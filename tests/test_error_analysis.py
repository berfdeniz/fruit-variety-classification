import json

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import fruitcls.error_analysis as analysis
from fruitcls.config import load_dataset_config

NAMES = ["class a", "class b", "class c"]
TARGETS = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
PREDS = np.array([0, 0, 1, 1, 1, 1, 2, 2, 0, 2])


def make_run(tmp_path, color="gray"):
    run_dir = tmp_path / "e2_baseline_gray_ce_s0"
    (run_dir / "eval" / "val").mkdir(parents=True)
    f1 = f1_score(TARGETS, PREDS, average="macro", labels=[0, 1, 2], zero_division=0)
    accuracy = accuracy_score(TARGETS, PREDS)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(dict(class_names=NAMES, data=dict(color=color))))
    (run_dir / "metrics.json").write_text(json.dumps(dict(best_epoch=3, best_val_macro_f1=f1,
                                                          best_val_accuracy=accuracy)))
    evaluation = dict(split="val", tag=None, cross_condition=False, n=len(TARGETS),
                      evaluated_condition=dict(color=color), checkpoint_epoch=3, macro_f1=f1, accuracy=accuracy)
    (run_dir / "eval" / "val" / "metrics.json").write_text(json.dumps(evaluation))
    pd.DataFrame(dict(target=TARGETS, pred=PREDS)).to_csv(run_dir / "eval" / "val" / "predictions.csv", index=False)
    pd.DataFrame(confusion_matrix(TARGETS, PREDS), index=NAMES, columns=NAMES).to_csv(
        run_dir / "eval" / "val" / "confusion_matrix.csv")
    log = {run_dir.name: dict(best_epoch="3", best_val_macro_f1=str(round(f1, 4)),
                              best_val_accuracy=str(round(accuracy, 4)))}
    return run_dir, log


def edit_json(path, **changes):
    data = json.loads(path.read_text())
    data.update(changes)
    path.write_text(json.dumps(data))


def test_sources_are_the_final_runs():
    rows = analysis.sources()
    runs = [row[-1] for row in rows]
    assert len(runs) == len(set(runs)) == 15
    assert sorted(r for r in runs if "_rgb_" in r) == [f"e1sel_{m}_rgb_ce_s{s}" for m in ("baseline", "residual")
                                                      for s in (0, 1, 2)]
    assert all(color == "gray" for *_, color, run in rows if run.startswith("e2_"))
    assert not any(run.startswith(("e1_", "e4")) for run in runs)


def test_val_split_reads_only_validation_rows(tmp_path):
    path = tmp_path / "split.csv"
    pd.DataFrame(dict(path=["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"], label=[0, 1, 2, 1, 0],
                      split=["train", "val", "test", "val", "unused"])).to_csv(path, index=False)
    paths, labels = analysis.val_split(path)
    assert paths == ["b.jpg", "d.jpg"]
    assert labels.tolist() == [1, 1]


def test_load_predictions_accepts_consistent_run(tmp_path):
    run_dir, log = make_run(tmp_path)
    preds, matrix, evaluation = analysis.load_predictions(run_dir, "gray", TARGETS, NAMES, log)
    assert preds.tolist() == PREDS.tolist()
    assert matrix.sum() - np.trace(matrix) == 2
    assert evaluation["checkpoint_epoch"] == 3


@pytest.mark.parametrize("mutation, message", [
    ("test_split", "own-condition validation"),
    ("tag", "own-condition validation"),
    ("cross_condition", "own-condition validation"),
    ("epoch", "best validation result"),
    ("training_f1", "best validation result"),
    ("colour", "training colour"),
    ("log", "experiment_log.csv"),
    ("targets", "targets differ"),
    ("predictions", "not reproducible"),
    ("matrix", "confusion_matrix.csv"),
])
def test_load_predictions_rejects_inconsistent_run(tmp_path, mutation, message):
    run_dir, log = make_run(tmp_path)
    evaluation = run_dir / "eval" / "val" / "metrics.json"
    color = "gray"
    if mutation == "test_split":
        edit_json(evaluation, split="test")
    elif mutation == "tag":
        edit_json(evaluation, tag="gray")
    elif mutation == "cross_condition":
        edit_json(evaluation, cross_condition=True)
    elif mutation == "epoch":
        edit_json(evaluation, checkpoint_epoch=4)
    elif mutation == "training_f1":
        edit_json(run_dir / "metrics.json", best_val_macro_f1=0.5)
    elif mutation == "colour":
        color = "rgb"
    elif mutation == "log":
        log[run_dir.name]["best_val_macro_f1"] = "0.1234"
    elif mutation in ("targets", "predictions"):
        frame = pd.read_csv(run_dir / "eval" / "val" / "predictions.csv")
        frame.loc[0, "target" if mutation == "targets" else "pred"] = 2
        frame.to_csv(run_dir / "eval" / "val" / "predictions.csv", index=False)
    elif mutation == "matrix":
        frame = pd.read_csv(run_dir / "eval" / "val" / "confusion_matrix.csv", index_col=0)
        frame.iloc[0, 0] += 1
        frame.to_csv(run_dir / "eval" / "val" / "confusion_matrix.csv")
    with pytest.raises(ValueError, match=message):
        analysis.load_predictions(run_dir, color, TARGETS, NAMES, log)


def test_pair_counts_reads_both_directions():
    names = [fruit.name for fruit in load_dataset_config().classes]
    matrix = np.diag(np.full(len(names), 10))
    peach, nectarine = names.index("Peach 1"), names.index("Nectarine 1")
    matrix[nectarine, peach] = 4
    matrix[peach, nectarine] = 1
    rows = {(row["class_a"], row["class_b"]): row for row in analysis.pair_counts(matrix, names)}
    assert len(rows) == len(analysis.PAIRS)
    assert rows[("Peach 1", "Nectarine 1")] == dict(class_a="Peach 1", class_b="Nectarine 1", a_as_b=1, b_as_a=4,
                                                     a_support=11, b_support=14)
    assert rows[("Lemon 1", "Lemon Meyer 1")]["a_as_b"] == rows[("Lemon 1", "Lemon Meyer 1")]["b_as_a"] == 0


def test_error_examples_ranks_by_frequency_and_prefers_unseen_images():
    errors = pd.DataFrame(dict(run=["r1", "r1", "r1", "r2", "r2", "r2"],
                               path=["x.jpg", "y.jpg", "z.jpg", "x.jpg", "w.jpg", "v.jpg"],
                               true=[1, 1, 1, 2, 2, 0], pred=[0, 0, 0, 0, 0, 2]))
    examples = analysis.error_examples(errors, limit=2)
    assert [(e["true"], e["pred"], e["count"]) for e in examples] == [(1, 0, 3), (2, 0, 2)]
    assert [e["path"] for e in examples] == ["x.jpg", "w.jpg"]
