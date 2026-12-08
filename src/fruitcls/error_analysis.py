import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from fruitcls.config import PROJECT_ROOT, load_dataset_config
from fruitcls.data import SPLIT_CSV

FAMILIES = ("apple", "pear", "cherry", "lemon", "grape", "peach")
PAIRS = (
    ("Peach 1", "Nectarine 1"),
    ("Lemon 1", "Lemon Meyer 1"),
    ("Apple Golden 1", "Apple Granny Smith 1"),
    ("Apple Golden 1", "Pear Williams 1"),
    ("Cherry 1", "Plum 1"),
    ("Grape Blue 1", "Plum 1"),
)
N_VAL = 1599
SEEDS = (0, 1, 2)
SCRATCH = {"baseline": "Baseline CNN", "residual": "Compact Residual CNN"}
PRETRAINED = {"mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNetB0", "resnet50": "ResNet50"}
FIGURES = {"rgb": "12_b6_rgb_reference_family_confusion.png", "gray": "13_b6_gray_family_confusion.png",
           "examples": "14_b6_validation_errors.png"}
EXAMPLE_SLOTS = 8


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    rows = []
    for model, label in SCRATCH.items():
        for seed in SEEDS:
            rows.append(("scratch", model, label, seed, "rgb", f"e1sel_{model}_rgb_ce_s{seed}"))
            rows.append(("scratch", model, label, seed, "gray", f"e2_{model}_gray_ce_s{seed}"))
    for model, label in PRETRAINED.items():
        rows.append(("pretrained", model, label, 0, "gray", f"e2_{model}_gray_ce_s0"))
    return rows


def val_split(path=SPLIT_CSV):
    with Path(path).open(newline="", encoding="utf-8") as manifest:
        rows = [row for row in csv.DictReader(manifest) if row["split"] == "val"]
    return [row["path"] for row in rows], np.array([int(row["label"]) for row in rows])


def read_experiment_log(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return {row["name"]: row for row in csv.DictReader(file)}


def load_predictions(run_dir, color, targets, class_names, log):
    where = f"{run_dir.name}/eval/val"
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    trained = json.loads((run_dir / "metrics.json").read_text())
    evaluation = json.loads((run_dir / "eval" / "val" / "metrics.json").read_text())
    check(config["class_names"] == class_names, f"{where}: unexpected class order")
    check(config["data"]["color"] == color, f"{where}: training colour is not {color}")
    check(evaluation["split"] == "val" and evaluation["tag"] is None and not evaluation["cross_condition"],
          f"{where}: not an own-condition validation evaluation")
    check(evaluation["n"] == len(targets), f"{where}: n = {evaluation['n']}")
    check(evaluation["evaluated_condition"]["color"] == color, f"{where}: evaluated colour is not {color}")
    check(evaluation["checkpoint_epoch"] == trained["best_epoch"]
          and evaluation["macro_f1"] == trained["best_val_macro_f1"]
          and evaluation["accuracy"] == trained["best_val_accuracy"],
          f"{where}: does not reproduce the best validation result of training")
    row = log.get(run_dir.name)
    check(row is not None and row["best_epoch"] == str(trained["best_epoch"])
          and row["best_val_macro_f1"] == str(round(evaluation["macro_f1"], 4))
          and row["best_val_accuracy"] == str(round(evaluation["accuracy"], 4)),
          f"{where}: differs from experiment_log.csv")
    predictions = pd.read_csv(run_dir / "eval" / "val" / "predictions.csv")
    check(np.array_equal(predictions.target.to_numpy(), targets), f"{where}: targets differ from the validation split")
    labels = list(range(len(class_names)))
    check(abs(accuracy_score(predictions.target, predictions.pred) - evaluation["accuracy"]) <= 1e-12
          and abs(f1_score(predictions.target, predictions.pred, average="macro", labels=labels, zero_division=0)
                  - evaluation["macro_f1"]) <= 1e-12, f"{where}: metrics not reproducible from predictions.csv")
    matrix = confusion_matrix(predictions.target, predictions.pred, labels=labels)
    stored = pd.read_csv(run_dir / "eval" / "val" / "confusion_matrix.csv", index_col=0)
    check(list(stored.index) == class_names and np.array_equal(stored.to_numpy(), matrix),
          f"{where}: confusion_matrix.csv does not match predictions.csv")
    return predictions.pred.to_numpy(), matrix, evaluation


def pair_counts(matrix, class_names):
    rows = []
    for a, b in PAIRS:
        i, j = class_names.index(a), class_names.index(b)
        rows.append(dict(class_a=a, class_b=b, a_as_b=int(matrix[i, j]), b_as_a=int(matrix[j, i]),
                         a_support=int(matrix[i].sum()), b_support=int(matrix[j].sum())))
    return rows


def error_examples(errors, limit):
    counts = errors.groupby(["true", "pred"]).size()
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    examples, shown = [], set()
    for (true, pred), count in ranked:
        candidates = errors[(errors.true == true) & (errors.pred == pred)]
        unseen = candidates[~candidates.path.isin(shown)]
        example = (unseen if len(unseen) else candidates).iloc[0]
        shown.add(example.path)
        examples.append(dict(example, count=int(count)))
    return examples


def plot_families(matrix, classes, path, title):
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for family, axis in zip(FAMILIES, axes.flat):
        labels = [i for i, fruit in enumerate(classes) if fruit.family == family]
        names = [classes[i].name.removesuffix(" 1") for i in labels] + ["Other"]
        counts = np.column_stack((
            matrix[np.ix_(labels, labels)],
            matrix[labels].sum(axis=1) - matrix[np.ix_(labels, labels)].sum(axis=1),
        ))
        support = counts.sum(axis=1, keepdims=True)
        rates = np.divide(counts, support, out=np.zeros_like(counts, dtype=float), where=support != 0)
        axis.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for row, col in np.ndindex(counts.shape):
            axis.text(col, row, str(counts[row, col]), ha="center", va="center",
                      color="white" if rates[row, col] > 0.55 else "black")
        axis.set_xticks(range(len(names)), names, rotation=25, ha="right")
        axis.set_yticks(range(len(labels)), names[:-1])
        axis.set_title(family.capitalize())
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
    figure.suptitle(title)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_examples(examples, class_names, root, path, title):
    figure, axes = plt.subplots(2, 4, figsize=(13, 8), layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for axis, example in zip(axes.flat, examples):
        with Image.open(root / example["path"]) as image:
            axis.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255)
        errors = f"{example['count']} error{'s' if example['count'] != 1 else ''}"
        axis.set_title(f"True: {class_names[example['true']]}\nPred: {class_names[example['pred']]}\n"
                       f"{errors} in six runs\n{example['run']} · {Path(example['path']).name}", fontsize=9)
    figure.suptitle(title)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def build(runs_dir, tables_dir, figures_dir, split_csv=SPLIT_CSV, experiment_log=None):
    classes = load_dataset_config().classes
    class_names = [fruit.name for fruit in classes]
    paths, targets = val_split(split_csv)
    check(len(targets) == N_VAL, f"validation split has {len(targets)} images")
    log = read_experiment_log(experiment_log or PROJECT_ROOT / "results" / "experiment_log.csv")
    summary, pairs, confusions, errors = [], [], [], []
    pooled = {color: np.zeros((len(class_names), len(class_names)), dtype=int) for color in ("rgb", "gray")}
    for family, model, label, seed, color, run in sources():
        preds, matrix, evaluation = load_predictions(runs_dir / run, color, targets, class_names, log)
        key = dict(run=run, family=family, model=model, model_label=label, color=color, seed=seed)
        wrong = np.flatnonzero(preds != targets)
        summary.append(dict(key, checkpoint_epoch=evaluation["checkpoint_epoch"], images=len(targets),
                            errors=len(wrong), accuracy=evaluation["accuracy"], macro_f1=evaluation["macro_f1"]))
        pairs.extend(dict(key, **row) for row in pair_counts(matrix, class_names))
        confusions.extend(dict(key, true=class_names[t], pred=class_names[p], count=int(matrix[t, p]))
                          for t, p in zip(*np.nonzero(matrix)) if t != p)
        errors.extend(dict(key, index=int(i), path=paths[i], true=int(targets[i]), pred=int(preds[i])) for i in wrong)
        if family == "scratch":
            pooled[color] += matrix
    errors = pd.DataFrame(errors)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(tables_dir / "validation_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(tables_dir / "hard_pairs.csv", index=False)
    pd.DataFrame(confusions).to_csv(tables_dir / "validation_confusions.csv", index=False)
    errors.assign(true_class=[class_names[t] for t in errors.true],
                  predicted_class=[class_names[p] for p in errors.pred]).drop(columns=["true", "pred"]).to_csv(
        tables_dir / "validation_errors.csv", index=False)
    totals = {color: int(pooled[color].sum() - np.trace(pooled[color])) for color in pooled}
    plot_families(pooled["rgb"], classes, figures_dir / FIGURES["rgb"],
                  "RGB reference models (Baseline and Compact Residual CNN, three seeds each) · validation · "
                  f"pooled predictions of six runs · {totals['rgb']} errors")
    plot_families(pooled["gray"], classes, figures_dir / FIGURES["gray"],
                  "Gray-trained models (E2a; Baseline and Compact Residual CNN, three seeds each) · gray validation · "
                  f"pooled predictions of six runs · {totals['gray']} errors")
    scratch_gray = errors[(errors.family == "scratch") & (errors.color == "gray")].reset_index(drop=True)
    plot_examples(error_examples(scratch_gray, EXAMPLE_SLOTS), class_names, load_dataset_config().local_dir,
                  figures_dir / FIGURES["examples"],
                  "Gray-trained scratch CNNs (E2a) · validation errors, one example per most frequent confusion · "
                  "shown in grayscale as seen by the models")


def main():
    parser = argparse.ArgumentParser(description="B6 error analysis from saved validation predictions.")
    parser.add_argument("--runs-dir", default=PROJECT_ROOT / "results" / "runs", type=Path)
    parser.add_argument("--tables-dir", default=PROJECT_ROOT / "reports" / "error_analysis", type=Path)
    parser.add_argument("--figures-dir", default=PROJECT_ROOT / "reports" / "figures", type=Path)
    args = parser.parse_args()
    build(args.runs_dir, args.tables_dir, args.figures_dir)


if __name__ == "__main__":
    main()
