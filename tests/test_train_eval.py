import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from fruitcls.evaluate import compute_metrics, evaluate
from fruitcls.train import (compute_class_weights, is_better_checkpoint, load_config, make_loader,
                             parse_overrides, predict, train)

CLASSES = ["a", "b", "c"]
COUNTS = {"train": [30, 20, 10], "val": [10, 10, 10], "test": [8, 8, 8]}
CALLS = []


class Toy(Dataset):
    def __init__(self, counts, seed):
        g = torch.Generator().manual_seed(seed)
        self.targets = [c for c, n in enumerate(counts) for _ in range(n)]
        self.x = torch.randn(len(self.targets), 3, 8, 8, generator=g) * 0.3
        for i, c in enumerate(self.targets):
            self.x[i, c] += 1.5

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.x[i], self.targets[i]


def toy_dataset(split, data_cfg):
    CALLS.append((split, dict(data_cfg)))
    return Toy(COUNTS[split], seed={"train": 0, "val": 1, "test": 2}[split])


def tiny_model(num_classes, width=8):
    return nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(width, num_classes))


def wrong_output_model(num_classes):
    return tiny_model(num_classes + 1)


def make_cfg(tmp_path, name="toy", **train_overrides):
    return load_config(overrides=dict(
        name=name, device="cpu", class_names=CLASSES,
        paths=dict(runs_dir=str(tmp_path / "runs"), log_file=str(tmp_path / "experiment_log.csv"),
                   test_log_file=str(tmp_path / "test_evaluations.csv")),
        data=dict(builder=toy_dataset), model=dict(builder=tiny_model),
        train=dict(dict(epochs=6, batch_size=16, lr=0.05), **train_overrides)))


BUILDERS = dict(data=dict(builder=toy_dataset), model=dict(builder=tiny_model))


def test_defaults_match_agreed_hyperparameters():
    cfg = load_config(overrides=dict(name="x", model=dict(builder="m:f")))
    t = cfg["train"]
    assert (t["optimizer"], t["lr"], t["weight_decay"], t["scheduler"]) == ("adamw", 0.001, 0.0001, "cosine")
    assert (t["batch_size"], t["epochs"], t["early_stopping_patience"]) == (64, 30, 5)
    assert cfg["data"]["input_size"] == 100 and cfg["num_classes"] == 20


def test_overrides_are_typed_and_nested():
    o = parse_overrides(["train.lr=3e-4", "data.color=gray", "data.color_jitter=true", "train.epochs=5"])
    assert o == {"train": {"lr": 3e-4, "epochs": 5}, "data": {"color": "gray", "color_jitter": True}}
    with pytest.raises(ValueError):
        parse_overrides(["train.lr"])


def test_config_requires_name_and_model_builder():
    with pytest.raises(ValueError):
        load_config(overrides=dict(model=dict(builder="m:f")))
    with pytest.raises(ValueError):
        load_config(overrides=dict(name="x"))


def test_training_end_to_end_writes_outputs_and_selects_best_val_macro_f1(tmp_path):
    CALLS.clear()
    run_dir, metrics = train(make_cfg(tmp_path))
    for f in ("config.yaml", "history.csv", "curves.png", "best.pt", "metrics.json"):
        assert (run_dir / f).exists(), f
    history = pd.read_csv(run_dir / "history.csv")
    best = None
    for row in history.to_dict("records"):
        if is_better_checkpoint(row, best):
            best = row
    assert metrics["best_epoch"] == int(best["epoch"])
    assert metrics["best_val_macro_f1"] == pytest.approx(best["val_macro_f1"])
    assert metrics["best_val_balanced_nll"] == pytest.approx(best["val_balanced_nll"])
    assert metrics["f1_tie_tolerance"] == 0.001 and "selection_rule" in metrics
    assert metrics["best_val_macro_f1"] > 0.9
    assert [s for s, _ in CALLS] == ["train", "val"]
    log = pd.read_csv(tmp_path / "experiment_log.csv")
    assert len(log) == 1 and log.name[0] == "toy" and log.best_epoch[0] == metrics["best_epoch"]


def test_saved_checkpoint_reproduces_best_val_score(tmp_path):
    cfg = make_cfg(tmp_path)
    run_dir, metrics = train(cfg)
    model = tiny_model(3)
    model.load_state_dict(torch.load(run_dir / "best.pt")["model_state"])
    y, p = predict(model, make_loader(toy_dataset("val", cfg["data"]), cfg, False), torch.device("cpu"))
    assert compute_metrics(y, p, CLASSES)["macro_f1"] == pytest.approx(metrics["best_val_macro_f1"])


def test_early_stopping_after_patience(tmp_path):
    _, metrics = train(make_cfg(tmp_path, lr=0.0, epochs=10, early_stopping_patience=2))
    assert metrics["stopped_early"] and metrics["epochs_run"] == 3 and metrics["best_epoch"] == 1


def test_training_is_deterministic(tmp_path):
    h1 = pd.read_csv(train(make_cfg(tmp_path, name="r1"))[0] / "history.csv")
    h2 = pd.read_csv(train(make_cfg(tmp_path, name="r2"))[0] / "history.csv")
    cols = ["train_loss", "val_loss", "val_macro_f1"]
    assert np.allclose(h1[cols], h2[cols])


def test_class_weights_from_train_targets_only(tmp_path):
    w = compute_class_weights([0] * 30 + [1] * 20 + [2] * 10, 3)
    assert torch.allclose(w, torch.tensor([60 / 90, 60 / 60, 60 / 30]))
    with pytest.raises(ValueError):
        compute_class_weights([0, 0, 1], 3)
    _, metrics = train(make_cfg(tmp_path, loss="weighted_ce"))
    assert metrics["class_weights"] == pytest.approx([60 / 90, 1.0, 2.0])


def test_test_split_is_never_loaded_during_training(tmp_path):
    CALLS.clear()
    train(make_cfg(tmp_path, early_stopping_patience=1))
    assert "test" not in [s for s, _ in CALLS]


def test_wrong_model_output_shape_is_rejected(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["model"]["builder"] = wrong_output_model
    with pytest.raises(ValueError):
        train(cfg)


def test_compute_metrics_on_known_predictions():
    r = compute_metrics(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0]), CLASSES)
    assert r["accuracy"] == pytest.approx(4 / 6)
    f1 = [2 * 0.5 * 0.5 / 1.0, 2 * (2 / 3) * 1 / (2 / 3 + 1), 2 * 1 * 0.5 / 1.5]
    assert r["macro_f1"] == pytest.approx(np.mean(f1))
    assert r["confusion"].tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert r["per_class"].support.tolist() == [2, 2, 2]


def test_evaluate_val_writes_outputs_matching_training(tmp_path):
    run_dir, metrics = train(make_cfg(tmp_path))
    out_dir, summary = evaluate(run_dir, "val", overrides=BUILDERS)
    assert summary["macro_f1"] == pytest.approx(metrics["best_val_macro_f1"])
    assert summary["checkpoint_epoch"] == metrics["best_epoch"]
    for f in ("metrics.json", "per_class.csv", "confusion_matrix.csv", "confusion_matrix.png", "predictions.csv"):
        assert (out_dir / f).exists(), f


def test_test_evaluation_requires_final_flag_and_is_logged(tmp_path):
    run_dir, _ = train(make_cfg(tmp_path))
    with pytest.raises(PermissionError):
        evaluate(run_dir, "test", overrides=BUILDERS)
    out_dir, summary = evaluate(run_dir, "test", overrides=BUILDERS, final=True)
    assert summary["n"] == 24 and out_dir.name == "test"
    log = pd.read_csv(tmp_path / "test_evaluations.csv")
    assert len(log) == 1 and log.run[0] == "toy"


def test_evaluation_condition_override_reaches_dataset_builder(tmp_path):
    run_dir, _ = train(make_cfg(tmp_path))
    CALLS.clear()
    overrides = dict(BUILDERS, data=dict(builder=toy_dataset, color="gray"))
    out_dir, summary = evaluate(run_dir, "val", overrides=overrides, tag="gray")
    assert CALLS[-1][0] == "val" and CALLS[-1][1]["color"] == "gray"
    assert out_dir.name == "val_gray" and json.loads((out_dir / "metrics.json").read_text())["tag"] == "gray"
