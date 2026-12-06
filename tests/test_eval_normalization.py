import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torchvision import transforms

import fruitcls.data as data_module
from fruitcls.config import load_dataset_config
from fruitcls.data import build_dataset
from fruitcls.evaluate import evaluate, training_stats_condition
from fruitcls.models.scratch import baseline_cnn
from fruitcls.transforms import spatial_transform
from fruitcls.train import (NLL_PROB_EPS, class_balanced_nll, make_loader, per_class_nll, predict_logits,
                            train, true_class_nll)
from test_train_eval import BUILDERS, CALLS, make_cfg, tiny_model, toy_dataset

RGB_STATS = ([0.639580, 0.549652, 0.474989], [0.324946, 0.360747, 0.385605])
CONDITIONS = [("gray", 100), ("rgb", 64), ("rgb", 32), ("gray", 32)]
RAW = load_dataset_config().local_dir
needs_raw = pytest.mark.skipif(not RAW.is_dir(), reason="Raw data is not downloaded")


@pytest.fixture
def stats_calls(monkeypatch):
    calls = []

    def fake(dataset, color, resolution, input_size, manifest):
        calls.append((color, resolution, input_size))
        return RGB_STATS if (color, resolution, input_size) == ("rgb", 100, 100) else ([0.5] * 3, [0.25] * 3)

    monkeypatch.setattr(data_module, "train_statistics", fake)
    return calls


def normalize_of(dataset):
    return next(op for op in dataset.transform.pipeline.transforms if isinstance(op, transforms.Normalize))


def test_without_stats_condition_each_condition_uses_its_own_statistics(stats_calls):
    build_dataset("train", dict(normalization="train_stats", color="gray", resolution=32))
    assert stats_calls == [("gray", 32, 100)]


@pytest.mark.parametrize(("color", "resolution"), CONDITIONS)
def test_stats_condition_pins_statistics_while_image_condition_changes(stats_calls, color, resolution):
    cfg = dict(normalization="train_stats", color=color, resolution=resolution,
               stats_condition=dict(color="rgb", resolution=100, input_size=100))
    dataset = build_dataset("val", cfg)
    assert stats_calls == [("rgb", 100, 100)]
    assert list(normalize_of(dataset).mean) == RGB_STATS[0]
    assert (dataset.transform.color, dataset.transform.resolution) == (color, resolution)


@pytest.mark.parametrize("bad", [dict(color="sepia"), dict(resolution=50), dict(colour="rgb")])
def test_invalid_stats_condition_is_rejected(stats_calls, bad):
    with pytest.raises(ValueError):
        build_dataset("val", dict(normalization="train_stats", stats_condition=bad))


@needs_raw
@pytest.mark.parametrize(("color", "resolution"), CONDITIONS)
def test_val_tensor_is_degraded_image_normalized_with_rgb_statistics(stats_calls, color, resolution):
    cfg = dict(normalization="train_stats", color=color, resolution=resolution,
               stats_condition=dict(color="rgb", resolution=100, input_size=100))
    dataset = build_dataset("val", cfg)
    path, _ = dataset.samples[0]
    with Image.open(dataset.root / path) as source:
        image = spatial_transform(source.convert("RGB"), color, resolution, 100)
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in RGB_STATS)
    expected = (transforms.functional.to_tensor(image) - mean) / std
    assert torch.allclose(dataset[0][0], expected, atol=1e-6)


def test_training_condition_is_read_from_saved_config():
    assert training_stats_condition(dict(color="rgb", resolution=100, input_size=100)) == \
        dict(color="rgb", resolution=100, input_size=100)
    assert training_stats_condition(dict(color="gray", resolution=64, input_size=224, stats_condition=None)) == \
        dict(color="gray", resolution=64, input_size=224)


@pytest.mark.parametrize("override", [dict(color="gray"), dict(resolution=64), dict(resolution=32),
                                      dict(stats_condition=dict(color="gray"))])
def test_evaluate_pins_statistics_to_the_training_condition(tmp_path, override):
    run_dir, _ = train(make_cfg(tmp_path))
    CALLS.clear()
    overrides = dict(BUILDERS, data=dict(builder=toy_dataset, **override))
    out_dir, summary = evaluate(run_dir, "val", overrides=overrides, tag="cond")
    received = CALLS[-1][1]
    assert received["stats_condition"] == dict(color="rgb", resolution=100, input_size=100)
    for key, value in override.items():
        if key != "stats_condition":
            assert received[key] == value
    saved = json.loads((out_dir / "metrics.json").read_text())
    assert saved["normalization"]["stats_condition"] == dict(color="rgb", resolution=100, input_size=100)


def make_real_rgb_run(tmp_path):
    run_dir = tmp_path / "rgb_run"
    run_dir.mkdir()
    cfg = make_cfg(tmp_path, name="rgb_run")
    cfg.update(class_names=load_dataset_config().class_names, num_classes=20)
    cfg["data"] = dict(builder="fruitcls.data:build_dataset", color="rgb", resolution=100, input_size=100,
                       normalization="train_stats", augment=True, color_jitter=False, color_shift="none",
                       stats_condition=None)
    cfg["model"] = dict(builder="fruitcls.models.scratch:baseline_cnn", pretrained=False, kwargs={})
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.manual_seed(0)
    torch.save(dict(model_state=baseline_cnn(20).state_dict(), epoch=1), run_dir / "best.pt")
    return run_dir


@needs_raw
@pytest.mark.parametrize(("color", "resolution", "tag"), [("gray", 100, "gray"), ("rgb", 64, "res64"),
                                                          ("rgb", 32, "res32")])
def test_rgb_run_evaluates_degraded_val_with_its_own_rgb_statistics(tmp_path, stats_calls, color, resolution, tag):
    run_dir = make_real_rgb_run(tmp_path)
    out_dir, summary = evaluate(run_dir, "val", overrides=dict(data=dict(color=color, resolution=resolution)),
                                tag=tag)
    assert stats_calls == [("rgb", 100, 100)]
    assert summary["n"] == 1599 and out_dir.name == f"val_{tag}"
    assert summary["normalization"] == dict(kind="train_stats", stats_source="training", diagnostic=False,
                                            stats_condition=dict(color="rgb", resolution=100, input_size=100),
                                            mean=RGB_STATS[0], std=RGB_STATS[1])


def test_nll_uses_true_class_probability_and_balances_classes():
    targets = np.array([0, 0, 0, 1])
    probs = torch.tensor([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]], dtype=torch.float64)
    logits = probs.log()
    per_class = per_class_nll(targets, logits, 2)
    assert per_class[0] == pytest.approx(-(math.log(0.9) + math.log(0.6) + math.log(0.3)) / 3)
    assert per_class[1] == pytest.approx(-math.log(0.8))
    assert class_balanced_nll(targets, logits, 2) == pytest.approx((per_class[0] + per_class[1]) / 2)
    assert class_balanced_nll(targets, logits, 2) != pytest.approx(float(true_class_nll(targets, logits).mean()))


def test_wrong_prediction_is_scored_by_true_class_not_predicted_class():
    logits = torch.tensor([[0.0, math.log(9.0)]])
    assert float(true_class_nll(np.array([0]), logits)[0]) == pytest.approx(-math.log(0.1))


def test_absent_class_is_ignored_in_the_balanced_mean():
    targets = np.array([0, 0])
    logits = torch.zeros(2, 3)
    assert math.isnan(per_class_nll(targets, logits, 3)[2])
    assert class_balanced_nll(targets, logits, 3) == pytest.approx(math.log(3.0))


def test_nll_is_finite_and_capped_for_extreme_logits():
    logits = torch.tensor([[-1e4, 1e4], [1e4, -1e4]])
    nll = true_class_nll(np.array([0, 0]), logits)
    assert torch.isfinite(nll).all()
    assert float(nll[0]) == pytest.approx(-math.log(NLL_PROB_EPS))
    assert float(nll[1]) == pytest.approx(0.0, abs=1e-12)


def test_eval_nll_on_training_condition_matches_selected_checkpoint(tmp_path):
    run_dir, metrics = train(make_cfg(tmp_path))
    _, summary = evaluate(run_dir, "val", overrides=BUILDERS)
    assert summary["balanced_nll"] == pytest.approx(metrics["best_val_balanced_nll"], rel=1e-6)
    assert summary["cross_condition"] is False
    assert summary["training_condition"] == summary["evaluated_condition"]


@pytest.mark.parametrize(("override", "tag"), [(dict(color="gray"), "gray"), (dict(resolution=64), "res64"),
                                               (dict(resolution=32), "res32")])
def test_cross_condition_eval_records_nll_condition_and_normalization(tmp_path, override, tag):
    cfg = make_cfg(tmp_path)
    run_dir, _ = train(cfg)
    out_dir, summary = evaluate(run_dir, "val", overrides=dict(BUILDERS, data=dict(builder=toy_dataset, **override)),
                                tag=tag)
    model = tiny_model(3)
    model.load_state_dict(torch.load(run_dir / "best.pt")["model_state"])
    y, logits = predict_logits(model, make_loader(toy_dataset("val", cfg["data"]), cfg, False), torch.device("cpu"))
    saved = json.loads((out_dir / "metrics.json").read_text())
    assert saved["balanced_nll"] == pytest.approx(class_balanced_nll(y, logits, 3))
    assert saved["cross_condition"] is True
    assert saved["training_condition"] == dict(color="rgb", resolution=100, input_size=100, color_shift="none")
    expected = dict(saved["training_condition"], **override)
    assert saved["evaluated_condition"] == expected
    assert saved["normalization"]["stats_condition"] == dict(color="rgb", resolution=100, input_size=100)
    per_class = pd.read_csv(out_dir / "per_class.csv")
    assert np.nanmean(per_class.nll) == pytest.approx(saved["balanced_nll"], abs=1e-5)


GRAY_STATS = ([0.5] * 3, [0.25] * 3)


@pytest.mark.parametrize("override", [dict(color="gray"), dict(resolution=64)])
def test_default_evaluation_keeps_training_statistics_even_if_stats_condition_is_set(tmp_path, override):
    run_dir, _ = train(make_cfg(tmp_path))
    CALLS.clear()
    data = dict(builder=toy_dataset, stats_condition=dict(color="gray", resolution=64), **override)
    _, summary = evaluate(run_dir, "val", overrides=dict(BUILDERS, data=data), tag="x")
    assert CALLS[-1][1]["stats_condition"] == dict(color="rgb", resolution=100, input_size=100)
    assert summary["normalization"]["stats_source"] == "training"
    assert summary["normalization"]["diagnostic"] is False


def test_diagnostic_source_uses_the_evaluated_condition_statistics(tmp_path):
    run_dir, _ = train(make_cfg(tmp_path))
    CALLS.clear()
    data = dict(builder=toy_dataset, color="gray", stats_condition=dict(color="rgb"))
    out_dir, summary = evaluate(run_dir, "val", overrides=dict(BUILDERS, data=data), tag="gray_graystats",
                                stats_source="evaluated")
    assert CALLS[-1][1]["stats_condition"] == dict(color="gray", resolution=100, input_size=100)
    saved = json.loads((out_dir / "metrics.json").read_text())
    assert saved["normalization"]["stats_source"] == "evaluated" and saved["normalization"]["diagnostic"] is True
    assert saved["normalization"]["stats_condition"] == dict(color="gray", resolution=100, input_size=100)
    assert saved["training_condition"]["color"] == "rgb" and saved["evaluated_condition"]["color"] == "gray"
    assert saved["cross_condition"] is True and out_dir.name == "val_gray_graystats"


def test_diagnostic_source_requires_tag_val_split_and_a_fresh_output(tmp_path):
    run_dir, _ = train(make_cfg(tmp_path))
    gray = dict(BUILDERS, data=dict(builder=toy_dataset, color="gray"))
    with pytest.raises(ValueError):
        evaluate(run_dir, "val", overrides=gray, stats_source="evaluated")
    with pytest.raises(PermissionError):
        evaluate(run_dir, "test", overrides=gray, tag="d", final=True, stats_source="evaluated")
    with pytest.raises(ValueError):
        evaluate(run_dir, "val", overrides=gray, tag="d", stats_source="something")
    evaluate(run_dir, "val", overrides=gray, tag="d", stats_source="evaluated")
    before = (run_dir / "eval" / "val_d" / "metrics.json").read_bytes()
    with pytest.raises(FileExistsError):
        evaluate(run_dir, "val", overrides=gray, tag="d", stats_source="evaluated")
    assert (run_dir / "eval" / "val_d" / "metrics.json").read_bytes() == before


def test_cli_defaults_to_training_statistics(monkeypatch):
    import fruitcls.evaluate as ev
    seen = {}

    def fake(run, split, overrides, tag, final, stats_source):
        seen["source"] = stats_source
        return Path("x"), {}

    monkeypatch.setattr(ev, "evaluate", fake)
    ev.main(["--run", "r", "--split", "val"])
    assert seen["source"] == "training"
    ev.main(["--run", "r", "--split", "val", "--tag", "t", "--stats-source", "evaluated"])
    assert seen["source"] == "evaluated"


@needs_raw
def test_rgb_run_on_gray_val_with_diagnostic_gray_statistics(tmp_path, stats_calls):
    run_dir = make_real_rgb_run(tmp_path)
    out_dir, summary = evaluate(run_dir, "val", overrides=dict(data=dict(color="gray")), tag="gray_graystats",
                                stats_source="evaluated")
    assert stats_calls == [("gray", 100, 100)]
    assert summary["n"] == 1599
    assert summary["normalization"] == dict(kind="train_stats", stats_source="evaluated", diagnostic=True,
                                            stats_condition=dict(color="gray", resolution=100, input_size=100),
                                            mean=GRAY_STATS[0], std=GRAY_STATS[1])
    assert summary["training_condition"]["color"] == "rgb" and summary["evaluated_condition"]["color"] == "gray"
    assert summary["cross_condition"] is True
