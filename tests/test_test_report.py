import numpy as np
import pandas as pd
import pytest

import fruitcls.test_report as report
from fruitcls.evaluate import compute_metrics
from fruitcls.train import NLL_PROB_EPS

CLASSES = [f"class {i}" for i in range(5)]


def sample_predictions():
    rng = np.random.default_rng(0)
    targets = np.repeat(np.arange(len(CLASSES)), [7, 3, 6, 4, 5])
    preds = np.where(rng.random(len(targets)) < 0.7, targets, rng.integers(0, len(CLASSES), len(targets)))
    preds[preds == 4] = 0
    return pd.DataFrame(dict(target=targets, pred=preds))


def stored_outputs(tmp_path, predictions):
    result = compute_metrics(predictions.target, predictions.pred, CLASSES)
    per_class = result["per_class"]
    per_class["nll"] = np.random.default_rng(1).uniform(0.001, 3.0, len(CLASSES))
    path = tmp_path / "per_class.csv"
    per_class.to_csv(path, index=False, float_format="%.6f")
    metrics = dict(macro_f1=result["macro_f1"], balanced_nll=float(np.nanmean(per_class.nll)),
                   nll_prob_eps=NLL_PROB_EPS)
    return pd.read_csv(path), metrics


def test_per_class_from_predictions_matches_evaluate():
    predictions = sample_predictions()
    reference = compute_metrics(predictions.target, predictions.pred, CLASSES)["per_class"]
    recomputed = report.per_class_from_predictions(predictions.target, predictions.pred, len(CLASSES))
    for column in ("precision", "recall", "f1"):
        assert np.allclose(recomputed[column], reference[column], rtol=0, atol=1e-12)
    assert recomputed.support.tolist() == reference.support.tolist()
    assert recomputed.precision[4] == 0 and recomputed.f1[4] == 0


def test_check_per_class_metrics_accepts_rounded_outputs(tmp_path):
    predictions = sample_predictions()
    per_class, metrics = stored_outputs(tmp_path, predictions)
    report.check_per_class_metrics(per_class, predictions, metrics, "run/test")


@pytest.mark.parametrize("column", ["precision", "recall", "f1"])
def test_check_per_class_metrics_rejects_changed_metric(tmp_path, column):
    predictions = sample_predictions()
    per_class, metrics = stored_outputs(tmp_path, predictions)
    per_class.loc[1, column] += 2e-6
    with pytest.raises(ValueError, match=f"{column} differs from predictions.csv for \\['class 1'\\]"):
        report.check_per_class_metrics(per_class, predictions, metrics, "run/test")


def test_check_per_class_metrics_rejects_changed_support(tmp_path):
    predictions = sample_predictions()
    per_class, metrics = stored_outputs(tmp_path, predictions)
    per_class.loc[0, "support"] += 1
    with pytest.raises(ValueError, match="support differs"):
        report.check_per_class_metrics(per_class, predictions, metrics, "run/test")


def test_check_per_class_metrics_rejects_balanced_nll_mismatch(tmp_path):
    predictions = sample_predictions()
    per_class, metrics = stored_outputs(tmp_path, predictions)
    metrics["balanced_nll"] += 1e-5
    with pytest.raises(ValueError, match="differs from balanced_nll"):
        report.check_per_class_metrics(per_class, predictions, metrics, "run/test")


@pytest.mark.parametrize("value", [np.nan, -0.001, -np.log(NLL_PROB_EPS) + 0.01])
def test_check_per_class_metrics_rejects_invalid_nll(tmp_path, value):
    predictions = sample_predictions()
    per_class, metrics = stored_outputs(tmp_path, predictions)
    per_class.loc[2, "nll"] = value
    metrics["balanced_nll"] = float(per_class.nll.mean())
    with pytest.raises(ValueError, match="nll outside"):
        report.check_per_class_metrics(per_class, predictions, metrics, "run/test")


def test_check_per_class_metrics_rejects_other_nll_eps(tmp_path):
    predictions = sample_predictions()
    per_class, metrics = stored_outputs(tmp_path, predictions)
    metrics["nll_prob_eps"] = 1e-9
    with pytest.raises(ValueError, match="nll_prob_eps"):
        report.check_per_class_metrics(per_class, predictions, metrics, "run/test")
