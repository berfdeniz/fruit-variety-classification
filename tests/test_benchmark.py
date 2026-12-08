import json

import pandas as pd
import pytest
import torch
from torch import nn

from fruitcls.benchmark import OUT_DIR, REFERENCE_RUNS, run_benchmark, time_forward
from fruitcls.weights import CHECKPOINT_FILE, RUNS_DIR, final_runs, read_manifest
from test_predict import make_run, no_downloads  # noqa: F401

COLUMNS = ["model", "run", "input_size", "n_params", "checkpoint_mb", "fp32_params_mb", "device", "batch_size",
           "median_ms_per_batch", "iqr_ms_per_batch", "ms_per_image", "images_per_s", "warmup", "iterations"]


def test_time_forward_returns_one_positive_timing_per_iteration():
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 20))
    timings = time_forward(model, 32, 2, torch.device("cpu"), warmup=2, iterations=3)
    assert timings.shape == (3,) and (timings > 0).all()


def test_rows_cover_every_model_device_and_batch_size(tmp_path):
    for name in ("toy_a", "toy_b"):
        make_run(tmp_path, name=name)
    table = run_benchmark(dict(A="toy_a", B="toy_b"), tmp_path, ["cpu"], (1, 4), warmup=1, iterations=2)
    assert list(table.columns) == COLUMNS and len(table) == 4
    assert list(zip(table.model, table.batch_size)) == [("A", 1), ("A", 4), ("B", 1), ("B", 4)]
    assert (table.ms_per_image == table.median_ms_per_batch / table.batch_size).all()
    assert (table.images_per_s == 1000 * table.batch_size / table.median_ms_per_batch).all()
    assert (table.checkpoint_mb == (tmp_path / "toy_a" / CHECKPOINT_FILE).stat().st_size / 1e6).all()
    assert (table.fp32_params_mb == table.n_params * 4 / 1e6).all()


def test_parameter_count_must_match_the_recorded_metrics(tmp_path):
    run_dir, _ = make_run(tmp_path)
    (run_dir / "metrics.json").write_text(json.dumps(dict(n_params=1)))
    with pytest.raises(ValueError, match="parameters"):
        run_benchmark(dict(A="toy_run"), tmp_path, ["cpu"], (1,), warmup=0, iterations=1)


def test_reference_runs_are_the_final_rgb_checkpoint_of_each_architecture():
    assert len(REFERENCE_RUNS) == 5 and set(REFERENCE_RUNS.values()) <= set(final_runs())
    assert all("_rgb_ce_s0" in run for run in REFERENCE_RUNS.values())


def test_recorded_results_match_the_published_checkpoints():
    path = OUT_DIR / "inference.csv"
    if not path.is_file():
        pytest.skip("benchmark not run yet")
    table = pd.read_csv(path)
    manifest = read_manifest()
    assert list(table.columns) == COLUMNS
    assert set(table.model) == set(REFERENCE_RUNS) and table.groupby("model").size().nunique() == 1
    for row in table.itertuples():
        assert row.run == REFERENCE_RUNS[row.model]
        assert row.n_params == json.loads((RUNS_DIR / row.run / "metrics.json").read_text())["n_params"]
        assert row.checkpoint_mb == pytest.approx(manifest[row.run]["bytes"] / 1e6, abs=1e-6)
    assert json.loads((OUT_DIR / "environment.json").read_text())["chip"]
