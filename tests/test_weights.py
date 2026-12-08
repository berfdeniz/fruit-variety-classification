import hashlib
import io
import json
import re

import pytest
import yaml

from fruitcls import weights
from fruitcls.evaluate import training_stats_condition
from fruitcls.transforms import IMAGENET_MEAN, IMAGENET_STD
from fruitcls.weights import (CHECKPOINT_FILE, MANIFEST, NORMALIZATION_FILE, RELEASE_URL, RUNS_DIR, checkpoint_status,
                              download, final_runs, read_manifest, verify, write_manifest)

PAYLOAD = b"checkpoint bytes"


class FakeOpener:
    def __init__(self, payload=PAYLOAD):
        self.payload = payload
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        return io.BytesIO(self.payload)


def make_release(tmp_path, runs=("run_a", "run_b"), payload=PAYLOAD):
    runs_dir = tmp_path / "runs"
    for run in runs:
        (runs_dir / run).mkdir(parents=True)
        (runs_dir / run / "config.yaml").write_text("name: x\n")
        (runs_dir / run / CHECKPOINT_FILE).write_bytes(payload)
    manifest = tmp_path / "checkpoints.csv"
    write_manifest(runs_dir, manifest, list(runs))
    for run in runs:
        (runs_dir / run / CHECKPOINT_FILE).unlink()
    return runs_dir, manifest


def test_final_runs_are_the_39_test_evaluated_checkpoints():
    runs = final_runs()
    assert len(runs) == len(set(runs)) == 39
    for run in runs:
        assert (RUNS_DIR / run / "config.yaml").is_file()
        assert (RUNS_DIR / run / "eval" / "test" / "metrics.json").is_file() or \
            any((RUNS_DIR / run / "eval").glob("test_*/metrics.json"))
    assert not any(run.startswith(("e1_", "e4_")) or "weighted" in run for run in runs)


def test_manifest_lists_every_final_run_with_a_sha256():
    entries = read_manifest(MANIFEST)
    assert list(entries) == final_runs()
    for entry in entries.values():
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) and entry["bytes"] > 0


def test_local_checkpoints_match_the_manifest_when_present():
    statuses = verify()
    if any(status == "missing" for status in statuses.values()):
        pytest.skip("checkpoints not downloaded")
    assert set(statuses.values()) == {"ok"}


def test_normalization_files_match_the_recorded_training_statistics():
    for run in final_runs():
        record = json.loads((RUNS_DIR / run / NORMALIZATION_FILE).read_text())
        data = yaml.safe_load((RUNS_DIR / run / "config.yaml").read_text())["data"]
        assert record["kind"] == data["normalization"]
        if record["kind"] == "imagenet":
            assert (record["mean"], record["std"]) == (list(IMAGENET_MEAN), list(IMAGENET_STD))
            continue
        assert record["split"] == "train"
        assert record["stats_condition"] == training_stats_condition(data)
        recorded = json.loads((RUNS_DIR / run / "eval" / "test" / "metrics.json").read_text())["normalization"]
        assert recorded["stats_source"] == "training" and not recorded["diagnostic"]
        assert (record["mean"], record["std"]) == (recorded["mean"], recorded["std"])


def test_download_fetches_verifies_and_skips_present_checkpoints(tmp_path):
    runs_dir, manifest = make_release(tmp_path)
    opener = FakeOpener()
    assert download(["run_a"], runs_dir, manifest, opener=opener) == {"run_a": "downloaded"}
    assert (runs_dir / "run_a" / CHECKPOINT_FILE).read_bytes() == PAYLOAD
    assert opener.urls == [f"{RELEASE_URL}/run_a.pt"]
    assert download(None, runs_dir, manifest, opener=opener) == {"run_a": "present", "run_b": "downloaded"}
    assert len(opener.urls) == 2


def test_corrupted_download_is_rejected_and_leaves_no_file(tmp_path):
    runs_dir, manifest = make_release(tmp_path)
    for payload in (b"wrong bytes 1234", b"short"):
        with pytest.raises(ValueError, match="SHA-256"):
            download(["run_a"], runs_dir, manifest, opener=FakeOpener(payload))
    assert sorted(p.name for p in (runs_dir / "run_a").iterdir()) == ["config.yaml"]


def test_download_never_overwrites_a_different_checkpoint(tmp_path):
    runs_dir, manifest = make_release(tmp_path)
    (runs_dir / "run_a" / CHECKPOINT_FILE).write_bytes(b"locally trained")
    with pytest.raises(FileExistsError):
        download(["run_a"], runs_dir, manifest, opener=FakeOpener())
    assert (runs_dir / "run_a" / CHECKPOINT_FILE).read_bytes() == b"locally trained"


def test_download_rejects_unknown_runs_and_missing_run_folders(tmp_path):
    runs_dir, manifest = make_release(tmp_path)
    with pytest.raises(ValueError, match="run_c"):
        download(["run_c"], runs_dir, manifest, opener=FakeOpener())
    (runs_dir / "run_b" / "config.yaml").unlink()
    with pytest.raises(FileNotFoundError):
        download(["run_b"], runs_dir, manifest, opener=FakeOpener())


def test_verify_reports_each_checkpoint_state(tmp_path):
    runs_dir, manifest = make_release(tmp_path, runs=("run_a", "run_b", "run_c"))
    (runs_dir / "run_a" / CHECKPOINT_FILE).write_bytes(PAYLOAD)
    (runs_dir / "run_b" / CHECKPOINT_FILE).write_bytes(PAYLOAD[::-1])
    assert verify(runs_dir, manifest) == {"run_a": "ok", "run_b": "mismatch", "run_c": "missing"}
    expected = dict(bytes=len(PAYLOAD), sha256=hashlib.sha256(PAYLOAD).hexdigest())
    assert checkpoint_status(runs_dir / "run_a" / CHECKPOINT_FILE, expected) == "ok"


def test_cli_verify_exit_code(monkeypatch, tmp_path):
    runs_dir, manifest = make_release(tmp_path)
    monkeypatch.setattr(weights, "verify", lambda: verify(runs_dir, manifest))
    assert weights.main(["verify"]) == 1
    for run in ("run_a", "run_b"):
        (runs_dir / run / CHECKPOINT_FILE).write_bytes(PAYLOAD)
    assert weights.main(["verify"]) == 0
