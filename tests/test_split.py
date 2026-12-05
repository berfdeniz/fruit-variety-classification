"""Validation-split checks.

Unit tests use synthetic data. Data tests read splits/split.csv and recompute every rule independently of the
split code (angles, circular distances, near-duplicate distances), then rebuild the split to check determinism.
"""

import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from fruitcls.config import load_dataset_config
from fruitcls.eda import corr_dist, load_rgb, pairwise_rmse, thumb, to_gray_thumb
from fruitcls.split import MANIFEST, SPLIT_CSV, STATS_DIR, angular_distance, build_split, choose_sector

CFG = load_dataset_config()


# ----------------------------------------------------------------------------- unit tests (synthetic)

def test_angular_distance_wraps_only_when_periodic():
    assert angular_distance([2], [98], 100)[0, 0] == 4
    assert angular_distance([2], [98], None)[0, 0] == 96


def _neighbours_ok(angles, period, val, unused, buffer):
    """Every non-val frame within `buffer` of a val frame must be unused; no train frame within buffer."""
    train = ~val & ~unused
    d_train = angular_distance(angles[train], angles[val], period).min(1)
    return d_train.min() > buffer


def test_sector_without_gaps_needs_two_sided_buffer():
    angles = np.arange(100)
    val, unused, _ = choose_sector(angles, 100, n_val=10, buffer=5)
    assert val.sum() == 10 and unused.sum() == 10
    assert _neighbours_ok(angles, 100, val, unused, 5)


def test_sector_prefers_gap_and_uses_one_sided_buffer():
    angles = np.array([a for a in range(100) if not 40 <= a < 60])
    val, unused, info = choose_sector(angles, 100, n_val=10, buffer=5)
    assert unused.sum() == 5
    assert info["sector_end_angle"] == 39 or info["sector_start_angle"] == 60
    assert _neighbours_ok(angles, 100, val, unused, 5)


def test_circular_seam_is_buffered():
    angles = np.array([a for a in range(100) if not 10 <= a < 50])
    val, unused, _ = choose_sector(angles, 100, n_val=6, buffer=5)
    assert _neighbours_ok(angles, 100, val, unused, 5)
    # angles 0..9 and 95..99 are circular neighbours across the seam
    assert angular_distance([0], [99], 100)[0, 0] == 1


def test_linear_video_does_not_wrap():
    angles = np.arange(100)
    val, unused, info = choose_sector(angles, None, n_val=10, buffer=5)
    assert info["sector_start_angle"] == 0 and unused.sum() == 5
    assert not unused[95:].any()


def test_choose_sector_is_deterministic():
    rng = np.random.default_rng(0)
    angles = np.sort(rng.choice(300, 220, replace=False))
    a = choose_sector(angles, 300, 33, 20)
    b = choose_sector(angles, 300, 33, 20)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all() and a[2] == b[2]


# ----------------------------------------------------------------------------- data tests

needs_data = pytest.mark.skipif(not (CFG.local_dir.is_dir() and SPLIT_CSV.exists()),
                                reason="raw data or splits/split.csv missing; run download and split first")


@pytest.fixture(scope="module")
def split():
    return pd.read_csv(SPLIT_CSV)


@pytest.fixture(scope="module")
def videos():
    return pd.read_csv(STATS_DIR / "split_by_video.csv")


@needs_data
def test_partitions_disjoint_and_complete(split):
    assert set(split.split) <= {"train", "val", "unused", "test"}
    assert split.path.is_unique
    parts = {s: set(split.path[split.split == s]) for s in ("train", "val", "unused", "test")}
    names = list(parts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not parts[names[i]] & parts[names[j]], (names[i], names[j])
    on_disk_train = {str(p.relative_to(CFG.local_dir)) for c in CFG.class_names for p in (CFG.train_dir / c).glob("*.jpg")}
    on_disk_test = {str(p.relative_to(CFG.local_dir)) for c in CFG.class_names for p in (CFG.test_dir / c).glob("*.jpg")}
    assert parts["train"] | parts["val"] | parts["unused"] == on_disk_train
    assert parts["test"] == on_disk_test


@needs_data
def test_official_test_never_in_train_or_val(split):
    from_test = split.path.str.startswith(CFG.test_dir.name + "/")
    assert (split.split[from_test] == "test").all()
    assert not (split.split[~from_test] == "test").any()


@needs_data
def test_labels_match_class_order(split):
    expected = {c: i for i, c in enumerate(CFG.class_names)}
    assert (split.cls.map(expected) == split.label).all()


@needs_data
def test_every_class_and_video_has_validation(split, videos):
    tr = split[split.split != "test"]
    per_video = tr.groupby(["cls", "video"]).split.apply(lambda s: (s == "val").sum())
    assert len(per_video) == 42 and (per_video > 0).all()
    share = tr.groupby("cls").split.apply(lambda s: (s == "val").mean())
    assert set(share.index) == set(CFG.class_names)
    assert share.between(0.14, 0.17).all(), share
    assert 0.145 <= (tr.split == "val").mean() <= 0.16


@needs_data
def test_angular_buffer_per_video_including_circular_seam(split, videos):
    tr = split[split.split != "test"]
    for _, v in videos.iterrows():
        g = tr[(tr.cls == v.cls) & (tr.video == v.video)]
        period = None if pd.isna(v.period) else int(v.period)
        angles = (g.idx % period if period else g.idx).to_numpy()
        assert (angles == g.angle.to_numpy()).all(), f"{v.cls} {v.video}: angle column inconsistent"
        a_tr, a_val = angles[(g.split == "train").to_numpy()], angles[(g.split == "val").to_numpy()]
        d = np.abs(a_tr[:, None] - a_val[None, :])
        if period:
            d = np.minimum(d, period - d)
        assert d.min() > v.buffer, f"{v.cls} {v.video}: train frame at angle distance {d.min()} <= buffer {v.buffer}"


@needs_data
def test_empirical_no_near_duplicates_between_val_and_train(split, videos):
    """Independent of the period estimate: no train frame is as similar to a val frame as consecutive frames are."""
    tr = split[split.split != "test"]
    for _, v in videos.iterrows():
        g = tr[(tr.cls == v.cls) & (tr.video == v.video)]
        Xv = np.stack([thumb(load_rgb(CFG.local_dir / p)) for p in g.path[g.split == "val"]])
        Xt = np.stack([thumb(load_rgb(CFG.local_dir / p)) for p in g.path[g.split == "train"]])
        rmse = pairwise_rmse(Xv, Xt).min()
        corr = corr_dist(to_gray_thumb(np.vstack([Xv, Xt])))[:len(Xv), len(Xv):].min()
        assert rmse > v.adj_rmse, f"{v.cls} {v.video}: RMSE {rmse:.4f} <= adjacent {v.adj_rmse:.4f}"
        assert corr > v.adj_corr, f"{v.cls} {v.video}: corr {corr:.4f} <= adjacent {v.adj_corr:.4f}"


@needs_data
def test_split_is_reproducible_byte_for_byte():
    rebuilt, _ = build_split(CFG)
    csv = rebuilt.to_csv(index=False, lineterminator="\n").encode()
    assert csv == SPLIT_CSV.read_bytes()
    assert hashlib.sha256(csv).hexdigest() == json.loads(MANIFEST.read_text())["split_csv_sha256"]


@needs_data
def test_original_dataset_files_unmodified():
    out = subprocess.run(["git", "-C", str(CFG.local_dir), "status", "--porcelain", "--",
                          CFG.train_dir.name, CFG.test_dir.name], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
