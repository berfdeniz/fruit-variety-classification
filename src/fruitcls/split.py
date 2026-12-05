"""Validation split: one circular angular sector per video + per-video buffer.

Approved method (docs/dataset_decisions.md, D5):
- angle = frame index mod P for periodic videos (circular distance), plain index otherwise (linear distance);
- per video, B_v = max(B50_RMSE, B50_corr), measured on the video's training frames (same code as the EDA);
- validation = one contiguous angular window holding ceil(0.15 * n_train) training frames, chosen deterministically
  as the window that loses the fewest training frames to the buffer (ties: smallest start angle);
- training frames within angular distance <= B_v of any validation frame are marked "unused" (never deleted);
- empirical safety net: training frames as similar to a validation frame as two consecutive frames are
  (RGB RMSE or grayscale correlation distance <= the video's adjacent-frame median) are also marked "unused".
Only training files are partitioned; official test files are listed with split="test" and never reassigned.

Usage:  python -m fruitcls.split
Outputs: splits/split.csv, splits/split_manifest.json, reports/split/*.csv
"""

import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd

from fruitcls.config import PROJECT_ROOT, load_dataset_config
from fruitcls.eda import PRIMARY_RISE, analyse_video, corr_dist, load_rgb, pairwise_rmse, scan, thumb, to_gray_thumb

VAL_FRACTION = 0.15
SPLIT_DIR = PROJECT_ROOT / "splits"
STATS_DIR = PROJECT_ROOT / "reports" / "split"
SPLIT_CSV = SPLIT_DIR / "split.csv"
MANIFEST = SPLIT_DIR / "split_manifest.json"
SPLITS = ("train", "val", "unused", "test")


def angular_distance(a, b, period):
    """|a_i - b_j| in frames; circular (mod period) when period is given."""
    d = np.abs(np.asarray(a)[:, None] - np.asarray(b)[None, :])
    if period:
        d = np.minimum(d, period - d)
    return d


def choose_sector(angles, period, n_val, buffer):
    """Return (val_mask, unused_mask, info) for the window of n_val angle-consecutive frames with minimal buffer loss."""
    n = len(angles)
    order = np.lexsort((np.arange(n), angles))
    starts = range(n) if period else range(n - n_val + 1)
    best = None
    for s in starts:
        win = order[(s + np.arange(n_val)) % n]
        val = np.zeros(n, bool)
        val[win] = True
        nearest = angular_distance(angles[~val], angles[val], period).min(1)
        unused = np.zeros(n, bool)
        unused[np.nonzero(~val)[0][nearest <= buffer]] = True
        key = (int(unused.sum()), int(angles[order[s]]), s)
        if best is None or key < best[0]:
            best = (key, val, unused, int(angles[win[0]]), int(angles[win[-1]]))
    (cost, _, _), val, unused, a0, a1 = best
    return val, unused, dict(sector_start_angle=a0, sector_end_angle=a1)


def rise_level(curve, level=PRIMARY_RISE):
    return float(curve[1] + level * (np.nanmax(curve) - curve[1]))


def nearest_val_distances(X, val, train):
    """For each train frame: min RGB RMSE and min grayscale correlation distance to any val frame."""
    rmse = pairwise_rmse(X[train], X[val]).min(1)
    c = corr_dist(to_gray_thumb(np.vstack([X[train], X[val]])))
    return rmse, c[:train.sum(), train.sum():].min(1)


def split_video(idx, X):
    """Partition one video's training frames. idx: frame indices, X: 32x32 RGB thumbnails (rows)."""
    stats, curve, ccurve, _ = analyse_video(idx, X)
    period = stats["period"]
    buffer = int(max(stats["B50"], stats["B50_corr"]))
    angles = idx % period if period else idx.copy()
    n_val = math.ceil(VAL_FRACTION * len(idx))
    val, unused, info = choose_sector(angles, period, n_val, buffer)
    n_unused_angular = int(unused.sum())

    # Empirical safety net (independent of the period estimate): a train frame that is as similar to a validation
    # frame as two consecutive frames are (in either metric) is a near-duplicate and is also marked unused.
    adj_r, adj_c = float(curve[1]), float(ccurve[1])
    train = ~val & ~unused
    rmse, corr = nearest_val_distances(X, val, train)
    near_dup = (rmse <= adj_r) | (corr <= adj_c)
    unused[np.nonzero(train)[0][near_dup]] = True
    train = ~val & ~unused

    rmse_v = pairwise_rmse(X[val], X[train]).min(1)
    corr_v = corr_dist(to_gray_thumb(np.vstack([X[val], X[train]])))[:val.sum(), val.sum():].min(1)
    row = dict(period=period, periodic=period is not None, B50_rmse=stats["B50"], B50_corr=stats["B50_corr"],
               buffer=buffer, n_frames=len(idx), n_train=int(train.sum()), n_val=int(val.sum()),
               n_unused=int(unused.sum()), n_unused_angular=n_unused_angular,
               n_unused_empirical=int(near_dup.sum()), unused_angular_over_buffer=round(n_unused_angular / buffer, 2),
               **info, min_train_val_angle=int(angular_distance(angles[train], angles[val], period).min()),
               adj_rmse=adj_r, adj_corr=adj_c, level50_rmse=rise_level(curve), level50_corr=rise_level(ccurve),
               val_nn_rmse_min=float(rmse_v.min()), val_nn_rmse_median=float(np.median(rmse_v)),
               val_nn_corr_min=float(corr_v.min()), val_nn_corr_median=float(np.median(corr_v)))
    return np.where(val, "val", np.where(unused, "unused", "train")), angles, row


def build_split(cfg=None):
    """Deterministically build the split. Returns (per-image DataFrame, per-video DataFrame)."""
    cfg = cfg or load_dataset_config()
    df, unexpected = scan(cfg)
    if unexpected:
        raise RuntimeError(f"Unexpected files in dataset folders: {unexpected[:5]}")
    label = {c: i for i, c in enumerate(cfg.class_names)}
    df["label"] = df.cls.map(label)
    df["angle"] = -1
    df["part"] = np.where(df.split == "test", "test", "")
    videos = []
    train = df[df.split == "train"]
    for c in cfg.class_names:
        for v, g in train[train.cls == c].groupby("video", sort=True):
            g = g.sort_values("idx")
            X = np.stack([thumb(load_rgb(p)) for p in g.path])
            assign, angles, row = split_video(g.idx.to_numpy(), X)
            df.loc[g.index, "part"] = assign
            df.loc[g.index, "angle"] = angles
            videos.append(dict(cls=c, video=v, **row))
    if (df["part"] == "").any():
        raise RuntimeError("Some training images were not assigned")

    out = pd.DataFrame(dict(
        path=[str(p.relative_to(cfg.local_dir)) for p in df.path], cls=df.cls, label=df.label,
        video=df.video, idx=df.idx, angle=df.angle.astype(int), split=df["part"]))
    out["_s"] = out.split.map({s: i for i, s in enumerate(SPLITS)})
    out = out.sort_values(["label", "_s", "video", "idx"]).drop(columns="_s").reset_index(drop=True)
    return out, pd.DataFrame(videos)


def count_tables(split_df, video_df, cfg):
    by_class = (split_df.groupby(["cls", "split"]).size().unstack(fill_value=0)
                .reindex(index=cfg.class_names, columns=list(SPLITS), fill_value=0))
    by_class.loc["TOTAL"] = by_class.sum()
    by_class = by_class.assign(val_share=(by_class.val / by_class[["train", "val", "unused"]].sum(axis=1)).round(3))
    return by_class


def main() -> int:
    cfg = load_dataset_config()
    split_df, video_df = build_split(cfg)
    SPLIT_DIR.mkdir(exist_ok=True)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(SPLIT_CSV, index=False, lineterminator="\n")
    video_df.to_csv(STATS_DIR / "split_by_video.csv", index=False, float_format="%.4f", lineterminator="\n")
    by_class = count_tables(split_df, video_df, cfg)
    by_class.to_csv(STATS_DIR / "split_by_class.csv", lineterminator="\n")

    manifest_src = json.loads((cfg.local_dir.parent / "download_manifest.json").read_text())
    totals = {s: int((split_df.split == s).sum()) for s in SPLITS}
    manifest = dict(
        method=("circular angular sector + per-video buffer B_v = max(B50_RMSE, B50_corr)"
                " + empirical near-duplicate exclusion (<= adjacent-frame distance)"),
        dataset_commit=manifest_src["commit"], val_fraction=VAL_FRACTION, rise_level=PRIMARY_RISE,
        totals=totals, train_folder_total=totals["train"] + totals["val"] + totals["unused"],
        shares={s: round(totals[s] / (totals["train"] + totals["val"] + totals["unused"]), 4)
                for s in ("train", "val", "unused")},
        n_videos=len(video_df), periodic_videos=int(video_df.periodic.sum()),
        unused_angular=int(video_df.n_unused_angular.sum()), unused_empirical=int(video_df.n_unused_empirical.sum()),
        split_csv_sha256=hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest())
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(by_class.to_string())
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
