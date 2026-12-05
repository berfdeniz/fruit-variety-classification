"""Exploratory data analysis for the 20-class Fruits-360 subset.

Read-only: the original Training/ and Test/ folders are never modified.
Validation-design analyses (period, angular similarity, buffer) use TRAINING images only.
Test images are used only for counts, integrity checks and documenting train-test near-duplicates.

Usage:  python -m fruitcls.eda
Outputs: reports/figures/*.png, reports/eda/*.csv, reports/eda/summary.json
"""

import collections
import hashlib
import json
import math
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from fruitcls.config import PROJECT_ROOT, load_dataset_config

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
TAB_DIR = PROJECT_ROOT / "reports" / "eda"
FILENAME_RE = re.compile(r"((?:r\d?_)?)(\d+)_100\.jpg")

THUMB = 32                      # thumbnail side for pixel-distance analysis
MIN_PAIRS = 4                   # minimum frame pairs to estimate a median at a given lag
PERIOD_MIN_LAG = 150            # a full turn cannot be shorter than this many frames
PERIOD_REF_LAG = 5              # periodic if d(P) <= d(5): frame P apart is as similar as frames 5 apart
RISE_LEVELS = (0.4, 0.5, 0.6)   # buffer = lag where the distance has risen this fraction from adjacent level to peak
PRIMARY_RISE = 0.5
BG_THRESHOLD = 235              # pixels with all channels >= this are treated as (white) background

SIMILAR_GROUPS = {
    "Apples": ["Apple Golden 1", "Apple Granny Smith 1", "Apple Red Delicious 1"],
    "Pears": ["Pear Williams 1", "Pear Red 1"],
    "Cherries": ["Cherry 1", "Cherry Rainier 1"],
    "Lemons": ["Lemon 1", "Lemon Meyer 1"],
    "Grapes": ["Grape Blue 1", "Grape White 1"],
    "Peach / Nectarine": ["Peach 1", "Nectarine 1"],
    "Dark round": ["Cherry 1", "Plum 1", "Grape Blue 1"],
    "Green": ["Apple Granny Smith 1", "Mango 1", "Avocado 1", "Pear Williams 1"],
}


# ----------------------------------------------------------------------------- loading

def scan(cfg):
    """Return a DataFrame with one row per image: split, class, video prefix, frame index, path."""
    rows, unexpected = [], []
    for split, root in (("train", cfg.train_dir), ("test", cfg.test_dir)):
        for c in cfg.class_names:
            for p in sorted((root / c).iterdir()):
                m = FILENAME_RE.fullmatch(p.name)
                if not m:
                    unexpected.append(str(p.relative_to(cfg.local_dir)))
                    continue
                rows.append(dict(split=split, cls=c, video=m.group(1) or "plain", idx=int(m.group(2)), path=p))
        for p in root.iterdir():
            if p.is_file():
                unexpected.append(str(p.relative_to(cfg.local_dir)))
    return pd.DataFrame(rows), unexpected


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def gray(rgb):
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)


def thumb(rgb):
    im = Image.fromarray(rgb).resize((THUMB, THUMB), Image.BOX)
    return np.asarray(im, dtype=np.float32).ravel() / 255.0


def corr_dist(g):
    """1 - Pearson correlation between rows (grayscale thumbnails); insensitive to brightness/contrast."""
    z = g - g.mean(1, keepdims=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
    return 1 - z @ z.T


def pairwise_rmse(a, b):
    sq = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(sq / a.shape[1], 0))


def to_gray_thumb(X):
    x = X.reshape(len(X), -1, 3)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


# ----------------------------------------------------------------------------- 1. distribution

def class_distribution(df, cfg):
    counts = (df.groupby(["cls", "split"]).size().unstack(fill_value=0)
              .reindex(cfg.class_names)[["train", "test"]])
    counts["family"] = [c.family for c in cfg.classes]
    videos = df[df.split == "train"].groupby(["cls", "video"]).size().unstack(fill_value=0).reindex(cfg.class_names)
    counts = counts.join(videos.add_prefix("train_"))
    counts.to_csv(TAB_DIR / "class_counts.csv")

    stats = {s: dict(min=int(counts[s].min()), min_class=counts[s].idxmin(),
                     max=int(counts[s].max()), max_class=counts[s].idxmax(),
                     mean=round(float(counts[s].mean()), 1), median=float(counts[s].median()),
                     std=round(float(counts[s].std()), 1), total=int(counts[s].sum()),
                     imbalance_ratio=round(float(counts[s].max() / counts[s].min()), 2))
             for s in ("train", "test")}

    order = counts.sort_values("train", ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(order))
    ax.bar(x - 0.2, order["train"], 0.4, label="train", color="#4C72B0")
    ax.bar(x + 0.2, order["test"], 0.4, label="test", color="#DD8452")
    ax.axhline(stats["train"]["mean"], ls="--", c="#4C72B0", lw=1, label=f"train mean {stats['train']['mean']}")
    ax.set_xticks(x, order.index, rotation=60, ha="right")
    ax.set_ylabel("images")
    ax.set_title(f"Class distribution (train imbalance max/min = {stats['train']['imbalance_ratio']})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_class_distribution.png", dpi=120)
    plt.close(fig)
    return counts, stats


# ----------------------------------------------------------------------------- 2. visual inspection

def representative(df, cls, n_per_video=3):
    """Evenly spaced training frames from every video of a class."""
    out = []
    sub = df[(df.split == "train") & (df.cls == cls)]
    for _, g in sub.groupby("video"):
        g = g.sort_values("idx")
        pos = np.linspace(0, len(g) - 1, n_per_video + 2)[1:-1].round().astype(int)
        out += list(g.iloc[pos].path)
    return out


def image_grid(rows, labels, path, title, with_gray=True):
    ncol = max(len(r) for r in rows)
    width = ncol * (2 if with_gray else 1)
    label_w = 2.6
    fig, axes = plt.subplots(len(rows), width, figsize=(width * 1.05 + label_w, len(rows) * 1.1 + 0.6), squeeze=False)
    for i, (paths, label) in enumerate(zip(rows, labels)):
        for j in range(width):
            ax = axes[i, j]
            ax.axis("off")
            k = j % ncol
            if k < len(paths):
                rgb = load_rgb(paths[k])
                ax.imshow(rgb if j < ncol else gray(rgb), cmap=None if j < ncol else "gray", vmin=0, vmax=255)
        axes[i, 0].text(-8, 50, label, ha="right", va="center", fontsize=8)
    if with_gray:
        axes[0, 0].set_title("RGB", fontsize=9, loc="left", pad=2)
        axes[0, ncol].set_title("Grayscale", fontsize=9, loc="left", pad=2)
    fig.suptitle(title, fontsize=10, y=1 - 0.08 / (len(rows) * 1.1 + 0.6))
    fig.subplots_adjust(left=label_w / (width * 1.05 + label_w), right=0.99, bottom=0.01,
                        wspace=0.03, hspace=0.05, top=1 - 0.55 / (len(rows) * 1.1 + 0.6))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def visual_inspection(df, cfg):
    names = cfg.class_names
    for part, chunk in (("a", names[:10]), ("b", names[10:])):
        image_grid([representative(df, c, 3)[:6] for c in chunk], chunk,
                   FIG_DIR / f"02_samples_{part}.png", f"Representative training images ({part})")
    rows, labels = [], []
    for g, members in SIMILAR_GROUPS.items():
        for c in members:
            rows.append(representative(df, c, 2)[:4])
            labels.append(f"[{g}] {c}")
    image_grid(rows, labels, FIG_DIR / "03_similar_groups.png", "Visually similar groups (RGB vs grayscale)")


def hand_features(rgb):
    """Colour and grayscale descriptors of the foreground (non-white) pixels."""
    fg = ~(rgb >= BG_THRESHOLD).all(-1)
    if fg.sum() < 50:
        fg = np.ones(fg.shape, bool)
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"))[fg]
    color = np.concatenate([np.histogram(hsv[:, 0], 18, (0, 256))[0],
                            np.histogram(hsv[:, 1], 8, (0, 256))[0],
                            np.histogram(hsv[:, 2], 8, (0, 256))[0]]).astype(np.float32) / fg.sum()
    g = gray(rgb).astype(np.float32)
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)[fg]
    gfeat = np.concatenate([np.histogram(g[fg], 16, (0, 256))[0],
                            np.histogram(mag, 8, (0, 64))[0]]).astype(np.float32) / fg.sum()
    return color, gfeat


def separability(df, cfg):
    """Pairwise class separability (centroid distance / summed spread) in colour vs grayscale feature space."""
    train = df[df.split == "train"]
    feats = {"color": {}, "gray": {}}
    for c in cfg.class_names:
        cf, gf = zip(*(hand_features(load_rgb(p)) for p in train[train.cls == c].path))
        feats["color"][c], feats["gray"][c] = np.stack(cf), np.stack(gf)
    names = cfg.class_names
    mats = {}
    for kind, F in feats.items():
        mu = {c: F[c].mean(0) for c in names}
        sd = {c: np.sqrt(((F[c] - mu[c]) ** 2).sum(1)).mean() for c in names}
        m = np.full((len(names), len(names)), np.nan)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    m[i, j] = np.linalg.norm(mu[a] - mu[b]) / (sd[a] + sd[b])
        mats[kind] = m
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append(dict(a=names[i], b=names[j], color=mats["color"][i, j], gray=mats["gray"][i, j]))
    pairs = pd.DataFrame(pairs)
    pairs["gray_minus_color"] = pairs.gray - pairs.color
    pairs.sort_values("color").to_csv(TAB_DIR / "pair_separability.csv", index=False, float_format="%.3f")

    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    vmax = np.nanpercentile(np.concatenate([mats["color"].ravel(), mats["gray"].ravel()]), 95)
    for ax, kind in zip(axes, ("color", "gray")):
        im = ax.imshow(mats[kind], cmap="viridis", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.set_title(f"Class separability, {kind} features (low = similar)")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_separability_color_vs_gray.png", dpi=110)
    plt.close(fig)
    return pairs


# ----------------------------------------------------------------------------- 3. integrity

def integrity(df, unexpected):
    """Exact duplicates (MD5), decode/format check; returns 32x32 RGB thumbnails of all images."""
    md5 = df.path.map(lambda p: hashlib.md5(p.read_bytes()).hexdigest())
    exact = df.assign(md5=md5).groupby("md5").filter(lambda g: len(g) > 1)
    exact_groups = [g[["split", "cls", "video", "idx"]].to_dict("records") for _, g in exact.groupby("md5")]

    bad = []
    thumbs = np.zeros((len(df), THUMB * THUMB * 3), dtype=np.float32)
    for k, p in enumerate(df.path):
        try:
            with Image.open(p) as im:
                im.load()
                if im.size != (100, 100) or im.mode != "RGB":
                    bad.append(f"{p.name}: {im.size} {im.mode}")
                thumbs[k] = thumb(np.asarray(im.convert("RGB")))
        except OSError as e:
            bad.append(f"{p.name}: {e}")
    return dict(n_files=len(df), unexpected_files=unexpected, corrupted_or_wrong_format=bad,
                exact_duplicate_groups=exact_groups), thumbs


def perceptual_duplicates(df, thumbs, threshold):
    """Near-identical images by 32x32 RGB RMSE; threshold = measured adjacent-frame distance."""
    cls = df.cls.to_numpy()
    split = df.split.to_numpy()
    cross_nn = np.empty(len(df), dtype=np.float32)
    cross_pairs = 0
    for start in range(0, len(df), 2000):
        d = pairwise_rmse(thumbs[start:start + 2000], thumbs)
        same = cls[start:start + 2000, None] == cls[None, :]
        d[same] = np.inf
        cross_nn[start:start + 2000] = d.min(1)
        cross_pairs += int((d <= threshold).sum())
    k = int(np.argmin(cross_nn))
    j = int(np.argmin(np.where(cls == cls[k], np.inf, pairwise_rmse(thumbs[k:k + 1], thumbs)[0])))

    tt = []
    for c in df.cls.unique():
        te = np.nonzero((cls == c) & (split == "test"))[0]
        tr = np.nonzero((cls == c) & (split == "train"))[0]
        tt.append(pd.DataFrame(dict(cls=c, nn=pairwise_rmse(thumbs[te], thumbs[tr]).min(1))))
    tt = pd.concat(tt)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].hist(tt.nn, bins=60, color="#55A868")
    axes[0].axvline(threshold, c="k", ls="--", lw=1, label=f"adjacent-frame level ({threshold:.3f})")
    axes[0].set_xlabel("RMSE of each TEST image to nearest TRAIN image of the same class")
    axes[0].set_ylabel("test images")
    axes[0].legend(fontsize=8)
    axes[1].hist(cross_nn, bins=60, color="#C44E52")
    axes[1].axvline(threshold, c="k", ls="--", lw=1, label="adjacent-frame level")
    axes[1].set_xlabel("RMSE of each image to nearest image of a DIFFERENT class")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_near_duplicates.png", dpi=120)
    plt.close(fig)
    return dict(threshold_rmse=round(float(threshold), 4),
                cross_class_pairs_le_threshold=cross_pairs // 2,
                cross_class_min_rmse=round(float(cross_nn.min()), 4),
                cross_class_closest=[f"{df.cls[k]}/{df.path[k].name}", f"{df.cls[j]}/{df.path[j].name}"],
                test_nn_le_threshold=int((tt.nn <= threshold).sum()),
                test_nn_le_2x_threshold=int((tt.nn <= 2 * threshold).sum()),
                test_nn_median=round(float(tt.nn.median()), 4), test_count=int(len(tt)))


# ----------------------------------------------------------------------------- 4/5. videos, period, buffer

def median_by_lag(dist, lag, max_lag):
    out = np.full(max_lag + 1, np.nan)
    for lag_value in range(1, max_lag + 1):
        m = lag == lag_value
        if m.sum() >= MIN_PAIRS:
            out[lag_value] = np.median(dist[m])
    return out


def rise_lag(curve, level):
    """Smallest lag at which the curve has risen `level` of the way from lag-1 value to its peak."""
    base, peak = curve[1], np.nanmax(curve)
    target = base + level * (peak - base)
    hits = np.nonzero(curve >= target)[0]
    return int(hits[0]) if len(hits) else None


def analyse_video(idx, X):
    dist = pairwise_rmse(X, X)
    cdist = corr_dist(to_gray_thumb(X))
    lin = np.abs(idx[:, None] - idx[None, :])
    max_idx = int(idx.max())
    lin_curve = median_by_lag(dist, lin, max_idx)

    cand = np.arange(PERIOD_MIN_LAG, max_idx + 1)
    cand = cand[~np.isnan(lin_curve[cand])]
    period, d_at_p = None, None
    if len(cand):
        p = int(cand[np.nanargmin(lin_curve[cand])])
        d_at_p = float(lin_curve[p])
        if d_at_p <= lin_curve[PERIOD_REF_LAG]:
            period = p

    if period:
        a = idx % period
        circ = np.abs(a[:, None] - a[None, :])
        circ = np.minimum(circ, period - circ)
        max_c = period // 2
    else:
        circ, max_c = lin, max_idx // 2
    curve = median_by_lag(dist, circ, max_c)
    ccurve = median_by_lag(cdist, circ, max_c)
    buffers = {lvl: rise_lag(curve, lvl) for lvl in RISE_LEVELS}
    return dict(n_train=len(idx), max_idx=max_idx, frames_span=max_idx + 1,
                period=period, d_at_candidate=d_at_p, d_lag5=float(lin_curve[PERIOD_REF_LAG]),
                turns=round((max_idx + 1) / period, 2) if period else None,
                repeated_frames=(max_idx + 1 - period) if period and max_idx + 1 > period else 0,
                d_adjacent=float(curve[1]), d_peak=float(np.nanmax(curve)),
                **{f"B{int(l * 100)}": v for l, v in buffers.items()},
                B50_corr=rise_lag(ccurve, PRIMARY_RISE)), curve, ccurve, lin_curve


def video_analysis(df, thumbs, cfg):
    train = df[df.split == "train"]
    rows, curves = [], {}
    for c in cfg.class_names:
        for v, g in train[train.cls == c].groupby("video"):
            g = g.sort_values("idx")
            stats, curve, ccurve, lin_curve = analyse_video(g.idx.to_numpy(), thumbs[g.index.to_numpy()])
            rows.append(dict(cls=c, video=v, **stats))
            curves[(c, v)] = (curve, ccurve, lin_curve)
    vt = pd.DataFrame(rows)
    vt.to_csv(TAB_DIR / "video_stats.csv", index=False, float_format="%.4f")
    return vt, curves


def plot_video_sheets(df, cfg, n_frames=8):
    """Per class: one row per video, frames at evenly spaced angles — for the physical-fruit check."""
    names = cfg.class_names
    for part in range(4):
        chunk = names[part * 5:(part + 1) * 5]
        rows, labels = [], []
        for c in chunk:
            sub = df[(df.split == "train") & (df.cls == c)]
            for v, g in sub.groupby("video"):
                g = g.sort_values("idx")
                pos = np.linspace(0, len(g) - 1, n_frames).round().astype(int)
                rows.append(list(g.iloc[pos].path))
                labels.append(f"{c} [{v}] idx {g.idx.iloc[0]}–{g.idx.iloc[-1]}")
        image_grid(rows, labels, FIG_DIR / f"06_videos_{part + 1}.png",
                   "Videos per class (train frames, evenly spaced): same physical fruit?", with_gray=False)


def plot_curves(vt, curves):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for (c, v), (curve, _, lin_curve) in curves.items():
        x = np.arange(len(lin_curve))
        axes[0].plot(x, lin_curve, lw=0.6, alpha=0.6)
    axes[0].set_xlabel("frame index difference (linear)")
    axes[0].set_ylabel("median RMSE between frames (32×32 RGB)")
    axes[0].set_title("Linear lag: dip near ~300 = one full turn (frames repeat)")
    norm_all = []
    for (c, v), (curve, _, _) in curves.items():
        base, peak = curve[1], np.nanmax(curve)
        norm = (curve - base) / (peak - base)
        norm_all.append(norm[:120])
        axes[1].plot(np.arange(len(norm)), norm, lw=0.6, alpha=0.5)
    for lvl in RISE_LEVELS:
        axes[1].axhline(lvl, ls="--", c="k", lw=0.8 if lvl == PRIMARY_RISE else 0.4)
    axes[1].set_xlim(0, 120)
    axes[1].set_xlabel("circular angular distance (frames, using estimated period)")
    axes[1].set_ylabel("normalised rise (0 = adjacent frame, 1 = peak)")
    axes[1].set_title(f"Circular similarity curves, all {len(curves)} videos")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_similarity_vs_lag.png", dpi=120)
    plt.close(fig)

    fams = collections.defaultdict(list)
    for (c, v) in curves:
        fams[c].append(v)
    names = list(fams)
    fig, axes = plt.subplots(4, 5, figsize=(18, 12), sharex=True)
    for ax, c in zip(axes.ravel(), names):
        for v in fams[c]:
            curve = curves[(c, v)][0]
            ax.plot(np.arange(len(curve)), curve, label=v)
            b = vt[(vt.cls == c) & (vt.video == v)].B50.iloc[0]
            if b and not math.isnan(b):
                ax.axvline(b, ls=":", lw=0.8, c=ax.lines[-1].get_color())
        ax.set_title(c, fontsize=9)
        ax.set_xlim(0, 160)
        ax.legend(fontsize=7)
    fig.supxlabel("circular angular distance (frames); dotted = B50 buffer")
    fig.supylabel("median RMSE")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_similarity_per_class.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for (c, v), (_, ccurve, _) in curves.items():
        base, peak = ccurve[1], np.nanmax(ccurve)
        axes[0].plot(np.arange(len(ccurve)), (ccurve - base) / (peak - base), lw=0.6, alpha=0.5)
    axes[0].axhline(PRIMARY_RISE, ls="--", c="k", lw=0.8)
    axes[0].set_xlim(0, 120)
    axes[0].set_xlabel("circular angular distance (frames)")
    axes[0].set_ylabel("normalised rise of 1 - Pearson (grayscale)")
    axes[0].set_title("Second metric: grayscale correlation distance")
    axes[1].scatter(vt.B50, vt.B50_corr, s=14)
    lim = max(vt.B50.max(), vt.B50_corr.max()) + 5
    axes[1].plot([0, lim], [0, lim], "k--", lw=0.8)
    axes[1].set_xlabel("B50 from RGB RMSE")
    axes[1].set_ylabel("B50 from grayscale correlation")
    axes[1].set_title("Agreement of the two metrics (per video)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_second_metric.png", dpi=120)
    plt.close(fig)


def buffer_summary(vt):
    out = {}
    for lvl in RISE_LEVELS:
        col = f"B{int(lvl * 100)}"
        s = vt[col].dropna()
        out[col] = dict(min=int(s.min()), median=float(s.median()), p90=float(s.quantile(0.9)),
                        max=int(s.max()), max_video=" ".join(vt.loc[s.idxmax(), ["cls", "video"]]),
                        missing=int(vt[col].isna().sum()))
    cand = list(range(5, 61, 5))
    loss = pd.DataFrame({b: (b / vt.n_train) for b in cand})
    covered = pd.DataFrame({b: (vt.B50 <= b) for b in cand})
    out["candidates"] = [dict(B=b, videos_covered=int(covered[b].sum()), videos_total=len(vt),
                              buffer_frames_one_side=int(b * len(vt)),
                              median_loss_one_side=round(float(loss[b].median()), 3),
                              max_loss_one_side=round(float(loss[b].max()), 3))
                         for b in cand]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    order = vt.sort_values("B50")
    axes[0].bar(range(len(order)), order.B50, color="#4C72B0", label="B50")
    axes[0].scatter(range(len(order)), order.B40, s=8, c="k", label="B40")
    axes[0].scatter(range(len(order)), order.B60, s=8, c="r", label="B60")
    axes[0].set_xticks(range(len(order)), [f"{c} [{v}]" for c, v in zip(order.cls, order.video)], rotation=90, fontsize=6)
    axes[0].set_ylabel("buffer (frames ≈ degrees)")
    axes[0].set_title("Per-video buffer at 40/50/60 % rise")
    axes[0].legend(fontsize=8)
    axes[1].plot(cand, [covered[b].mean() * 100 for b in cand], "o-", label="% videos with B50 ≤ B")
    axes[1].plot(cand, [loss[b].median() * 100 for b in cand], "s-", label="median % train frames lost (one-sided)")
    axes[1].set_xlabel("global buffer B (frames)")
    axes[1].set_ylabel("%")
    axes[1].set_title("Coverage vs cost of a single global buffer")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_buffer_choice.png", dpi=120)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- main

def main() -> int:
    cfg = load_dataset_config()
    if not cfg.local_dir.is_dir():
        print(f"Raw data missing at {cfg.local_dir}. Run `python -m fruitcls.download`.", file=sys.stderr)
        return 1
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    df, unexpected = scan(cfg)
    print(f"Scanned {len(df)} images ({(df.split == 'train').sum()} train / {(df.split == 'test').sum()} test)")
    counts, dist_stats = class_distribution(df, cfg)
    print("1. distribution done")
    visual_inspection(df, cfg)
    pairs = separability(df, cfg)
    print("2. visual inspection + separability done")
    integ, thumbs = integrity(df, unexpected)
    plot_video_sheets(df, cfg)
    vt, curves = video_analysis(df, thumbs, cfg)
    integ["perceptual"] = perceptual_duplicates(df, thumbs, float(vt.d_adjacent.median()))
    print("3. integrity done")
    plot_curves(vt, curves)
    buf = buffer_summary(vt)
    print("4/5. video, period and buffer analysis done")

    summary = dict(
        parameters=dict(thumb=THUMB, min_pairs=MIN_PAIRS, period_min_lag=PERIOD_MIN_LAG,
                        period_ref_lag=PERIOD_REF_LAG, rise_levels=RISE_LEVELS, primary_rise=PRIMARY_RISE,
                        bg_threshold=BG_THRESHOLD),
        distribution=dist_stats,
        closest_pairs_color=pairs.nsmallest(10, "color")[["a", "b", "color", "gray"]].round(3).to_dict("records"),
        closest_pairs_gray=pairs.nsmallest(10, "gray")[["a", "b", "color", "gray"]].round(3).to_dict("records"),
        largest_gray_drop=pairs.nsmallest(8, "gray_minus_color")[["a", "b", "color", "gray"]].round(3).to_dict("records"),
        integrity=integ,
        videos=dict(n_videos=len(vt), periodic=int(vt.period.notna().sum()),
                    period_min=float(vt.period.min()), period_max=float(vt.period.max()),
                    period_median=float(vt.period.median()),
                    non_periodic=[f"{c} [{v}]" for c, v in vt[vt.period.isna()][["cls", "video"]].values],
                    multi_turn=[f"{c} [{v}]" for c, v in vt[vt.turns >= 1.9][["cls", "video"]].values]),
        buffer=buf,
    )
    (TAB_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"Figures: {FIG_DIR}\nTables:  {TAB_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
