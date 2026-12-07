"""E4 (colour augmentation) report: tables and figures built only from existing run and evaluation outputs.

ColorJitter off = `e1sel_<model>_rgb_ce_s<seed>`, on = `e4sel_<model>_rgb_jitter_ce_s<seed>` (both selected with the
current checkpoint rule). Clean validation values come from the selected checkpoint (`eval/val/metrics.json` for e1sel,
the run's `metrics.json` for e4sel); colour-shifted values from `eval/val_colorshift/`. Never trains or evaluates.
Writes `reports/error_analysis/e4_*.csv` and `reports/figures/17_*.png`, `18_*.png`.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from fruitcls.config import PROJECT_ROOT
from fruitcls.resolution_report import GRID, METRICS, MODELS, SEEDS, aggregate, style

SPLITS = {"clean": "Clean val", "colorshift": "Colour-shifted val (e4)"}
# Categorical slots 1-2 of the validated dataviz palette; identity is also carried by marker shape and labels.
JITTER = {
    "off": dict(label="ColorJitter off (e1sel)", color="#f47230", marker="s"),
    "on": dict(label="ColorJitter on (e4sel)", color="#257de0", marker="o"),
}


def run_name(model, seed, jitter):
    return f"e4sel_{model}_rgb_jitter_ce_s{seed}" if jitter == "on" else f"e1sel_{model}_rgb_ce_s{seed}"


def clean_metrics(run_dir, jitter):
    if jitter == "off":
        metrics = json.loads((run_dir / "eval" / "val" / "metrics.json").read_text())
        return metrics["checkpoint_epoch"], {m: metrics[m] for m in METRICS}
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return metrics["best_epoch"], dict(macro_f1=metrics["best_val_macro_f1"], accuracy=metrics["best_val_accuracy"],
                                       balanced_nll=metrics["best_val_balanced_nll"])


def collect(runs_dir):
    rows, per_class, confusions = [], [], []
    for model in MODELS:
        for seed in SEEDS:
            for jitter in JITTER:
                run = run_name(model, seed, jitter)
                epoch, clean = clean_metrics(runs_dir / run, jitter)
                key = dict(model=model, seed=seed, jitter=jitter, run=run)
                rows.append(dict(key, split="clean", checkpoint_epoch=epoch, **clean))
                path = runs_dir / run / "eval" / "val_colorshift"
                shifted = json.loads((path / "metrics.json").read_text())
                if shifted["checkpoint_epoch"] != epoch:
                    raise ValueError(f"{run}: colour-shift evaluation used epoch {shifted['checkpoint_epoch']}, "
                                     f"selected checkpoint is epoch {epoch}")
                rows.append(dict(key, split="colorshift", checkpoint_epoch=epoch, **{m: shifted[m] for m in METRICS}))
                classes = pd.read_csv(path / "per_class.csv")
                per_class += [dict(key, split="colorshift", cls=c.cls, f1=c.f1, precision=c.precision,
                                   recall=c.recall, support=c.support) for c in classes.itertuples()]
                matrix = pd.read_csv(path / "confusion_matrix.csv", index_col=0)
                for true in matrix.index:
                    for pred in matrix.columns:
                        if true != pred and matrix.loc[true, pred] > 0:
                            confusions.append(dict(key, split="colorshift", true=true, pred=pred,
                                                   count=int(matrix.loc[true, pred])))
    return pd.DataFrame(rows), pd.DataFrame(per_class), pd.DataFrame(confusions)


def paired_differences(summary):
    def values(jitter, split):
        part = summary[(summary.jitter == jitter) & (summary.split == split)]
        return part.set_index(["model", "seed"])[list(METRICS)]

    out = []
    for name, diff in (("on - off (clean)", values("on", "clean") - values("off", "clean")),
                       ("on - off (colorshift)", values("on", "colorshift") - values("off", "colorshift")),
                       ("colorshift - clean (off)", values("off", "colorshift") - values("off", "clean")),
                       ("colorshift - clean (on)", values("on", "colorshift") - values("on", "clean"))):
        for (model, seed), row in diff.iterrows():
            out.append(dict(model=model, seed=seed, comparison=name, **row.to_dict()))
    return pd.DataFrame(out)


def plot_metrics(summary, path):
    offsets = {"off": -0.08, "on": 0.08}
    figure, axes = plt.subplots(len(METRICS), len(MODELS), figsize=(10, 10.5), sharex=True, layout="constrained")
    for col, (model, title) in enumerate(MODELS.items()):
        for row, (metric, metric_label) in enumerate(METRICS.items()):
            axis = axes[row, col]
            style(axis)
            for jitter, spec in JITTER.items():
                part = summary[(summary.model == model) & (summary.jitter == jitter)]
                xs = [i + offsets[jitter] for i in range(len(SPLITS))]
                means = [part[part.split == split][metric].mean() for split in SPLITS]
                axis.plot(xs, means, color=spec["color"], linewidth=2, zorder=3, label=spec["label"])
                for x, split in zip(xs, SPLITS):
                    seeds = part[part.split == split][metric]
                    axis.scatter([x] * len(seeds), seeds, s=26, marker=spec["marker"], facecolor="white",
                                 edgecolor=spec["color"], linewidth=1.4, zorder=4)
                    axis.scatter([x], [seeds.mean()], s=70, marker=spec["marker"], color=spec["color"],
                                 edgecolor="white", linewidth=1.5, zorder=5)
                if row == 0:
                    axis.annotate("on" if jitter == "on" else "off", (xs[-1], means[-1]), xytext=(9, 0),
                                  textcoords="offset points", va="center", fontsize=8.5, color="#191919")
            if metric == "balanced_nll":
                axis.set_yscale("log")
                axis.set_ylabel(f"{metric_label} (log scale, lower is better)")
            else:
                axis.set_ylim(0, 1.03)
                axis.set_ylabel(metric_label)
            axis.set_xlim(-0.4, len(SPLITS) - 0.5)
            if row == 0:
                axis.set_title(title, fontsize=12)
            if row == len(METRICS) - 1:
                axis.set_xticks(range(len(SPLITS)), list(SPLITS.values()))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    figure.suptitle("E4 — validation metrics, clean vs colour-shifted (filled = mean of 3 seeds, hollow = seeds)",
                    fontsize=12)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_per_class(per_class, path):
    order = (per_class.groupby(["cls", "jitter"]).f1.mean().unstack().assign(gain=lambda t: t.on - t.off)
             .sort_values("gain").index.tolist())
    figure, axes = plt.subplots(1, len(MODELS), figsize=(12, 9), sharey=True, layout="constrained")
    for axis, (model, title) in zip(axes, MODELS.items()):
        style(axis)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        data = per_class[per_class.model == model]
        for y, cls in enumerate(order):
            for jitter, spec in JITTER.items():
                values = data[(data.cls == cls) & (data.jitter == jitter)].sort_values("seed").f1.tolist()
                base = y + (0.17 if jitter == "on" else -0.17)
                axis.scatter(values, [base] * len(values), s=24, marker=spec["marker"], facecolor="white",
                             edgecolor=spec["color"], linewidth=1.3, zorder=3)
                axis.scatter([sum(values) / len(values)], [base], s=60, marker=spec["marker"], color=spec["color"],
                             edgecolor="white", linewidth=1.2, zorder=4)
        axis.set_xlim(-0.03, 1.03)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Per-class F1 on colour-shifted val")
    axes[0].set_yticks(range(len(order)), order)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], linestyle="", marker=s["marker"], color=s["color"], label=s["label"])
               for s in JITTER.values()]
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    figure.suptitle("E4 — per-class F1 on colour-shifted val (filled = mean of 3 seeds, hollow = seeds; "
                    "sorted by mean gain from ColorJitter)", fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def build(runs_dir, tables_dir, figures_dir):
    summary, per_class, confusions = collect(runs_dir)
    paired = paired_differences(summary)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables_dir / "e4_runs.csv", index=False, float_format="%.6f")
    aggregate(summary, ["model", "jitter", "split"], list(METRICS)).to_csv(
        tables_dir / "e4_summary.csv", index=False, float_format="%.6f")
    paired.to_csv(tables_dir / "e4_paired_runs.csv", index=False, float_format="%.6f")
    aggregate(paired, ["model", "comparison"], list(METRICS)).to_csv(
        tables_dir / "e4_paired_summary.csv", index=False, float_format="%.6f")
    per_class.to_csv(tables_dir / "e4_per_class.csv", index=False, float_format="%.6f")
    confusions.to_csv(tables_dir / "e4_confusions.csv", index=False)
    plot_metrics(summary, figures_dir / "17_e4_colorshift_metrics.png")
    plot_per_class(per_class, figures_dir / "18_e4_per_class_f1_colorshift.png")


def main():
    parser = argparse.ArgumentParser(description="Build E4 colour-augmentation tables and figures from existing runs.")
    parser.add_argument("--runs", type=Path, default=PROJECT_ROOT / "results" / "runs")
    parser.add_argument("--tables", type=Path, default=PROJECT_ROOT / "reports" / "error_analysis")
    parser.add_argument("--figures", type=Path, default=PROJECT_ROOT / "reports" / "figures")
    args = parser.parse_args()
    build(args.runs, args.tables, args.figures)


if __name__ == "__main__":
    main()
