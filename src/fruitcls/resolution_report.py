"""E3 (resolution) report: tables and figures built only from existing evaluation outputs.

Reads `results/runs/*/eval/*/{metrics.json,per_class.csv,confusion_matrix.csv}`; never trains or evaluates.
Writes `reports/error_analysis/e3_*.csv` and `reports/figures/15_*.png`, `16_*.png`.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fruitcls.config import PROJECT_ROOT

MODELS = {"baseline": "Baseline CNN", "residual": "Compact Residual CNN"}
SEEDS = (0, 1, 2)
RESOLUTIONS = (100, 64, 32)
METRICS = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "balanced_nll": "Class-balanced NLL"}
# Categorical slots 1-3 of the dataviz reference palette (validated, light surface); identity is also carried by
# marker shape, line style and direct labels because two of the hues sit below 3:1 contrast.
CONDITIONS = {
    "E3a": dict(label="E3a: trained & evaluated at r", color="#257de0", marker="o", linestyle="-"),
    "E3b": dict(label="E3b main: 100 px model, 100 px stats", color="#f47230", marker="s", linestyle="-"),
    "E3b-diag": dict(label="E3b diagnostic: 100 px model, r px stats", color="#00b894", marker="^", linestyle="--"),
}
DIRECT_LABELS = {"E3a": "E3a", "E3b": "E3b main", "E3b-diag": "E3b diag."}
# (dx, dy, ha) in points; keeps end labels clear of the seed markers when the means are close
LABEL_NUDGE = {"E3a": (0, 11, "center"), "E3b": (9, -10, "left"), "E3b-diag": (9, 9, "left")}
REFERENCE_COLOR, TEXT, GRID = "#191919", "#666666", "#e6e6e6"
SEED_MARKERS = {0: "o", 1: "s", 2: "^"}


def eval_dir(model, seed, condition, resolution):
    reference = f"e1sel_{model}_rgb_ce_s{seed}"
    if resolution == 100:
        return reference, "val"
    if condition == "E3a":
        return f"e3_{model}_res{resolution}_ce_s{seed}", "val"
    suffix = "_resstats" if condition == "E3b-diag" else ""
    return reference, f"val_res{resolution}{suffix}"


def collect(runs_dir):
    rows, per_class, confusions = [], [], []
    for model in MODELS:
        for seed in SEEDS:
            for resolution in RESOLUTIONS:
                for condition in (("reference",) if resolution == 100 else CONDITIONS):
                    run, folder = eval_dir(model, seed, condition, resolution)
                    path = runs_dir / run / "eval" / folder
                    metrics = json.loads((path / "metrics.json").read_text())
                    key = dict(model=model, seed=seed, resolution=resolution, condition=condition, run=run,
                               eval_folder=folder)
                    normalization = metrics["normalization"]
                    # Evaluations written before the stats-source option always used the training statistics.
                    rows.append(dict(key, checkpoint_epoch=metrics["checkpoint_epoch"], n=metrics["n"],
                                     stats_source=normalization.get("stats_source", "training"),
                                     stats_resolution=normalization["stats_condition"]["resolution"],
                                     **{m: metrics[m] for m in METRICS}))
                    classes = pd.read_csv(path / "per_class.csv")
                    per_class += [dict(key, cls=c.cls, f1=c.f1, precision=c.precision, recall=c.recall,
                                       support=c.support) for c in classes.itertuples()]
                    matrix = pd.read_csv(path / "confusion_matrix.csv", index_col=0)
                    for true in matrix.index:
                        for pred in matrix.columns:
                            if true != pred and matrix.loc[true, pred] > 0:
                                confusions.append(dict(key, true=true, pred=pred, count=int(matrix.loc[true, pred])))
    return pd.DataFrame(rows), pd.DataFrame(per_class), pd.DataFrame(confusions)


def paired_differences(summary):
    def values(condition, resolution):
        part = summary[(summary.condition == condition) & (summary.resolution == resolution)]
        return part.set_index(["model", "seed"])[list(METRICS)]

    out = []
    for resolution in (64, 32):
        ref = values("reference", 100)
        a, b, d = (values(c, resolution) for c in CONDITIONS)
        for name, diff in (("E3b - reference", b - ref), ("E3b-diag - E3b", d - b), ("E3a - E3b", a - b),
                           ("E3a - E3b-diag", a - d), ("E3a - reference", a - ref)):
            for (model, seed), row in diff.iterrows():
                out.append(dict(model=model, seed=seed, resolution=resolution, comparison=name, **row.to_dict()))
    return pd.DataFrame(out)


def aggregate(frame, by, columns):
    grouped = frame.groupby(by, sort=False)[columns]
    return grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_sd")).reset_index()


def style(axis):
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(TEXT)
    axis.tick_params(colors=TEXT, labelcolor="#191919")


def plot_metrics(summary, path):
    offsets = {"E3a": -0.12, "E3b": 0.0, "E3b-diag": 0.12}
    x_of = {r: i for i, r in enumerate(RESOLUTIONS)}
    figure, axes = plt.subplots(len(METRICS), len(MODELS), figsize=(11, 11), sharex=True, layout="constrained")
    for col, (model, title) in enumerate(MODELS.items()):
        for row, (metric, metric_label) in enumerate(METRICS.items()):
            axis = axes[row, col]
            style(axis)
            data = summary[summary.model == model]
            ref = data[data.condition == "reference"][metric]
            for condition, spec in CONDITIONS.items():
                part = data[data.condition == condition]
                # every condition starts from the shared 100 px reference point
                xs = [x_of[100]] + [x_of[r] + offsets[condition] for r in (64, 32)]
                means = [ref.mean()] + [part[part.resolution == r][metric].mean() for r in (64, 32)]
                axis.plot(xs, means, color=spec["color"], linestyle=spec["linestyle"], linewidth=2, zorder=3,
                          label=spec["label"])
                if row == 0:
                    dx, dy, ha = LABEL_NUDGE[condition]
                    axis.annotate(DIRECT_LABELS[condition], (xs[-1], means[-1]), xytext=(dx, dy),
                                  textcoords="offset points", ha=ha, va="center", fontsize=8.5, color="#191919")
                for r in (64, 32):
                    seeds = part[part.resolution == r][metric]
                    axis.scatter([x_of[r] + offsets[condition]] * len(seeds), seeds, s=26, marker=spec["marker"],
                                 facecolor="white", edgecolor=spec["color"], linewidth=1.4, zorder=4)
                    axis.scatter([x_of[r] + offsets[condition]], [seeds.mean()], s=70, marker=spec["marker"],
                                 color=spec["color"], edgecolor="white", linewidth=1.5, zorder=5)
            axis.scatter([x_of[100]] * len(ref), ref, s=26, marker="D", facecolor="white", edgecolor=REFERENCE_COLOR,
                         linewidth=1.4, zorder=4)
            axis.scatter([x_of[100]], [ref.mean()], s=70, marker="D", color=REFERENCE_COLOR, edgecolor="white",
                         linewidth=1.5, zorder=6, label="100 px reference (e1sel, own val)")
            if metric == "balanced_nll":
                axis.set_yscale("log")
                axis.set_ylabel(f"{metric_label} (log scale, lower is better)")
            else:
                axis.set_ylim(0.85, 1.008)
                axis.set_ylabel(metric_label)
            if row == 0:
                axis.set_title(title, fontsize=12)
            axis.set_xlim(-0.3, len(RESOLUTIONS) - 1 + 0.55)
            if row == len(METRICS) - 1:
                axis.set_xticks(range(len(RESOLUTIONS)), [f"{r} px" for r in RESOLUTIONS])
                axis.set_xlabel("Validation image resolution r (upsampled to 100 px input)")
            if row == 0 and col == 0:
                handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    figure.suptitle("E3 — validation metrics vs resolution (filled = mean of 3 seeds, hollow = individual seeds)",
                    fontsize=12)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_per_class(per_class, path, resolution=32):
    data = per_class[per_class.resolution == resolution]
    dropped = data[data.f1 < 1].groupby("cls").f1.min().sort_values().index.tolist()
    panels = [(m, c) for m in MODELS for c in ("E3b", "E3b-diag")]
    figure, axes = plt.subplots(1, len(panels), figsize=(14, 0.42 * len(dropped) + 2.2), sharey=True,
                                layout="constrained")
    for axis, (model, condition) in zip(axes, panels):
        style(axis)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        spec = CONDITIONS[condition]
        part = data[(data.model == model) & (data.condition == condition)].set_index(["cls", "seed"]).f1
        for y, cls in enumerate(dropped):
            values = [part[(cls, s)] for s in SEEDS]
            axis.plot([min(values), max(values)], [y, y], color=GRID, linewidth=3, zorder=1)
            for seed, value in zip(SEEDS, values):
                axis.scatter(value, y + (seed - 1) * 0.18, marker=SEED_MARKERS[seed], s=34, facecolor="white",
                             edgecolor=spec["color"], linewidth=1.4, zorder=3)
            axis.scatter(np.mean(values), y, marker="|", s=260, color=REFERENCE_COLOR, linewidth=2, zorder=4)
        axis.set_xlim(-0.03, 1.03)
        axis.set_title(f"{MODELS[model]}\n{spec['label'].replace('r px', f'{resolution} px')}", fontsize=9.5)
        axis.set_xlabel("Per-class F1")
    axes[0].set_yticks(range(len(dropped)), dropped)
    axes[0].invert_yaxis()
    seed_handles = [plt.Line2D([], [], linestyle="", marker=SEED_MARKERS[s], markerfacecolor="white",
                               markeredgecolor=TEXT, label=f"seed {s}") for s in SEEDS]
    seed_handles.append(plt.Line2D([], [], linestyle="", marker="|", markersize=14, color=REFERENCE_COLOR,
                                   label="mean of 3 seeds"))
    figure.legend(handles=seed_handles, loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle(f"E3b at {resolution} px — classes with F1 < 1 in any seed or condition "
                    "(orange = main, 100 px stats; aqua = diagnostic, own-resolution stats)", fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def build(runs_dir, tables_dir, figures_dir):
    summary, per_class, confusions = collect(runs_dir)
    paired = paired_differences(summary)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables_dir / "e3_runs.csv", index=False, float_format="%.6f")
    aggregate(summary, ["model", "condition", "resolution"], list(METRICS)).to_csv(
        tables_dir / "e3_summary.csv", index=False, float_format="%.6f")
    paired.to_csv(tables_dir / "e3_paired_runs.csv", index=False, float_format="%.6f")
    aggregate(paired, ["model", "resolution", "comparison"], list(METRICS)).to_csv(
        tables_dir / "e3_paired_summary.csv", index=False, float_format="%.6f")
    per_class.to_csv(tables_dir / "e3_per_class.csv", index=False, float_format="%.6f")
    confusions.to_csv(tables_dir / "e3_confusions.csv", index=False)
    plot_metrics(summary, figures_dir / "15_e3_resolution_metrics.png")
    plot_per_class(per_class, figures_dir / "16_e3_per_class_f1_32px.png")


def main():
    parser = argparse.ArgumentParser(description="Build E3 resolution tables and figures from existing evaluations.")
    parser.add_argument("--runs", type=Path, default=PROJECT_ROOT / "results" / "runs")
    parser.add_argument("--tables", type=Path, default=PROJECT_ROOT / "reports" / "error_analysis")
    parser.add_argument("--figures", type=Path, default=PROJECT_ROOT / "reports" / "figures")
    args = parser.parse_args()
    build(args.runs, args.tables, args.figures)


if __name__ == "__main__":
    main()
