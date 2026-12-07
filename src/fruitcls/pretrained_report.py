import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from fruitcls.config import PROJECT_ROOT
from fruitcls.resolution_report import GRID, TEXT, style
from fruitcls.transforms import IMAGENET_MEAN, IMAGENET_STD

PRETRAINED = {"mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNetB0", "resnet50": "ResNet50"}
SCRATCH = {"baseline": "Baseline CNN", "residual": "Compact Residual CNN"}
SEEDS = (0, 1, 2)
METRICS = ("macro_f1", "accuracy", "balanced_nll")
N_VAL = 1599
CONDITIONS = {
    "rgb": "RGB → RGB",
    "e2a_gray": "E2a: gray → gray",
    "e2b_gray": "E2b: RGB → gray",
    "e3a_64": "E3a: 64 px → 64 px",
    "e3a_32": "E3a: 32 px → 32 px",
    "e3b_64": "E3b: 100 px → 64 px",
    "e3b_32": "E3b: 100 px → 32 px",
    "e4_off_shift": "E4: jitter off, colour-shifted",
    "e4_on_clean": "E4: jitter on, clean",
    "e4_on_shift": "E4: jitter on, colour-shifted",
}
TRAINED_CONDITION = {
    "rgb": dict(color="rgb", resolution=100, color_jitter=False),
    "e2a_gray": dict(color="gray", resolution=100, color_jitter=False),
    "e3a_64": dict(color="rgb", resolution=64, color_jitter=False),
    "e3a_32": dict(color="rgb", resolution=32, color_jitter=False),
    "e4_on_clean": dict(color="rgb", resolution=100, color_jitter=True),
}
EVALUATED_CONDITION = {
    "e2a_gray": dict(color="gray", resolution=100, input_size=224, color_shift="none"),
    "e2b_gray": dict(color="gray", resolution=100, input_size=224, color_shift="none"),
    "e3b_64": dict(color="rgb", resolution=64, input_size=224, color_shift="none"),
    "e3b_32": dict(color="rgb", resolution=32, input_size=224, color_shift="none"),
    "e4_off_shift": dict(color="rgb", resolution=100, input_size=224, color_shift="e4"),
    "e4_on_shift": dict(color="rgb", resolution=100, input_size=224, color_shift="e4"),
}
DIFFERENCES = {
    "e2a_gray": ("e2a_gray", "rgb"), "e2b_gray": ("e2b_gray", "rgb"),
    "e3a_64": ("e3a_64", "rgb"), "e3a_32": ("e3a_32", "rgb"), "e3b_64": ("e3b_64", "rgb"), "e3b_32": ("e3b_32", "rgb"),
    "e3a_minus_e3b_64": ("e3a_64", "e3b_64"), "e3a_minus_e3b_32": ("e3a_32", "e3b_32"),
    "e4_shift_minus_clean_off": ("e4_off_shift", "rgb"), "e4_shift_minus_clean_on": ("e4_on_shift", "e4_on_clean"),
    "e4_on_minus_off_clean": ("e4_on_clean", "rgb"), "e4_on_minus_off_shift": ("e4_on_shift", "e4_off_shift"),
}
BLUE, ORANGE, AQUA, INK = "#257de0", "#f47230", "#00b894", "#191919"
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FIGURE_ROWS = [("scratch", "baseline"), ("scratch", "residual"), ("pretrained", "mobilenet_v2"),
               ("pretrained", "efficientnet_b0"), ("pretrained", "resnet50")]
FIGURE_COLUMNS = [("scratch", "baseline"), ("scratch", "residual"), ("pretrained", "efficientnet_b0")]
PANEL_METRICS = {"macro_f1": "Macro-F1", "balanced_nll": "Class-balanced NLL (log scale, lower is better)"}
E2_STYLE = {
    "rgb": dict(label="RGB model, RGB {short} (reference)", color=BLUE, marker="o"),
    "e2a_gray": dict(label="E2a: gray model, gray {short}", color=AQUA, marker="^"),
    "e2b_gray": dict(label="E2b: RGB model, gray {short}", color=ORANGE, marker="s"),
}
E3_STYLE = {
    "E3a": dict(label="E3a: trained and evaluated at r px", color=BLUE, marker="o",
                points={100: "rgb", 64: "e3a_64", 32: "e3a_32"}),
    "E3b": dict(label="E3b: 100 px model evaluated at r px", color=ORANGE, marker="s",
                points={100: "rgb", 64: "e3b_64", 32: "e3b_32"}),
}
E3_REFERENCE = dict(label="RGB 100 px reference (shared start)", color=INK, marker="D")
E4_STYLE = {
    "off": dict(label="ColorJitter off", color=ORANGE, marker="s", points={"clean": "rgb", "shift": "e4_off_shift"}),
    "on": dict(label="ColorJitter on", color=BLUE, marker="o", points={"clean": "e4_on_clean", "shift": "e4_on_shift"}),
}
HEATMAP_COLUMNS = [("mobilenet_v2", "e2a_gray"), ("efficientnet_b0", "e2a_gray"), ("resnet50", "e2a_gray"),
                   ("mobilenet_v2", "e2b_gray"), ("efficientnet_b0", "e2b_gray"), ("resnet50", "e2b_gray"),
                   ("efficientnet_b0", "e3b_64"), ("efficientnet_b0", "e3b_32"),
                   ("efficientnet_b0", "e4_off_shift"), ("efficientnet_b0", "e4_on_shift")]
HEATMAP_GROUPS = {"e2a_gray": "E2a gray → gray", "e2b_gray": "E2b RGB → gray", "e3b_64": "E3b 100 → 64 px",
                  "e3b_32": "E3b 100 → 32 px", "e4_off_shift": "E4 shifted, jitter off",
                  "e4_on_shift": "E4 shifted, jitter on"}
SPLIT_WORDS = {"val": dict(short="val", long="validation", title="Validation"),
               "test": dict(short="test", long="test", title="Test")}


def pretrained_sources(model):
    rgb = f"e2_{model}_rgb_ce_s0"
    sources = {"rgb": (rgb, None), "e2a_gray": (f"e2_{model}_gray_ce_s0", "val"), "e2b_gray": (rgb, "val_gray")}
    if model == "efficientnet_b0":
        jitter = "e4sel_efficientnet_b0_rgb_jitter_ce_s0"
        sources.update({"e3a_64": ("e3_efficientnet_b0_res64_ce_s0", None),
                        "e3a_32": ("e3_efficientnet_b0_res32_ce_s0", None),
                        "e3b_64": (rgb, "val_res64"), "e3b_32": (rgb, "val_res32"),
                        "e4_off_shift": (rgb, "val_colorshift"), "e4_on_clean": (jitter, None),
                        "e4_on_shift": (jitter, "val_colorshift")})
    return sources


def scratch_sources(model, seed):
    rgb = f"e1sel_{model}_rgb_ce_s{seed}"
    jitter = f"e4sel_{model}_rgb_jitter_ce_s{seed}"
    return {"rgb": (rgb, "val"), "e2a_gray": (f"e2_{model}_gray_ce_s{seed}", "val"), "e2b_gray": (rgb, "val_gray"),
            "e3a_64": (f"e3_{model}_res64_ce_s{seed}", "val"), "e3a_32": (f"e3_{model}_res32_ce_s{seed}", "val"),
            "e3b_64": (rgb, "val_res64"), "e3b_32": (rgb, "val_res32"), "e4_off_shift": (rgb, "val_colorshift"),
            "e4_on_clean": (jitter, None), "e4_on_shift": (jitter, "val_colorshift")}


def read_json(path):
    return json.loads(Path(path).read_text())


def training_values(run_dir):
    metrics = read_json(run_dir / "metrics.json")
    return metrics["best_epoch"], dict(macro_f1=metrics["best_val_macro_f1"], accuracy=metrics["best_val_accuracy"],
                                       balanced_nll=metrics["best_val_balanced_nll"])


def pretrained_value(runs_dir, model, condition, run, folder):
    run_dir = runs_dir / run
    best_epoch, trained = training_values(run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    expected = TRAINED_CONDITION.get(condition)
    if expected and any(config["data"][k] != v for k, v in expected.items()):
        raise ValueError(f"{run}: training condition does not match {condition}")
    if folder is None:
        return dict(checkpoint_epoch=best_epoch, n=N_VAL, eval_folder="(training)", **trained)
    evaluation = read_json(run_dir / "eval" / folder / "metrics.json")
    if evaluation["checkpoint_epoch"] != best_epoch:
        raise ValueError(f"{run}/{folder}: checkpoint epoch {evaluation['checkpoint_epoch']} != {best_epoch}")
    if evaluation["n"] != N_VAL or evaluation["split"] != "val":
        raise ValueError(f"{run}/{folder}: unexpected split or size")
    if evaluation["evaluated_condition"] != EVALUATED_CONDITION[condition]:
        raise ValueError(f"{run}/{folder}: evaluated condition {evaluation['evaluated_condition']}")
    normalization = evaluation["normalization"]
    if normalization["kind"] != "imagenet" or normalization["diagnostic"] or not (
            np.allclose(normalization["mean"], IMAGENET_MEAN) and np.allclose(normalization["std"], IMAGENET_STD)):
        raise ValueError(f"{run}/{folder}: unexpected normalization {normalization}")
    if condition == "e2a_gray":
        if evaluation["cross_condition"] or evaluation["macro_f1"] != trained["macro_f1"] or not math.isclose(
                evaluation["balanced_nll"], trained["balanced_nll"], rel_tol=1e-3, abs_tol=1e-5):
            raise ValueError(f"{run}/{folder}: own-condition evaluation does not reproduce training")
    elif not evaluation["cross_condition"]:
        raise ValueError(f"{run}/{folder}: expected a cross-condition evaluation")
    return dict(checkpoint_epoch=best_epoch, n=evaluation["n"], eval_folder=folder,
                **{m: evaluation[m] for m in METRICS})


def scratch_value(runs_dir, run, folder):
    run_dir = runs_dir / run
    if folder is None:
        epoch, values = training_values(run_dir)
        return dict(checkpoint_epoch=epoch, n=N_VAL, eval_folder="(training)", **values)
    evaluation = read_json(run_dir / "eval" / folder / "metrics.json")
    return dict(checkpoint_epoch=evaluation["checkpoint_epoch"], n=evaluation["n"], eval_folder=folder,
                **{m: evaluation[m] for m in METRICS})


def collect_values(runs_dir):
    rows = []
    for model, label in PRETRAINED.items():
        for condition, (run, folder) in pretrained_sources(model).items():
            rows.append(dict(family="pretrained", model=model, model_label=label, seed=0, condition=condition,
                             run=run, **pretrained_value(runs_dir, model, condition, run, folder)))
    for model, label in SCRATCH.items():
        for seed in SEEDS:
            for condition, (run, folder) in scratch_sources(model, seed).items():
                rows.append(dict(family="scratch", model=model, model_label=label, seed=seed, condition=condition,
                                 run=run, **scratch_value(runs_dir, run, folder)))
    return pd.DataFrame(rows)


def summarize(values):
    rows = []
    for (family, model, label, condition), group in values.groupby(
            ["family", "model", "model_label", "condition"], sort=False):
        row = dict(family=family, model=model, model_label=label, condition=condition,
                   condition_label=CONDITIONS[condition], n_seeds=len(group))
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1) if len(group) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def differences(values):
    rows = []
    for (family, model, label, seed), group in values.groupby(["family", "model", "model_label", "seed"], sort=False):
        by_condition = group.set_index("condition")
        for name, (left, right) in DIFFERENCES.items():
            if left not in by_condition.index or right not in by_condition.index:
                continue
            row = dict(family=family, model=model, model_label=label, seed=seed, comparison=name, left=left,
                       right=right)
            for metric in METRICS:
                row[metric] = by_condition.loc[left, metric] - by_condition.loc[right, metric]
            rows.append(row)
    frame = pd.DataFrame(rows)
    summary = []
    for (family, model, label, comparison), group in frame.groupby(
            ["family", "model", "model_label", "comparison"], sort=False):
        row = dict(family=family, model=model, model_label=label, comparison=comparison, n_seeds=len(group))
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1) if len(group) > 1 else float("nan")
        summary.append(row)
    return frame, pd.DataFrame(summary)


def model_label(family, model):
    return SCRATCH[model] if family == "scratch" else PRETRAINED[model]


def family_note(family):
    return "from scratch, 3 seeds" if family == "scratch" else "ImageNet, seed 0"


def draw_points(axis, xs, ys, spec, horizontal):
    xs, ys = list(xs), list(ys)
    points, centre = (xs, ys[0]) if horizontal else (ys, xs[0])
    if len(points) > 1:
        hollow = (points, [centre] * len(points)) if horizontal else ([centre] * len(points), points)
        axis.scatter(*hollow, s=30, marker=spec["marker"], facecolor="white", edgecolor=spec["color"],
                     linewidth=1.4, zorder=4)
    mean = float(np.mean(points))
    filled = ([mean], [centre]) if horizontal else ([centre], [mean])
    axis.scatter(*filled, s=80, marker=spec["marker"], color=spec["color"], edgecolor="white", linewidth=1.5,
                 zorder=5)
    return mean


def select(values, family, model, condition):
    return values[(values.family == family) & (values.model == model) & (values.condition == condition)]


def plot_e2(values, path, split="val"):
    words = SPLIT_WORDS[split]
    offsets = {"rgb": -0.25, "e2a_gray": 0.0, "e2b_gray": 0.25}
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 6.4), sharey=True, layout="constrained")
    for axis, (metric, metric_label) in zip(axes, PANEL_METRICS.items()):
        style(axis)
        axis.grid(axis="y", visible=False)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        for y, (family, model) in enumerate(FIGURE_ROWS):
            for condition, spec in E2_STYLE.items():
                points = select(values, family, model, condition)[metric]
                mean = draw_points(axis, points, [y + offsets[condition]], spec, horizontal=True)
                if metric == "macro_f1" and condition == "e2b_gray":
                    axis.annotate(f"{mean:.2f}", (points.max(), y + offsets[condition]), xytext=(10, 0),
                                  textcoords="offset points", va="center", fontsize=8.5, color=INK)
        axis.axhline(1.5, color=TEXT, linewidth=0.8, linestyle=":")
        if metric == "balanced_nll":
            axis.set_xscale("log")
        else:
            axis.set_xlim(0, 1.05)
        axis.set_xlabel(metric_label)
    axes[0].set_yticks(range(len(FIGURE_ROWS)),
                       [f"{model_label(f, m)}\n({family_note(f)})" for f, m in FIGURE_ROWS])
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], linestyle="", marker=s["marker"], markersize=8, color=s["color"],
                          label=s["label"].format(**words)) for s in E2_STYLE.values()]
    figure.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle(f"E2 — colour vs grayscale on {words['long']} (filled = mean of 3 seeds or the single "
                    "pretrained run; hollow = individual seeds)", fontsize=11.5)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_e3(values, path, split="val"):
    words = SPLIT_WORDS[split]
    offsets = {"E3a": -0.05, "E3b": 0.05}
    resolutions = (100, 64, 32)
    figure, axes = plt.subplots(len(PANEL_METRICS), len(FIGURE_COLUMNS), figsize=(12, 8.2), sharex=True,
                                sharey="row", layout="constrained")
    for col, (family, model) in enumerate(FIGURE_COLUMNS):
        for row, (metric, metric_label) in enumerate(PANEL_METRICS.items()):
            axis = axes[row, col]
            style(axis)
            reference = select(values, family, model, "rgb")[metric]
            for name, spec in E3_STYLE.items():
                xs, means = [0], [reference.mean()]
                for i, resolution in enumerate(resolutions[1:], start=1):
                    x = i + offsets[name]
                    points = select(values, family, model, spec["points"][resolution])[metric]
                    means.append(draw_points(axis, [x], points, spec, horizontal=False))
                    xs.append(x)
                axis.plot(xs, means, color=spec["color"], linewidth=2, zorder=3)
                if row == 0:
                    axis.annotate(name, (xs[-1], means[-1]), xytext=(10, -9 if name == "E3b" else 9),
                                  textcoords="offset points", va="center", fontsize=8.5, color=INK,
                                  annotation_clip=False)
            draw_points(axis, [0], reference, E3_REFERENCE, horizontal=False)
            if metric == "balanced_nll":
                axis.set_yscale("log")
            else:
                low = values[values.condition.isin(["e3a_64", "e3a_32", "e3b_64", "e3b_32"])].macro_f1.min()
                axis.set_ylim(low - 0.02, 1.01)
            if col == 0:
                axis.set_ylabel(metric_label)
            if row == 0:
                axis.set_title(f"{model_label(family, model)} ({family_note(family)})", fontsize=11)
            if row == len(PANEL_METRICS) - 1:
                axis.set_xticks(range(len(resolutions)), [f"{r} px" for r in resolutions])
                axis.set_xlabel(f"{words['title']} resolution r")
            axis.set_xlim(-0.35, len(resolutions) - 0.45)
    handles = [plt.Line2D([], [], linestyle="", marker=E3_REFERENCE["marker"], markersize=8,
                          color=E3_REFERENCE["color"], label=E3_REFERENCE["label"])]
    handles += [plt.Line2D([], [], marker=s["marker"], markersize=8, color=s["color"], linewidth=2, label=s["label"])
                for s in E3_STYLE.values()]
    figure.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle(f"E3 — resolution on {words['long']} (filled = mean of 3 seeds or the single pretrained run; "
                    "hollow = seeds)", fontsize=11.5)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_e4(values, path, split="val"):
    words = SPLIT_WORDS[split]
    offsets = {"off": -0.06, "on": 0.06}
    splits = {"clean": f"Clean {words['short']}", "shift": f"Colour-shifted {words['short']} (e4)"}
    figure, axes = plt.subplots(len(PANEL_METRICS), len(FIGURE_COLUMNS), figsize=(12, 8.2), sharex=True,
                                sharey="row", layout="constrained")
    for col, (family, model) in enumerate(FIGURE_COLUMNS):
        for row, (metric, metric_label) in enumerate(PANEL_METRICS.items()):
            axis = axes[row, col]
            style(axis)
            for name, spec in E4_STYLE.items():
                xs = [i + offsets[name] for i in range(len(splits))]
                means = [draw_points(axis, [x], select(values, family, model, spec["points"][split])[metric], spec,
                                     horizontal=False) for x, split in zip(xs, splits)]
                axis.plot(xs, means, color=spec["color"], linewidth=2, zorder=3)
                if row == 0:
                    axis.annotate(name, (xs[-1], means[-1]), xytext=(10, 0), textcoords="offset points",
                                  va="center", fontsize=8.5, color=INK)
            if metric == "balanced_nll":
                axis.set_yscale("log")
            else:
                axis.set_ylim(0, 1.05)
            if col == 0:
                axis.set_ylabel(metric_label)
            if row == 0:
                axis.set_title(f"{model_label(family, model)} ({family_note(family)})", fontsize=11)
            if row == len(PANEL_METRICS) - 1:
                axis.set_xticks(range(len(splits)), list(splits.values()))
            axis.set_xlim(-0.4, len(splits) - 0.45)
    handles = [plt.Line2D([], [], marker=s["marker"], markersize=8, color=s["color"], linewidth=2, label=s["label"])
               for s in E4_STYLE.values()]
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    figure.suptitle(f"E4 — ColorJitter on clean and colour-shifted {words['long']} "
                    "(filled = mean of 3 seeds or the single pretrained run; hollow = seeds)", fontsize=11.5)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def text_color(rgb):
    luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return "white" if luminance < 0.45 else INK


def plot_per_class(per_class, path):
    classes = list(dict.fromkeys(per_class.cls))
    grid = np.array([[per_class[(per_class.model == model) & (per_class.condition == condition)
                                & (per_class.cls == cls)].f1.item() for model, condition in HEATMAP_COLUMNS]
                     for cls in classes])
    colormap = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL_BLUE)
    figure, axis = plt.subplots(figsize=(12.5, 10), layout="constrained")
    mesh = axis.pcolormesh(grid, cmap=colormap, vmin=0, vmax=1, edgecolors="white", linewidth=1.5)
    for row, cls in enumerate(classes):
        for col in range(len(HEATMAP_COLUMNS)):
            value = grid[row, col]
            if value < 0.995:
                axis.text(col + 0.5, row + 0.5, f"{value:.2f}", ha="center", va="center", fontsize=8.5,
                          color=text_color(to_rgb(colormap(value))))
    boundaries = [i for i in range(1, len(HEATMAP_COLUMNS))
                  if HEATMAP_COLUMNS[i][1] != HEATMAP_COLUMNS[i - 1][1]]
    for boundary in boundaries:
        axis.axvline(boundary, color="white", linewidth=6)
    axis.set_yticks(np.arange(len(classes)) + 0.5, classes)
    axis.set_xticks(np.arange(len(HEATMAP_COLUMNS)) + 0.5,
                    [f"{HEATMAP_GROUPS[condition]}\n{PRETRAINED[model]}" for model, condition in HEATMAP_COLUMNS],
                    rotation=35, ha="right", rotation_mode="anchor")
    axis.invert_yaxis()
    axis.tick_params(length=0, colors=TEXT, labelcolor=INK)
    for spine in axis.spines.values():
        spine.set_visible(False)
    colorbar = figure.colorbar(mesh, ax=axis, shrink=0.6, pad=0.02)
    colorbar.set_label("Per-class F1 on validation")
    colorbar.outline.set_visible(False)
    axis.set_title("Pretrained models (seed 0) — per-class F1 on validation. Unlabelled cells = 1.00; RGB references, "
                   "E3a runs and\nthe ColorJitter-on run on clean val reach 1.00 in every class and are not shown",
                   fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def collect_training(runs_dir):
    rows = []
    for model, label in PRETRAINED.items():
        for condition, (run, folder) in pretrained_sources(model).items():
            if folder is not None and condition != "e2a_gray":
                continue
            run_dir = runs_dir / run
            metrics = read_json(run_dir / "metrics.json")
            history = pd.read_csv(run_dir / "history.csv")
            frozen = history[history.phase == "frozen"]
            tied = history[(history.val_macro_f1 - metrics["best_val_macro_f1"]).abs()
                           < metrics["f1_tie_tolerance"] - 1e-12]
            rows.append(dict(run=run, model=model, model_label=label, condition=condition,
                             best_epoch=metrics["best_epoch"], best_phase=metrics["best_phase"],
                             epochs_run=metrics["epochs_run"], stopped_early=metrics["stopped_early"],
                             n_f1_tied_epochs=len(tied), selected_by="balanced_nll" if len(tied) > 1 else "macro_f1",
                             frozen_end_macro_f1=frozen.val_macro_f1.iloc[-1],
                             frozen_end_balanced_nll=frozen.val_balanced_nll.iloc[-1],
                             best_val_macro_f1=metrics["best_val_macro_f1"],
                             best_val_accuracy=metrics["best_val_accuracy"],
                             best_val_balanced_nll=metrics["best_val_balanced_nll"],
                             train_time_s=metrics["train_time_s"],
                             median_frozen_epoch_s=frozen.epoch_time_s.median(),
                             median_full_epoch_s=history[history.phase == "full"].epoch_time_s.median(),
                             max_epoch_s=history.epoch_time_s.max(),
                             n_params=metrics["n_params"], device=metrics["device"]))
    return pd.DataFrame(rows)


def collect_classes(runs_dir):
    per_class, confusions = [], []
    for model, label in PRETRAINED.items():
        for condition, (run, folder) in pretrained_sources(model).items():
            if folder is None:
                continue
            path = runs_dir / run / "eval" / folder
            key = dict(model=model, model_label=label, condition=condition, run=run, eval_folder=folder)
            for row in pd.read_csv(path / "per_class.csv").itertuples():
                per_class.append(dict(key, cls=row.cls, precision=row.precision, recall=row.recall, f1=row.f1,
                                      support=row.support, nll=row.nll))
            matrix = pd.read_csv(path / "confusion_matrix.csv", index_col=0)
            predictions = pd.read_csv(path / "predictions.csv")
            check = pd.crosstab(predictions.target, predictions.pred).reindex(
                index=range(len(matrix)), columns=range(len(matrix)), fill_value=0).to_numpy()
            if not np.array_equal(check, matrix.to_numpy()):
                raise ValueError(f"{run}/{folder}: confusion matrix does not match predictions.csv")
            for true in matrix.index:
                for pred in matrix.columns:
                    if true != pred and matrix.loc[true, pred] > 0:
                        confusions.append(dict(key, true=true, pred=pred, count=int(matrix.loc[true, pred])))
    return pd.DataFrame(per_class), pd.DataFrame(confusions)


def build(runs_dir, tables_dir, figures_dir):
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    values = collect_values(runs_dir)
    summary = summarize(values)
    paired, paired_summary = differences(values)
    training = collect_training(runs_dir)
    per_class, confusions = collect_classes(runs_dir)
    outputs = {"pretrained_values.csv": values, "pretrained_summary.csv": summary,
               "pretrained_differences.csv": paired, "pretrained_differences_summary.csv": paired_summary,
               "pretrained_training.csv": training, "pretrained_per_class.csv": per_class,
               "pretrained_confusions.csv": confusions.sort_values(["model", "condition", "count"],
                                                                   ascending=[True, True, False])}
    for name, frame in outputs.items():
        frame.to_csv(tables_dir / name, index=False, float_format="%.6f")
    plot_e2(values, figures_dir / "19_pretrained_e2_grayscale.png")
    plot_e3(values, figures_dir / "20_pretrained_e3_resolution.png")
    plot_e4(values, figures_dir / "21_pretrained_e4_colorshift.png")
    plot_per_class(per_class, figures_dir / "22_pretrained_per_class_f1.png")
    return outputs


def main():
    parser = argparse.ArgumentParser(description="Pretrained-model tables and figures from existing run and "
                                                 "evaluation outputs.")
    parser.add_argument("--runs-dir", default=PROJECT_ROOT / "results" / "runs", type=Path)
    parser.add_argument("--tables-dir", default=PROJECT_ROOT / "reports" / "error_analysis", type=Path)
    parser.add_argument("--figures-dir", default=PROJECT_ROOT / "reports" / "figures", type=Path)
    args = parser.parse_args()
    for name, frame in build(args.runs_dir, args.tables_dir, args.figures_dir).items():
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
