import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from sklearn.metrics import accuracy_score, f1_score

from fruitcls.config import PROJECT_ROOT
from fruitcls.evaluate import image_condition, training_stats_condition
from fruitcls.pretrained_report import (BLUE, CONDITIONS, FIGURE_ROWS, INK, METRICS, ORANGE, PRETRAINED, SCRATCH, SEEDS,
                                        SEQUENTIAL_BLUE, TRAINED_CONDITION, collect_values, differences, draw_points,
                                        family_note, model_label, plot_e2, plot_e3, plot_e4, summarize, text_color)
from fruitcls.resolution_report import GRID, TEXT, style
from fruitcls.train import NLL_PROB_EPS

N_TEST = 3552
CSV_ROUNDING = 5e-7 + 1e-12
SOURCES = {"rgb": ("rgb", "test"), "e2a_gray": ("gray", "test"), "e2b_gray": ("rgb", "test_gray"),
           "e3a_64": ("res64", "test"), "e3a_32": ("res32", "test"), "e3b_64": ("rgb", "test_res64"),
           "e3b_32": ("rgb", "test_res32"), "e4_off_shift": ("rgb", "test_colorshift"),
           "e4_on_clean": ("jitter", "test"), "e4_on_shift": ("jitter", "test_colorshift")}
PRETRAINED_CONDITIONS = {"mobilenet_v2": ("rgb", "e2a_gray", "e2b_gray"),
                         "efficientnet_b0": tuple(SOURCES),
                         "resnet50": ("rgb", "e2a_gray", "e2b_gray")}
CROSS = {"gray": ("color", "gray"), "res64": ("resolution", 64), "res32": ("resolution", 32),
         "colorshift": ("color_shift", "e4")}
MODEL_MARKERS = {"baseline": "o", "residual": "s", "mobilenet_v2": "^", "efficientnet_b0": "D", "resnet50": "v"}
FAMILY_COLORS = {"scratch": BLUE, "pretrained": ORANGE}
HEATMAP_GROUPS = {"e2a_gray": "E2a gray → gray", "e2b_gray": "E2b RGB → gray", "e3b_32": "E3b 100 → 32 px",
                  "e4_on_clean": "E4 clean, jitter on", "e4_off_shift": "E4 shifted, jitter off",
                  "e4_on_shift": "E4 shifted, jitter on"}
HEATMAP_MODELS = {"e2a_gray": list(SCRATCH) + list(PRETRAINED), "e2b_gray": list(SCRATCH) + list(PRETRAINED)}
SHORT_LABELS = {"baseline": "Baseline", "residual": "Residual", "mobilenet_v2": "MobileNetV2",
                "efficientnet_b0": "EfficientNetB0", "resnet50": "ResNet50"}


def run_name(family, model, seed, kind):
    if kind == "rgb":
        return f"{'e1sel' if family == 'scratch' else 'e2'}_{model}_rgb_ce_s{seed}"
    if kind == "gray":
        return f"e2_{model}_gray_ce_s{seed}"
    if kind == "jitter":
        return f"e4sel_{model}_rgb_jitter_ce_s{seed}"
    return f"e3_{model}_{kind}_ce_s{seed}"


def sources():
    rows = []
    for model in SCRATCH:
        for seed in SEEDS:
            for condition, (kind, folder) in SOURCES.items():
                rows.append(("scratch", model, seed, condition, run_name("scratch", model, seed, kind), folder))
    for model, conditions in PRETRAINED_CONDITIONS.items():
        for condition in conditions:
            kind, folder = SOURCES[condition]
            rows.append(("pretrained", model, 0, condition, run_name("pretrained", model, 0, kind), folder))
    return rows


def read_test_log(path):
    rows = list(csv.DictReader(Path(path).open(newline="", encoding="utf-8")))
    log = {}
    for row in rows:
        key = (row["run"], row["tag"])
        if key in log:
            raise ValueError(f"duplicate test log row for {key}")
        log[key] = row
    return log


def check(condition, message):
    if not condition:
        raise ValueError(message)


def per_class_from_predictions(targets, preds, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(targets), np.asarray(preds)), 1)
    hits = np.diag(matrix).astype(float)
    predicted, support = matrix.sum(axis=0), matrix.sum(axis=1)
    zeros = np.zeros(num_classes)
    return pd.DataFrame(dict(precision=np.divide(hits, predicted, out=zeros.copy(), where=predicted > 0),
                             recall=np.divide(hits, support, out=zeros.copy(), where=support > 0),
                             f1=np.divide(2 * hits, predicted + support, out=zeros.copy(),
                                          where=predicted + support > 0),
                             support=support))


def check_per_class_metrics(per_class, predictions, metrics, where):
    expected = per_class_from_predictions(predictions.target, predictions.pred, len(per_class))
    check(per_class.support.tolist() == expected.support.tolist(),
          f"{where}: per_class.csv support differs from predictions.csv")
    for column in ("precision", "recall", "f1"):
        differing = per_class.cls[(per_class[column] - expected[column]).abs() > CSV_ROUNDING].tolist()
        check(not differing, f"{where}: per_class.csv {column} differs from predictions.csv for {differing}")
    eps = metrics["nll_prob_eps"]
    check(eps == NLL_PROB_EPS, f"{where}: nll_prob_eps {eps} differs from evaluate.py ({NLL_PROB_EPS})")
    nll = per_class.nll.to_numpy(dtype=float)
    check(np.isfinite(nll).all() and (nll >= 0).all() and (nll <= -np.log(eps) + CSV_ROUNDING).all(),
          f"{where}: per_class.csv nll outside [0, -log({eps})]")
    check(abs(nll.mean() - metrics["balanced_nll"]) <= CSV_ROUNDING,
          f"{where}: mean per-class nll {nll.mean()} differs from balanced_nll {metrics['balanced_nll']}")


def test_value(runs_dir, log, targets, class_counts, condition, run, folder):
    run_dir = runs_dir / run
    where = f"{run}/{folder}"
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    trained = json.loads((run_dir / "metrics.json").read_text())
    expected_training = TRAINED_CONDITION.get(condition)
    check(not expected_training or all(config["data"][k] == v for k, v in expected_training.items()),
          f"{where}: training condition does not match {condition}")
    path = run_dir / "eval" / folder
    metrics = json.loads((path / "metrics.json").read_text())
    tag = folder[len("test_"):] if folder != "test" else None
    evaluated = image_condition(config["data"])
    if tag:
        key, value = CROSS[tag]
        evaluated[key] = value
    normalization = metrics["normalization"]
    check(metrics["run"] == run and metrics["split"] == "test" and metrics["tag"] == tag, f"{where}: run/split/tag")
    check(metrics["n"] == N_TEST, f"{where}: n = {metrics['n']}")
    check(metrics["checkpoint_epoch"] == trained["best_epoch"], f"{where}: checkpoint epoch differs from best epoch")
    check(metrics["training_condition"] == image_condition(config["data"]), f"{where}: training condition")
    check(metrics["evaluated_condition"] == evaluated, f"{where}: evaluated condition")
    check(metrics["cross_condition"] == bool(tag), f"{where}: cross_condition flag")
    check(normalization["stats_source"] == "training" and not normalization["diagnostic"]
          and normalization["kind"] == config["data"]["normalization"]
          and normalization["stats_condition"] == training_stats_condition(config["data"]),
          f"{where}: normalization {normalization}")
    row = log.get((run, tag or ""))
    check(row is not None, f"{where}: no row in test_evaluations.csv")
    check(row["checkpoint_epoch"] == str(metrics["checkpoint_epoch"]) and row["n"] == str(N_TEST)
          and row["macro_f1"] == str(round(metrics["macro_f1"], 4))
          and row["accuracy"] == str(round(metrics["accuracy"], 4))
          and row["overrides"] == json.dumps(metrics["overrides"]), f"{where}: test log row differs from metrics.json")
    predictions = pd.read_csv(path / "predictions.csv")
    check(np.array_equal(predictions.target.to_numpy(), targets), f"{where}: targets differ from the test manifest")
    labels = list(range(len(config["class_names"])))
    f1 = f1_score(predictions.target, predictions.pred, average="macro", labels=labels, zero_division=0)
    check(abs(f1 - metrics["macro_f1"]) <= 1e-12, f"{where}: macro-F1 not reproducible from predictions.csv")
    check(abs(accuracy_score(predictions.target, predictions.pred) - metrics["accuracy"]) <= 1e-12,
          f"{where}: accuracy not reproducible from predictions.csv")
    matrix = pd.read_csv(path / "confusion_matrix.csv", index_col=0)
    crosstab = pd.crosstab(predictions.target, predictions.pred).reindex(index=labels, columns=labels, fill_value=0)
    check(list(matrix.index) == config["class_names"] and np.array_equal(matrix.to_numpy(), crosstab.to_numpy()),
          f"{where}: confusion_matrix.csv does not match predictions.csv")
    per_class = pd.read_csv(path / "per_class.csv")
    check(per_class.cls.tolist() == config["class_names"] and per_class.support.tolist() == class_counts
          and abs(per_class.f1.mean() - metrics["macro_f1"]) < 1e-5, f"{where}: per_class.csv inconsistent")
    check_per_class_metrics(per_class, predictions, metrics, where)
    value = dict(checkpoint_epoch=metrics["checkpoint_epoch"], n=metrics["n"], eval_folder=folder,
                 **{m: metrics[m] for m in METRICS})
    return value, per_class, matrix


def collect_test(runs_dir, log_path, manifest_path):
    manifest = pd.read_csv(manifest_path)
    targets = manifest[manifest.split == "test"].label.to_numpy()
    class_counts = [int((targets == i).sum()) for i in range(int(targets.max()) + 1)]
    check(len(targets) == N_TEST, f"test manifest has {len(targets)} rows")
    log = read_test_log(log_path)
    planned = sources()
    keys = {(run, folder[len("test_"):] if folder != "test" else "") for *_, run, folder in planned}
    check(set(log) == keys, f"test log rows {len(log)} do not match the {len(keys)} planned evaluations")
    found = {(p.parent.parent.name, p.name) for p in runs_dir.glob("*/eval/test*")}
    check(found == {(run, folder) for *_, run, folder in planned}, "eval/test* folders do not match the plan")
    values, per_class_rows, confusions = [], [], []
    for family, model, seed, condition, run, folder in planned:
        value, per_class, matrix = test_value(runs_dir, log, targets, class_counts, condition, run, folder)
        key = dict(family=family, model=model, model_label=model_label(family, model), seed=seed,
                   condition=condition, run=run)
        values.append(dict(key, **value))
        for row in per_class.itertuples():
            per_class_rows.append(dict(key, eval_folder=folder, cls=row.cls, precision=row.precision,
                                       recall=row.recall, f1=row.f1, support=row.support, nll=row.nll))
        for true in matrix.index:
            for pred in matrix.columns:
                if true != pred and matrix.loc[true, pred] > 0:
                    confusions.append(dict(key, eval_folder=folder, true=true, pred=pred,
                                           count=int(matrix.loc[true, pred])))
    return pd.DataFrame(values), pd.DataFrame(per_class_rows), pd.DataFrame(confusions)


def compare_with_validation(test, validation):
    keys = ["family", "model", "model_label", "seed", "condition"]
    merged = test[keys + ["run"] + list(METRICS)].merge(validation[keys + list(METRICS)], on=keys, how="left",
                                                        suffixes=("_test", "_val"), validate="one_to_one")
    check(not merged[[f"{m}_val" for m in METRICS]].isna().any().any(), "missing validation counterpart")
    for metric in METRICS:
        merged[f"{metric}_diff"] = merged[f"{metric}_test"] - merged[f"{metric}_val"]
    columns = keys + ["run"] + [f"{m}_{s}" for m in METRICS for s in ("val", "test", "diff")]
    merged = merged[columns]
    summary = []
    for (family, model, label, condition), group in merged.groupby(
            ["family", "model", "model_label", "condition"], sort=False):
        row = dict(family=family, model=model, model_label=label, condition=condition,
                   condition_label=CONDITIONS[condition], n_seeds=len(group))
        for metric in METRICS:
            for side in ("val", "test", "diff"):
                column = group[f"{metric}_{side}"]
                row[f"{metric}_{side}_mean"] = column.mean()
                row[f"{metric}_{side}_std"] = column.std(ddof=1) if len(group) > 1 else float("nan")
        summary.append(row)
    return merged, pd.DataFrame(summary)


def heatmap_columns():
    columns = []
    for condition in HEATMAP_GROUPS:
        for model in HEATMAP_MODELS.get(condition, ["baseline", "residual", "efficientnet_b0"]):
            columns.append((model, condition))
    return columns


def plot_per_class(per_class, path):
    classes = list(dict.fromkeys(per_class.cls))
    means = per_class.groupby(["model", "condition", "cls"]).f1.mean()
    columns = heatmap_columns()
    grid = np.array([[means.loc[(model, condition, cls)] for model, condition in columns] for cls in classes])
    omitted = per_class[~per_class.condition.isin(HEATMAP_GROUPS)]
    omitted_min = omitted.groupby(["model", "condition", "cls"]).f1.mean().min()
    colormap = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL_BLUE)
    figure, axis = plt.subplots(figsize=(17, 10.5), layout="constrained")
    mesh = axis.pcolormesh(grid, cmap=colormap, vmin=0, vmax=1, edgecolors="white", linewidth=1.2)
    for row in range(len(classes)):
        for col in range(len(columns)):
            value = grid[row, col]
            if value < 0.995:
                axis.text(col + 0.5, row + 0.5, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                          color=text_color(to_rgb(colormap(value))))
    for boundary in [i for i in range(1, len(columns)) if columns[i][1] != columns[i - 1][1]]:
        axis.axvline(boundary, color="white", linewidth=6)
    axis.set_yticks(np.arange(len(classes)) + 0.5, classes)
    axis.set_xticks(np.arange(len(columns)) + 0.5,
                    [f"{HEATMAP_GROUPS[condition]}\n{SHORT_LABELS[model]}" for model, condition in columns],
                    rotation=40, ha="right", rotation_mode="anchor", fontsize=8.5)
    axis.invert_yaxis()
    axis.tick_params(length=0, colors=TEXT, labelcolor=INK)
    for spine in axis.spines.values():
        spine.set_visible(False)
    colorbar = figure.colorbar(mesh, ax=axis, shrink=0.6, pad=0.01)
    colorbar.set_label("Per-class F1 on test (scratch: mean of 3 seeds; pretrained: seed 0)")
    colorbar.outline.set_visible(False)
    axis.set_title("Per-class F1 on the official test set. Unlabelled cells ≥ 0.995. Not shown: RGB references, "
                   f"E3a and E3b 64 px\n(lowest per-class F1 in those conditions: {omitted_min:.3f})", fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_val_test(comparison, path):
    conditions = list(CONDITIONS)
    models = [model for _, model in FIGURE_ROWS]
    offsets = dict(zip(models, np.linspace(-0.3, 0.3, len(models))))
    figure, axis = plt.subplots(figsize=(11.5, 8.4), layout="constrained")
    style(axis)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.axvline(0, color=TEXT, linewidth=1)
    for y, condition in enumerate(conditions):
        for family, model in FIGURE_ROWS:
            group = comparison[(comparison.model == model) & (comparison.condition == condition)]
            if group.empty:
                continue
            spec = dict(color=FAMILY_COLORS[family], marker=MODEL_MARKERS[model])
            draw_points(axis, group.macro_f1_diff, [y + offsets[model]], spec, horizontal=True)
        if y:
            axis.axhline(y - 0.5, color=GRID, linewidth=0.8)
    axis.set_yticks(range(len(conditions)), [CONDITIONS[c] for c in conditions])
    axis.invert_yaxis()
    axis.set_xlabel("Test − validation macro-F1 (same checkpoint and condition)")
    handles = [plt.Line2D([], [], linestyle="", marker=MODEL_MARKERS[m], markersize=8, color=FAMILY_COLORS[f],
                          label=f"{model_label(f, m)} ({family_note(f)})") for f, m in FIGURE_ROWS]
    figure.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle("Validation vs test — macro-F1 difference per condition (filled = mean of 3 seeds or the single "
                    "pretrained run; hollow = seeds)", fontsize=11.5)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def build(runs_dir, log_path, manifest_path, tables_dir, figures_dir):
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    values, per_class, confusions = collect_test(runs_dir, log_path, manifest_path)
    summary = summarize(values)
    paired, paired_summary = differences(values)
    comparison, comparison_summary = compare_with_validation(values, collect_values(runs_dir))
    outputs = {"test_values.csv": values, "test_summary.csv": summary, "test_differences.csv": paired,
               "test_differences_summary.csv": paired_summary, "test_val_comparison.csv": comparison,
               "test_val_comparison_summary.csv": comparison_summary, "test_per_class.csv": per_class,
               "test_confusions.csv": confusions.sort_values(["model", "condition", "seed", "count"],
                                                             ascending=[True, True, True, False])}
    for name, frame in outputs.items():
        frame.to_csv(tables_dir / name, index=False, float_format="%.6f")
    plot_e2(values, figures_dir / "23_test_e2_grayscale.png", split="test")
    plot_e3(values, figures_dir / "24_test_e3_resolution.png", split="test")
    plot_e4(values, figures_dir / "25_test_e4_colorshift.png", split="test")
    plot_per_class(per_class, figures_dir / "26_test_per_class_f1.png")
    plot_val_test(comparison, figures_dir / "27_test_vs_validation.png")
    return outputs


def main():
    parser = argparse.ArgumentParser(description="Official test tables and figures from existing test evaluation "
                                                 "outputs; never evaluates a model.")
    parser.add_argument("--runs-dir", default=PROJECT_ROOT / "results" / "runs", type=Path)
    parser.add_argument("--test-log", default=PROJECT_ROOT / "results" / "test_evaluations.csv", type=Path)
    parser.add_argument("--manifest", default=PROJECT_ROOT / "splits" / "split.csv", type=Path)
    parser.add_argument("--tables-dir", default=PROJECT_ROOT / "reports" / "error_analysis", type=Path)
    parser.add_argument("--figures-dir", default=PROJECT_ROOT / "reports" / "figures", type=Path)
    args = parser.parse_args()
    outputs = build(args.runs_dir, args.test_log, args.manifest, args.tables_dir, args.figures_dir)
    for name, frame in outputs.items():
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
