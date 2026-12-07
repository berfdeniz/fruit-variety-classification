import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torchvision import transforms

from fruitcls.data import STATS_CONDITION_KEYS
from fruitcls.train import (NLL_PROB_EPS, append_csv, build_dataset, build_model, class_balanced_nll, deep_merge,
                            make_loader, parse_overrides, per_class_nll, predict_logits, project_path,
                            select_device, serializable)

EVAL_SPLITS = ("val", "test")
STATS_SOURCES = ("training", "evaluated")
TEST_LOG_FIELDS = ["evaluated_at", "run", "tag", "checkpoint_epoch", "macro_f1", "accuracy", "n", "overrides"]


def compute_metrics(targets, preds, class_names):
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, zero_division=0)
    per_class = pd.DataFrame(dict(cls=class_names, precision=precision, recall=recall, f1=f1, support=support))
    return dict(accuracy=float(accuracy_score(targets, preds)), macro_f1=float(np.mean(f1)),
                per_class=per_class, confusion=confusion_matrix(targets, preds, labels=labels))


def plot_confusion(cm, class_names, path, title):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    size = max(6, 0.45 * len(class_names))
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


CONDITION_KEYS = ("color", "resolution", "input_size", "color_shift")
CONDITION_DEFAULTS = ("rgb", 100, 100, "none")


def image_condition(data_cfg):
    return {k: data_cfg.get(k, default) for k, default in zip(CONDITION_KEYS, CONDITION_DEFAULTS)}


def training_stats_condition(trained_data):
    own = trained_data.get("stats_condition") or {}
    return {k: own.get(k, trained_data.get(k, default))
            for k, default in zip(STATS_CONDITION_KEYS, ("rgb", 100, 100))}


def normalization_values(dataset):
    pipeline = getattr(getattr(dataset, "transform", None), "pipeline", None)
    for op in getattr(pipeline, "transforms", []):
        if isinstance(op, transforms.Normalize):
            return [float(v) for v in op.mean], [float(v) for v in op.std]
    return None, None


def checkpoint_model_cfg(cfg):
    kwargs = cfg["model"].get("kwargs") or {}
    if "weights" not in kwargs:
        return cfg
    return dict(cfg, model=dict(cfg["model"], kwargs=dict(kwargs, weights=None)))


def evaluate(run_dir, split, overrides=None, tag=None, final=False, stats_source="training"):
    if split not in EVAL_SPLITS:
        raise ValueError(f"split must be one of {EVAL_SPLITS}")
    if split == "test" and not final:
        raise PermissionError("Test evaluation is only for final results; pass final=True (--final)")
    if stats_source not in STATS_SOURCES:
        raise ValueError(f"stats_source must be one of {STATS_SOURCES}")
    diagnostic = stats_source == "evaluated"
    if diagnostic and split != "val":
        raise PermissionError("Diagnostic normalization (stats_source='evaluated') is allowed on val only")
    if diagnostic and not tag:
        raise ValueError("Diagnostic normalization (stats_source='evaluated') requires a tag")
    run_dir = Path(run_dir)
    if diagnostic and (run_dir / "eval" / f"{split}_{tag}").exists():
        raise FileExistsError(f"Evaluation output already exists: {run_dir / 'eval' / f'{split}_{tag}'}")
    trained = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg = deep_merge(trained, overrides)
    cfg["data"]["stats_condition"] = (training_stats_condition({k: v for k, v in cfg["data"].items()
                                                                if k != "stats_condition"})
                                      if diagnostic else training_stats_condition(trained["data"]))
    device = select_device(cfg["device"])
    dataset = build_dataset(cfg, split)
    model = build_model(checkpoint_model_cfg(cfg))
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    mean, std = normalization_values(dataset)
    targets, logits = predict_logits(model.to(device), make_loader(dataset, cfg, False), device)
    preds = logits.argmax(1).numpy()

    result = compute_metrics(targets, preds, cfg["class_names"])
    result["per_class"]["nll"] = per_class_nll(targets, logits, cfg["num_classes"])
    balanced_nll = class_balanced_nll(targets, logits, cfg["num_classes"])
    training_condition, evaluated_condition = image_condition(trained["data"]), image_condition(cfg["data"])
    out_dir = run_dir / "eval" / (f"{split}_{tag}" if tag else split)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(run=cfg["name"], split=split, tag=tag, checkpoint_epoch=checkpoint["epoch"],
                   n=int(len(targets)), accuracy=result["accuracy"], macro_f1=result["macro_f1"],
                   balanced_nll=balanced_nll, nll_prob_eps=NLL_PROB_EPS,
                   training_condition=training_condition, evaluated_condition=evaluated_condition,
                   cross_condition=training_condition != evaluated_condition,
                   overrides=serializable(overrides or {}),
                   normalization=dict(kind=cfg["data"].get("normalization"), stats_source=stats_source,
                                      diagnostic=diagnostic, stats_condition=cfg["data"]["stats_condition"],
                                      mean=mean, std=std))
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    result["per_class"].to_csv(out_dir / "per_class.csv", index=False, float_format="%.6f")
    pd.DataFrame(result["confusion"], index=cfg["class_names"], columns=cfg["class_names"]).to_csv(
        out_dir / "confusion_matrix.csv")
    pd.DataFrame(dict(target=targets, pred=preds)).to_csv(out_dir / "predictions.csv", index=False)
    plot_confusion(result["confusion"], cfg["class_names"], out_dir / "confusion_matrix.png",
                   f"{cfg['name']} — {split}{' / ' + tag if tag else ''} (macro-F1 {result['macro_f1']:.3f})")

    if split == "test":
        append_csv(project_path(cfg["paths"]["test_log_file"]), TEST_LOG_FIELDS, dict(
            evaluated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), run=cfg["name"], tag=tag or "",
            checkpoint_epoch=checkpoint["epoch"], macro_f1=round(result["macro_f1"], 4),
            accuracy=round(result["accuracy"], 4), n=len(targets), overrides=json.dumps(summary["overrides"])))
    return out_dir, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the best checkpoint of a run on val or test.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", required=True, choices=EVAL_SPLITS)
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    parser.add_argument("--tag")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--stats-source", choices=STATS_SOURCES, default="training",
                        help="training (default): normalize with the model's training statistics. evaluated: "
                             "diagnostic only, val only, needs --tag; statistics from the evaluated image condition.")
    args = parser.parse_args(argv)
    out_dir, summary = evaluate(args.run, args.split, parse_overrides(args.set), args.tag, args.final,
                                args.stats_source)
    print(json.dumps(summary, indent=2))
    print(f"Results: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
