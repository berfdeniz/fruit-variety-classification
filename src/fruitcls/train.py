import argparse
import copy
import csv
import importlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from fruitcls.config import PROJECT_ROOT, load_dataset_config
from fruitcls.models.pretrained import late_blocks

DEFAULTS = PROJECT_ROOT / "configs" / "defaults.yaml"
TRAINING_SPLITS = ("train", "val")
LOG_FIELDS = [
    "finished_at", "name", "run_by", "model_builder", "pretrained", "optimizer", "lr", "weight_decay",
    "batch_size", "max_epochs", "epochs_run", "early_stopping_patience", "stopped_early", "scheduler", "loss",
    "seed", "color", "resolution", "input_size", "normalization", "augment", "color_jitter",
    "best_epoch", "best_val_macro_f1", "best_val_accuracy", "train_time_s", "device", "n_params",
]
F1_TIE_TOLERANCE = 0.001
NLL_EQUAL_ATOL = 1e-12
NLL_PROB_EPS = 1e-12
SELECTION_RULE = (f"max val macro-F1; |delta| < {F1_TIE_TOLERANCE} is a tie, broken by lower class-balanced "
                  "val NLL, then by the earlier epoch")


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _parse_value(text):
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def parse_overrides(items):
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"Override must look like section.key=value, got: {item}")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(value)
    return out


def load_config(path=None, overrides=None, defaults=DEFAULTS):
    cfg = yaml.safe_load(Path(defaults).read_text())
    if path:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    cfg = deep_merge(cfg, overrides)
    if not cfg.get("name"):
        raise ValueError("Config must define a non-empty 'name'")
    if not cfg["model"].get("builder"):
        raise ValueError("Config must define model.builder as 'module:function'")
    if "class_names" not in cfg:
        cfg["class_names"] = load_dataset_config().class_names
    cfg.setdefault("num_classes", len(cfg["class_names"]))
    if cfg["num_classes"] != len(cfg["class_names"]):
        raise ValueError("num_classes does not match class_names")
    return cfg


def resolve(spec):
    if callable(spec):
        return spec
    module, sep, attr = str(spec).partition(":")
    if not sep:
        raise ValueError(f"Builder must look like 'package.module:function', got: {spec}")
    return getattr(importlib.import_module(module), attr)


def spec_name(spec):
    if callable(spec):
        return f"{spec.__module__}:{spec.__qualname__}"
    return spec


def serializable(cfg):
    if isinstance(cfg, dict):
        return {k: serializable(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [serializable(v) for v in cfg]
    if callable(cfg):
        return spec_name(cfg)
    return cfg


def project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def select_device(name):
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dataset(cfg, split):
    if split not in TRAINING_SPLITS + ("test",):
        raise ValueError(f"Unknown split: {split}")
    dataset = resolve(cfg["data"]["builder"])(split, cfg["data"])
    if not hasattr(dataset, "targets"):
        raise TypeError("Dataset must expose a 'targets' sequence of integer labels")
    return dataset


def build_model(cfg):
    return resolve(cfg["model"]["builder"])(cfg["num_classes"], **(cfg["model"].get("kwargs") or {}))


def make_loader(dataset, cfg, shuffle):
    generator = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=shuffle,
                      num_workers=cfg["train"]["num_workers"], generator=generator)


def compute_class_weights(targets, num_classes):
    counts = np.bincount(np.asarray(targets, dtype=int), minlength=num_classes)
    if len(counts) != num_classes or (counts == 0).any():
        raise ValueError(f"Every class needs at least one training image, counts: {counts.tolist()}")
    return torch.tensor(len(targets) / (num_classes * counts), dtype=torch.float32)


def build_loss(cfg, train_targets):
    kind = cfg["train"]["loss"]
    if kind == "ce":
        return nn.CrossEntropyLoss(), None
    if kind == "weighted_ce":
        weights = compute_class_weights(train_targets, cfg["num_classes"])
        return nn.CrossEntropyLoss(weight=weights), weights
    raise ValueError(f"Unknown loss: {kind}")


def build_optimizer(cfg, model, lr=None):
    params = [p for p in model.parameters() if p.requires_grad]
    lr = cfg["train"]["lr"] if lr is None else lr
    if cfg["train"]["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=cfg["train"]["weight_decay"])
    raise ValueError(f"Unknown optimizer: {cfg['train']['optimizer']}")


def build_scheduler(cfg, optimizer, epochs=None):
    kind = cfg["train"]["scheduler"]
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["train"]["epochs"] if epochs is None else epochs)
    if kind in (None, "none"):
        return None
    raise ValueError(f"Unknown scheduler: {kind}")


FINETUNE_MODES = ("full", "late")


def training_phases(cfg):
    t = cfg["train"]
    frozen, full = t.get("frozen_epochs", 0), t["epochs"]
    finetune = t.get("finetune", "full")
    if finetune not in FINETUNE_MODES:
        raise ValueError(f"train.finetune must be one of {FINETUNE_MODES}, got {finetune!r}")
    if finetune == "late" and not frozen:
        raise ValueError("train.finetune=late needs a frozen phase (train.frozen_epochs > 0)")
    for key, value in (("train.frozen_epochs", frozen), ("train.epochs", full)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a non-negative integer, got {value!r}")
    if frozen + full == 0:
        raise ValueError("train.frozen_epochs + train.epochs must be at least 1")
    phases = []
    if frozen:
        if t.get("frozen_lr") is None:
            raise ValueError("train.frozen_lr is required when train.frozen_epochs > 0")
        phases.append(("frozen", frozen, t["frozen_lr"]))
    if full:
        phases.append((finetune, full, t["lr"]))
    return phases


def backbone_of(model):
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, nn.Module):
        raise ValueError("train.frozen_epochs > 0 needs a model with a 'backbone' submodule")
    return backbone


def set_backbone_frozen(model, frozen):
    backbone = backbone_of(model)
    backbone.requires_grad_(not frozen)
    return backbone if frozen else None


def set_phase_trainable(model, phase):
    if phase != "late":
        return set_backbone_frozen(model, phase == "frozen"), None
    backbone = set_backbone_frozen(model, True)
    late = late_blocks(model)
    late.requires_grad_(True)
    return backbone, late


def schedule_label(cfg):
    t = cfg["train"]
    if t.get("frozen_epochs", 0):
        late = "late+" if t.get("finetune", "full") == "late" else ""
        return f"frozen{t['frozen_epochs']}@{t['frozen_lr']}+{late}{t['scheduler']}"
    return t["scheduler"]


def pretrained_label(cfg):
    kwargs = cfg["model"].get("kwargs") or {}
    return kwargs["weights"] if "weights" in kwargs else cfg["model"].get("pretrained")


def run_epoch(model, loader, loss_fn, device, optimizer=None, frozen=None, active=None):
    training = optimizer is not None
    model.train(training)
    if training and frozen is not None:
        frozen.eval()
    if training and active is not None:
        active.train()
    total, n = 0.0, 0
    targets, logits_all = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), torch.as_tensor(y).to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
            targets.append(y.cpu())
            logits_all.append(logits.detach().cpu())
    logits_all = torch.cat(logits_all)
    return total / n, torch.cat(targets).numpy(), logits_all.argmax(1).numpy(), logits_all


def true_class_nll(targets, logits):
    log_probs = torch.log_softmax(torch.as_tensor(logits, dtype=torch.float64), dim=1)
    targets = torch.as_tensor(targets, dtype=torch.long)
    true_log_prob = log_probs[torch.arange(len(targets)), targets]
    return -true_log_prob.clamp(min=float(np.log(NLL_PROB_EPS)))


def per_class_nll(targets, logits, num_classes):
    nll = true_class_nll(targets, logits)
    targets = torch.as_tensor(targets, dtype=torch.long)
    return [nll[targets == c].mean().item() if (targets == c).any() else float("nan") for c in range(num_classes)]


def class_balanced_nll(targets, logits, num_classes):
    return float(np.nanmean(per_class_nll(targets, logits, num_classes)))


def f1_tied(a, b, tolerance=F1_TIE_TOLERANCE):
    return abs(a - b) < tolerance - 1e-12


def nll_equal(a, b):
    return abs(a - b) <= NLL_EQUAL_ATOL


def is_better_checkpoint(candidate, best, tolerance=F1_TIE_TOLERANCE):
    if best is None:
        return True
    if not f1_tied(candidate["val_macro_f1"], best["val_macro_f1"], tolerance):
        return candidate["val_macro_f1"] > best["val_macro_f1"]
    if not nll_equal(candidate["val_balanced_nll"], best["val_balanced_nll"]):
        return candidate["val_balanced_nll"] < best["val_balanced_nll"]
    return candidate["epoch"] < best["epoch"]


def is_significant_improvement(candidate, reference, min_delta, tolerance=F1_TIE_TOLERANCE):
    if reference is None:
        return True
    if not f1_tied(candidate["val_macro_f1"], reference["val_macro_f1"], tolerance):
        return candidate["val_macro_f1"] > reference["val_macro_f1"]
    return reference["val_balanced_nll"] - candidate["val_balanced_nll"] >= min_delta - 1e-12


def update_selection(candidate, best, reference, min_delta, tolerance=F1_TIE_TOLERANCE):
    new_best = is_better_checkpoint(candidate, best, tolerance)
    reset = new_best and is_significant_improvement(candidate, reference, min_delta, tolerance)
    return (candidate if new_best else best), (candidate if reset else reference), new_best, reset


def choose_loss(ce_metrics, weighted_metrics, tolerance=F1_TIE_TOLERANCE):
    a, b = ce_metrics, weighted_metrics
    if not f1_tied(a["best_val_macro_f1"], b["best_val_macro_f1"], tolerance):
        return "ce" if a["best_val_macro_f1"] > b["best_val_macro_f1"] else "weighted_ce"
    if not nll_equal(a["best_val_balanced_nll"], b["best_val_balanced_nll"]):
        return "ce" if a["best_val_balanced_nll"] < b["best_val_balanced_nll"] else "weighted_ce"
    return "ce"


def predict_logits(model, loader, device):
    model.eval()
    targets, logits = [], []
    with torch.no_grad():
        for x, y in loader:
            logits.append(model(x.to(device)).float().cpu())
            targets.append(torch.as_tensor(y))
    return torch.cat(targets).numpy(), torch.cat(logits)


def predict(model, loader, device):
    targets, logits = predict_logits(model, loader, device)
    return targets, logits.argmax(1).numpy()


def summarize(targets, preds, num_classes):
    return dict(accuracy=float((targets == preds).mean()),
                macro_f1=float(f1_score(targets, preds, labels=list(range(num_classes)),
                                        average="macro", zero_division=0)))


def check_output_shape(model, dataset, cfg, device):
    x, _ = dataset[0]
    with torch.no_grad():
        out = model.eval()(x.unsqueeze(0).to(device))
    if tuple(out.shape) != (1, cfg["num_classes"]):
        raise ValueError(f"Model output shape {tuple(out.shape)} != (1, {cfg['num_classes']})")


def plot_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.epoch, history.train_loss, label="train")
    axes[0].plot(history.epoch, history.val_loss, label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[1].plot(history.epoch, history.train_macro_f1, label="train")
    axes[1].plot(history.epoch, history.val_macro_f1, label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("macro-F1")
    if "phase" in history and (history.phase == "frozen").any():
        boundary = history.epoch[history.phase == "frozen"].max() + 0.5
        for ax in axes:
            ax.axvline(boundary, color="grey", linestyle="--", linewidth=1, label="backbone unfrozen")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def append_csv(path, fields, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def train(cfg):
    phases = training_phases(cfg)
    two_phase = phases[0][0] == "frozen"
    set_seed(cfg["seed"])
    device = select_device(cfg["device"])
    run_dir = project_path(cfg["paths"]["runs_dir"]) / cfg["name"]
    if (run_dir / "metrics.json").exists() or (run_dir / "history.csv").exists():
        raise FileExistsError(f"Run directory already holds results: {run_dir}. Choose a new name.")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(serializable(cfg), sort_keys=False))

    train_ds, val_ds = build_dataset(cfg, "train"), build_dataset(cfg, "val")
    model = build_model(cfg).to(device)
    check_output_shape(model, val_ds, cfg, device)
    if two_phase:
        backbone_of(model)
    loss_fn, class_weights = build_loss(cfg, train_ds.targets)
    loss_fn = loss_fn.to(device)
    train_loader, val_loader = make_loader(train_ds, cfg, True), make_loader(val_ds, cfg, False)

    history, best, reference, n_trainable_frozen = [], None, None, None
    min_delta = cfg["train"]["nll_min_delta"]
    patience = cfg["train"]["early_stopping_patience"]
    epoch = 0
    start = time.time()
    for phase, phase_epochs, phase_lr in phases:
        frozen, active = set_phase_trainable(model, phase) if two_phase else (None, None)
        if phase == "frozen":
            n_trainable_frozen = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = build_optimizer(cfg, model, phase_lr)
        scheduler = build_scheduler(cfg, optimizer, phase_epochs) if phase != "frozen" else None
        since_best = 0
        for _ in range(phase_epochs):
            epoch += 1
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            tr_loss, tr_y, tr_p, _ = run_epoch(model, train_loader, loss_fn, device, optimizer, frozen, active)
            va_loss, va_y, va_p, va_logits = run_epoch(model, val_loader, loss_fn, device)
            va_nll = class_balanced_nll(va_y, va_logits, cfg["num_classes"])
            if scheduler:
                scheduler.step()
            tr, va = summarize(tr_y, tr_p, cfg["num_classes"]), summarize(va_y, va_p, cfg["num_classes"])
            history.append(dict(epoch=epoch, phase=phase, lr=lr, train_loss=tr_loss, train_accuracy=tr["accuracy"],
                                train_macro_f1=tr["macro_f1"], val_loss=va_loss, val_accuracy=va["accuracy"],
                                val_macro_f1=va["macro_f1"], val_balanced_nll=va_nll,
                                epoch_time_s=round(time.time() - t0, 2)))
            print(f"epoch {epoch:3d}  {phase:6s}  train loss {tr_loss:.4f}  val loss {va_loss:.4f}  "
                  f"val acc {va['accuracy']:.4f}  val macro-F1 {va['macro_f1']:.4f}  val bal-NLL {va_nll:.4f}")
            candidate = dict(epoch=epoch, phase=phase, val_macro_f1=va["macro_f1"], val_accuracy=va["accuracy"],
                             val_balanced_nll=va_nll)
            best, reference, new_best, reset = update_selection(candidate, best, reference, min_delta)
            if new_best:
                torch.save(dict(model_state={k: v.cpu() for k, v in model.state_dict().items()},
                                epoch=epoch, phase=phase, val_macro_f1=va["macro_f1"], val_balanced_nll=va_nll),
                           run_dir / "best.pt")
            if reset:
                since_best = 0
            else:
                since_best += 1
                if phase != "frozen" and since_best >= patience:
                    break
    train_time = round(time.time() - start, 1)

    history = pd.DataFrame(history)
    history.to_csv(run_dir / "history.csv", index=False)
    plot_curves(history, run_dir / "curves.png")
    n_params = sum(p.numel() for p in model.parameters())
    data, tr_cfg = cfg["data"], cfg["train"]
    max_epochs = sum(n for _, n, _ in phases)
    frozen_epochs = tr_cfg.get("frozen_epochs", 0)
    metrics = dict(
        name=cfg["name"], best_epoch=best["epoch"], best_phase=best["phase"], best_val_macro_f1=best["val_macro_f1"],
        best_val_accuracy=best["val_accuracy"], best_val_balanced_nll=best["val_balanced_nll"],
        selection_rule=SELECTION_RULE, f1_tie_tolerance=F1_TIE_TOLERANCE, nll_min_delta=min_delta,
        epochs_run=len(history), stopped_early=len(history) < max_epochs,
        frozen_epochs=frozen_epochs, frozen_lr=tr_cfg.get("frozen_lr") if frozen_epochs else None,
        finetune=tr_cfg.get("finetune", "full"),
        pretrained=pretrained_label(cfg), train_time_s=train_time, device=str(device),
        n_params=n_params, n_trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        n_trainable_params_frozen=n_trainable_frozen, n_train=len(train_ds), n_val=len(val_ds),
        class_weights=class_weights.tolist() if class_weights is not None else None,
        torch_version=torch.__version__, torchvision_version=torchvision.__version__)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    append_csv(project_path(cfg["paths"]["log_file"]), LOG_FIELDS, dict(
        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), name=cfg["name"],
        run_by=cfg.get("run_by", ""), model_builder=spec_name(cfg["model"]["builder"]),
        pretrained=pretrained_label(cfg), optimizer=tr_cfg["optimizer"], lr=tr_cfg["lr"],
        weight_decay=tr_cfg["weight_decay"], batch_size=tr_cfg["batch_size"], max_epochs=max_epochs,
        epochs_run=metrics["epochs_run"], early_stopping_patience=tr_cfg["early_stopping_patience"],
        stopped_early=metrics["stopped_early"], scheduler=schedule_label(cfg), loss=tr_cfg["loss"],
        seed=cfg["seed"], color=data.get("color"), resolution=data.get("resolution"),
        input_size=data.get("input_size"), normalization=data.get("normalization"), augment=data.get("augment"),
        color_jitter=data.get("color_jitter"), best_epoch=best["epoch"],
        best_val_macro_f1=round(best["val_macro_f1"], 4), best_val_accuracy=round(best["val_accuracy"], 4),
        train_time_s=train_time, device=str(device), n_params=n_params))
    return run_dir, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a model on the train split, select the checkpoint on val macro-F1 "
                                                 "with a class-balanced val NLL tie-break.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, parse_overrides(args.set))
    run_dir, metrics = train(cfg)
    print(json.dumps(metrics, indent=2))
    print(f"Run directory: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
