import math

import pandas as pd
import pytest
import torch
import torchvision.models._api as weights_api
from torch import nn
from torch.utils.data import Dataset
from torchvision import models

from fruitcls.config import PROJECT_ROOT
from fruitcls.evaluate import evaluate
from fruitcls.models import pretrained
from fruitcls.models.pretrained import TransferModel, late_blocks, resolve_weights
from fruitcls.train import (build_optimizer, is_better_checkpoint, load_config, run_epoch, set_backbone_frozen,
                            set_phase_trainable, set_seed, train, training_phases)
from test_train_eval import BUILDERS, make_cfg

ARCHS = {
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights, "classifier", 1280, 2_249_492),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights, "classifier", 1280, 4_033_168),
    "resnet50": (models.resnet50, models.ResNet50_Weights, "fc", 2048, 23_549_012),
}
LATE_PARAMS = {"mobilenet_v2": 886_080, "efficientnet_b0": 1_129_392, "resnet50": 14_964_736}
CPU = torch.device("cpu")
OPTIMIZER_CFG = {"train": {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-4}}
RECORDED_WEIGHTS = []


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    def refuse(url, *args, **kwargs):
        raise AssertionError(f"Tests must not download weights: {url}")

    monkeypatch.setattr(weights_api, "load_state_dict_from_url", refuse)


def build(name, weights=None):
    return getattr(pretrained, name)(20, weights=weights)


def final_linear(model):
    return model.head if isinstance(model.head, nn.Linear) else model.head[-1]


def bn_layers(module):
    return [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def bn_buffers(module):
    return [t.clone() for m in bn_layers(module) for t in (m.running_mean, m.running_var, m.num_batches_tracked)]


def snapshot(parameters):
    return [p.detach().clone() for p in parameters]


def all_equal(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def record_modes(model):
    modes = {"bn": [], "head": []}
    handles = [m.register_forward_pre_hook(lambda mod, _: modes["bn"].append(mod.training))
               for m in bn_layers(model.backbone)]
    handles.append(model.head.register_forward_pre_hook(lambda mod, _: modes["head"].append(mod.training)))
    return modes, handles


def batches(seed=0, n=2):
    g = torch.Generator().manual_seed(seed)
    return [(torch.rand(4, 3, 64, 64, generator=g), torch.tensor([0, 5, 10, 19])) for _ in range(n)]


def tiny_transfer(num_classes, width=8):
    backbone = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten())
    return TransferModel(backbone, nn.Sequential(nn.Dropout(0.1), nn.Linear(width, num_classes)))


def recording_transfer(num_classes, weights):
    RECORDED_WEIGHTS.append(weights)
    return tiny_transfer(num_classes)


class NoisyToy(Dataset):
    def __init__(self, per_class, seed):
        g = torch.Generator().manual_seed(seed)
        self.targets = [c for c in range(3) for _ in range(per_class)]
        self.x = torch.randn(len(self.targets), 3, 8, 8, generator=g)
        for i, c in enumerate(self.targets):
            self.x[i, c] += 0.5

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.x[i], self.targets[i]


def noisy_dataset(split, data_cfg):
    return NoisyToy({"train": 30, "val": 20}[split], {"train": 0, "val": 1}[split])


def two_phase_cfg(tmp_path, name="tl", **train_overrides):
    settings = dict(frozen_epochs=2, frozen_lr=0.05, epochs=4, lr=0.01, early_stopping_patience=10)
    cfg = make_cfg(tmp_path, name=name, **dict(settings, **train_overrides))
    cfg["model"]["builder"] = tiny_transfer
    return cfg


@pytest.mark.parametrize("name", ARCHS)
def test_builder_replaces_only_the_final_layer(name):
    _, _, _, features, n_params = ARCHS[name]
    model = build(name)
    assert isinstance(model, TransferModel)
    assert (final_linear(model).in_features, final_linear(model).out_features) == (features, 20)
    assert sum(p.numel() for p in model.parameters()) == n_params
    x = torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        assert model.eval().backbone(x).shape == (2, features)
    logits = model.train()(x)
    assert logits.shape == (2, 20) and torch.isfinite(logits).all()
    nn.functional.cross_entropy(logits, torch.tensor([0, 19])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("name", ARCHS)
def test_pretrained_weights_reach_the_backbone(name, monkeypatch):
    factory, enum, head_attr, _, _ = ARCHS[name]
    torch.manual_seed(123)
    reference = factory(weights=None).state_dict()
    requested = []

    def fake_download(url, *args, **kwargs):
        requested.append(url)
        return reference

    monkeypatch.setattr(weights_api, "load_state_dict_from_url", fake_download)
    model = build(name, "IMAGENET1K_V1")
    assert requested == [enum.IMAGENET1K_V1.url]
    expected = {k: v for k, v in reference.items() if not k.startswith(f"{head_attr}.")}
    loaded = model.backbone.state_dict()
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[k], expected[k]) for k in expected)
    assert final_linear(model).out_features == 20


def test_weight_names_must_be_explicit_and_valid():
    assert resolve_weights(models.ResNet50_Weights, "IMAGENET1K_V1") is models.ResNet50_Weights.IMAGENET1K_V1
    assert resolve_weights(models.ResNet50_Weights, None) is None
    for bad in ("DEFAULT", "IMAGENET1K_V3", "imagenet"):
        with pytest.raises(ValueError):
            resolve_weights(models.ResNet50_Weights, bad)
    with pytest.raises(TypeError):
        pretrained.resnet50(20)


@pytest.mark.parametrize("name", ARCHS)
def test_experiment_config_matches_agreed_protocol(name):
    cfg = load_config(PROJECT_ROOT / "configs" / "experiments" / f"e1_{name}.yaml")
    t, d, m = cfg["train"], cfg["data"], cfg["model"]
    assert m["builder"] == f"fruitcls.models.pretrained:{name}" and m["kwargs"] == {"weights": "IMAGENET1K_V1"}
    resolve_weights(ARCHS[name][1], m["kwargs"]["weights"])
    assert training_phases(cfg) == [("frozen", 3, 0.001), ("full", 15, 0.0001)]
    assert (t["optimizer"], t["weight_decay"], t["scheduler"], t["batch_size"]) == ("adamw", 0.0001, "cosine", 32)
    assert (t["early_stopping_patience"], t["nll_min_delta"], t["loss"], cfg["seed"]) == (5, 0.001, "ce", 0)
    assert (d["input_size"], d["normalization"], d["color"], d["resolution"]) == (224, "imagenet", "rgb", 100)
    assert (d["augment"], d["color_jitter"], d["color_shift"]) == (True, False, "none")
    assert cfg["run_by"] == "A" and cfg["num_classes"] == 20


@pytest.mark.parametrize("name", ARCHS)
def test_frozen_phase_leaves_backbone_bn_statistics_and_weights_unchanged(name):
    torch.manual_seed(0)
    model = build(name)
    frozen = set_backbone_frozen(model, True)
    optimizer = build_optimizer(OPTIMIZER_CFG, model, 1e-3)
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert optimized == {id(p) for p in model.head.parameters()}
    bn_before, backbone_before = bn_buffers(model.backbone), snapshot(model.backbone.parameters())
    head_before = snapshot(model.head.parameters())
    modes, handles = record_modes(model)
    run_epoch(model, batches(), nn.CrossEntropyLoss(), CPU, optimizer, frozen)
    for handle in handles:
        handle.remove()
    assert modes["bn"] and not any(modes["bn"])
    assert modes["head"] == [True, True]
    assert all_equal(bn_buffers(model.backbone), bn_before)
    assert all_equal(snapshot(model.backbone.parameters()), backbone_before)
    assert all(p.grad is None for p in model.backbone.parameters())
    assert not all_equal(snapshot(model.head.parameters()), head_before)


@pytest.mark.parametrize("name", ARCHS)
def test_full_phase_trains_backbone_in_train_mode(name):
    torch.manual_seed(0)
    model = build(name)
    frozen = set_backbone_frozen(model, True)
    run_epoch(model, batches(), nn.CrossEntropyLoss(), CPU, build_optimizer(OPTIMIZER_CFG, model, 1e-3), frozen)
    assert set_backbone_frozen(model, False) is None
    optimizer = build_optimizer(OPTIMIZER_CFG, model, 1e-4)
    assert sum(len(group["params"]) for group in optimizer.param_groups) == len(list(model.parameters()))
    tracked_before = [m.num_batches_tracked.item() for m in bn_layers(model.backbone)]
    stats_before, backbone_before = bn_buffers(model.backbone), snapshot(model.backbone.parameters())
    modes, handles = record_modes(model)
    run_epoch(model, batches(seed=1), nn.CrossEntropyLoss(), CPU, optimizer)
    for handle in handles:
        handle.remove()
    assert modes["bn"] and all(modes["bn"])
    assert [m.num_batches_tracked.item() for m in bn_layers(model.backbone)] == [n + 2 for n in tracked_before]
    assert not all_equal(bn_buffers(model.backbone), stats_before)
    assert not all_equal(snapshot(model.backbone.parameters()), backbone_before)


def test_two_phase_history_learning_rates_and_log(tmp_path):
    run_dir, metrics = train(two_phase_cfg(tmp_path))
    history = pd.read_csv(run_dir / "history.csv")
    assert history.epoch.tolist() == [1, 2, 3, 4, 5, 6]
    assert history.phase.tolist() == ["frozen"] * 2 + ["full"] * 4
    assert history.lr.tolist()[:2] == [0.05, 0.05]
    assert history.lr.tolist()[2:] == pytest.approx([0.01 * (1 + math.cos(math.pi * k / 4)) / 2 for k in range(4)])
    assert metrics["epochs_run"] == 6 and not metrics["stopped_early"]
    assert (metrics["frozen_epochs"], metrics["frozen_lr"]) == (2, 0.05)
    head_params = sum(p.numel() for p in tiny_transfer(3).head.parameters())
    assert metrics["n_trainable_params_frozen"] == head_params
    assert metrics["n_trainable_params"] == metrics["n_params"]
    row = pd.read_csv(tmp_path / "experiment_log.csv").iloc[0]
    assert (row.max_epochs, row.lr, row.scheduler) == (6, 0.01, "frozen2@0.05+cosine")


def test_frozen_phase_in_training_keeps_backbone_identical_to_initialisation(tmp_path):
    cfg = two_phase_cfg(tmp_path, frozen_epochs=3, epochs=0)
    run_dir, _ = train(cfg)
    set_seed(cfg["seed"])
    initial = tiny_transfer(3)
    saved = torch.load(run_dir / "best.pt")["model_state"]
    for key, value in initial.backbone.state_dict().items():
        assert torch.equal(saved[f"backbone.{key}"], value), key
    assert not torch.equal(saved["head.1.weight"], initial.head[1].weight)
    assert set(pd.read_csv(run_dir / "history.csv").phase) == {"frozen"}


def test_patience_counts_only_in_the_full_phase(tmp_path):
    cfg = two_phase_cfg(tmp_path, frozen_epochs=4, frozen_lr=0.0, epochs=5, lr=0.0, early_stopping_patience=1)
    run_dir, _ = train(cfg)
    phases = pd.read_csv(run_dir / "history.csv").phase.tolist()
    assert phases[:4] == ["frozen"] * 4
    assert len(phases) > 4 and set(phases[4:]) == {"full"}


@pytest.mark.parametrize("full_lr, best_phase", [(10.0, "frozen"), (1.0, "full")])
def test_checkpoint_selection_spans_both_phases(tmp_path, full_lr, best_phase):
    cfg = two_phase_cfg(tmp_path, frozen_epochs=4, frozen_lr=0.05, epochs=6, lr=full_lr, early_stopping_patience=2)
    cfg["data"]["builder"] = noisy_dataset
    run_dir, metrics = train(cfg)
    history = pd.read_csv(run_dir / "history.csv")
    best = None
    for row in history.to_dict("records"):
        if is_better_checkpoint(row, best):
            best = row
    checkpoint = torch.load(run_dir / "best.pt")
    assert best["phase"] == best_phase
    assert (metrics["best_epoch"], metrics["best_phase"]) == (best["epoch"], best["phase"])
    assert (checkpoint["epoch"], checkpoint["phase"]) == (best["epoch"], best["phase"])
    if best_phase == "frozen":
        assert metrics["stopped_early"] and history.phase.tolist()[4:] == ["full", "full"]


@pytest.mark.parametrize("overrides", [dict(frozen_epochs=-1), dict(frozen_epochs=1.5), dict(frozen_epochs=True),
                                       dict(frozen_lr=None), dict(frozen_epochs=0, epochs=0)])
def test_invalid_phase_settings_are_rejected_before_the_run_starts(tmp_path, overrides):
    with pytest.raises(ValueError):
        train(two_phase_cfg(tmp_path, **overrides))
    assert not (tmp_path / "runs" / "tl").exists()


def test_freezing_requires_a_backbone(tmp_path):
    with pytest.raises(ValueError, match="backbone"):
        train(make_cfg(tmp_path, frozen_epochs=1, frozen_lr=0.01))
    assert not (tmp_path / "runs" / "toy" / "history.csv").exists()


def test_single_phase_runs_keep_their_settings(tmp_path):
    run_dir, metrics = train(make_cfg(tmp_path))
    assert set(pd.read_csv(run_dir / "history.csv").phase) == {"full"}
    assert metrics["frozen_epochs"] == 0 and metrics["frozen_lr"] is None
    assert metrics["n_trainable_params_frozen"] is None and metrics["best_phase"] == "full"
    row = pd.read_csv(tmp_path / "experiment_log.csv").iloc[0]
    assert (row.scheduler, row.max_epochs, row.lr) == ("cosine", 6, 0.05)


def test_evaluation_rebuilds_without_pretrained_weights(tmp_path):
    cfg = two_phase_cfg(tmp_path)
    cfg["model"]["builder"] = recording_transfer
    cfg["model"]["kwargs"] = {"weights": "IMAGENET1K_V1"}
    RECORDED_WEIGHTS.clear()
    run_dir, metrics = train(cfg)
    assert RECORDED_WEIGHTS == ["IMAGENET1K_V1"] and metrics["pretrained"] == "IMAGENET1K_V1"
    _, summary = evaluate(run_dir, "val", overrides=dict(BUILDERS, model=dict(builder=recording_transfer)))
    assert RECORDED_WEIGHTS[-1] is None
    assert summary["macro_f1"] == pytest.approx(metrics["best_val_macro_f1"])
    assert summary["checkpoint_epoch"] == metrics["best_epoch"]
    assert pd.read_csv(tmp_path / "experiment_log.csv").pretrained[0] == "IMAGENET1K_V1"


def bn_state(layers):
    return [t.clone() for m in layers for t in (m.running_mean, m.running_var, m.num_batches_tracked)]


@pytest.mark.parametrize("name", ARCHS)
def test_late_blocks_are_the_last_stage_of_each_backbone(name):
    model = build(name)
    late = late_blocks(model)
    assert sum(p.numel() for p in late.parameters()) == LATE_PARAMS[name]
    assert {id(p) for p in late.parameters()} < {id(p) for p in model.backbone.parameters()}


@pytest.mark.parametrize("name", ARCHS)
def test_late_phase_trains_only_the_late_blocks_and_the_head(name):
    torch.manual_seed(0)
    model = build(name)
    frozen, active = set_phase_trainable(model, "late")
    late_ids = {id(p) for p in active.parameters()}
    early = [p for p in model.backbone.parameters() if id(p) not in late_ids]
    optimizer = build_optimizer(OPTIMIZER_CFG, model, 1e-4)
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert optimized == late_ids | {id(p) for p in model.head.parameters()}
    late_bn = bn_layers(active)
    early_bn = [m for m in bn_layers(model.backbone) if all(m is not x for x in late_bn)]
    early_stats, late_stats = bn_state(early_bn), bn_state(late_bn)
    early_before, late_before = snapshot(early), snapshot(active.parameters())
    head_before = snapshot(model.head.parameters())
    modes = {"early": [], "late": []}
    handles = [m.register_forward_pre_hook(lambda mod, _: modes["early"].append(mod.training)) for m in early_bn]
    handles += [m.register_forward_pre_hook(lambda mod, _: modes["late"].append(mod.training)) for m in late_bn]
    run_epoch(model, batches(), nn.CrossEntropyLoss(), CPU, optimizer, frozen, active)
    for handle in handles:
        handle.remove()
    assert modes["early"] and not any(modes["early"])
    assert modes["late"] and all(modes["late"])
    assert all_equal(bn_state(early_bn), early_stats)
    assert not all_equal(bn_state(late_bn), late_stats)
    assert all_equal(snapshot(early), early_before)
    assert all(p.grad is None for p in early)
    assert not all_equal(snapshot(active.parameters()), late_before)
    assert not all_equal(snapshot(model.head.parameters()), head_before)


def test_late_finetuning_run_keeps_early_layers_fixed(tmp_path, monkeypatch):
    monkeypatch.setattr("fruitcls.train.late_blocks", lambda model: model.backbone[1:2])
    cfg = two_phase_cfg(tmp_path, finetune="late")
    set_seed(cfg["seed"])
    initial = tiny_transfer(3)
    run_dir, metrics = train(cfg)
    history = pd.read_csv(run_dir / "history.csv")
    assert history.phase.tolist() == ["frozen"] * 2 + ["late"] * 4
    head_params = sum(p.numel() for p in initial.head.parameters())
    late_params = sum(p.numel() for p in initial.backbone[1].parameters())
    assert metrics["finetune"] == "late"
    assert metrics["n_trainable_params_frozen"] == head_params
    assert metrics["n_trainable_params"] == head_params + late_params
    saved = torch.load(run_dir / "best.pt")["model_state"]
    assert torch.equal(saved["backbone.0.weight"], initial.backbone[0].weight)
    assert torch.equal(saved["backbone.0.bias"], initial.backbone[0].bias)
    row = pd.read_csv(tmp_path / "experiment_log.csv").iloc[0]
    assert row.scheduler == "frozen2@0.05+late+cosine"


@pytest.mark.parametrize("overrides", [dict(finetune="partial"), dict(finetune="late", frozen_epochs=0)])
def test_invalid_finetune_settings_are_rejected_before_the_run_starts(tmp_path, overrides):
    with pytest.raises(ValueError, match="finetune"):
        train(two_phase_cfg(tmp_path, **overrides))
    assert not (tmp_path / "runs" / "tl").exists()


def test_full_finetuning_stays_the_default():
    cfg = load_config(overrides=dict(name="x", model=dict(builder="m:f")))
    assert cfg["train"]["finetune"] == "full"
