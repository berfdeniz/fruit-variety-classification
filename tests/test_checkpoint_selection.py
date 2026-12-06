import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from fruitcls.train import (F1_TIE_TOLERANCE, choose_loss, class_balanced_nll, is_better_checkpoint,
                             is_significant_improvement, load_config, train, update_selection)
from test_train_eval import make_cfg


def ckpt(epoch, f1, nll):
    return dict(epoch=epoch, val_macro_f1=f1, val_balanced_nll=nll)


def loss_metrics(f1, nll):
    return dict(best_val_macro_f1=f1, best_val_balanced_nll=nll)


def test_tolerance_is_the_agreed_value():
    assert F1_TIE_TOLERANCE == 0.001


def test_first_epoch_is_always_selected():
    assert is_better_checkpoint(ckpt(1, 0.2, 3.0), None)


def test_clearly_higher_macro_f1_wins_even_with_worse_nll():
    assert is_better_checkpoint(ckpt(5, 0.95, 0.9), ckpt(2, 0.90, 0.1))
    assert not is_better_checkpoint(ckpt(5, 0.90, 0.1), ckpt(2, 0.95, 0.9))


def test_equal_macro_f1_is_decided_by_lower_nll():
    assert is_better_checkpoint(ckpt(6, 1.0, 0.01), ckpt(3, 1.0, 0.03))
    assert not is_better_checkpoint(ckpt(6, 1.0, 0.03), ckpt(3, 1.0, 0.01))


def test_difference_below_tolerance_is_a_tie():
    assert is_better_checkpoint(ckpt(6, 0.9995, 0.01), ckpt(3, 1.0, 0.05))
    assert not is_better_checkpoint(ckpt(6, 1.0, 0.05), ckpt(3, 0.9995, 0.01))


def test_difference_at_or_above_tolerance_is_not_a_tie():
    assert not is_better_checkpoint(ckpt(6, 0.999, 0.001), ckpt(3, 1.0, 0.5))
    assert is_better_checkpoint(ckpt(6, 1.0, 0.5), ckpt(3, 0.999, 0.001))
    assert is_better_checkpoint(ckpt(6, 0.5012, 0.9), ckpt(3, 0.5, 0.1))


def test_equal_f1_and_equal_nll_keep_the_earlier_epoch():
    assert not is_better_checkpoint(ckpt(7, 1.0, 0.02), ckpt(3, 1.0, 0.02))
    assert is_better_checkpoint(ckpt(3, 1.0, 0.02), ckpt(7, 1.0, 0.02))


def test_nll_equality_ignores_float_rounding_noise():
    a = 0.1 + 0.2
    assert not is_better_checkpoint(ckpt(7, 1.0, 0.3), ckpt(3, 1.0, a))


def test_choose_loss_follows_the_same_rule_and_prefers_ce_on_full_tie():
    assert choose_loss(loss_metrics(0.97, 0.1), loss_metrics(0.99, 0.5)) == "weighted_ce"
    assert choose_loss(loss_metrics(1.0, 0.05), loss_metrics(0.9995, 0.01)) == "weighted_ce"
    assert choose_loss(loss_metrics(1.0, 0.01), loss_metrics(1.0, 0.05)) == "ce"
    assert choose_loss(loss_metrics(1.0, 0.02), loss_metrics(1.0, 0.02)) == "ce"


def test_class_balanced_nll_averages_classes_equally():
    targets = np.array([0, 0, 0, 1])
    logits = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, math.log(3.0)]])
    expected = (math.log(2.0) + -math.log(0.75)) / 2
    assert class_balanced_nll(targets, logits, 2) == pytest.approx(expected)
    plain_mean = (3 * math.log(2.0) - math.log(0.75)) / 4
    assert class_balanced_nll(targets, logits, 2) != pytest.approx(plain_mean)


def test_class_balanced_nll_is_independent_of_training_loss():
    targets = np.array([0, 1, 2])
    logits = torch.eye(3) * 4
    expected = -torch.log_softmax(logits.double(), 1).diagonal().mean().item()
    assert class_balanced_nll(targets, logits, 3) == pytest.approx(expected)


def test_history_and_metrics_record_balanced_nll_and_checkpoint_matches(tmp_path):
    run_dir, metrics = train(make_cfg(tmp_path))
    history = pd.read_csv(run_dir / "history.csv")
    assert "val_balanced_nll" in history.columns and history.val_balanced_nll.notna().all()
    saved = json.loads((run_dir / "metrics.json").read_text())
    for key in ("best_val_balanced_nll", "selection_rule", "f1_tie_tolerance"):
        assert key in saved
    checkpoint = torch.load(run_dir / "best.pt")
    assert checkpoint["epoch"] == metrics["best_epoch"]
    assert checkpoint["val_balanced_nll"] == pytest.approx(metrics["best_val_balanced_nll"])
    row = history[history.epoch == metrics["best_epoch"]].iloc[0]
    assert row.val_balanced_nll == pytest.approx(metrics["best_val_balanced_nll"])


def test_existing_run_results_are_never_overwritten(tmp_path):
    cfg = make_cfg(tmp_path, name="keep")
    run_dir, _ = train(cfg)
    before = {f: (run_dir / f).read_bytes() for f in ("metrics.json", "history.csv", "best.pt")}
    with pytest.raises(FileExistsError):
        train(make_cfg(tmp_path, name="keep"))
    assert before == {f: (run_dir / f).read_bytes() for f in before}


def replay(sequence, min_delta):
    best = reference = None
    steps = []
    for c in sequence:
        best, reference, new_best, reset = update_selection(c, best, reference, min_delta)
        steps.append((best["epoch"], new_best, reset))
    return steps


def test_default_nll_min_delta():
    cfg = load_config(overrides=dict(name="x", model=dict(builder="m:f")))
    assert cfg["train"]["nll_min_delta"] == 0.001


def test_tiny_nll_gains_update_checkpoint_but_not_patience():
    seq = [ckpt(1, 1.0, 0.0500), ckpt(2, 1.0, 0.0498), ckpt(3, 1.0, 0.0497), ckpt(4, 1.0, 0.0496)]
    steps = replay(seq, 0.001)
    assert [e for e, _, _ in steps] == [1, 2, 3, 4]
    assert [r for _, _, r in steps] == [True, False, False, False]


def test_cumulative_small_gains_eventually_reset_patience():
    seq = [ckpt(1, 1.0, 0.0500), ckpt(2, 1.0, 0.0496), ckpt(3, 1.0, 0.0492), ckpt(4, 1.0, 0.0489)]
    assert [r for _, _, r in replay(seq, 0.001)] == [True, False, False, True]


def test_nll_gain_at_min_delta_resets_patience():
    assert is_significant_improvement(ckpt(2, 1.0, 0.049), ckpt(1, 1.0, 0.050), 0.001)
    assert not is_significant_improvement(ckpt(2, 1.0, 0.0491), ckpt(1, 1.0, 0.050), 0.001)


def test_clear_f1_gain_resets_patience_regardless_of_nll():
    steps = replay([ckpt(1, 0.95, 0.10), ckpt(2, 0.97, 0.30)], 0.001)
    assert steps[1] == (2, True, True)


def test_f1_drop_beyond_tolerance_never_resets_even_with_much_lower_nll():
    steps = replay([ckpt(1, 1.0, 0.10), ckpt(2, 0.99, 0.001)], 0.001)
    assert steps[1] == (1, False, False)


def test_zero_min_delta_resets_on_every_new_checkpoint():
    seq = [ckpt(1, 1.0, 0.0500), ckpt(2, 1.0, 0.04999), ckpt(3, 1.0, 0.06), ckpt(4, 1.0, 0.04998)]
    assert all(new_best == reset for _, new_best, reset in replay(seq, 0.0))


def random_sequences(n_seq=300, length=25, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n_seq):
        f1 = np.clip(1.0 - np.abs(rng.normal(0, 0.002, length)) * rng.integers(0, 2, length), 0, 1)
        f1 = np.round(f1, 4)
        nll = np.abs(0.05 + np.cumsum(rng.normal(-0.0005, 0.0015, length)))
        yield [ckpt(e + 1, float(f), float(n)) for e, (f, n) in enumerate(zip(f1, nll))]


def test_min_delta_never_changes_which_checkpoint_is_selected():
    for seq in random_sequences():
        picks = {d: [e for e, _, _ in replay(seq, d)] for d in (0.0, 0.001, 0.01)}
        assert picks[0.0] == picks[0.001] == picks[0.01]


def test_patience_reset_implies_a_new_checkpoint_was_saved():
    for seq in random_sequences(seed=1):
        for _, new_best, reset in replay(seq, 0.001):
            assert new_best or not reset


def test_metrics_record_nll_min_delta(tmp_path):
    _, metrics = train(make_cfg(tmp_path, nll_min_delta=0.002))
    assert metrics["nll_min_delta"] == 0.002
