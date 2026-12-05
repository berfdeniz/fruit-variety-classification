"""Unit tests for the EDA helpers on synthetic data with a known rotation period."""

import numpy as np
import pytest

from fruitcls.eda import analyse_video, corr_dist, pairwise_rmse, rise_lag


def synthetic_video(period, n_frames, dim=3 * 32 * 32, seed=0):
    """Frames on a smooth closed loop: frame i and frame i + period are identical."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, dim)).astype(np.float32)
    t = 2 * np.pi * np.arange(n_frames) / period
    X = 0.5 + 0.1 * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b)
    return np.arange(n_frames), X.astype(np.float32)


def test_pairwise_rmse_matches_direct():
    rng = np.random.default_rng(1)
    A, B = rng.random((5, 12)), rng.random((4, 12))
    direct = np.sqrt(((A[:, None] - B[None]) ** 2).mean(-1))
    assert np.allclose(pairwise_rmse(A, B), direct, atol=1e-6)


def test_corr_dist_is_brightness_invariant():
    rng = np.random.default_rng(2)
    g = rng.random((1, 50))
    d = corr_dist(np.vstack([g, 0.5 * g + 0.2]))
    assert d[0, 1] == pytest.approx(0, abs=1e-6)


def test_rise_lag():
    curve = np.array([np.nan, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert rise_lag(curve, 0.5) == 4
    assert rise_lag(curve, 0.4) == 3


@pytest.mark.parametrize("period,n_frames", [(300, 328), (310, 328)])
def test_period_detected_when_video_exceeds_one_turn(period, n_frames):
    idx, X = synthetic_video(period, n_frames)
    stats, *_ = analyse_video(idx, X)
    assert stats["period"] == period
    assert stats["repeated_frames"] == n_frames - period


def test_no_period_when_video_shorter_than_one_turn():
    idx, X = synthetic_video(period=500, n_frames=300)
    stats, *_ = analyse_video(idx, X)
    assert stats["period"] is None


def test_buffer_grows_with_period():
    short = analyse_video(*synthetic_video(200, 230))[0]["B50"]
    long = analyse_video(*synthetic_video(320, 340))[0]["B50"]
    assert long > short
