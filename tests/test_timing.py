import numpy as np
import pytest

from phiramind.controller import Controller, Track
from phiramind.episodes import read
from phiramind.rewards import commit_reward
from phiramind.spec import FLICK, TAP
from phiramind.timing import FEATURES, Timing, features
from phiramind.vision import Intent


def sample(t=0.055):
    return Intent(0.3, 0.7, TAP, t, 0.05, 0.3, 0.8, 0.0, 0.99, 0.92, 1.0)


def test_timing_features_only_require_live_track():
    tr = Track(sample(), 1.5)
    tr.see(sample(0.035), 1.52)
    assert tr.age == pytest.approx(0.02)
    assert tr.same_kind == 2
    assert tr.eta_rate == pytest.approx(-0.8)
    assert len(features(tr)) == FEATURES
    assert np.all(np.isfinite(features(tr)))


def test_commit_rewards_use_timing_type_and_distance():
    reference = [(2.042, TAP, 0.3, 0.8)]
    assert commit_reward(sample(), (0.3, 0.8), 2, reference) == pytest.approx(1)
    assert commit_reward(sample(), (0.3, 0.8), 1.8, reference) < 0
    assert commit_reward(sample(), (0.4, 0.8), 2, reference) < 0
    assert commit_reward(sample(), (0.3, 0.8), 2, [(2.042, FLICK, 0.3, 0.8)]) < 0


def test_learned_gate_can_wait_or_touch(tmp_path):
    p = tmp_path / "q.npz"
    for action in range(2):
        np.savez(
            p,
            w0=np.zeros((FEATURES, 2)),
            b0=np.zeros(2),
            w1=np.eye(2),
            b1=np.zeros(2),
            w2=np.eye(2),
            b2=np.eye(2)[action],
        )
        c = Controller(timing=Timing(p))
        assert len(c.update(1.0, [sample(0.135)])) == action
        assert not c.update(1.02, [sample(0.11)])


def test_episodes_keep_empty_frames(tmp_path):
    from dataclasses import astuple

    p = tmp_path / "episode.npz"
    np.savez(p, frames=np.array([3, 4, 6]), intents=np.array([[4, *astuple(sample())]]))
    assert list(read(p)) == [(3, []), (4, [sample()]), (6, [])]


def test_real_track_discount_uses_fractional_frame_time_and_stops_at_gaps():
    from phiramind import motion as m
    from phiramind.rewards import GAMMA, from_observations

    motion = np.zeros((1, 20), dtype="f")
    motion[0, [m.FRAME, m.KIND, m.HX, m.HY]] = [120, TAP, 0.3, 0.8]
    frames = [(117.5, [sample(0.04)]), (118.75, [sample(0.021)]), (125, [sample(-0.08)])]
    x, r, j, g = from_observations(motion, frames)
    assert x.shape == (3, FEATURES)
    assert j.tolist() == [1, -1, -1]
    assert g[0] == pytest.approx(GAMMA**1.25) and not g[1:].any()
    assert r[0] > r[1] > r[2]


def test_recorded_episodes_only_mix_with_the_same_model_and_partition(tmp_path):
    from scripts.observed_timing import combined, join, save

    group = (
        np.zeros((2, FEATURES), dtype="f"),
        np.array([0.1, 0.9]),
        np.array([1, -1]),
        np.array([0.96, 0]),
    )
    file = tmp_path / "base.npz"
    save(file, group, "train", "pulse", [1, 2, 3])
    (x, r, j, g), ids = combined(file, group, "train", "pulse", [2])
    assert len(x) == len(r) == len(g) == 4 and ids == [1, 2, 3]
    assert j.tolist() == [1, -1, 3, -1] and group[2].tolist() == [1, -1]
    for split, model, chosen in [("val", "pulse", [2]), ("train", "old", [2]), ("train", "pulse", [4])]:
        with pytest.raises(ValueError, match="partition"):
            combined(file, group, split, model, chosen)
    with pytest.raises(ValueError, match="trajectory"):
        join([(group[0], group[1], np.array([3, -1]), group[3])])
