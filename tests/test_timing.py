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
