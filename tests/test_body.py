"""Safety invariants of the articulated tabletop controller and its shared decoder."""

import itertools

import numpy as np
import pytest

from phiramind.body import AIM, PLANT, RADII, RELEASE, Body


def chord(body, frames=20):
    for f in range(8):
        body.goals[f] = (AIM, (1 if f % 2 else -1) * (12 + 24 * (f // 2)), -28, 0.12, 1)
    for _ in range(frames):
        body.step(1 / 60)
        body.goals[:, 3] -= 1 / 60
        assert body.check() >= 0.089


def test_eight_contacts_lock_without_teleporting_and_release_before_repeating():
    hand = Body(210)
    assert not hand.press(0, commit=True)
    chord(hand)
    for f in range(8):
        before = hand.pads.copy()
        assert hand.press(f) and hand.press(f, commit=True)
        assert np.array_equal(hand.pads[:, :2], before[:, :2])
        assert hand.pads[f, 2] == RADII[f // 2]
        hand.goals[f, 0] = PLANT
    pins = hand.pads.copy()
    hand.step(0.018)
    assert np.allclose(hand.pads, pins, atol=1e-10)
    assert hand.check() > 0.1
    hand.goals[4, 0] = RELEASE
    hand.step(0.015)
    hand.goals[4, 0] = AIM
    hand.step(0.015)
    assert not hand.press(4)


@pytest.mark.parametrize("width", [110, 148, 180, 210, 252, 360])
def test_competing_goals_preserve_clearance_lengths_speed_and_hinge_ranges(width):
    body = Body(width)
    assert body.check() > 0
    rng = np.random.default_rng(639)
    lengths = np.linalg.norm(np.diff(body.bones[:, 2:, :3].reshape(2, 5, 4, 3), axis=2), axis=3)
    for i in range(300):
        if i % 11 == 0:
            body.goals[:] = 0
            for f in rng.choice(8, size=5, replace=False):
                body.target(f, AIM, rng.uniform(0.08, 0.92), rng.uniform(0.18, 0.84), 0.1)
        dt = (1 / 60, 1 / 120, 0.004, 0.03, 0.011)[i % 5]
        prev = body.pads.copy()
        angles = body.angles.copy()
        old = body.palms.copy()
        body.step(dt)
        assert body.check() >= 0.08999
        assert np.all(np.linalg.norm(body.pads - prev, axis=1) <= 1075 * dt + 1e-6)
        assert np.all(np.linalg.norm(body.palms[:, :3] - old[:, :3], axis=1) <= 550 * dt + 1e-6)
        assert np.all(np.abs(body.angles - angles) <= np.array([11, 15, 18, 13]) * dt + 1e-6)
        assert np.all(np.abs(np.degrees(body.angles[:, 0])) <= 25.001)
        assert np.all(np.degrees(body.angles[:, 1:]) >= [-21.001, 5.999, 0])
        assert np.all(np.degrees(body.angles[:, 1:]) <= [73.001, 96.001, 61])
        loc = body.bones[:, 2:, :3].reshape(2, 5, 4, 3)
        assert np.allclose(lengths, np.linalg.norm(np.diff(loc, axis=2), axis=3), atol=1e-7)
        assert np.all(loc[:, :, 1:, 2] > 4.8)
        for a, b in itertools.combinations(body.pads, 2):
            assert np.linalg.norm(a - b) > 11.5
    body.goals[:] = 0
    for _ in range(70):
        body.step(0.016)
    assert body.check() > 0.2


def test_each_body_has_its_own_store_and_invalid_motion_fails_closed():
    a = Body(210)
    b = Body(210)
    origin = b.snapshot()
    chord(a, 5)
    assert b.snapshot() == origin and a.snapshot() != origin
    for dt in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            a.step(dt)
    a.goals[0, 2] = float("nan")
    with pytest.raises(ValueError):
        a.step(0.016)
