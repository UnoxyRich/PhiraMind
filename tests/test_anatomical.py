"""Exercise physical limits through the real controller, including the socket boundary."""

from dataclasses import replace

import numpy as np
import pytest

from phiramind.android import Phase
from phiramind.body import RADII
from phiramind.controller import Controller
from phiramind.play import FIXED, LEARNED
from phiramind.spec import DRAG, FLICK, HOLD, TAP
from phiramind.vision import Intent


def cue(x, y, eta, kind=TAP):
    return Intent(x, y, kind, eta, 0.23, x, y, 0, 0.93, 0.97, 0.99)


@pytest.mark.parametrize("count", [2, 4, 6, 8])
def test_reachable_chords_use_the_live_pose_and_finish_with_the_glass_clear(count):
    assert FIXED.anatomical and LEARNED.anatomical
    c = Controller(replace(FIXED, fingers=count))
    body = c.hands.body
    pressed = {}
    for i in range(40):
        now = i / 60
        projected = [
            cue(0.5 + side * (13 + rank * 24) / 210, 0.70, 0.31 - now)
            for rank in range(count // 2)
            for side in (-1, 1)
        ]
        events = c.update(now, projected if i < 19 else [])
        assert body.check() > 0.0899
        for e in events:
            assert body.tip(e.finger) == (e.x, e.y)
            if e.phase == Phase.DOWN:
                assert e.finger not in pressed and now >= 0.083
                pressed[e.finger] = now, e.x, e.y
            else:
                started, x, y = pressed[e.finger]
                assert e.phase == Phase.UP and now - started >= 0.034
                assert (x, y) == (e.x, e.y)
        for f, contact in c.active.items():
            assert body.tip(f) == (contact.x, contact.y)
            assert body.pads[f, 2] == pytest.approx(RADII[f // 2])
    assert len(pressed) == count and len({p[0] for p in pressed.values()}) == 1
    assert not c.active
    assert np.all(body.pads[:, 2] > np.repeat(RADII, 2) + 3)


@pytest.mark.parametrize("kind", [HOLD, FLICK, DRAG])
def test_swipe_follows_the_actual_finger_and_reset_lifts_in_place(kind):
    c = Controller(replace(FIXED, fingers=2))
    body = c.hands.body
    pressed = False
    moved = 0
    for i in range(24):
        now = i / 60
        for e in c.update(now, [cue(0.39, 0.66, 0.31 - now, kind)]):
            assert (e.x, e.y) == body.tip(e.finger)
            if e.phase == Phase.DOWN:
                pressed = True
            elif e.phase == Phase.MOVE:
                moved += 1
        if i == 17:
            break
    assert pressed and c.active
    if kind == FLICK:
        assert moved >= 2
    before = body.snapshot()
    events = c.reset(0.3)
    assert body.snapshot() == before
    assert all(e.phase == Phase.UP and (e.x, e.y) == body.tip(e.finger) for e in events)
    assert c.update(0.31, [cue(0.39, 0.66, 0, kind)]) == []
    assert not c.active


def test_no_instant_reaction_and_no_extra_fingers_for_a_stack():
    c = Controller(FIXED)
    surprise = cue(0.82, 0.18, 0.001)
    assert c.update(0.0, [surprise]) == []
    assert c.update(0.02, []) == []
    assert not c.active
    seen = []
    for i in range(30):
        now = i / 60 + 0.1
        events = c.update(now, [cue(0.5, 0.7, 0.4 - now)] * 8 if i < 19 else [])
        seen.extend(e for e in events if e.phase == Phase.DOWN)
        assert c.hands.body.check() > 0
    assert len(seen) == 1
    with pytest.raises(ValueError, match="eight"):
        Controller(replace(FIXED, fingers=9))
