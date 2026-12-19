from dataclasses import replace
from pathlib import Path

import pytest

from phiramind.android import Phase
from phiramind.body import RADII
from phiramind.expert import LaneController
from phiramind.judgment import NORMAL_LIMIT_MM, JudgmentController, controller_for, normal_error
from phiramind.play import FIXED
from phiramind.spec import TAP
from phiramind.vision import Intent, Perception

MODEL = Path(__file__).resolve().parents[1] / "phiramind/models"


def test_judgment_metadata_preserves_archived_lane_policy():
    assert isinstance(controller_for(Perception(MODEL / "hard16.onnx"), FIXED), LaneController)
    assert type(controller_for(Perception(MODEL / "judgment.onnx"), FIXED)) is JudgmentController


@pytest.mark.parametrize("angle", [0.0, 0.43, -0.7])
def test_actual_pad_strikes_near_judgment_line(angle):
    player = JudgmentController(replace(FIXED, fingers=8))
    body = player.hands.body
    target = (0.62, 0.62)
    presses = []
    for i in range(48):
        now = i / 60
        cues = [Intent(*target, TAP, 0.36 - now, 0.0, *target, angle, 0.98, 0.99, 0.99)] if i < 29 else []
        for e in player.update(now, cues):
            assert body.tip(e.finger) == (e.x, e.y)
            if e.phase == Phase.DOWN:
                assert body.pads[e.finger, 2] == pytest.approx(RADII[e.finger // 2])
                assert normal_error(*target, e.x, e.y, angle, 210) <= NORMAL_LIMIT_MM
                presses.append(e)
        assert body.check() >= 0.0899
    assert len(presses) == 1


def test_no_press_on_clipped_offscreen_judgment_line():
    player = JudgmentController(FIXED)
    for i in range(35):
        now = i / 60
        obs = Intent(0.5, 0.05, TAP, 0.3 - now, 0, 0.5, 0.05, 0, 0.99, 0.99, 0.99)
        assert all(e.phase != Phase.DOWN for e in player.update(now, [obs]))


@pytest.mark.parametrize(("x", "finger"), [(0.23, 2), (0.77, 3), (0.4, 0), (0.6, 1), (0.20, 4), (0.80, 5)])
def test_inner_fingers_lead_until_outer_pads_have_a_shorter_reach(x, finger):
    player = JudgmentController(replace(FIXED, fingers=8))
    target = (x, 0.70)
    presses = []
    for i in range(40):
        now = i / 60
        note = Intent(*target, TAP, 0.36 - now, 0, *target, 0, 0.98, 0.99, 0.99)
        events = player.update(now, [note] if i < 24 else [])
        presses.extend(e.finger for e in events if e.phase == Phase.DOWN)
        assert player.hands.body.check() >= 0.0899
    assert presses == [finger]


def test_outer_fingers_can_still_reserve_a_chord():
    player = JudgmentController(replace(FIXED, fingers=8))
    targets = [(0.3, x, 0.7, TAP) for x in (0.43, 0.57, 0.31, 0.69, 0.19, 0.81)]
    booked = player.hands._reserve(0, targets, {}, {})
    assert len(booked) == 6
    assert set(range(4)) <= booked.keys()
