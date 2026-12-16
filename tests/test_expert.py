from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from phiramind.android import Phase
from phiramind.body import CYCLE, RADII, travel_time
from phiramind.controller import Controller
from phiramind.expert import METADATA, LaneController, controller_for
from phiramind.play import DEFAULT_MODEL, FIXED
from phiramind.spec import DRAG, FLICK, HOLD, TAP
from phiramind.vision import Intent, Perception
from scripts.hard_evidence import MODEL, check_frozen
from scripts.prepare_experience import prepare_windows


def cue(x, y, eta, kind=TAP, angle=0):
    return Intent(x, y, kind, eta, 0.24, x, y, angle, 0.93, 0.97, 0.99)


def test_archived_and_hard_checkpoint_select_distinct_policies():
    frozen = check_frozen()
    assert type(controller_for(Perception(DEFAULT_MODEL), FIXED)) is Controller
    vision = Perception(MODEL)
    assert isinstance(vision.predict(np.zeros((144, 256, 9), dtype=np.uint8)), list)
    policy = controller_for(vision, type(FIXED)(**frozen["settings"]))
    assert isinstance(policy, LaneController)
    assert policy.cfg.anatomical and policy.cfg.fingers == 8 and policy.cfg.width_mm == 210
    with pytest.raises(ValueError, match="linked hands"):
        controller_for(vision, replace(FIXED, anatomical=False))
    unknown = SimpleNamespace(custom_metadata_map={METADATA: "unknown"})
    with pytest.raises(ValueError, match="Unknown"):
        controller_for(SimpleNamespace(session=SimpleNamespace(get_modelmeta=lambda: unknown)), FIXED)


@pytest.mark.parametrize("kind", [TAP, HOLD, FLICK, DRAG])
def test_dual_lane_strikes_keep_actual_pad_and_joint_rates(kind):
    policy = LaneController(FIXED)
    body = policy.hands.body
    previous = body.motion_state()
    downs = {}
    for i in range(49):
        now = i / 60
        obs = [cue(0.2, 0.16, 0.31 - now, kind), cue(0.80, 0.87, 0.31 - now, kind)] if i < 19 else []
        events = policy.update(now, obs)
        assert body.check() > 0.0899
        pose = body.motion_state()
        assert travel_time(previous, pose) <= 1 / 60 + 1e-6
        previous = pose
        for event in events:
            f = event.finger
            assert body.tip(f) == (event.x, event.y)
            assert body.pads[f, 2] == pytest.approx(RADII[f // 2])
            if event.phase == Phase.DOWN:
                assert now >= 0.083
                assert min(abs(event.x - 0.20), abs(event.x - 0.80)) <= 0.082
                downs[f] = now
            elif event.phase == Phase.UP:
                assert now - downs[f] >= 0.034
    assert len(downs) == 2
    assert not policy.active


def test_alternating_burst_does_not_bypass_recovery():
    player = LaneController(FIXED)
    started, ended = {}, {}
    downs = 0
    for i in range(150):
        t = i / 60
        notes = [
            cue(0.5, 0.69, when - t) for when in np.arange(0.4, 1.65, 0.086) if -0.03 < when - t < 0.295
        ]
        for event in player.update(t, notes):
            f = event.finger
            if event.phase == Phase.DOWN:
                assert t - started.get(f, -1) >= CYCLE[f // 2]
                assert t - ended.get(f, -1) >= 0.039
                started[f] = t
                downs += 1
            elif event.phase == Phase.UP:
                ended[f] = t
        assert player.hands.body.check() > 0.0899
    assert downs >= 3 and not player.active


def test_no_unprepared_contact_or_stale_hold_after_reset():
    player = LaneController(FIXED)
    assert not player.update(0, [cue(0.3, 0.5, 0.001)])
    assert not player.update(0.016, [])
    player.follow[2] = (0.2, 0.3)
    player.reset(0.02)
    assert not player.follow
    assert not player.hands.forecasts


def test_reserved_recordings_cannot_be_used_for_transfer(tmp_path):
    schedules = {26551: (tmp_path, {"split": "test"})}
    with pytest.raises(ValueError, match="training and validation"):
        prepare_windows(tmp_path, schedules, tmp_path, "test", 16, 1, 1)
    with pytest.raises(ValueError, match="outside"):
        prepare_windows(tmp_path, schedules, tmp_path, "train", 16, 1, 1)
    assert not (tmp_path / "train").exists()
