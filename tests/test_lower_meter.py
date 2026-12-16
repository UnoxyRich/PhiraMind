import numpy as np
import pytest

from phiramind.lower_meter import LowerMotionGate, lower_playhead


def frame(stop, *, score=True):
    pixels = np.full((540, 960, 3), 18, np.uint8)
    pixels[-3:, 75:stop] = 194
    if score:
        for i in range(7):
            pixels[8:20, 790 + 12 * i : 794 + 12 * i] = (0, 220, 241)
    return pixels


def test_moving_lower_progress_needs_score_and_time():
    assert lower_playhead(frame(133)) == (75, 133)
    assert lower_playhead(frame(133, score=False)) is None
    gate = LowerMotionGate()
    for i in range(36):
        assert not gate.update(frame(150), i / 20)
    for i in range(30):
        visible = gate.update(frame(151 + i // 4), 1.8 + i / 20)
    assert visible and not gate.active and gate.inset == 75
    gate.confirm()
    assert gate.active


def test_rapid_jump_and_blank_are_not_gameplay():
    gate = LowerMotionGate()
    for i in range(24):
        assert not gate.update(frame(100 + 20 * i), i / 50)
    assert not gate.update(np.zeros((540, 960, 3), np.uint8), 1)
    with pytest.raises(ValueError):
        gate.confirm()
