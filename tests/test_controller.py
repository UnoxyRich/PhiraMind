import math

import numpy as np

from phiramind.android import Phase
from phiramind.controller import Controller
from phiramind.play import hud_visible
from phiramind.spec import DRAG, FLICK, HOLD, SUSTAIN, TAP
from phiramind.vision import Intent, decode


def obs(x, kind=TAP, y=0.75, eta=0.03):
    return Intent(x, y, kind, eta, 0.4, x, y, 0, 0.95, 0.88, 0.99)


def test_chord_does_not_retrigger():
    c = Controller()
    chord = [obs(0.23), obs(0.73)]
    first = c.update(0, chord)
    assert {e.finger for e in first} == {0, 1}
    for i in range(1, 10):
        assert all(e.phase != Phase.DOWN for e in c.update(i / 60, chord))
    assert c.active == {}


def test_continuing_hold_tracks_motion_then_releases():
    c = Controller()
    (down,) = c.update(0, [obs(0.2, HOLD)])
    for i in range(1, 40):
        events = c.update(i / 60, [obs(0.2 + i * 0.006, SUSTAIN)])
        assert all(e.phase == Phase.MOVE and e.finger == down.finger for e in events)
    assert c.active[down.finger].x > 0.42
    for i in range(40, 54):
        c.update(i / 60, [])
    assert not c.active


def test_flick_has_two_moves_and_stays_in_bounds():
    c = Controller()
    events = c.update(0, [obs(0.2, FLICK, y=0.05)])
    for i in range(1, 10):
        events += c.update(i / 60, [])
    assert events[-1].phase == Phase.UP
    moves = [e for e in events if e.phase == Phase.MOVE]
    assert len(moves) >= 2
    assert all(0 < e.x < 1 and 0 < e.y < 1 for e in events)
    assert moves[-1].y - moves[0].y > 0.08


def test_drag_reuses_one_finger_and_disconnect_is_safe():
    c = Controller()
    c.update(0, [obs(0.25, DRAG)])
    c.update(0.09, [obs(0.36, DRAG)])
    moves = c.update(0.11, [])
    assert len(moves) == 1 and moves[0].phase == Phase.MOVE
    assert 0.25 < moves[0].x < 0.36
    result = c.update(1.0, [])
    assert result[0].phase == Phase.UP
    assert c.reset() == []


def test_decode_and_hud_gate():
    scores = np.full((15, 36, 64), -12.0, dtype=np.float32)
    scores[:, 8, 4] = 0
    scores[0, 8, 4] = 8
    scores[3, 8, 4] = 6
    scores[8, 8, 4] = 0.25
    (item,) = decode(scores)
    assert item.kind == FLICK and math.isclose(item.eta, 0.05)
    blank = np.zeros((540, 960, 3), dtype=np.uint8)
    assert not hud_visible(blank)
    blank[19:42, 18:25] = 255
    blank[19:42, 32:40] = 255
    assert not hud_visible(blank)
    blank[20:30, 811:935] = 255
    assert hud_visible(blank)


def test_results_avatar_is_not_the_pause_icon():
    # The result page can have a bright portrait and text on a light stage.
    image = np.full((540, 960, 3), 148, dtype=np.uint8)
    image[19:42, 18:25] = 235
    image[19:42, 32:40] = 217
    image[19:42, 26:31] = 196
    image[25:40, 820:950] = 201
    assert not hud_visible(image)
