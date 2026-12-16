from types import SimpleNamespace

import pytest

from phiramind.hands import MAX_SPEED, Hands, inversion, separation, span
from phiramind.spec import TAP
from scripts.contact_log import encode, encode_air, encode_sent
from scripts.poses import from_archive, from_rehearsal, measure
from scripts.presses import packets


def test_forecast_pairs_measure_real_pixel_rounding_and_ignore_contact_only_pairs():
    rows = [
        dict(
            pts=0.0,
            events=[[0, 0, 0.21, 0.67], [0, 1, 0.87, 0.71]],
            hover=[[2, 0.72, 0.65]],
            sent_us=[13000, 13020],
        ),
        dict(pts=0.02, events=[], hover=[[2, 0.97, 0.65]]),
        dict(pts=0.04, events=[]),
        dict(pts=0.08, events=[], hover=[[2, 0.15, 0.75]]),
        dict(pts=0.1, events=[[1, 0, 0.21, 0.67], [1, 1, 0.87, 0.71]], sent_us=[113000, 113015]),
    ]
    sample = measure(from_rehearsal(rows), 210)
    stream = packets(encode(rows, 0), encode_sent(rows))
    assert sample == measure(from_archive(stream, encode_air(rows, 0)), 210)
    assert sample["steps"] == sample["fast_steps"] == sample["crossed"] == 1
    assert sample["overspan"] == sample["inverted"] == 2
    assert sample["same_hand_pairs"] == sample["opposite_hand_pairs"] == 3
    with pytest.raises(ValueError):
        measure([(1, {2: (0.8, 0.4)}, {2: (0.2, 0.6)})], 210)


@pytest.mark.parametrize("width", [148, 210, 252])
def test_hover_link_preserves_firm_anchor_during_reversing_forecasts(width):
    hands = Hands(4, width, anticipate=True, smooth_landings=True, linked_fingers=True)
    x, y = hands.homes[0]
    anchored = {0: SimpleNamespace(x=x, y=y, until=2)}
    dt = 1 / 60
    for i in range(70):
        before = [(t.x, t.y) for t in hands.tips]
        targets = [
            (0.10, 0.03 if i < 35 else 0.93, 0.12, TAP),
            (0.15, 0.81 if i < 35 else 0.25, 0.46, TAP),
        ]
        hands.prepare(i * dt, dt, targets, anchored, {})
        assert (hands.tips[0].x, hands.tips[0].y) == (x, y)
        for f, tip in enumerate(hands.tips):
            assert separation(*before[f], tip.x, tip.y, width) <= MAX_SPEED * dt
            for g, other in enumerate(hands.tips[:f]):
                same = f % 2 == g % 2
                assert inversion(f, tip.x, g, other.x, width) <= (10 if same else 14)
                if same:
                    assert separation(tip.x, tip.y, other.x, other.y, width) <= span(f, g)
