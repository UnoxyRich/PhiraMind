import math
from dataclasses import astuple
from types import SimpleNamespace

import pytest

from phiramind.android import Phase
from phiramind.controller import Controller, Tuning
from phiramind.hands import (
    PAD,
    TABLET_MM,
    flight_time,
    label,
    limit_move,
    posture,
    separation,
    switch_excess,
)
from phiramind.spec import DRAG, FLICK, HOLD, SUSTAIN, TAP
from phiramind.vision import Intent
from scripts.hand_audit import Audit
from scripts.rehearse import simulate


def obs(x, kind=TAP, eta=0.025, y=0.74):
    return Intent(x, y, kind, eta, 0.4, x, y, 0, 0.96, 0.93, 0.99)


def trace(notes, width=TABLET_MM, fingers=8):
    """Ideal visual estimates becoming available a quarter-second before landing."""
    c = Controller(Tuning(hands=True, width_mm=width, fingers=fingers))
    for frame in range(round(60 * (1 + max(t + hold for t, _, _, hold in notes)))):
        now = frame / 60
        signals = []
        for t, x, k, length in notes:
            if 0 < t - now < 0.24:
                signals.append(obs(x, k, t - now))
            elif k == HOLD and 0 <= now - t <= length:
                signals.append(obs(x, SUSTAIN, 0))
        events = c.update(now, signals)
        yield dict(pts=now, gestures=c.debug.copy(), events=[astuple(e) for e in events])


def downs(rows):
    return [(r["pts"], f, x, y) for r in rows for p, f, x, y in r["events"] if p == Phase.DOWN]


def test_flight_budget_recovers_then_limits_acceleration_and_peak_speed():
    assert flight_time(0) == 0.038
    assert 0.07 < flight_time(20) < 0.09
    assert flight_time(180) >= 1.875 * 180 / 1150
    assert label(0) == "L1" and label(1) == "R1" and label(7) == "R4"
    for bad in (0, 99, 365, float("nan")):
        with pytest.raises(ValueError, match="width"):
            Controller(Tuning(hands=True, width_mm=bad))


@pytest.mark.parametrize("width", [148, 210, 252])
def test_home_cues_and_simultaneous_chord_respect_hand_order(width):
    notes = [(0.5, x, TAP, 0) for x in (0.17, 0.39, 0.61, 0.83)]
    rows = list(trace(notes, width))
    press = downs(rows)
    assert len(press) == 4 and len({r[0] for r in press}) == 1
    assert [f % 2 for _, f, _, _ in sorted(press, key=lambda r: r[2])] == [0, 0, 1, 1]
    audit = Audit()
    audit.add(rows, width)
    result = audit.result()
    assert all(n == 0 for n in result["checks"].values())
    assert result["counts"]["contact_pairs"] == 6


def test_one_digit_cannot_teleport_across_the_display_even_on_its_first_cue():
    c = Controller(Tuning(fingers=1, hands=True))
    assert not c.update(0, [obs(0.88)])
    assert c.hands.hovering(0, c.active)
    for i in range(1, 13):
        events = c.update(i / 60, [obs(0.88)])
        if events:
            assert i >= 4
            break
    assert c.active[0].x > 0.82
    c.reset(0.22)
    assert not c.update(0.23, [obs(0.25)])
    assert not c.update(0.27, [obs(0.25)])
    c.reset()
    assert not c.lifted and not c.hands.hits


def test_rapid_repeats_roll_between_two_fingers_and_sparse_accents_rest_longer():
    notes = [(0.5 + 0.125 * i, 0.48, TAP, 0) for i in range(16)]
    rows = list(trace(notes))
    press = downs(rows)
    assert len(press) == 16
    assert sum(a[1] != b[1] for a, b in zip(press, press[1:], strict=False)) >= 14
    audit = Audit()
    audit.add(rows)
    assert audit.result()["tap_ms"]["median"] < audit.taps[0]
    assert audit.counts["quick_repeats"] == 15
    assert not any(audit.result()["checks"].values())


def test_anchored_hold_covers_a_drag_and_leaves_another_finger_free_to_flick():
    notes = [(0.4, 0.22, HOLD, 1.3), (0.67, 0.22, DRAG, 0), (0.8, 0.4, TAP, 0), (1.1, 0.75, FLICK, 0)]
    rows = list(trace(notes))
    presses = downs(rows)
    assert len(presses) == 3
    assert presses[0][1] % 2 == 0 and presses[-1][1] % 2 == 1
    assert presses[1][1] != presses[0][1]
    audit = Audit()
    audit.add(rows)
    assert audit.counts["flicks_during_hold"] == 1
    assert audit.counts["drags_under_holds"] == 1
    assert not any(audit.result()["checks"].values())


def test_long_slide_changes_hands_when_the_original_hand_has_another_cue():
    notes = [(0.5 + 0.1 * i, x, DRAG, 0) for i, x in enumerate([0.75, 0.66, 0.57, 0.47, 0.38, 0.30])]
    rows = list(trace(notes + [(0.91, 0.81, TAP, 0)]))
    drags = [(g[1], g[2]) for r in rows for g in r["gestures"] if g[0] == DRAG]
    assert len(drags) == 6
    assert drags[0][0] == drags[1][0] and drags[0][0] % 2 == 1
    assert drags[-1][0] % 2 == 0
    assert any(abs(x - 0.81) < 0.05 for _, _, x, _ in downs(rows))
    audit = Audit()
    audit.add(rows)
    assert not any(audit.result()["checks"].values())


def test_a_continuous_sweep_cannot_go_through_another_fingertip():
    stuck = SimpleNamespace(x=0.49, y=0.75)
    x, y = limit_move(0, 0.4, 0.75, 0.8, 0.75, {1: stuck}, TABLET_MM)
    assert x < stuck.x and separation(x, y, stuck.x, stuck.y) >= PAD - 1e-6
    assert math.isinf(posture(0, 0.4, 0.72, 2, 0.7, 0.72, TABLET_MM))
    assert math.isinf(posture(1, 0.4, 0.72, 0, 0.65, 0.72, TABLET_MM))
    assert switch_excess(2, 0.05, 0.72, 0, 0.47, 0.72, 0.016, TABLET_MM) > 0
    assert switch_excess(2, 0.05, 0.72, 0, 0.47, 0.72, 0.2, TABLET_MM) == 0


def test_audit_identifies_impossible_swaps_and_short_air_travel():
    a = Audit()
    a.add(
        [
            dict(pts=0, events=[[0, 0, 0.22, 0.5], [0, 2, 0.21, 0.5]]),
            dict(pts=0.05, events=[[1, 0, 0.22, 0.5], [1, 2, 0.21, 0.5]]),
            dict(pts=0.06, events=[[0, 0, 0.69, 0.5], [0, 1, 0.27, 0.5]]),
            dict(pts=0.12, events=[[1, 0, 0.69, 0.5], [1, 1, 0.27, 0.5]]),
        ]
    )
    assert a.counts["crowded_pairs"] == 1
    assert a.counts["crossed_pairs"] == 1
    assert a.counts["short_flights"] == 1
    assert a.counts["unreachable_hand_switches"] >= 1
    with pytest.raises(ValueError, match="lifts"):
        Audit().add([dict(pts=0, events=[[0, 0, 0.22, 0.5]])])


def test_rehearsal_reports_an_exact_mismatch_and_releases_a_different_last_stroke():
    rows = [dict(pts=1, seq=1, intents=[astuple(obs(0.38))], events=[])]
    with pytest.raises(ValueError, match="differs"):
        list(simulate(Controller(Tuning(hands=True)), rows, exact=True))
    result = list(simulate(Controller(Tuning(hands=True)), rows))
    assert result[-1]["cleanup"] and result[-1]["events"][0][0] == Phase.UP
