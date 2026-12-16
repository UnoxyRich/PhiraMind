import math
from dataclasses import astuple, replace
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


def trace(notes, width=TABLET_MM, fingers=8, anticipate=False):
    """Ideal visual estimates becoming available a quarter-second before landing."""
    c = Controller(Tuning(hands=True, width_mm=width, fingers=fingers, anticipate=anticipate))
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


def test_rehearsal_clears_hover_on_the_same_frame_as_live_release():
    c = Controller(Tuning(hands=True, anticipate=True, smooth_landings=True, linked_fingers=True))
    rows = [
        dict(pts=10.0, seq=1, intents=[astuple(obs(0.42, eta=0.14))]),
        dict(pts=10.018, seq=2, cleanup=True),
    ]
    forecast, release = simulate(c, rows)
    assert forecast["hover"] and release["cleanup"] and not release["hover"]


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


def test_a_late_target_change_must_fit_the_final_approach_and_pad():
    from phiramind.controller import constrain
    from phiramind.hands import MAX_ACCEL, MAX_SPEED, PIXEL_MARGIN, Hands

    hand = Hands(1, 210, True, True)
    now = 3.0
    tip = hand.tips[0]
    for dt in (0.0001, 0.007, 0.016, 0.022, 0.031):
        tip.pin(0.5, 0.52)
        tip.vx = 620
        hand.prepare(now, dt, [], {}, {})
        for x, y in ((0.25, 0.43), (0.8, 0.52), (0.71, 0.89), (0.49, 0.7)):
            proposed = hand.landing(0, x, y, constrain)
            if dt < 0.0005:
                assert proposed is None
                continue
            assert proposed is not None
            u, v = proposed
            assert separation(0.5, 0.52, u, v) <= MAX_SPEED * dt - PIXEL_MARGIN + 1e-6
            assert separation(0.5 + 620 * dt / 210, 0.52, u, v) <= MAX_ACCEL * dt**2 + PAD / 2 + 1e-6


def test_burst_with_irregular_frames_limits_the_last_step_and_releases_every_finger():
    from scripts.rehearse import approaches

    c = Controller(Tuning(hands=True, anticipate=True, smooth_landings=True))
    rows = []
    t = 0.0
    while t < 4.2:
        signals = []
        for j in range(32):
            eta = 0.34 + j * 0.105 - t
            if -0.05 < eta < 0.26:
                target = (0.24, 0.75, 0.30, 0.49, 0.82, 0.39, 0.52, 0.28)[j % 8]
                if eta < 0.065:
                    target += 0.067 * (-1) ** j
                signals.append(obs(target, eta=eta))
        events = c.update(t, signals)
        rows.append(dict(pts=t, events=[astuple(e) for e in events], hover=c.hands.hovering(t, c.active)))
        t += (0.017, 0.011, 0.019, 0.007, 0.027)[len(rows) % 5]
    check = approaches(rows, 210)
    assert check["with_prior_plan"] >= 24
    assert check["above_speed_limit"] == 0
    assert not c.active
    c.reset()
    assert c.hands.smooth_landings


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


def test_outer_holds_leave_both_index_fingers_free_for_a_chord():
    rows = list(
        trace(
            [
                (0.5, 0.15, HOLD, 0.5),
                (0.58, 0.405, TAP, 0),
                (0.58, 0.56, TAP, 0),
                (0.5, 0.8, HOLD, 0.5),
            ],
            anticipate=True,
        )
    )
    anchors = downs(rows)
    assert [f for _, f, _, _ in anchors] == [4, 5, 0, 1]
    assert anchors[2][0] == anchors[3][0]
    audit = Audit()
    audit.add(rows)
    assert not any(audit.result()["checks"].values())


def test_aim_ahead_of_the_note_and_wait_through_a_false_ready_frame():
    controller = Controller(Tuning(hands=True, anticipate=True))
    high = replace(obs(0.38, FLICK, 0.02, 0.3), landing_y=0.74)
    assert not controller.update(0.1, [high])
    assert controller.hands.tips[0].ty == pytest.approx(0.74)
    assert not controller.update(0.12, [replace(high, y=0.4)])
    strike = controller.update(0.14, [replace(high, y=0.635)])
    assert len(strike) == 1
    assert strike[0].phase == Phase.DOWN and strike[0].y > 0.7
    controller.reset()
    assert controller.hands.anticipate
    assert not controller.hands.cues


def test_only_a_finished_slide_yields_early_to_a_nearby_strike():
    def release(upcoming):
        c = Controller(Tuning(hands=True, anticipate=True))
        press = c.update(0, [obs(0.38, DRAG)])
        assert press and press[0].phase == Phase.DOWN
        for frame in range(1, 12):
            events = c.update(frame / 60, [obs(0.28 if k == DRAG else 0.49, k, 0.12) for k in upcoming])
            if any(t.phase == Phase.UP and t.finger == press[0].finger for t in events):
                return frame
        raise AssertionError("Drag did not end")

    assert release([TAP]) == 6
    assert release([]) == 10
    assert release([TAP, DRAG]) == 10


def test_separate_the_next_tap_in_a_roll_only_with_position_and_timing_evidence():
    def count(x, eta):
        c = Controller(Tuning(hands=True, anticipate=True))
        assert c.update(0.1, [obs(0.38)])
        c.update(0.116, [obs(x, eta=eta)])
        return len(c.tracks)

    assert count(0.437, 0.10) == 2
    assert count(0.38, 0.10) == 1
    assert count(0.437, 0.025) == 1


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


@pytest.mark.parametrize("name", ["gestures", "hold_flicks", "hover"])
def test_exact_rehearsal_checks_plans_even_without_a_press(name):
    empty = dict(pts=0.3, seq=1, intents=[], events=[])
    assert list(simulate(Controller(Tuning(hands=True)), [empty], exact=True))
    with pytest.raises(ValueError, match=name):
        list(simulate(Controller(Tuning(hands=True)), [{**empty, name: [0]}], exact=True))


def test_opposite_approaches_share_timing_only_with_independent_agreement():
    def played(staggered=False, same_direction=False):
        c = Controller(Tuning(hands=True, anticipate=True))
        for i in range(9):
            eta = 0.04 + (8 - i) / 60
            k = 0.74 * (16 / 9) * eta
            a = replace(obs(0.36, eta=eta, y=0.52 - k), landing_y=0.52, ready=0.95 if i == 8 else 0.05)
            b = replace(
                obs(
                    0.64,
                    eta=eta + (0.088 if staggered or i >= 6 else 0.008),
                    y=0.52 + (-k if same_direction else k),
                ),
                landing_y=0.52,
                angle=0 if same_direction else math.pi,
                ready=0.1,
            )
            c.update(i / 60, [a, b])
        return sorted(c.active)

    assert played() == [0, 1]
    assert played(staggered=True) == [0]
    assert played(same_direction=True) == [0]


def test_opposed_flicks_need_independent_motion_and_temporal_evidence():
    def chord(*, staggered=False, other_kind=FLICK, enabled=True):
        c = Controller(Tuning(hands=True, anticipate=True, smooth_landings=enabled))
        events = []
        for frame in range(10):
            remaining = 0.065 + (9 - frame) / 60
            height = 0.6 * (16 / 9) * remaining
            a = replace(obs(0.38, FLICK, y=0.49 - height, eta=remaining), landing_y=0.49, ready=0.10)
            extra = 0.057 if staggered or frame == 9 else 0.015
            b = replace(
                obs(0.62, other_kind, y=0.49 + height, eta=remaining + extra),
                landing_y=0.49,
                ready=0.1,
                angle=math.pi,
            )
            events.extend(c.update(frame / 60, [a, b]))
        return [e for e in events if e.phase == Phase.DOWN]

    assert len(chord()) == 2
    assert len(chord(staggered=True)) == 1
    assert len(chord(other_kind=TAP)) == 1
    assert len(chord(enabled=False)) == 1


def test_corrected_partner_eta_does_not_start_a_second_flick():
    from phiramind.controller import Track

    observation = obs(0.34, FLICK, y=0.6, eta=0.224)
    original = Track(observation, 1.0, vy=-1.2, fired=True, paired=True)
    close = replace(observation, y=0.58, eta=0.042)
    assert original.cost(close, 1.016) < 0.01
    assert original.cost(replace(close, x=0.48), 1.016) >= 1
    assert original.cost(replace(close, angle=math.pi), 1.016) >= 1
    assert replace(original, paired=False).cost(close, 1.016) >= 1
