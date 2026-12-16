from types import SimpleNamespace

import pytest

from phiramind import dispatch
from phiramind.android import Phase, Touch
from phiramind.controller import Tuning
from phiramind.hands import flight_time, separation
from phiramind.screen import Viewport


@pytest.fixture
def clock(monkeypatch):
    t = SimpleNamespace(now=0, sent=[])

    def wait(seconds):
        t.now += max(1, round(1e6 * seconds))

    def transmit(event):
        t.sent.append((event, t.now))
        t.now += 15

    t.send = transmit
    monkeypatch.setattr(dispatch.time, "sleep", wait)
    monkeypatch.setattr(dispatch, "microseconds", lambda: t.now)
    return t


def test_burst_arrivals_do_not_generate_impossible_swipes_or_fast_reaches(clock):
    pc = dispatch.Dispatch(Viewport(960, 540), Tuning(hands=True))
    press = Touch(Phase.DOWN, 0, 0.25, 0.68)
    chord = Touch(Phase.DOWN, 1, 0.86, 0.67)
    slide = Touch(Phase.MOVE, 0, 0.35, 0.68)
    up = Touch(Phase.UP, 0, 0.35, 0.68)
    following = Touch(Phase.DOWN, 0, 0.70, 0.68)
    stamps = pc.send(clock, [press, chord, slide, up, following])
    assert stamps == [t for _, t in clock.sent]
    assert stamps[:2] == [0, 15]
    x, y = dispatch.field_position(press, pc.viewport)
    u, v = dispatch.field_position(slide, pc.viewport)
    assert stamps[2] >= 1e6 * separation(x, y, u, v) / pc.speed
    assert stamps[3] >= 34000
    distance = separation(u, v, *dispatch.field_position(following, pc.viewport))
    assert stamps[4] - stamps[3] >= 1e6 * flight_time(distance)
    assert pc.stats()["paced_events"] == 3
    before = clock.now
    pc.send(clock, [Touch(Phase.UP, 0, 0.70, 0.68), Touch(Phase.UP, 1, 0.86, 0.67)], cleanup=True)
    assert not pc.active and clock.now == before + 30


def test_real_width_and_hand_switch_waits_are_independent_of_dead_space(clock):
    view = Viewport(1200, 540)
    pc = dispatch.Dispatch(view, Tuning(hands=True))
    events = [
        view.contact(Touch(p, f, x, 0.6))
        for p, f, x in [(Phase.DOWN, 0, 0.14), (Phase.UP, 0, 0.14), (Phase.DOWN, 2, 0.75)]
    ]
    x, y = dispatch.field_position(events[0], view)
    assert x == pytest.approx(0.14, abs=0.001) and y == pytest.approx(0.6, abs=0.001)
    stamps = pc.send(clock, events)
    assert stamps[2] - stamps[1] > 0.15 * 1e6


def test_host_audit_reads_real_timestamps_and_packet_coordinates():
    from scripts.hand_audit import Audit

    example = dict(
        pts=10.0,
        events=[[0, 0, 0.40, 0.72], [1, 0, 0.40, 0.72], [0, 0, 0.5, 0.71], [1, 0, 0.5, 0.71]],
        sent_us=[1000, 71000, 181000, 252000],
    )
    view = Viewport(960, 540)
    measured = Audit()
    measured.add([example], dispatch=view)
    assert measured.result()["tap_ms"]["median"] == 70.5
    assert measured.result()["flight_ms"]["min"] == 110
    assert measured.reaches[0] == pytest.approx(separation(384 / 959, 388 / 539, 480 / 959, 383 / 539))
    planned = Audit()
    planned.add([example])
    assert planned.counts["short_flights"] == 1 and measured.counts["short_flights"] == 0
    example["sent_us"][2] = 2
    with pytest.raises(ValueError, match="ordered"):
        Audit().add([example], dispatch=view)
    example["sent_us"].pop()
    with pytest.raises(ValueError, match="send time"):
        Audit().add([example], dispatch=view)


def test_physical_clock_retains_a_full_index_cycle_even_in_a_frame_burst(clock):
    from phiramind.body import AIM, Body

    pc = dispatch.Dispatch(Viewport(960, 540), Tuning(hands=True, anatomical=True))
    body = Body(210)
    body.target(0, AIM, 0.39, 0.7)
    for _ in range(20):
        body.step(0.016)
    assert body.press(0, commit=True)
    phases = (Phase.DOWN, Phase.UP)
    pair = [Touch(p, 0, *body.tip(0)) for p in phases]
    first, _ = pc.send(clock, pair, body=body)
    again, _ = pc.send(clock, pair, body=body)
    assert again - first >= 130000


def test_unreached_target_aborts_entire_frame_before_first_packet(clock):
    from phiramind.body import AIM, Body

    pc = dispatch.Dispatch(Viewport(1200, 540), Tuning(hands=True, anatomical=True))
    body = Body(210)
    body.target(0, AIM, 0.4, 0.7)
    for _ in range(20):
        body.step(0.016)
    assert body.press(0, commit=True)
    down = pc.viewport.contact(Touch(Phase.DOWN, 0, *body.tip(0)))
    for frame in ([down, Touch(Phase.DOWN, 1, *body.tip(1))], [Touch(Phase.DOWN, 0, 0.1, 0.1)]):
        with pytest.raises(ValueError, match="solved pad"):
            pc.send(clock, frame, body=body)
    assert not clock.sent
