import pytest

from phiramind.android import Phase
from phiramind.screen import Viewport
from phiramind.spec import HOLD, TAP
from scripts.contact_log import encode, encode_sent
from scripts.hand_audit import Audit
from scripts.presses import as_trace, physical_metrics, presses


def session():
    def row(at, f, phase, x, kind=TAP):
        return {
            "pts": 100 + at / 1e6,
            "events": [[phase, f, x, 0.72]],
            "sent_us": [at + 50000],
            "gestures": [[kind, f]] if phase == Phase.DOWN else [],
            "hold_flicks": [f] if kind == HOLD and phase == Phase.DOWN else [],
        }

    return [
        row(0, 3, Phase.DOWN, 0.72, HOLD),
        row(17000, 0, Phase.DOWN, 0.31),
        row(20000, 3, Phase.MOVE, 0.75, HOLD),
        row(67000, 0, Phase.UP, 0.31),
        row(125000, 2, Phase.DOWN, 0.28),
        row(175000, 2, Phase.UP, 0.28),
        row(225000, 3, Phase.UP, 0.75, HOLD),
        row(260000, 0, Phase.DOWN, 0.55),
        row(320000, 0, Phase.UP, 0.55),
    ]


def test_press_export_uses_packet_pixels_and_separates_hover_time_from_dwell():
    rows = session()
    raw, sent = encode(rows, 100), encode_sent(rows)
    a, b, c, d = presses(1, raw, sent, 210, 3.8)
    assert a.video_us == 0 and a.sent_us == 50000
    assert a.chord and b.chord and not c.chord
    assert a.finger == "R2" and a.kind == "hold+flick"
    assert a.moves == 1 and a.slide_mm == pytest.approx(210 * (719 - 690) / 959)
    assert a.contact_ms == 225 and a.peak_slide_mm_s == pytest.approx(a.slide_mm / 0.020)
    assert c.finger == "L2" and c.anchored_by == "R2" and c.roll_from == "L1"
    assert d.finger == "L1" and d.reach_mm == pytest.approx(210 * (527 - 297) / 959)
    assert d.flight_ms == 193 and d.flight_ms > d.minimum_flight_ms
    assert d.down_together == 1 and d.down_x_mm == pytest.approx(210 * 527 / 959)
    assert d.contact_ms == 60
    assert all(h.flight_ms is None for h in (a, b, c))


def test_rebuild_the_physical_audit_from_exact_packets_only():
    rows = session()
    raw, sent = encode(rows, 100), encode_sent(rows)
    reference = Audit()
    reference.add(rows, 210, dispatch=Viewport(960, 540))
    repeat = Audit()
    repeat.add(as_trace(raw, sent), 210, dispatch=Viewport(960, 540))
    assert physical_metrics(reference.result()) == physical_metrics(repeat.result())
    with pytest.raises(ValueError):
        list(as_trace(raw, sent[:-1]))
    rows[2]["sent_us"] = rows[1]["sent_us"] = rows[0]["sent_us"]
    with pytest.raises(ValueError, match="zero elapsed"):
        presses(1, raw, encode_sent(rows), 210, 3.8)
