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


def test_approach_matches_only_the_prior_frame_and_uses_video_time():
    from scripts.contact_log import AIR, CLEAR, encode_air
    from scripts.presses import approach_metrics, attach_approaches

    rows = session()
    hits = presses(1, encode(rows, 100), encode_sent(rows), 210, 3.8)
    hints = encode_air(
        [
            dict(pts=100.000, hover=[[0, 0.25, 0.72]]),
            dict(pts=100.017, hover=[[2, 0.29, 0.72]]),
            dict(pts=100.020),
            dict(pts=100.240, hover=[[0, 0.1, 0.72]]),
        ],
        100,
    )
    attach_approaches(hits, hints, 210)
    a, b, c, d = hits
    assert (a.planned_step_ms, c.planned_step_ms) == (None, None)
    assert b.planned_step_ms == 17
    assert b.planned_step_mm == pytest.approx(210 * (297 / 959 - 0.25), abs=0.01)
    assert d.planned_step_ms == 20
    assert d.planned_step_mm_s > 1150
    report = approach_metrics(hits)
    assert report["above_speed_limit"] == 1 and report["with_prior_plan"] == 2
    assert report["without_prior_plan"] == 2
    for invalid in [hints[:-1], hints + AIR.pack(1, CLEAR), AIR.pack(1, 12 << 28), AIR.pack(1, 0) * 2]:
        with pytest.raises(ValueError):
            attach_approaches(hits, invalid, 210)


def test_technique_counts_overlap_and_are_bound_to_the_packet_index(tmp_path):
    import json

    from scripts.presses import techniques
    from scripts.report import technique_index
    from scripts.results import digest

    rows = session()
    hits = presses(1, encode(rows, 100), encode_sent(rows), 210, 3.8)
    keys = techniques(hits)
    assert keys == {"rolls": 1, "chords": 2, "anchors": 1, "sweeps": 1, "slides": 0, "reaches": 1}
    keys2 = techniques(hits[:2])
    index = tmp_path / "index.json"
    index.write_text("{}")
    path = tmp_path / "approaches.json"
    table = dict(
        index_sha256=digest(index),
        techniques={k: v + keys2[k] for k, v in keys.items()},
        charts=[
            dict(id=1, presses=len(hits), techniques=keys),
            dict(id=2, presses=2, techniques=keys2),
        ],
    )
    path.write_text(json.dumps(table))
    assert technique_index(path, index, {1, 2})[1]["techniques"] == keys
    with pytest.raises(ValueError, match="cover"):
        technique_index(path, index, {2})
    table["techniques"]["anchors"] += 1
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="differ"):
        technique_index(path, index, {1, 2})
    table["charts"][1]["techniques"]["slides"] = 9
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="Invalid"):
        technique_index(path, index, {1, 2})
    index.write_text("changed")
    with pytest.raises(ValueError, match="packet archive"):
        technique_index(path, index, {1, 2})
