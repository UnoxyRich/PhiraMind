import json

import pytest

from phiramind.kinematics import describe, measure
from scripts.hand_audit import Audit, pass_distance, session


def test_short_trace_counts_required_air_travel():
    rows = [
        {"pts": t, "events": [[phase, 1, x, 0.5]]}
        for t, phase, x in [(0, 0, 0.2), (0.03, 2, 0.25), (0.05, 1, 0.25), (0.15, 0, 0.75), (0.2, 1, 0.75)]
    ]
    report = describe(rows)
    assert report["reaches_over_4_widths_per_s"] == 1
    assert report["between_contacts_widths"] == 0.5
    assert report["duration_ms"]["p50"] == 50
    assert report["peak_contacts"] == 1
    with pytest.raises(ValueError, match="still down"):
        describe(rows[:-1])
    with pytest.raises(ValueError, match="without"):
        describe(rows[1:])


def test_pad_clearance_catches_a_pass_between_well_separated_samples():
    start, end = (0.2, 0.5), (0.4, 0.5)
    assert pass_distance(start, end, (0.3, 0.6), 160) == pytest.approx(9)
    assert pass_distance(start, end, (0.5, 0.5), 160) == pytest.approx(16)
    assert pass_distance(start, start, (0.3, 0.5), 160) == pytest.approx(16)
    audit = Audit()
    audit.add(
        [
            dict(pts=0, events=[[0, 0, *start], [0, 1, 0.3, 0.6]]),
            dict(pts=0.08, events=[[2, 0, *end]]),
            dict(pts=0.15, events=[[1, 0, *end], [1, 1, 0.3, 0.6]]),
        ],
        160,
    )
    stats = audit.result()
    assert stats["checks"]["crowded_pairs"] == 0
    assert stats["stroke_clearance"]["below_pad_spacing"] == 1
    assert stats["on_glass_total_mm"] == 32


def test_wide_phone_uses_field_width_both_in_normalized_and_sent_pixel_audits(tmp_path):
    trace = tmp_path / "trace.jsonl"
    # A 20:9 stream with 96-pixel side bars around a 768-pixel field.
    rows = [
        dict(pts=t / 1e6, events=[[phase, 1, x / 959, 0.5]], sent_us=[t])
        for t, phase, x in [(0, 0, 200), (50000, 1, 200), (260000, 0, 584), (310000, 1, 584)]
    ]
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    info = dict(stream_size=[960, 432], playfield_left_px=96, dispatch={}, downs=2)
    (tmp_path / "summary.json").write_text(json.dumps(info))
    cfg = dict(touch=True, tuning=dict(hands=True, width_mm=148, fingers=4))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert describe(rows)["between_contacts_widths"] == 0.4
    assert measure(trace)["between_contacts_widths"] == round(384 / 767, 3)
    data = session(tmp_path)
    assert data["clock"] == "host-send" and data["playfield_left_px"] == 96
    assert data["summary"]["flight_distance_mm"]["median"] == round(148 * 384 / 767, 3)
    assert not any(data["summary"]["checks"].values())
    info["playfield_left_px"] = 0
    (tmp_path / "summary.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="viewport"):
        session(tmp_path)
