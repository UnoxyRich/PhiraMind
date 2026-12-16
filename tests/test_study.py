import json

import pytest

from scripts import study


def fixture(tmp_path):
    setup = dict(
        touch=True,
        record=True,
        details=True,
        tuning=dict(hands=True, fingers=8, width_mm=210, reach_limit=3.8),
        model_sha256="0" * 64,
    )
    summary = dict(
        stream_size=[960, 540], playfield_left_px=0, dispatch=dict(paced_events=0), peak_contacts=1, downs=2
    )
    report = dict(movement=dict(events=dict(DOWN=2, UP=2)))
    trace = [
        dict(pts=1.0, events=[[0, 0, 0.35, 0.7]], sent_us=[5500], gestures=[[0, 0]], intents=[[1]]),
        dict(pts=1.05, events=[[1, 0, 0.35, 0.7]], sent_us=[55500]),
        dict(pts=1.14, events=[[0, 2, 0.34, 0.7]], sent_us=[142000], gestures=[[0, 2]]),
        dict(pts=1.19, events=[[1, 2, 0.34, 0.7]], sent_us=[199000]),
    ]
    for name, payload in (("config", setup), ("summary", summary), ("report", report)):
        (tmp_path / (name + ".json")).write_text(json.dumps(payload))
    (tmp_path / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in trace))
    (tmp_path / "screen.pts").write_text("1 1 9\n2 1.05 10\n3 1.14 11\n4 1.19 12\n")
    return setup, summary


def test_interactive_study_keeps_sent_clock_and_excludes_raw_predictions(tmp_path, monkeypatch):
    setup, stats = fixture(tmp_path)
    monkeypatch.setattr(study, "remux", lambda source, ticks, dest: dest.write_bytes(b"movie"))
    title = "</script><script>alert(5)</script>"
    study.local(tmp_path, title)
    loaded = study.load(tmp_path / "study.json")
    assert loaded["title"] == title and loaded["audit"]["repeat_alternation_pct"] == 100
    assert loaded["audit"]["tap_ms"]["median"] == 53.5
    assert loaded["replay"]["sent"] and len(loaded["trace_sha256"]) == 64
    assert loaded["replay"]["fingers"] == 8 and loaded["replay"]["reach_limit"] == 3.8
    assert "intents" not in list(study.compact(tmp_path / "trace.jsonl"))[0]
    page = tmp_path / "Study.html"
    study.build(tmp_path, title, page)
    assert title not in page.read_text() and "Evidence/Study.mp4" in page.read_text()
    assert (tmp_path / "Evidence" / "Study.mp4").exists()
    stats["downs"] = 1
    (tmp_path / "summary.json").write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="Press count"):
        study.local(tmp_path, title)
    setup["touch"] = False
    (tmp_path / "config.json").write_text(json.dumps(setup))
    with pytest.raises(ValueError, match="touch"):
        study.local(tmp_path, title)
