import json
from zipfile import ZipFile

from phiramind.drill import build, chart, pattern


def test_calibration_charts(tmp_path):
    path = tmp_path / "Stillwater.pez"
    assert build(path, "flat") == 80
    with ZipFile(path) as z:
        assert set(z.namelist()) == {"info.yml", "cover.png", "notes.json", "pulse.wav"}
        assert z.read("pulse.wav").startswith(b"RIFF")
        above = json.loads(z.read("notes.json"))["judgeLineList"][0]["notesAbove"]
        assert {r["type"] for r in above} == {1, 2, 3, 4}
    mixed = pattern()
    doc, duration = chart(mixed, True)
    assert len(mixed) == 168
    assert doc["judgeLineList"][0]["notesBelow"]
    assert max(t + length for t, _, _, length, _ in mixed) < duration


def test_relay_includes_same_lane_bursts_stacked_notes_and_four_finger_chords():
    from collections import Counter

    notes = pattern("relay")
    assert len(notes) == 270
    assert [t for t, x, k, _, _ in notes if 10 <= t < 11 and x == 0.30 and k == "tap"] == [
        10 + i * 0.125 for i in range(8)
    ]
    assert max(Counter(t for t, *_ in notes).values()) == 4
    assert [k for t, x, k, *_ in notes if t == 42 and x == 0.71] == ["hold", "flick"]
    assert [t for t, *_ in notes] == sorted(t for t, *_ in notes)


def test_bright_and_narrow_calibrations(tmp_path):
    import yaml

    from scripts.gate_drill import daylight, inset

    path = tmp_path / "Daylight.pez"
    assert daylight(path) == 48
    with ZipFile(path) as z:
        assert yaml.safe_load(z.read("info.yml"))["format"] == "rpe"
        wash, lane, pause = json.loads(z.read("notes.json"))["judgeLineList"]
        assert wash["zOrder"] < 0 and not wash["notes"]
        assert len(lane["notes"]) == 48
        assert pause["attachUI"] == "pause"
        assert pause["eventLayers"][0]["alphaEvents"][0]["start"] == 0
    path = tmp_path / "Inset.pez"
    assert inset(path) == 270
    with ZipFile(path) as z:
        info = yaml.safe_load(z.read("info.yml"))
        assert info["forceAspectRatio"] and info["aspectRatio"] == 1.5


def test_bright_and_narrow_calibration_sessions_have_verifiable_touches():
    import hashlib
    from pathlib import Path

    from scripts.pixel_check import read_bundle
    from scripts.results import load

    folder = Path(__file__).resolve().parents[1] / "experiments/calibration"
    blank = load(folder / "daylight-control.json")
    assert blank["trace_sha256"] == hashlib.sha256(b"").hexdigest()
    assert blank["duration_us"] >= blank["wait_s"] * 1e6
    for name, notes, perfect, presses in [
        ("inset-session", 270, 270, 223),
        ("daylight-session", 48, 12, 12),
        ("daylight-normalized", 48, 48, 48),
    ]:
        data = read_bundle(folder / name)
        assert data["settings"]["model"] == blank["model"]
        assert data["settings"].get("adapt_light", False) == (name == "daylight-normalized")
        assert data["game"]["notes"] == notes and data["game"]["perfect"] == perfect
        assert data["verification"]["presses"] == presses
        audit = load(folder / name / "hands.json")
        assert audit["sha256"] == data["trace_sha256"]
        assert not any(audit["summary"]["checks"].values())
