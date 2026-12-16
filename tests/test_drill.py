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
