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
