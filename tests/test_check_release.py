from pathlib import Path
from shutil import copyfile

import pytest

from scripts.benchmark import save_json
from scripts.check_release import check_pixels
from scripts.results import digest, load

ROOT = Path(__file__).resolve().parents[1]


def test_blind_sheets_and_transcripts_do_not_use_automatic_predictions(tmp_path):
    from PIL import Image

    from scripts.review import sheets
    from scripts.transcribe import add

    game = tmp_path / "14"
    game.mkdir()
    shot = game / "result.png"
    Image.new("RGB", (960, 540), "navy").save(shot)
    row = dict(id=14, screenshot_sha256=digest(shot))
    report = dict(charts=[row])
    assert sheets(tmp_path, report, tmp_path, blind=True) == 1
    first = digest(tmp_path / "blind-01.png")
    row["game"] = dict(score=1)
    assert sheets(tmp_path, report, tmp_path, blind=True) == 1
    assert first == digest(tmp_path / "blind-01.png")
    text = ["14 1000000 270 0 0 0 270 9"]
    answer = add(report, [], text)
    assert answer[0]["score"] == 1000000 and answer[0]["error_ms"] == 9
    assert sheets(tmp_path, report, tmp_path, blind=True, reviewed=answer) == 0
    with pytest.raises(ValueError, match="Already read"):
        add(report, answer, text)
    with pytest.raises(ValueError, match="combo"):
        add(report, [], ["14 1000000 270 0 0 0 269 9"])
    row["screenshot_sha256"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        add(report, answer, [])


def test_local_verifier_checks_schedule_totals_replayed_positions_and_media(tmp_path):
    relay = ROOT / "experiments/calibration/relay"
    doc = load(relay / "session.json")
    for suffix in ("air", "bin", "sent"):
        copyfile(relay / f"touch.{suffix}", tmp_path / f"1.{suffix}")
    copyfile(relay / "screen.steps", tmp_path / "1.steps")
    index = dict(charts=[dict(id=1, **doc["item"])])
    save_json(tmp_path / "index.json", index)
    trial = dict(id=1, **doc["verification"])
    report = dict(
        index_sha256=digest(tmp_path / "index.json"),
        charts=[trial],
        summary={k: trial[k] for k in ("frames", "controller_frames", "events", "presses")},
    )
    assert check_pixels(tmp_path, index, report)["presses"] == 222
    with pytest.raises(ValueError, match="1.mp4"):
        check_pixels(tmp_path, index, report, tmp_path)
    trial["packet_pixels_match"] = False
    with pytest.raises(ValueError, match="accounting"):
        check_pixels(tmp_path, index, report)
    (tmp_path / "1.steps").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Schedule"):
        check_pixels(tmp_path, index, report)
