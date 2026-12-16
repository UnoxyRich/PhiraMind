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


def test_combined_replay_requires_matching_inputs_and_complete_unique_coverage(tmp_path):
    from scripts.pixel_check import combine, summary

    def make(name, ids):
        root = tmp_path / name
        folder = root / "contacts"
        folder.mkdir(parents=True)
        relay = ROOT / "experiments/calibration/relay"
        doc = load(relay / "session.json")
        for key in ids:
            for suffix in ("air", "bin", "sent"):
                copyfile(relay / f"touch.{suffix}", folder / f"{key}.{suffix}")
            copyfile(relay / "screen.steps", folder / f"{key}.steps")
        report = root / "results.json"
        save_json(report, dict(settings={}, charts=[dict(id=k, status="recorded") for k in ids]))
        index = dict(report_sha256=digest(report), charts=[dict(id=k, **doc["item"]) for k in ids])
        save_json(folder / "index.json", index)
        save_json(root / "pixels.json", summary(folder, [dict(id=k, **doc["verification"]) for k in ids]))
        return root

    first, second, full = make("a", [1]), make("b", [2]), make("both", [2, 1])
    assert combine(full, [first, second]) == load(full / "pixels.json")
    with pytest.raises(ValueError, match="Incomplete"):
        combine(full, [first])
    with pytest.raises(ValueError, match="duplicate"):
        combine(full, [first, second, first])
    target = full / "contacts/index.json"
    data = load(target)
    data["charts"][0]["movie_sha256"] = "different"
    save_json(target, data)
    with pytest.raises(ValueError, match="Changed"):
        combine(full, [first, second])
    data["adapt_light"] = True
    save_json(target, data)
    with pytest.raises(ValueError, match="configuration"):
        combine(full, [first, second])


def test_stopped_attempt_remains_playable_without_receiving_a_grade(tmp_path):
    from shutil import copytree

    from scripts.interrupted import evidence, partial

    base = ROOT / "experiments/holdout"
    plan = load(base / "protocol.json")
    settings = plan["settings"]
    folder = copytree(base / "interrupted/35826", tmp_path / "35826")
    status = load(folder / "status.json")
    trial = {k: status[k] for k in ("id", "started", "status")}
    _, doc = evidence(folder, trial, settings, tuning=plan["tuning"])
    assert doc["game"] is None
    replay = partial(folder, trial, settings, None, False)
    assert replay["presses"] == 323
    assert replay["at"] == pytest.approx(112.994468)
    assert not replay["replay"]["video"] and replay["replay"]["sent"]
    for altered in (dict(trial, game={}), dict(trial, id=14), dict(trial, status="recorded")):
        with pytest.raises(ValueError, match="unscored"):
            evidence(folder, altered, settings)
    with pytest.raises(ValueError, match="policy"):
        evidence(folder, trial, settings, tuning={})
    with pytest.raises(ValueError, match="changed"):
        evidence(folder, trial, settings, media=tmp_path)
    save_json(folder / "status.json", dict(status, frame=status["frame"] - 1))
    with pytest.raises(ValueError, match="interruption point"):
        evidence(folder, trial, settings)


def test_validation_lost_visual_evidence_records_only_the_last_active_interval(tmp_path):
    from shutil import copytree

    from phiramind import frame_log
    from scripts.extra_validation import PANEL, PLAN
    from scripts.interrupted import evidence

    root = PANEL / "extended"
    report = load(root / "results.json")
    (trial,) = [row for row in report["charts"] if row["status"] == "failed_started"]
    assert trial["id"] == 54890 and "game" not in trial
    folder = copytree(root / "interrupted/54890", tmp_path / "lost")
    status, doc = evidence(folder, trial, report["settings"], tuning=load(PLAN)["tuning"])
    assert status["kind"] == "lost" and doc["verification"]["presses"] == 51
    assert doc["settings"]["adapt_light"]
    # A much earlier release also exists, but gameplay resumed after it.
    flags = (folder / "screen.steps").read_bytes()
    earlier = next(i for i, step in enumerate(flags) if step & frame_log.RELEASE)
    save_json(folder / "status.json", dict(status, frame=earlier + 1))
    with pytest.raises(ValueError, match="interruption point"):
        evidence(folder, trial, report["settings"])


def test_timeout_has_no_gestures_and_cannot_impersonate_a_played_song(tmp_path):
    from shutil import copytree

    from scripts.interrupted import evidence, partial

    base = ROOT / "experiments/holdout"
    plan = load(base / "protocol.json")
    folder = copytree(base / "interrupted/46535", tmp_path / "46535")
    status = load(folder / "status.json")
    trial = {k: status[k] for k in ("id", "started", "status")}
    clip = partial(folder, trial, plan["settings"], None, False)
    assert "replay" not in clip and not clip["video"] and clip["presses"] == 0
    assert 45 <= clip["at"] < 46
    (folder / "touch.sent").write_bytes(b"fake")
    with pytest.raises(ValueError, match="empty trace"):
        evidence(folder, trial, plan["settings"], tuning=plan["tuning"])
