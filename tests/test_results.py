import json
from pathlib import Path

import pytest

from scripts.results import digest, read_design, record, tally, verify_player
from scripts.scores import values


def outcome(group, game):
    return dict(
        group=group,
        status="recorded",
        game=game,
        performance=dict(
            frames=6000, elapsed_s=116.4, latency_ms=[3.0, 4.0, 5.0], interruptions=0, peak_contacts=4
        ),
        movement=dict(events={"DOWN": 45, "UP": 45}, reaches_over_4_widths_per_s=0),
    )


def test_equal_chart_weighting_differs_from_pooled_notes_and_counts_failures():
    rows = [
        outcome("A", values(1_000_000, 100, 0, 0, 0)),
        outcome("A", values(1_000_000, 100, 0, 0, 0)),
        outcome("B", values(500_000, 200, 0, 0, 200)),
        dict(status="failed_started"),
        dict(status="pending"),
    ]
    summary = tally(rows)
    assert summary["scheduled"] == 5 and summary["completed"] == 3 and summary["groups"] == 2
    assert summary["mean_accuracy_pct"] == pytest.approx(83.33333)
    assert summary["pooled_accuracy_pct"] == pytest.approx(66.66667)
    assert summary["mean_accuracy_bootstrap_95_pct"] == [50.0, 100.0]
    assert summary["all_perfect"] == 2
    assert summary["events"] == {"DOWN": 135, "MOVE": 0, "UP": 135}
    assert tally(rows[3:])["completed"] == 0


def test_report_rejects_mixed_or_duplicate_shards(tmp_path):
    def save(i, ids, model="v1"):
        config = dict(shard=i, shards=2, ids=ids, model=model)
        (tmp_path / f"shard-{i}.json").write_text(json.dumps(config))

    save(1, [1, 2])
    with pytest.raises(ValueError, match="Incomplete"):
        read_design(tmp_path)
    save(2, [2, 3])
    with pytest.raises(ValueError, match="Duplicate"):
        read_design(tmp_path)
    save(2, [3], "v2")
    with pytest.raises(ValueError, match="differ"):
        read_design(tmp_path)
    save(2, [3])
    assert read_design(tmp_path)[0]["model"] == "v1"


def test_recorded_run_is_bound_to_its_settings_and_screenshot(tmp_path):
    cfg = dict(split="test", model="v", timing=None)
    play = dict(touch=True, record=True, start="play", model_sha256="v")
    verify_player(cfg, play)
    for extra in [dict(touch=False), dict(model_sha256="other"), dict(timing_sha256="q"), dict(fingers=3)]:
        with pytest.raises(ValueError):
            verify_player(cfg, {**play, **extra})
    directory = tmp_path / "7"
    directory.mkdir()
    shot = directory / "result.png"
    shot.write_bytes(b"original")
    trial = dict(id=7, split="test", status="recorded", screenshot_sha256=digest(shot))
    (directory / "trial.json").write_text(json.dumps(trial))
    shot.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        record(tmp_path, cfg, dict(id=7, group="x", notes=200), None, {})


def test_published_models_match_training_record():
    root = Path(__file__).resolve().parents[1]
    exp = root / "experiments"
    docs = json.loads((exp / "training.json").read_text())
    assert docs["corpus"]["manifest_sha256"] == digest(exp / "manifest.jsonl")
    for stage in docs["vision"]:
        name = stage["stage"]
        assert digest(exp / f"visual/{name}.pt") == stage["pt_sha256"]
        log = exp / f"visual/{name}-history.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        best = min(rows, key=lambda x: x["validation"][0])
        assert best["epoch"] == stage["best_epoch"]
        assert best["validation"][0] == stage["best_validation_loss"]
    stages = {r["stage"]: r for r in docs["vision"]}
    assert stages[docs["deployed_stage"]]["onnx_sha256"] == digest(root / "phiramind/models/policy.onnx")
    assert stages["transfer"]["onnx_sha256"] == digest(exp / "experience/transfer.onnx")
    assert docs["timing"]["npz_sha256"] == digest(root / "phiramind/models/timing.npz")
    assert docs["chords"]["onnx_sha256"] == digest(root / "phiramind/models/chords.onnx")
    assert docs["chords"]["pt_sha256"] == digest(exp / "chords/best.pt")


def test_observed_timing_requires_matching_score_counts_combo_and_pixels():
    from scripts.results import verify_readings

    game = values(1000000, 100, 0, 0, 0)
    row = dict(id=11, screenshot_sha256="abc", **outcome("a", game))
    report = dict(charts=[row])
    record = dict(id=11, screenshot_sha256="abc", error_ms=12, **game)
    for change in (
        dict(score=900000),
        dict(max_combo=90),
        dict(bad=1),
        dict(screenshot_sha256="xyz"),
        dict(error_ms=-1),
    ):
        with pytest.raises(ValueError):
            verify_readings(report, [record | change])
    with pytest.raises(ValueError):
        verify_readings(report, [])
    assert verify_readings(report, [record])["summary"]["median_display_error_ms"] == 12
    assert row["display_error_ms"] == 12


def test_player_binds_overlap_predictions_to_locked_weights():
    cfg = dict(split="test", model="v", timing=None, merge_flicks=True, chords="c")
    play = dict(
        touch=True, record=True, start="play", model_sha256="v", merge_flicks=True, chords_sha256="c"
    )
    verify_player(cfg, play)
    for extra in (dict(chords_sha256=None), dict(chords_sha256="other"), dict(merge_flicks=False)):
        with pytest.raises(ValueError):
            verify_player(cfg, play | extra)


def test_counter_discrepancy_requires_the_displayed_combo_accuracy_and_manifest():
    from scripts.scores import transcribed
    from scripts.transcribe import add

    report = dict(charts=[dict(id=5, expected=2592, screenshot_sha256="locked")])
    row = add(report, [], ["5 852103 2424 10 6 153 212 67 2592 9377"])[0]
    with pytest.raises(ValueError):
        values(852103, 2424, 10, 6, 153, expected=2592)
    game = transcribed(row, 2592)
    assert game["miss"] == 153 and game["notes"] == 2592 and game["max_combo"] == 212
    assert game["accuracy_pct"] == 93.76929
    info = tally([dict(outcome("A", game), id=5)])
    assert info["judgment_count_discrepancies"] == [5] and info["mean_accuracy_pct"] == game["accuracy_pct"]
    for mismatch in [
        dict(accuracy_bp=9378),
        dict(max_combo=213),
        dict(displayed_notes=2593),
        dict(score=852110),
    ]:
        with pytest.raises(ValueError):
            transcribed(dict(row, **mismatch), 2592)
