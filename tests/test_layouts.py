import json

import pytest

from scripts.layouts import compare


def test_linked_fingers_improve_the_recorded_pose_without_forecast_speed_violations():
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "experiments/validation"
    trial = json.loads((folder / "linked.json").read_text())
    source = json.loads((folder / "transfer-fixed-host.json").read_text())
    assert trial["trace_sha256"] == {str(r["id"]): r["sha256"] for r in source["charts"]}
    data = {(r["width_mm"], r["linked_fingers"]): r for r in trial["profiles"]}
    for width in (148, 210):
        linked, original = data[width, True], data[width, False]
        assert linked["anticipate"] and linked["smooth_landings"]
        assert linked["approach"]["above_speed_limit"] == 0
        assert sum(linked["checks"].values()) == 0
        for key in ("overspan", "inverted", "crossed", "fast_steps"):
            assert linked["poses"][key] == 0 < original["poses"][key]
        assert linked["poses"]["projected_within_6mm"] < original["poses"]["projected_within_6mm"]


def test_a_hand_comparison_must_use_the_same_images_and_different_settings(tmp_path):
    def example(name, width, sha="same"):
        path = tmp_path / name
        chart = dict(
            id=10,
            trace_sha256=sha,
            playfield_mm=width,
            fingers_available=4,
            anticipate=True,
            counts={"presses": 2, "quick_repeats": 1, "alternated_repeats": 1},
            fingers={"L1": 1, "L2": 1},
            checks={"crowded_pairs": 0},
            flight_distance_mm=None,
            decisions=2,
        )
        path.write_text(json.dumps({"charts": [chart]}))
        return path

    phone = example("phone", 148)
    tablet = example("tablet", 210)
    report = compare([tablet, phone])
    assert len(report["profiles"]) == 2 and report["profiles"][0]["width_mm"] == 148
    assert report["profiles"][0]["alternation_pct"] == 100
    assert report["profiles"][0]["mean_chart_median_travel_mm"] is None
    with pytest.raises(ValueError, match="distinct"):
        compare([phone, phone])
    with pytest.raises(ValueError, match="source"):
        compare([tablet, example("other", 148, "changed")])


def test_published_sweep_matches_the_validation_ids_and_obeys_finger_limits():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "experiments"
    data = json.loads((root / "validation/layouts.json").read_text())
    ids = {r["id"] for r in json.loads((root / "experience/val.json").read_text())["checks"]}
    assert set(map(int, data["trace_sha256"])) == ids
    assert len(data["profiles"]) == 7
    for row in data["profiles"]:
        assert {item["id"] for item in row["by_chart"]} == ids
        assert sum(row["checks"].values()) == 0
        assert (
            sum(r["presses"] for r in row["by_chart"])
            == row["counts"]["presses"]
            == sum(row["presses_by_finger"].values())
        )
        assert max(int(k[1:]) for k in row["presses_by_finger"]) * 2 <= row["fingers"]


def test_paired_landings_use_same_recordings_without_double_counting_last_step():
    from pathlib import Path

    val = Path(__file__).resolve().parents[1] / "experiments/validation"
    both = json.loads((val / "landings.json").read_text())
    assert both["trace_sha256"] == json.loads((val / "layouts.json").read_text())["trace_sha256"]
    profiles = {(r["width_mm"], r["fingers"], r["smooth_landings"]): r for r in both["profiles"]}
    for width, count in ((210, 8), (148, 4)):
        original = profiles[width, count, False]["approach"]
        row = profiles[width, count, True]
        changed = row["approach"]
        assert changed["with_prior_plan"] + changed["without_prior_plan"] == row["counts"]["presses"]
        assert changed["above_speed_limit"] == 0 < original["above_speed_limit"]
        assert changed["mean_chart_p95_mm"] < original["mean_chart_p95_mm"]
        assert not any(row["checks"].values())
