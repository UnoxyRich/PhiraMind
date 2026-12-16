"""Offline regression tests for the activity-boundary measurements."""

import pytest

from phiramind.android import Phase, Touch
from scripts.receipt import ROOT, in_order, measure, validate
from scripts.results import load


@pytest.mark.parametrize("subdir", ["initial", "."])
@pytest.mark.parametrize("profile", ["relay", "phone"])
def test_archived_android_input_delivery(profile, subdir):
    directory = ROOT / "experiments/calibration/native" / subdir
    item = validate(directory, profile)
    assert item == load(directory / "summary.json")[profile]
    assert item["presses"] == item["releases"] == 222
    assert item["peak_contacts"] == 4
    assert item["secondary_presses"] == 112
    assert item["landing_error_px"]["max"] == 0
    assert item["observed_moving_strokes"] == item["moving_strokes"] == 38
    assert item["all_moves_in_order_exact"] == 38
    assert item["distinct_move_steps"] == item["packets"] - 2 * item["presses"]


def test_receiver_distinguishes_android_ids_from_indices_and_counts_batched_moves():
    schedule = [
        (0, Touch(Phase.DOWN, 2, 0, 0)),
        (1000, Touch(Phase.DOWN, 3, 1, 1)),
        (3000, Touch(Phase.MOVE, 2, 0.25, 0)),
        (5000, Touch(Phase.UP, 2, 0.25, 0)),
        (8000, Touch(Phase.UP, 3, 1, 1)),
    ]
    times = [t for t, _ in schedule]
    p, q = [7, 0, 0, 1, 1], [4, 959, 539, 1, 1]
    moved = [7, 240, 0, 1, 1]
    samples = [
        [0, 0, 0, False, 4098, p],
        [1, 5, 0, False, 4098, q, p],
        [3, 2, 0, True, 4098, q, moved],
        [4, 2, 0, False, 4098, q, moved],
        [5, 6, 1, False, 4098, q, [7, 241, 0, 0, 1]],
        [7, 1, 0, False, 4098, [4, 959, 539, 0, 1]],
    ]
    record = measure(schedule, times, samples)
    assert record["history_samples"] == record["moving_strokes"] == record["all_moves_in_order_exact"] == 1
    assert record["lift_error_px"]["max"] == record["absolute_dwell_error_ms"]["max"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        measure(schedule, times, samples[:-1])
    samples[-2][2] = 0
    with pytest.raises(ValueError, match="finger lifted"):
        measure(schedule, times, samples)
    samples[0][5][4] = 2
    with pytest.raises(ValueError, match="touchscreen finger"):
        measure(schedule, times, samples)


def test_nearest_samples_do_not_imply_the_correct_path_order():
    path = [(2, 4), (8, 4)]
    assert not in_order(path, [(1, 4), (8, 4), (2, 4)], 0)
    assert not in_order(path, [(2, 4), (8, 4)], 0)
    assert in_order(path, [(1, 4), (3, 4), (5, 4), (8, 4)], 1)


def test_dense_android_delivery_with_timestamp_annotations():
    directory = ROOT / "experiments/calibration/native/dense"
    profile = "chart-44539"
    item = validate(directory, profile)
    assert item == load(directory / "summary.json")[profile]
    assert item["peak_contacts"] == 8
    assert item["presses"] == item["releases"] == 1802
    assert item["landing_error_px"]["max"] == 0
    assert item["observed_moving_strokes"] == item["moving_strokes"] == 872
    assert item["distinct_move_steps"] == 4541
    assert item["within_one_px"] == 4535
    assert item["repeated_move_timestamp_regressions_ms"] == [1, 6, 1, 4, 8, 2]


def test_quiet_eight_finger_delivery_and_csv_pointer_lifetimes(tmp_path):
    import csv

    from scripts.receipt import report_for

    directory = ROOT / "experiments/calibration/native/quiet"
    target = tmp_path / "presses.csv"
    report = report_for(directory, 44539, target)
    assert report == load(directory / "summary.json")
    item = report["chart-44539"]
    assert item["peak_contacts"] == 8 and item["presses"] == item["releases"] == 1802
    assert item["all_moves_in_order_exact"] == item["moving_strokes"] == 872
    assert item["within_one_px"] == item["distinct_move_steps"] == 4541
    assert item["absolute_dwell_error_ms"]["p95"] == 1.287
    with target.open() as source:
        rows = list(csv.DictReader(source))
    assert [int(r["press"]) for r in rows] == list(range(1, 1803))
    assert (rows[46]["finger"], rows[46]["contacts_at_press"]) == ("L4", "8")
    assert all(float(r["landing_error_px"]) == 0 for r in rows)
    assert sum(float(r["lift_error_px"]) == 0 for r in rows) == 1790
    assert sum(r["exact_in_order"] == "True" for r in rows) == 872
    assert sum(int(r["planned_moves"]) for r in rows) == 4541


def test_native_timestamp_regressions_must_be_repeated_move_samples_only():
    schedule = [
        (0, Touch(Phase.DOWN, 2, 0, 0)),
        (5000, Touch(Phase.MOVE, 2, 1, 0)),
        (8000, Touch(Phase.UP, 2, 1, 0)),
    ]
    times = [t for t, _ in schedule]
    repeated = [7, 959, 0, 1, 1]
    samples = [
        [0, 0, 0, False, 4098, [7, 0, 0, 1, 1]],
        [5, 2, 0, False, 4098, repeated],
        [3, 2, 0, True, 4098, repeated],
        [4, 2, 0, False, 4098, repeated],
        [8, 1, 0, False, 4098, [7, 959, 0, 0, 1]],
    ]
    assert measure(schedule, times, samples)["repeated_move_timestamp_regressions_ms"] == [2]
    samples[-1][0] = 4
    with pytest.raises(ValueError, match="changed sample"):
        measure(schedule, times, samples)
    samples[-1][0] = 8
    samples[2][-1] = [7, 957, 0, 1, 1]
    with pytest.raises(ValueError, match="changed sample"):
        measure(schedule, times, samples)


def test_articulated_gestures_survive_the_android_input_boundary(tmp_path):
    import csv

    from scripts.receipt import report_for

    folder = ROOT / "experiments/physical/receiver"
    target = tmp_path / "physical.csv"
    report = report_for(folder, csv_path=target, physical=True)
    assert report == load(folder / "summary.json")
    assert set(report) == {"live-two", "live-six", "live-phone", "live-relay", "live-eight"}
    assert sum(item["packets"] for item in report.values()) == 13868
    assert max(item["peak_contacts"] for item in report.values()) == 8
    for item in report.values():
        assert item["presses"] == item["releases"]
        assert item["landing_error_px"]["max"] == 0
        assert item["moving_strokes"] == item["all_moves_in_order_exact"]
        assert item["distinct_move_steps"] == item["within_one_px"]
    with target.open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 2812
    assert sum(int(row["planned_moves"]) for row in rows) == 5587
    assert sum(float(row["lift_error_px"]) > 0 for row in rows) == 21
    assert max(float(row["lift_error_px"]) for row in rows) == pytest.approx(7.0711)
