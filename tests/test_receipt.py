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
