import pytest

from scripts.load_study import eligible, match


def test_all_and_only_completed_low_rate_trials_are_accounted_for():
    from scripts.load_study import VAL, compare, load

    report = compare(VAL)
    assert report == load(VAL / "load-summary.json")
    assert report["summary"]["completed"] == report["summary"]["selected"] == 9
    assert all(row["rate_hz"] < 40 for row in report["charts"])
    assert {row["panel"] for row in report["charts"]} == {"phone-panel", "additional"}
    assert any(row["repeat_rate_hz"] < 40 for row in report["charts"])


def recorded(key, frames, accuracy):
    return dict(
        id=key,
        group=str(key),
        expected=3,
        status="recorded",
        performance=dict(frames=frames, elapsed_s=10),
        game=dict(accuracy_pct=accuracy),
    )


def test_repeat_selection_by_rate_is_independent_of_the_score():
    rows = {
        1: recorded(1, 399, 100),
        2: recorded(2, 400, 3),
        3: recorded(3, 410, 75),
        4: dict(id=4, status="failed_started"),
    }
    assert eligible(rows.values(), 40) == [1]
    repeated = {1: recorded(1, 550, 90)}
    (pair,) = match(rows, repeated, 40)
    assert pair["rate_hz"] == 39.9 and pair["repeat_rate_hz"] == 55
    assert pair["accuracy_pct"] == 100 and pair["repeat_accuracy_pct"] == 90
    with pytest.raises(ValueError, match="coverage"):
        match(rows, {}, 40)
    with pytest.raises(ValueError, match="coverage"):
        match(rows, {**repeated, 2: rows[2]}, 40)
    with pytest.raises(ValueError, match="mismatch"):
        match(rows, {1: dict(repeated[1], group="other")}, 40)
    failed = match(rows, {1: dict(repeated[1], status="failed_started")}, 40)
    assert len(failed) == 1 and "repeat_accuracy_pct" not in failed[0]
