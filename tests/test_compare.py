from pathlib import Path

import pytest

from scripts.compare import combine, paired

VAL = Path(__file__).resolve().parents[1] / "experiments/validation"


def test_compare_rejects_duplicates_or_mixed_settings():
    sample = VAL / "optics-learned.json"
    with pytest.raises(ValueError, match="one completed"):
        combine([sample, sample])
    with pytest.raises(ValueError, match="consistent"):
        combine([sample, VAL / "contrast-fast.json"])


def test_paired_comparison_uses_chart_weights_and_keeps_songs_together():
    def row(group, score):
        return {"group": group, "game": {"notes": 100, "perfect": score, "good": 0}}

    rows = {0: row(1, 100), 1: row(1, 90), 2: row(2, 95)}
    reference = {i: row(r["group"], 95) for i, r in rows.items()}
    report = paired(rows, reference)
    assert report["bootstrap_95_pp"] == [0, 0]
    assert report["lower"] == report["higher"] == report["tied"] == 1
    assert report["mean_change_pp"] == 0.0
    with pytest.raises(ValueError, match="same validation"):
        paired(rows, {0: reference[0]})
    reference[2]["game"]["notes"] += 1
    with pytest.raises(ValueError, match="note counts"):
        paired(rows, reference)


def test_failed_trials_stay_visible_and_out_of_paired_differences():
    from scripts.compare import matched_results

    done = dict(status="recorded", group=10, game=dict(notes=100, perfect=98, good=1))
    missing = dict(status="failed_started", group=10)
    case = {7: done, 8: missing}
    reference = {7: done, 8: done}
    result = matched_results(case, reference)
    assert result["pairs"] == 1 and result["unavailable_ids"] == [8]
    assert result["tied"] == 1
    with pytest.raises(ValueError, match="Schedules"):
        matched_results({7: done}, reference)
    with pytest.raises(ValueError, match="No common"):
        matched_results({7: missing}, {7: done})


def test_timing_choice_prioritizes_contact_limits_then_coverage_then_accuracy():
    from scripts.selection import FIXED, LEARNED, choose

    fixed = dict(checks={"short_flights": 0}, completed=22, mean_accuracy_pct=97)
    better = dict(fixed, mean_accuracy_pct=98)
    assert choose(fixed, fixed) == FIXED
    assert choose(fixed, better) == LEARNED
    assert choose(fixed, dict(better, completed=21)) == FIXED
    assert choose(fixed, dict(better, checks={"short_flights": 1})) == FIXED


def test_published_timing_selection_is_preserved_under_the_new_actuator():
    from phiramind.body import MODEL
    from scripts.protocol import design
    from scripts.results import digest, load
    from scripts.selection import FIXED, LEARNED, selection

    def options(**kwargs):
        config = design(**kwargs)["settings"]
        # The two timing trials predate the articulated actuator. Check
        # its activation and exact artifact separately, then compare every
        # original timing and perception option with the frozen selection.
        assert config.pop("anatomical") is True
        assert config.pop("hand") == digest(MODEL)
        config.pop("shards")
        config["split"] = "val"
        return config

    choice = selection()
    assert choice == load(VAL / "selection.json")
    assert choice["learned_minus_fixed"]["pairs"] == 22
    for key in (FIXED, LEARNED):
        candidate = choice["candidates"][key]
        assert candidate["settings"] == options(learned=key == LEARNED)
        assert candidate["completed"] == 22
        approach = candidate["approaches"]
        assert approach["with_prior_plan"] + approach["without_prior_plan"] == candidate["presses"]
        assert approach["above_speed_limit"] <= approach["with_prior_plan"]
    assert choice["candidates"][choice["selected"]]["settings"] == options()
