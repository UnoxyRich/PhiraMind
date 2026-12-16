import pytest

from scripts import hard_panel as hard


def test_hard_panel_preserves_existing_membership():
    plan = hard.verified_plan()
    parts = plan["partitions"]
    assert [(p["level16"], p["level17_plus"], p["notes"]) for p in parts.values()] == [
        (63, 34, 222463),
        (8, 4, 19629),
        (5, 4, 15454),
    ]
    ids = sum((r["ids"] for r in parts.values()), [])
    assert len(set(ids)) == len(ids) == 118
    assert 25523 in parts["train"]["ids"]


def test_hard_slice_uses_numeric_metadata_and_checks_all_groups():
    first = dict(id=1, group="a", split="train", difficulty=15.99, level="16+")
    second = dict(first, id=2, difficulty=16, level="IN")
    assert hard.hard_rows([first, second]) == [second]
    with pytest.raises(ValueError, match="group"):
        hard.hard_rows([first, dict(second, split="val")])
    with pytest.raises(ValueError, match="Duplicate"):
        hard.hard_rows([second, second])


@pytest.mark.parametrize(
    "key,value",
    [
        ("fingers", 10),
        ("width_mm", 110),
        ("anatomical", False),
        ("reach_limit", 0),
        ("linked_fingers", False),
        ("hands", False),
    ],
)
def test_reject_easier_hands(key, value):
    with pytest.raises(ValueError, match="profile"):
        hard.check_profile({**hard.PROTECTED, key: value})


def trial(notes, miss):
    return dict(
        id=1,
        group="a",
        status="recorded",
        game=dict(notes=notes, perfect=notes - miss, good=0, bad=0, miss=miss, score=0, max_combo=3),
        performance=dict(frames=70, elapsed_s=1.2, latency_ms=[2, 3, 4], interruptions=0, peak_contacts=2),
        movement=dict(events={}, reaches_over_4_widths_per_s=0),
    )


def test_targets_are_distinct_and_fail_closed():
    assert not hard.statistics([])["mean_target_met"]
    assert hard.statistics([trial(100, 1)])["each_target_met"]
    summary = hard.statistics([trial(100, 0), trial(1000, 20)])
    assert summary["mean_target_met"] and not summary["each_target_met"]
    assert summary["pooled_accuracy_pct"] < 99 and summary["accuracy_at_least_99"] == 1
    assert not hard.statistics([trial(999, 10)])["mean_target_met"]
    assert not hard.statistics([trial(100, 0), dict(status="review")])["mean_target_met"]
