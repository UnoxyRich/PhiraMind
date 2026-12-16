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
