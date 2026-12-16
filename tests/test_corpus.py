from collections import Counter
from pathlib import Path

import numpy as np

from phiramind.motion import manifest
from phiramind.samples import sample_ticks, window


def test_published_manifest_is_grouped_and_disjoint():
    rows = manifest(Path(__file__).resolve().parents[1] / "experiments/manifest.jsonl")
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["sha256"] for r in rows}) == len(rows)
    assert all(sum(r["counts"]) == r["notes"] for r in rows)
    counts = Counter(r["split"] for r in rows)
    assert counts["train"] >= 900 and counts["val"] > 0 and counts["test"] > 0
    for field in ("events", "audio", "group"):
        split = {}
        for r in rows:
            if r[field]:
                assert split.setdefault(r[field], r["split"]) == r["split"]


def test_sampler_is_reproducible_and_windows_causal():
    rows = np.zeros((3, 20), dtype=np.float32)
    rows[:, 0] = [100, 150, 150]
    rows[:, 4] = [0, 0, 2]
    first = sample_ticks(rows, 24, np.random.default_rng(27))
    second = sample_ticks(rows, 24, np.random.default_rng(27))
    np.testing.assert_array_equal(first, second)
    assert len(window(rows, rows[:, 0], 150)) == 2
    assert len(window(rows, rows[:, 0], 149)) == 0


def test_flash_history_is_causal_and_repeatable():
    from phiramind.motion import END, ETA, FAKE, FRAME, KIND
    from phiramind.samples import flash_at, flash_schedule

    a = np.zeros((33, 20), dtype=np.float32)
    a[:, FRAME] = np.arange(33)
    a[:, ETA] = -a[:, FRAME] / 60
    a[:, END] = 0.4 + a[:, ETA]
    a[:, KIND] = 1
    flashes = flash_schedule(a)
    assert flashes[:, 0].tolist() == [0, 9, 18]
    assert flash_at(flashes, 10)[:, 0].tolist() == [0, 9]
    assert flash_at(flashes, 31)[:, 0].tolist() == [9, 18]
    a[:, FAKE] = 1
    assert len(flash_schedule(a)) == 0


def test_decorative_negatives_are_seeded_and_keep_background_intact():
    from phiramind.augment import decorate

    base = np.full((288, 512, 3), 37, dtype="f")
    for seed in range(6):
        a = decorate(base, np.random.default_rng(seed))
        b = decorate(base, np.random.default_rng(seed))
        np.testing.assert_array_equal(a, b)
        assert a.shape == base.shape and a.std() > 0.5
        assert (base == 37).all()


def test_group_split_is_reproducible_from_the_original_metadata():
    from phiramind.motion import split_groups

    records = manifest(Path(__file__).resolve().parents[1] / "experiments/manifest.jsonl")
    computed = [dict(r) for r in records]
    split_groups(computed)
    assert records == computed
    assert all(len(r["package_sha256"]) == 64 for r in records)


def test_each_stage_contains_all_training_and_validation_charts():
    import json

    directory = Path(__file__).resolve().parents[1] / "experiments/visual"
    for name in (
        stage["stage"] for stage in json.loads((directory.parent / "training.json").read_text())["vision"]
    ):
        reports = json.loads((directory / (name + "-examples.json")).read_text())
        assert [row["split"] for row in reports] == ["train", "val"]
        assert [row["charts"] for row in reports] == [1087, 116]
        assert reports[0]["examples"] == 1087 * 96
        assert reports[0]["negative_only_charts"] == [16711]
        assert reports[0]["visible_labels"] > 500_000
        assert all(len(row["reproduced_windows"]) == 9 for row in reports)
