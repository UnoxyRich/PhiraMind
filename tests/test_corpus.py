import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from phiramind.collect import verify_package
from phiramind.motion import manifest
from phiramind.samples import sample_ticks, window
from scripts.check_library import check
from scripts.results import digest


def test_offline_collection_check_includes_rejected_charts(tmp_path):
    folder = tmp_path / "packages"
    folder.mkdir()
    rows = []
    for key in (5, 19):
        package = folder / f"{key}.pez"
        with ZipFile(package, "w") as z:
            z.writestr("example.json", json.dumps({"ticks": list(range(key + 10))}))
        rows.append(verify_package(package, {"id": key}))
    lock = tmp_path / "manifest.jsonl"
    index = tmp_path / "downloads.jsonl"
    library = tmp_path / "library.csv"
    lock.write_text(json.dumps(rows[0]) + "\n")
    index.write_text("".join(json.dumps(r) + "\n" for r in rows))
    library.write_text("id\n5\n19\n")
    corpus = dict(
        library_sha256=digest(library),
        manifest_sha256=digest(lock),
        downloads_sha256=digest(index),
        distinct_downloads=2,
        retained=1,
        omitted={"sample_limit": [19]},
    )
    (tmp_path / "training.json").write_text(json.dumps({"corpus": corpus}))
    assert check(tmp_path, lock) == dict(
        verified=2, retained=1, excluded=[19], bytes=sum(row["size"] for row in rows)
    )
    with ZipFile(package, "a") as z:
        z.writestr("change", "unexpected")
    with pytest.raises(ValueError, match="Archive checksum mismatch for 19"):
        check(tmp_path, lock)
    package.unlink()
    with pytest.raises(ValueError, match="Missing original package"):
        check(tmp_path, lock)
    assert not package.exists()
    index.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="library index"):
        check(tmp_path, lock)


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
    directory = Path(__file__).resolve().parents[1] / "experiments/visual"
    for stage in json.loads((directory.parent / "training.json").read_text())["vision"]:
        name = stage.get("rendered_stage", stage["stage"])
        reports = json.loads((directory / (name + "-examples.json")).read_text())
        assert [row["split"] for row in reports] == ["train", "val"]
        assert [row["charts"] for row in reports] == [1087, 116]
        assert reports[0]["examples"] == 1087 * 96
        assert reports[0]["negative_only_charts"] == [16711]
        assert reports[0]["visible_labels"] > 500_000
        assert all(len(row["reproduced_windows"]) == 9 for row in reports)


def test_playable_labels_leave_decoy_pixels_intact():
    from phiramind import motion as m
    from phiramind import samples as s

    rows = np.zeros((2, 20), dtype=np.float32)
    rows[:, m.UID] = [6, 9]
    rows[:, m.X] = [0.25, 0.75]
    rows[:, m.Y] = 0.5
    rows[:, m.ETA] = 0.05
    rows[:, [m.ALPHA, m.SCALE]] = 1
    rows[1, m.FAKE] = 1
    texture = np.ones((8, 32, 4), dtype="f")
    texture[:, :, :3] *= 160
    pack = {(0, False, 0): (texture, 32, 8)}
    style = ((230, 230, 230), 1, 0, 0, 0, -0.08, False, False)
    bg = np.zeros((s.H, s.W, 3), dtype="f")
    visible, all_notes = s.render(rows, pack, bg, style, 0)
    same, playable = s.render(rows, pack, bg, style, 0, playable_only=True)
    np.testing.assert_array_equal(visible, same)
    assert (same[s.HEIGHT // 2, 3 * s.WIDTH // 4] == 160).all()
    assert all_notes[all_notes[:, 2] >= 0, -1].tolist() == [6, 9]
    assert playable[playable[:, 2] >= 0, -1].tolist() == [6]


def test_extra_decoy_sampling_keeps_anchors_and_rests_and_ignores_invisible_cues():
    from phiramind import motion as m

    a = np.zeros((40, 20), dtype="f")
    a[:, m.FRAME] = np.arange(40) + 1000
    a[:, m.FAKE] = 1
    a[0, [m.FRAME, m.FAKE]] = [100, 0]
    a[1:, m.ETA] = 0.07
    a[:, [m.X, m.Y]] = 0.5
    a[:, [m.ALPHA, m.SCALE]] = 1
    a[31:, m.ALPHA] = 0

    def ticks(mine):
        return sample_ticks(a, 96, np.random.default_rng(400), include_decoys=mine)

    before, after = ticks(False), ticks(True)
    np.testing.assert_array_equal(after, ticks(True))
    added = after[after != before]
    assert len(added) == len(set(added)) == 4
    assert (added >= 1001).all() and (added <= 1030).all()
    np.testing.assert_array_equal(before[:48], after[:48])
    np.testing.assert_array_equal(before[-10:], after[-10:])
    a[1:, m.ALPHA] = 0
    np.testing.assert_array_equal(before, ticks(True))
