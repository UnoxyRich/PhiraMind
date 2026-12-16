from dataclasses import replace

import pytest

from scripts.pairs import build, captured, match


def test_contact_pairing_uses_time_and_position_instead_of_pointer_order(tmp_path):
    _, tablet, _ = captured("relay", tmp_path, "Finger-study")
    _, phone, _ = captured("phone", tmp_path, "Phone-study")
    pairs = match(tablet, phone)
    assert len(pairs) == 214
    assert sum(a.finger != b.finger for a, b in pairs) == 38
    assert any(a.number != b.number for a, b in pairs)
    assert all(a.kind == b.kind != "drag" for a, b in pairs)
    assert all(a.finger[0] == b.finger[0] for a, b in pairs)
    with pytest.raises(ValueError, match="Non-unique"):
        match(tablet, [*phone, replace(phone[9], number=500)])
    with pytest.raises(ValueError, match="missing"):
        match(tablet, phone[:-1])


def test_pairing_preserves_host_distances_and_works_without_video(tmp_path):
    dest = tmp_path / "compare.html"
    data = build(dest)
    assert dest.read_text().startswith("<!doctype html>")
    assert not data["tablet"]["movie"] and not data["phone"]["movie"]
    assert data["tablet"]["drags"] == data["phone"]["drags"] == 8
    flick = next(p for p in data["rows"] if p["tablet"]["number"] == 81)
    assert flick["kind"] == "flick" and flick["changed"]
    for k, finger, reach in (("tablet", "R2", 1.117), ("phone", "R1", 37.35)):
        sample = flick[k]
        assert sample["finger"] == finger and sample["reach"] == reach
        assert sample["gap"] >= sample["minimum"] > 0
        assert sample["previous"] and len(sample["points"]) > 1
    (tmp_path / "Evidence").mkdir()
    (tmp_path / "Evidence/Finger-study.mp4").write_bytes(b"other recording")
    with pytest.raises(ValueError, match="different recording"):
        build(dest)


def test_community_alignment_ignores_first_press_and_requires_mutual_uniqueness(tmp_path):
    from scripts.song_pairs import align, pair_song

    big, tablet, series = captured("relay", tmp_path, "Finger-study")
    small, phone, other = captured("phone", tmp_path, "Phone-study")
    keep = [replace(p, video_us=p.video_us + 240_000) for p in phone[1:]]
    shift, paired = align(tablet, keep)
    assert abs(shift - (phone[0].video_us + 240_000 - tablet[0].video_us)) < 30_000
    assert len(paired) > 200 and all(p.kind != "drag" for p, q in paired)
    first, second = paired[0]
    for side, extra in ((tablet, first), (keep, second)):
        duplicate = replace(extra, number=9999)
        side.insert(side.index(extra), duplicate)
        _, filtered = align(tablet, keep)
        assert all(p != first and q != second for p, q in filtered)
        side.remove(duplicate)
    with pytest.raises(ValueError, match="order"):
        align(tablet, list(reversed(keep)))
    assert align([], keep) == (None, [])
    song, stat = pair_song(dict(id=123, name="One"), (big, tablet[:3], series), (small, phone[:3], other))
    assert not stat["usable"] and not song["rows"]


def test_two_profile_evidence_can_rebuild_the_song_comparison(tmp_path):
    from scripts.results import load
    from scripts.song_pairs import MATCHED, overview

    result = overview(tmp_path)
    summary = result["summary"]
    assert summary == load(MATCHED / "summary.json")
    assert summary["phone_minus_tablet"]["pairs"] == 22
    assert (summary["aligned_songs"], summary["matched"], summary["changed"]) == (21, 15094, 5885)
    assert [r["id"] for r in summary["charts"] if not r["usable"]] == [51450]
    assert all(s["phone"]["movie"] is s["tablet"]["movie"] is None for s in result["songs"])


@pytest.mark.parametrize(
    ("profile", "frames", "events", "presses"),
    [("phone", 188805, 73687, 19545), ("tablet", 199955, 77995, 20149)],
)
def test_all_profile_recordings_reproduce_the_pixel_ledger(profile, frames, events, presses):
    from scripts.check_release import check_pixels
    from scripts.results import load
    from scripts.song_pairs import MATCHED

    folder = MATCHED / profile
    index = load(folder / "index.json")
    assert len(index["charts"]) == 22
    result = check_pixels(folder, index, load(MATCHED / f"{profile}-verified.json"))
    assert (result["controller_frames"], result["events"], result["presses"]) == (frames, events, presses)


def test_only_known_checked_recordings_can_be_served(tmp_path):
    import json

    from scripts.results import digest
    from scripts.song_pairs import movie

    folder = tmp_path / "tablet"
    folder.mkdir()
    path = folder / "26.mp4"
    path.write_bytes(b"recorded-media")
    (folder / "index.json").write_text(json.dumps({"charts": [dict(id=26, movie_sha256=digest(path))]}))
    assert movie("tablet", 26, tmp_path, tmp_path) == path
    assert movie("../tablet", 26, tmp_path, tmp_path) is None
    assert movie("tablet", 27, tmp_path, tmp_path) is None
    path.write_bytes(b"modified")
    assert movie("tablet", 26, tmp_path, tmp_path) is None
    path.rename(tmp_path / "moved")
    path.symlink_to(tmp_path / "moved")
    assert movie("tablet", 26, tmp_path, tmp_path) is None
