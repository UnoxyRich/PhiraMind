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
