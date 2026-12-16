import pytest

from phiramind.motion import manifest
from scripts import capture_training as capture


def test_stratified_capture_cannot_mix_song_groups_or_access_validation(monkeypatch, tmp_path):
    plan = capture.load(capture.PLAN)
    rows = capture.select(manifest(capture.LOCK, "train"))
    assert len(rows) == len({r["group"] for r in rows}) == 72
    assert plan["ids"] == [r["id"] for r in rows]
    assert plan["expected_notes"] == sum(r["notes"] for r in rows)
    assert sorted(i for a in plan["shards"] for i in a["ids"]) == plan["ids"]
    with pytest.raises(ValueError, match="Only training"):
        capture.select(manifest(capture.LOCK, "val"))

    monkeypatch.setattr(capture, "check_device", lambda serial: pytest.fail("Device touched"))
    model = tmp_path / "v"
    model.write_bytes(b"vision")
    timing = tmp_path / "t"
    timing.write_bytes(b"timing")
    with pytest.raises(ValueError, match="weights"):
        capture.capture(plan, "anything", 1, tmp_path, tmp_path, model, timing)
    plan.update(vision=capture.digest(model), timing=capture.digest(timing))
    plan["ids"][0] = manifest(capture.LOCK, "test")[0]["id"]
    with pytest.raises(ValueError, match="IDs"):
        capture.capture(plan, "anything", 1, tmp_path, tmp_path, model, timing)
