"""Independent checks using the compact hand states collected on Android."""

import json
import shutil

import pytest

from phiramind.body import AIR_SPEED, CYCLE, WRIST_SPEED, Body
from scripts import hand_view
from scripts.contact_log import ACTION, POSE, encode_poses
from scripts.pixel_check import read_bundle, viewport
from scripts.pose_audit import audit, bundle

SOURCE = hand_view.PHYSICAL / "live-two"


def test_encoding_preserves_submillimetre_motion_and_rejects_ambiguous_states():
    b = Body(148)
    sample = dict(pts=1.125, pose=b.snapshot())
    encoded = encode_poses([sample, sample], 1)
    assert POSE.unpack(encoded) == (125000, *b.snapshot())
    with pytest.raises(ValueError, match="Two different"):
        encode_poses([sample, dict(sample, pose=[1.0] * 32)], 1)
    with pytest.raises(ValueError, match="invalid"):
        encode_poses([dict(sample, pose=[float("nan")] * 32)], 1)
    with pytest.raises(ValueError, match="outside"):
        encode_poses([sample], 2)


@pytest.mark.parametrize("key", list(hand_view.LIVE))
def test_whole_hand_limits_hold_on_both_recording_and_dispatch_clocks(key):
    folder = hand_view.PHYSICAL / key
    data = read_bundle(folder)
    report = bundle(folder)
    t = data["tuning"]
    assert t["anatomical"] and t["hands"]
    assert report["presses"] == data["verification"]["presses"]
    assert report["packets"] == data["verification"]["events"]
    assert report["poses"] >= data["item"]["controller_frames"]
    assert 1 <= report["peak_contacts"] <= t["fingers"]
    assert report["minimum_clearance_mm"] >= 0.08999
    assert report["minimum_cycle_ms"] >= 1000 * min(CYCLE) - 0.001
    assert report["minimum_dwell_ms"] >= 34
    assert report["minimum_repeat_lift_mm"] >= 2.35 - 1e-5
    assert report["peak_wrist_mm_s"] <= WRIST_SPEED + 0.1
    assert report["peak_tip_mm_s"] <= AIR_SPEED + 0.1
    assert report["max_rounding_mm"] <= 0.16
    if key == "live-eight":
        assert report["peak_contacts"] == 8 and len(report["per_finger"]) == 8


def test_cannot_substitute_a_pose_log_or_another_solver(tmp_path):
    dest = tmp_path / "run"
    shutil.copytree(SOURCE, dest)
    meta = dest / "session.json"
    data = json.loads(meta.read_text())
    data["settings"]["hand"] = "0" * 64
    meta.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="solver differs"):
        read_bundle(dest)
    (dest / "hands.pose").write_bytes(b"")
    with pytest.raises(ValueError, match="poses changed"):
        read_bundle(dest)


def test_a_missing_or_impossible_pose_cannot_validate_a_down_packet():
    doc = read_bundle(SOURCE)
    raw = (SOURCE / "touch.bin").read_bytes()
    sent = (SOURCE / "touch.sent").read_bytes()
    motion = (SOURCE / "hands.pose").read_bytes()
    at = ACTION.unpack_from(raw)[0]
    offset = next(i for i in range(0, len(motion), POSE.size) if POSE.unpack_from(motion, i)[0] == at)

    def check(tape):
        audit(tape, raw, sent, viewport(doc["item"]), 148, 2)

    with pytest.raises(ValueError, match="Invalid articulated"):
        check(motion[:-1])
    with pytest.raises(ValueError, match="Unordered"):
        check(motion[:offset] + motion[offset - POSE.size :])
    position = list(POSE.unpack_from(motion, offset))
    position[1:5] = position[5:9]  # both palms in the same place
    with pytest.raises(ArithmeticError, match="Invalid pose"):
        check(motion[:offset] + POSE.pack(*position) + motion[offset + POSE.size :])
    with pytest.raises(ValueError, match="Missing release"):
        check(motion[:offset])


@pytest.mark.skipif(not (shutil.which("node") and shutil.which("c++")), reason="Requires Node and C++")
def test_actual_skinned_triangles_during_eight_way_contact():
    from scripts.surface_audit import audit as skin

    report = skin([hand_view.calibration("live-eight")], start=78.76, seconds=0.5, fps=120)
    (run,) = report["runs"]
    assert run["recorded"] and run["frames"] >= 60
    assert run["min_skin_z_mm"] >= -0.05
    assert 0 < run["max_planted_skin_distance_mm"] <= 0.08
    assert run["min_capsule_gap_mm"] >= 0.08999
    assert report["intersections"] == 0
