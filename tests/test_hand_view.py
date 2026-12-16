"""Check the model, replay assembly and joint fit independently of the game."""

import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from scripts import hand_view

ROOT = Path(__file__).resolve().parents[1]


def test_standalone_replay_works_without_media_and_never_inlines_metadata_as_code(tmp_path):
    bank = hand_view.sessions(tmp_path, featured=True)
    assert {row["key"] for row in bank} == set(hand_view.LIVE) | {
        "six",
        "two",
        "phone",
        "relay",
        "wide",
        "44539",
        "24135",
    }
    assert bank[0]["key"] in hand_view.LIVE
    assert all(("pose" in r["replay"]) == (r["key"] in hand_view.LIVE) for r in bank)
    assert not any(row["clip"] for row in bank)
    label = "</script><script>window.untrusted=true</script>"
    bank[0]["title"] = label
    html = hand_view.page(bank)
    assert label not in html
    assert 'id="archive"' in html and 'id="mesh"' in html and 'src="http' not in html
    assert "The MIT License" in html
    (tmp_path / "Evidence").mkdir()
    (tmp_path / "Evidence/Six-finger-study.mp4").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="Unexpected game capture"):
        hand_view.calibration("six", tmp_path)
    assert hand_view.source("../../.git/config") is None


def test_model_has_a_rigged_five_finger_hand_and_an_unnormalized_index_buffer():
    raw = (hand_view.ASSETS / "hand.glb").read_bytes()
    signature, version, size, n, chunk = struct.unpack_from("<4s4I", raw)
    assert (signature, version, size, chunk) == (b"glTF", 2, len(raw), 0x4E4F534A)
    doc = json.loads(raw[20 : 20 + n])
    assert len(doc["skins"][0]["joints"]) == 22
    assert [j["name"] for j in doc["nodes"] if j["name"].endswith(".Pad")] == [
        "Index.Pad",
        "Middle.Pad",
        "Ring.Pad",
        "Little.Pad",
        "Thumb.Pad",
    ]
    assert len(doc["meshes"][0]["primitives"]) == 2
    for mesh in doc["meshes"][0]["primitives"]:
        assert {"NORMAL", "POSITION", "JOINTS_0", "WEIGHTS_0"} <= mesh["attributes"].keys()
        assert not doc["accessors"][mesh["indices"]].get("normalized", False)


@pytest.mark.skipif(not shutil.which("node"), reason="Node is required for the independent joint audit")
def test_bimanual_replay_preserves_contact_pixels_and_bone_lengths(tmp_path):
    bank = hand_view.sessions(tmp_path, featured=True)
    data = subprocess.run(
        ["node", str(ROOT / "tools/hands/audit.mjs")],
        input=json.dumps(bank),
        text=True,
        capture_output=True,
        check=True,
        timeout=75,
    )
    summary = json.loads(data.stdout)
    assert summary["sessions"] == 7 + len(hand_view.LIVE)
    assert summary["max_recorded_error_mm"] < 0.16
    assert summary["max_target_error_mm"] < 0.001
    assert all(r["min_capsule_gap_mm"] >= 0.08999 for r in summary["runs"])
    assert summary["max_bone_error_mm"] < 0.000001
    runs = {r["key"]: r for r in summary["runs"]}
    for key in hand_view.LIVE:
        assert runs[key]["recorded"] and runs[key]["limited_targets"] == 0
    assert runs["six"]["presses"] == 736
    assert runs["six"]["limited_targets"] > 0
    assert not runs["six"]["recorded"]
    assert runs["44539"]["peak"] == 8
    assert runs["two"]["peak"] == 2
    assert runs["phone"]["presses"] == 222


@pytest.mark.skipif(not shutil.which("node"), reason="Node is required to bake keyframes")
def test_exported_glb_animates_independent_hands_and_lands_at_the_contact_markers(tmp_path):
    import numpy as np

    from scripts.hand_export import export

    path = tmp_path / "chord.glb"
    meta = export(path, key="live-eight", start=78.926, seconds=0.37, fps=30)
    assert meta["motion_source"] == "recorded"
    assert meta["fingers"] == 8 and meta["samples"] > 12
    raw = path.read_bytes()
    signature, version, size, n, chunk = struct.unpack_from("<4s4I", raw)
    assert (signature, version, size, chunk) == (b"glTF", 2, len(raw), 0x4E4F534A)
    doc = json.loads(raw[20 : 20 + n])
    assert len(doc["skins"]) == 2
    assert not set(doc["skins"][0]["joints"]).intersection(doc["skins"][1]["joints"])
    assert len(doc["animations"]) == 1
    assert not doc.get("images")
    nodes = doc["nodes"]
    names = {o["name"]: i for i, o in enumerate(nodes)}
    parents = {k: i for i, node in enumerate(nodes) for k in node.get("children", [])}

    def floats(idx, width):
        accessor = doc["accessors"][idx]
        view = doc["bufferViews"][accessor["bufferView"]]
        return np.frombuffer(
            raw, dtype="<f4", count=accessor["count"] * width, offset=28 + n + view["byteOffset"]
        ).reshape(-1, width)

    animation = doc["animations"][0]
    for channel in animation["channels"]:
        target = channel["target"]
        sampler = animation["samplers"][channel["sampler"]]
        times = floats(sampler["input"], 1).ravel()
        assert np.all(np.diff(times) > 0)
        field = target["path"]
        data = floats(sampler["output"], 4 if field == "rotation" else 3)
        assert len(times) == len(data)
        if field == "rotation":
            assert np.max(np.abs(np.linalg.norm(data, axis=1) - 1)) < 1e-5
            assert np.all((data[1:] * data[:-1]).sum(axis=1) >= -1e-6)
        nodes[target["node"]][field] = data[0]

    def world(idx):
        # Compose the baked child transforms independently of the JavaScript solver.
        p = np.array(nodes[idx]["translation"], dtype=float)
        while idx in parents:
            idx = parents[idx]
            x, y, z, w = nodes[idx]["rotation"]
            q = np.array([x, y, z])
            p += 2 * np.cross(q, np.cross(q, p) + w * p)
            p += nodes[idx]["translation"]
        return p

    for side in ("Right", "Left"):
        for finger in ("Index", "Middle", "Ring", "Little"):
            name = f"{side} {finger} contact"
            ring = nodes[names[name]]
            assert np.all(ring["scale"] == 1)
            pad = world(names[f"{finger}.Pad.{side[0]}"])
            assert np.allclose(pad[[0, 2]], ring["translation"][[0, 2]], atol=2e-6)
            assert 0.004 < pad[1] < 0.007
    if shutil.which("c++"):
        from scripts.baked_audit import audit

        report = audit(path)
        assert report["peak_contacts"] == 8
        assert report["intersections"] == 0
        assert report["min_skin_z_mm"] > -0.05
        assert report["max_marker_error_mm"] < 0.05


def test_export_rejects_bad_destinations_and_invalid_timing(tmp_path):
    from scripts.hand_export import export

    with pytest.raises(ValueError, match="destination"):
        export(tmp_path / "x.html")
    with pytest.raises(ValueError, match="seconds"):
        export(tmp_path / "x.glb", seconds=-1)
    with pytest.raises(ValueError, match="source mesh"):
        export(hand_view.ASSETS / "hand.glb")
