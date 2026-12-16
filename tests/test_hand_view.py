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
    assert {row["key"] for row in bank} == {"six", "two", "phone", "relay", "wide", "44539", "24135"}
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
    assert summary["sessions"] == 7
    assert summary["max_error_mm"] < 0.001
    assert summary["max_bone_error_mm"] < 0.000001
    runs = {r["key"]: r for r in summary["runs"]}
    assert runs["six"]["presses"] == 736
    assert runs["44539"]["peak"] == 8
    assert runs["two"]["peak"] == 2
    assert runs["phone"]["presses"] == 222
