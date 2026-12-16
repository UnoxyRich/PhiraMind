import json
import subprocess
import sys

import numpy as np

from phiramind.play import DEFAULT_MODEL
from phiramind.vision import Perception


def test_packaged_vision_policy_declares_deployment_abi():
    agent = Perception(DEFAULT_MODEL)
    inputs = agent.session.get_inputs()
    output = agent.session.get_outputs()
    assert [p.name for p in inputs] == ["frames"]
    assert inputs[0].shape == [1, 9, 144, 256]
    assert output[0].shape == [1, 15, 36, 64]
    assert agent.predict(np.zeros((144, 256, 9), np.uint8)) == []


def test_live_import_has_no_offline_teacher_or_training_dependencies():
    cmd = "import json,sys,phiramind.play; print(json.dumps(list(sys.modules)))"
    names = json.loads(subprocess.check_output([sys.executable, "-c", cmd], text=True))
    forbidden = {
        "torch",
        "cv2",
        "phiramind.motion",
        "phiramind.samples",
        "phiramind.episodes",
        "phiramind.rewards",
        "phiramind.audit",
        "phiramind.collect",
    }
    assert not set(names).intersection(forbidden)


def test_time_window_is_causal_in_bgr_and_clears_on_stalls():
    # Use a separate process so OpenCV's independent FFmpeg build is never mixed with PyAV here.
    script = """
import json,numpy as np
from phiramind.play import DEFAULT_MODEL
from phiramind.vision import Perception
p=Perception(DEFAULT_MODEL)
p.predict=lambda x:x[0,0].tolist()
def feed(t,b):
    frame=np.full((540,960,3),[b,b+1,b+2],dtype=np.uint8)
    return p.observe(frame,t)
feed(0,10)
feed(0.05,20)
print(json.dumps([feed(0.10,30),feed(1.0,40)]))
"""
    a, b = json.loads(subprocess.check_output([sys.executable, "-c", script], text=True))
    np.testing.assert_allclose(a, [10, 11, 12, 20, 21, 22, 30, 31, 32], atol=1)
    np.testing.assert_allclose(b, [40, 41, 42] * 3, atol=1)


def test_fitted_q_uses_the_shipped_vision_weights_and_training_split():
    import hashlib
    from pathlib import Path

    from phiramind.timing import FEATURES, Timing

    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "experiments/timing/fit.json").read_text())
    assert hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest() == report["vision"]
    assert report["train_charts"] == 1087 and report["validation_charts"] == 116
    assert report["best"]["mean_return"] > report["baseline"]["mean_return"]
    values = Timing(DEFAULT_MODEL.with_name("timing.npz")).values(np.zeros((4, FEATURES)))
    assert values.shape == (4, 2) and np.isfinite(values).all()


def test_player_and_demo_share_motion_controls_and_learned_threshold():
    import argparse

    import pytest

    from phiramind.play import FITTED_TIMING, add_policy_options, policy_args

    parser = argparse.ArgumentParser()
    add_policy_options(parser)
    learned = policy_args(parser, ["--timing"])
    assert learned.timing == FITTED_TIMING and learned.threshold == 0.30
    assert learned.q_margin == -0.025 and learned.repeat_ms == 65
    fixed = policy_args(parser, ["--fixed"])
    assert fixed.timing is None and fixed.threshold == 0.48
    assert fixed.q_margin == 0.0 and fixed.repeat_ms == 79
    assert fixed.confirm_holds and fixed.fingers == 8 and fixed.reach_limit == 3.8
    for cfg in (learned, fixed, policy_args(parser, [])):
        assert cfg.hands and cfg.anticipate and cfg.smooth_landings and cfg.linked_fingers
        assert cfg.timing_history and cfg.merge_flicks and cfg.drag_confidence == 0.77
    explicit = policy_args(
        parser, ["--timing", "--threshold", ".31", "--no-confirm-holds", "--reach-limit", "0"]
    )
    assert explicit.threshold == 0.31 and not explicit.confirm_holds and explicit.reach_limit == 0
    for invalid in [
        ["--q-margin", "nan"],
        ["--lead-ms", "199"],
        ["--repeat-ms", "-1"],
        ["--repeat-ms", "nan"],
        ["--reach-limit", "-1"],
        ["--threshold", "0"],
        ["--drag-confidence", "nan"],
        ["--drag-confidence", "1.3"],
    ]:
        with pytest.raises(SystemExit):
            policy_args(parser, invalid)


def test_packaged_patch_network_reads_only_current_non_sustain_crops():
    import hashlib
    from dataclasses import replace
    from pathlib import Path

    from phiramind.chords import MODEL, Chords, crop
    from phiramind.spec import FLICK, SUSTAIN
    from phiramind.vision import Intent

    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "experiments/chords/fit.json").read_text())
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == report["onnx_sha256"]
    assert (
        hashlib.sha256((root / "experiments/chords/best.pt").read_bytes()).hexdigest()
        == report["pt_sha256"]
    )
    assert report["train_charts"] == 1086 and report["validation_charts"] == 116
    net = Chords()
    image = np.random.default_rng(1).integers(256, size=(144, 256, 3), dtype=np.uint8)
    np.testing.assert_array_equal(crop(image, 0.5, 0.5, 0), image[48:96, 104:152])
    note = Intent(0.5, 0.5, FLICK, 0.08, 0.4, 0.52, 0.62, 0, 0.95, 0.88, 0.99)
    excluded = [replace(note, kind=SUSTAIN), replace(note, eta=0.3), replace(note, score=0.29)]
    assert net.scores(image, excluded) == []
    pairs = net.scores(image, [note, *excluded, replace(note, x=0.02, y=0.97, angle=1.3)])
    assert [i for i, _ in pairs] == [0, 4]
    assert all(0 <= p <= 1 for _, p in pairs)


def test_bright_field_transform_is_selective_and_preserves_note_colors():
    from phiramind.vision import adaptive_contrast

    for value in [[50, 40, 50], [242, 178, 179], [255, 255, 255]]:
        regular = np.full((144, 256, 3), value, dtype=np.uint8)
        assert adaptive_contrast(regular) is regular
    wash = np.full((144, 256, 3), [205, 201, 195], dtype=np.uint8)
    wash[:2] = 255
    wash[60:64, 88:118] = [220, 157, 67]
    wash[75:79, 164:194] = [87, 158, 240]
    adjusted = adaptive_contrast(wash)
    assert adjusted.shape == wash.shape and adjusted.dtype == np.uint8
    assert adjusted[15, 7].max() < 128 and wash[15, 7].min() == 195
    assert np.array_equal(adjusted[:2], wash[:2])
    assert np.array_equal(adjusted[60, 88:118], wash[60, 88:118])
    assert np.array_equal(adjusted[75, 164:194], wash[75, 164:194])
