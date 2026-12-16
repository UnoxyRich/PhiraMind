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
    assert learned.timing == FITTED_TIMING and learned.threshold == 0.22
    fixed = policy_args(parser, ["--fixed"])
    assert fixed.timing is None and fixed.threshold == 0.48
    assert fixed.confirm_holds and fixed.fingers == 8 and fixed.reach_limit == 3.8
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
