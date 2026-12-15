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
