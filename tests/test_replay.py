import numpy as np
from PIL import Image

from phiramind.replay import Overlay, template


def test_replay_does_not_look_ahead_or_modify_raw_gameplay():
    rows = [
        dict(pts=1.0, gestures=[[3, 2, 0.1, 0.8, 0.05, 0.9]], events=[[0, 2, 0.1, 0.8]], ms=2.0),
        dict(pts=1.1, gestures=[[3, 2, 0.3, 0.8, 0.04, 0.9]], events=[[2, 2, 0.3, 0.8]], ms=3.0),
        dict(pts=1.2, gestures=[], events=[[1, 2, 0.3, 0.8]], ms=2.5),
    ]
    overlay = Overlay(rows, template("Test", "Android"))
    frame = Image.new("RGB", (960, 540))
    image = overlay.paint(frame, 1.05)
    assert image.size == (1280, 720) and len(overlay.contacts) == 1
    assert sum(overlay.counts) == 1
    overlay.paint(frame, 1.21)
    assert not overlay.contacts and sum(overlay.counts) == 2
    assert not np.asarray(frame).any()
