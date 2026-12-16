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


def test_replay_letterboxes_wide_screens_and_matches_contact_locations():
    from phiramind.replay import LEFT, TOP, fitted_region

    assert fitted_region((960, 540)) == (LEFT, TOP, 960, 540)
    assert fitted_region((1200, 540)) == (LEFT, TOP + 54, 960, 432)
    assert fitted_region((800, 600)) == (LEFT + 120, TOP, 720, 540)
    rows = [dict(pts=0, gestures=[[0, 1, 0.3, 0, 0.05, 0.94]], events=[[0, 1, 0.3, 0]], ms=2.3)]
    overlay = Overlay(rows, template("Wide", "Android"))
    overlay.paint(Image.new("RGB", (1200, 540)), 0)
    assert overlay.contacts[1].points[-1] == (0, LEFT + round(0.3 * 959), TOP + 54)


def test_hovers_are_visually_distinct_and_expire_without_creating_touches():
    rows = [dict(pts=1, gestures=[], ms=3, events=[], hover=[[0, 0.25, 0.7]])]
    overlay = Overlay(rows, template("Hands", "Android", show_hover=True))
    frame = Image.new("RGB", (960, 540))
    pre = np.asarray(overlay.paint(frame, 0.9))
    now = np.asarray(overlay.paint(frame, 1.03))
    after = np.asarray(overlay.paint(frame, 1.1))
    assert np.any(pre[420:490, 230:305] != now[420:490, 230:305])
    assert np.array_equal(pre[420:490, 230:305], after[420:490, 230:305])
    assert not overlay.contacts and not sum(overlay.counts)
