from dataclasses import asdict

import av
import numpy as np
import pytest

from phiramind import frame_log
from phiramind.controller import Tuning
from phiramind.frame_log import ACT, CLEAR, OBSERVE, RELEASE, FrameLog
from phiramind.spec import TAP
from phiramind.vision import Intent
from scripts.contact_log import SEND, encode, event_counts
from scripts.pixel_check import hash_bytes, reproduce, verify
from scripts.results import digest


def test_frame_schedule_preserves_skips_and_empty_release(tmp_path):
    log = FrameLog(True)
    log.mark(2, OBSERVE)
    log.mark(4, OBSERVE)
    log.mark(4, ACT)
    log.mark(6, CLEAR)
    log.mark(6, RELEASE)
    log.mark(7, RELEASE)
    log.save(tmp_path)
    raw = (tmp_path / "screen.steps").read_bytes()
    assert raw == bytes([0, 1, 0, 5, 0, 10, 8])
    frame_log.check(raw, 8, 1)
    for data, frames, actions in [(raw, 6, 1), (raw, 7, 0), (b"", 7, 0), (bytes([1]), 1, 0)]:
        with pytest.raises(ValueError):
            frame_log.check(data, frames, actions)
    for step in (ACT, OBSERVE | ACT | CLEAR, 16):
        with pytest.raises(ValueError):
            frame_log.check(bytes([step, RELEASE]), 2, 1)
    for index, op in ((0, OBSERVE), (6, ACT), (7, 32)):
        with pytest.raises(ValueError):
            log.mark(index, op)
    muted = FrameLog(False)
    muted.mark(400, OBSERVE)
    muted.save(tmp_path)
    assert not muted.data and raw == (tmp_path / "screen.steps").read_bytes()


class BrightPixel:
    """Test double to exercise real MP4 decoding, the controller and both clocks."""

    def __init__(self):
        self.ticks = []
        self.shapes = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def observe(self, frame, ts):
        self.ticks.append(ts)
        self.shapes.append(frame.shape)
        if frame[300, 400, 0] < 150:
            return []
        return [Intent(0.25, 0.75, TAP, 0.03, 0.4, 0.25, 0.75, 0, 0.95, 0.9, 1.0)]


@pytest.mark.parametrize("height,left", [(540, 0), (432, 96)])
def test_movie_schedule_and_packet_reproduction(tmp_path, height, left):
    movie = tmp_path / "standin.mp4"
    with av.open(str(movie), "w") as container:
        stream = container.add_stream("mpeg4", rate=50)
        stream.width, stream.height = 960, height
        stream.pix_fmt = "yuv420p"
        for i, pixel in enumerate([10, 255, 230, 0, 80, 255]):
            frame = av.VideoFrame.from_ndarray(np.full((height, 960, 3), pixel, np.uint8), format="bgr24")
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    sched = tmp_path / "standin.steps"
    sched.write_bytes(bytes([OBSERVE, 0, OBSERVE | ACT, 0, RELEASE | CLEAR]))
    item = dict(
        movie_sha256=digest(movie),
        steps_sha256=digest(sched),
        first_frame_us=1451709,
        frames=6,
        controller_frames=1,
    )
    vision = BrightPixel()
    if left:
        item.update(stream_size=[960, height], playfield_left_px=left)
    cfg = dict(tuning=asdict(Tuning()))
    raw, air, xy = reproduce(movie, sched, item, cfg, (vision, None, None))
    assert vision.ticks == [1.451709, 1.491709]
    assert vision.shapes == [(height, 960 - 2 * left, 3)] * 2
    assert vision.resets == 2
    x = (left + 0.25 * (959 - 2 * left)) / 959
    assert raw == encode(
        [dict(pts=0.04, events=[[0, 0, x, 0.75]]), dict(pts=0.08, events=[[1, 0, x, 0.75]])], 0
    )
    pixel = (288, 323) if left else (240, 404)
    assert xy == [pixel] * 2 and not air
    assert event_counts(raw) == {"DOWN": 1, "UP": 1}
    sent = b"".join(SEND.pack(t, *pixel) for t in (48000, 90000))
    item.update(sha256=hash_bytes(raw), hover_sha256=hash_bytes(air), send_sha256=hash_bytes(sent))
    assert verify(raw, air, xy, item, sent)["presses"] == 1
    if left:
        with pytest.raises(ValueError, match="viewport"):
            reproduce(movie, sched, dict(item, playfield_left_px=0), cfg, (vision, None, None))
        with pytest.raises(ValueError, match="screen size"):
            reproduce(
                movie,
                sched,
                dict(item, stream_size=[960, 540], playfield_left_px=0),
                cfg,
                (vision, None, None),
            )
    for args in ((raw[:-9], air, xy), (raw, b"x", xy), (raw, air, [(241, 404), xy[1]])):
        with pytest.raises(ValueError):
            verify(*args, item, sent)
    sched.write_bytes(sched.read_bytes() + bytes([0]))
    with pytest.raises(ValueError, match="changed"):
        reproduce(movie, sched, item, cfg, (vision, None, None))


@pytest.mark.parametrize(
    ("session", "limit", "width", "presses", "perfect"),
    [
        ("two", 2, 148, 137, 168),
        ("phone", 4, 148, 222, 270),
        ("six", 6, 180, 736, 774),
        ("relay", 8, 210, 222, 270),
    ],
)
def test_studio_profiles_and_physical_checks(session, limit, width, presses, perfect):
    from pathlib import Path

    from phiramind.hands import label
    from phiramind.screen import Viewport
    from scripts.hand_audit import Audit
    from scripts.pixel_check import read_bundle
    from scripts.presses import as_trace, physical_metrics
    from scripts.results import load

    folder = Path(__file__).resolve().parents[1] / "experiments/calibration" / session
    record = read_bundle(folder)
    assert record["tuning"]["width_mm"] == width and record["tuning"]["fingers"] == limit
    assert record["verification"]["presses"] == presses and record["game"]["perfect"] == perfect
    assert record["settings"].get("adapt_light", False) == (session in ("two", "six"))
    audit = Audit()
    audit.add(
        as_trace((folder / "touch.bin").read_bytes(), (folder / "touch.sent").read_bytes()),
        width,
        dispatch=Viewport(960, 540),
    )
    results = audit.result()
    assert not any(results["checks"].values())
    measured = load(folder / "hands.json")
    assert measured["sha256"] == record["trace_sha256"]
    assert physical_metrics(results) == physical_metrics(measured["summary"])
    assert set(results["fingers"]) <= {label(i) for i in range(limit)}
    assert len(results["fingers"]) == min(limit, 6)


def test_portable_relay_fingering_and_duplicate_packet_detection(tmp_path):
    from pathlib import Path
    from shutil import copytree

    from phiramind.chords import MODEL as CHORDS
    from phiramind.screen import Viewport
    from scripts.hand_audit import Audit
    from scripts.pixel_check import read_bundle
    from scripts.presses import as_trace, physical_metrics
    from scripts.results import load

    root = Path(__file__).resolve().parents[1] / "experiments"
    folder = root / "calibration" / "relay"
    record = read_bundle(folder)
    assert record["settings"]["model"] == digest(root / "experience" / "transfer.onnx")
    assert record["settings"]["chords"] == digest(CHORDS)
    assert record["tuning"]["linked_fingers"] and record["tuning"]["timing_history"]
    assert record["game"]["score"] == 1_000_000
    assert record["game"]["notes"] == record["game"]["perfect"] == 270
    assert record["verification"]["packet_pixels_match"]
    audit = Audit()
    raw, sent = (folder / "touch.bin").read_bytes(), (folder / "touch.sent").read_bytes()
    audit.add(as_trace(raw, sent), record["tuning"]["width_mm"], dispatch=Viewport(960, 540))
    summary = audit.result()
    measurements = load(folder / "hands.json")
    assert measurements["sha256"] == record["trace_sha256"]
    assert physical_metrics(measurements["summary"]) == physical_metrics(summary)
    assert summary["stroke_clearance"]["below_pad_spacing"] == 0
    assert sum(summary["checks"].values()) == 0
    assert summary["counts"]["presses"] == record["verification"]["presses"]
    assert summary["counts"]["left"] == 111 and summary["counts"]["presses"] == 222
    assert summary["counts"]["combined_flick_holds"] == 4
    assert summary["counts"]["quick_repeats"] == summary["counts"]["alternated_repeats"] > 0
    other = copytree(folder, tmp_path / "altered")
    (other / "touch.sent").write_bytes(sent + sent[-8:])
    with pytest.raises(ValueError):
        read_bundle(other)
