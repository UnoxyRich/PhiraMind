"""ADB + scrcpy 4.1 transport. Video travels out, independent finger events go in."""

from __future__ import annotations

import contextlib
import enum
import os
import secrets
import socket
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

APP = "org.flos.phira"
VERSION = "4.1"
SESSION = 1 << 63
CONFIG = 1 << 62
TIME_MASK = (1 << 61) - 1


class Phase(enum.IntEnum):
    DOWN = 0
    UP = 1
    MOVE = 2


@dataclass(frozen=True, slots=True)
class Touch:
    phase: Phase
    finger: int
    x: float
    y: float

    def encode(self, width, height):
        if not (0 <= self.x <= 1 and 0 <= self.y <= 1 and 0 <= self.finger < 10):
            raise ValueError("Invalid pointer or normalized coordinates")
        return struct.pack(
            ">BBQiiHHHII",
            2,
            self.phase,
            self.finger,
            round(self.x * (width - 1)),
            round(self.y * (height - 1)),
            width,
            height,
            0 if self.phase == Phase.UP else 0xFFFF,
            0,
            0,
        )


@dataclass(frozen=True, slots=True)
class Frame:
    pts: float
    received: float
    bgr: np.ndarray
    seq: int


def read_exact(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("Video stream closed")
        view = view[n:]
    return data


def find_server():
    paths = [
        os.environ.get("SCRCPY_SERVER_PATH"),
        "/opt/homebrew/share/scrcpy/scrcpy-server",
        "/usr/local/share/scrcpy/scrcpy-server",
        "/usr/share/scrcpy/scrcpy-server",
    ]
    for p in paths:
        if p and Path(p).is_file():
            return Path(p)
    raise FileNotFoundError("Point SCRCPY_SERVER_PATH to a scrcpy 4.1 server")


def adb(serial, *args, timeout=10):
    if not serial or serial.startswith("-"):
        raise ValueError("An explicit Android serial is required")
    return subprocess.check_output(
        ["adb", "-s", serial, *args], text=True, timeout=timeout, stderr=subprocess.STDOUT
    ).strip()


def in_game_app(serial):
    focus = adb(serial, "shell", "dumpsys window | grep mCurrentFocus", timeout=3)
    screens = [row for row in focus.splitlines() if "mCurrentFocus=Window" in row]
    return bool(screens) and all(f"{APP}/" in row for row in screens)


class Bridge:
    """Single latest-frame buffer. No stale queues even when inference slows down."""

    def __init__(self, serial, *, server=None, size=960, fps=60, record=None, control=False):
        self.serial = serial
        self.server = server or find_server()
        self.size, self.fps = size, fps
        self.record = Path(record) if record else None
        self.control = control
        self.token = f"{secrets.randbits(31):08x}"
        self.remote = f"/data/local/tmp/phiramind-{self.token}.jar"
        self.port = None
        self.proc = self.video = self.ctrl = self.thread = None
        self.latest = None
        self.shape = None
        self.error = None
        self.condition = threading.Condition()
        self.closed = False
        self.active = {}

    def __enter__(self):
        try:
            self.open()
        except BaseException:
            self.close()
            raise
        return self

    def open(self):
        if not in_game_app(self.serial):
            raise RuntimeError("Bring Phira to the foreground on the selected device")
        adb(self.serial, "push", str(self.server), self.remote)
        self.port = int(adb(self.serial, "forward", "tcp:0", f"localabstract:scrcpy_{self.token}"))
        options = [
            f"scid={self.token}",
            "log_level=warn",
            "tunnel_forward=true",
            "audio=false",
            f"control={str(self.control).lower()}",
            "cleanup=false",
            "clipboard_autosync=false",
            f"max_size={self.size}",
            f"max_fps={self.fps}",
            "video_bit_rate=10000000",
            "power_on=false",
            "send_device_meta=false",
            "video_codec=h264",
        ]
        self.proc = subprocess.Popen(
            [
                "adb",
                "-s",
                self.serial,
                "shell",
                f"CLASSPATH={self.remote}",
                "app_process",
                "/",
                "com.genymobile.scrcpy.Server",
                VERSION,
                *options,
            ],
            stdin=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and self.proc.poll() is None:
            try:
                self.video = socket.create_connection(("127.0.0.1", self.port), timeout=1)
                if self.video.recv(1) == b"\0":
                    break
            except OSError:
                pass
            if self.video:
                self.video.close()
            time.sleep(0.04)
        else:
            raise RuntimeError("No video. Check the device and scrcpy server version.")
        if self.control:
            self.ctrl = socket.create_connection(("127.0.0.1", self.port), timeout=2)
            self.ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.video.settimeout(5)
        if read_exact(self.video, 4) != b"h264":
            raise ValueError("Unexpected scrcpy codec header")
        self.thread = threading.Thread(target=self._decode, daemon=True, name="phiramind-video")
        self.thread.start()

    def _decode(self):
        try:
            import av

            with contextlib.ExitStack() as stack:
                if self.record:
                    self.record.parent.mkdir(parents=True, exist_ok=True)
                    raw = stack.enter_context(self.record.open("wb", buffering=0))
                    timing = stack.enter_context(self.record.with_suffix(".pts").open("w", buffering=1))
                decoder = av.CodecContext.create("h264", "r")
                decoder.thread_count = 1
                config = b""
                seq = 0
                while not self.closed:
                    header = read_exact(self.video, 12)
                    pts, n = struct.unpack(">QI", header)
                    if pts & SESSION:
                        _, w, h = struct.unpack(">III", header)
                        if self.shape and self.shape != (w, h):
                            raise RuntimeError("Screen size changed. Restart in landscape.")
                        if not (0 < h < w <= 8192):
                            raise ValueError(f"Expected landscape, got {w}x{h}")
                        self.shape = (w, h)
                        continue
                    if n > 16 << 20:
                        raise ValueError("Invalid video payload size")
                    data = read_exact(self.video, n)
                    if self.record:
                        raw.write(data)
                    if pts & CONFIG:
                        config += data
                        continue
                    pts = (pts & TIME_MASK) / 1e6
                    frames = decoder.decode(av.Packet(config + data))
                    config = b""
                    for frame in frames:
                        seq += 1
                        now = time.monotonic()
                        if self.record:
                            timing.write(f"{seq} {pts:.6f} {now:.6f}\n")
                        item = Frame(pts, now, frame.to_ndarray(format="bgr24"), seq)
                        with self.condition:
                            self.latest = item
                            self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def next(self, after=0, timeout=2.0):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error or (self.latest and self.latest.seq > after), timeout=timeout
            )
            if self.error:
                raise self.error
            if not ready:
                raise TimeoutError("Camera stream stalled")
            return self.latest

    def send(self, touch):
        if not self.ctrl or not self.shape:
            raise RuntimeError("Touch control disabled or video not ready")
        if (touch.finger in self.active) == (touch.phase == Phase.DOWN):
            raise ValueError("Unbalanced finger sequence")
        self.ctrl.sendall(touch.encode(*self.shape))
        if touch.phase == Phase.UP:
            self.active.pop(touch.finger)
        else:
            self.active[touch.finger] = touch

    def release_all(self):
        for t in list(self.active.values()):
            self.send(Touch(Phase.UP, t.finger, t.x, t.y))

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        with contextlib.suppress(OSError):
            self.release_all()
        for sock in (self.ctrl, self.video):
            if sock:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                sock.close()
        if self.thread:
            self.thread.join(timeout=6)
        if self.proc:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=3)
        if self.port:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                adb(self.serial, "forward", "--remove", f"tcp:{self.port}")
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            adb(self.serial, "shell", "rm", "-f", self.remote)
