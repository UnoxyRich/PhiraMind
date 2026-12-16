"""Read-only preview of an agent's screen recording and synchronized touch log.

This runs on the host, in a different process from the player. It reads only
files the movie recorder and the controller have already produced.
"""

from __future__ import annotations

import base64
import io
import json
import statistics
from collections import deque
from pathlib import Path

import av

from phiramind.android import Phase


class History:
    """Keep active fingertips plus a short timeline of completed gestures."""

    def __init__(self):
        self.origin = None
        self.current = {}
        self.recent = deque()
        self.counts = [0] * 4
        self.latencies = deque(maxlen=60)
        self.frames = deque(maxlen=360)
        self.peak = 0
        self.downs = 0
        self.hover = []
        self.pose = None

    def add(self, row):
        now = row["pts"]
        self.hover = row.get("hover", [])
        self.pose = row.get("pose")
        if self.origin is None:
            self.origin = now
        if not row.get("cleanup"):
            self.latencies.append(row["ms"])
            self.frames.append(now)
        else:
            self.frames.clear()
        kinds = {}
        for k, i, *_ in row["gestures"]:
            kinds[i] = k
            self.counts[k] += 1
        for phase, finger, x, y in row["events"]:
            if phase == Phase.DOWN:
                if finger in self.current:
                    raise ValueError("Repeated contact")
                self.downs += 1
                self.current[finger] = [kinds[finger], now, deque(maxlen=24)]
                self.peak = max(self.peak, len(self.current))
            kind, start, points = self.current[finger]
            points.append((now, round(x, 5), round(y, 5)))
            if phase == Phase.UP:
                self.recent.append((finger, kind, start, now, points))
                del self.current[finger]

    def view(self, now):
        if self.origin is None:
            return None
        while self.frames and self.frames[0] < now - 3:
            self.frames.popleft()
        seconds = self.frames[-1] - self.frames[0] if self.frames else 0
        hz = (len(self.frames) - 1) / seconds if seconds >= 1.5 else None
        while self.recent and self.recent[0][3] < now - 6:
            self.recent.popleft()
        bars = []
        pointers = []

        def touch(i, k, start, end, pts, active):
            bars.append([i, k, round(now - start, 3), round(now - end, 3)])
            if active or now - end < 0.18:
                path = [[x, y] for t, x, y in pts if now - t < 0.18]
                if not path:
                    path = [list(pts[-1][1:])]
                pointers.append([i, k, 1.0 if active else round(max(0, 1 - (now - end) / 0.18), 2), path])

        for item in self.recent:
            touch(*item, False)
        for i, (k, start, pts) in self.current.items():
            touch(i, k, start, now, pts, True)
        view = dict(
            elapsed=round(now - self.origin, 3),
            counts=self.counts.copy(),
            peak=self.peak,
            contacts=len(self.current),
            downs=self.downs,
            latency=round(statistics.median(self.latencies), 2) if self.latencies else None,
            controller_hz=round(hz, 2) if hz is not None else None,
            bars=bars,
            hover=self.hover,
            pointers=pointers,
        )
        if self.pose:
            # Fading 2D trails can linger after a release. Only the current
            # pointer set is allowed to light up the glass in the 3D view.
            view["pose"] = self.pose
            view["planted"] = [[f, start - self.origin] for f, (_, start, _) in self.current.items()]
        return view


def complete_lines(source):
    """Do not consume a partial line while another process is writing it."""
    while True:
        pos = source.tell()
        raw = source.readline()
        if not raw.endswith(b"\n"):
            source.seek(pos)
            return
        yield raw


class Observer:
    """Decode a growing H.264 file without slowing or signaling the policy."""

    def __init__(self, path: Path):
        self.path = path
        self.decoder = av.CodecContext.create("h264", "r")
        self.decoder.thread_count = 1
        self.raw = self.pts = self.log = None
        self.seq = 0
        self.clock = deque()
        self.events = deque()
        self.frames = deque(maxlen=8)
        self.history = History()
        self.last = 0
        self.finished = False

    def close(self):
        for stream in (self.raw, self.pts, self.log):
            if stream:
                stream.close()

    def take(self, *, final=False):
        if self.finished:
            return None
        if not self.raw:
            files = [self.path / f for f in ("screen.h264", "screen.pts", "trace.jsonl")]
            if not all(p.is_file() for p in files):
                return None
            self.raw, self.pts, self.log = [p.open("rb") for p in files]
        data = self.raw.read(3 << 20)
        if data or final:
            for packet in self.decoder.parse(data):
                for frame in self.decoder.decode(packet):
                    self.seq += 1
                    self.frames.append((self.seq, frame))
            if final and not data:
                self.finished = True
        for line in complete_lines(self.pts):
            i, t, _ = line.split()
            self.clock.append((int(i), float(t)))
        for line in complete_lines(self.log):
            self.events.append(json.loads(line))
        # Leave one frame of slack for the policy to finish emitting its row.
        if len(self.frames) < (1 if final else 2) or not self.clock:
            return None
        seq, frame = self.frames[-1 if final else -2]
        if seq <= self.last or seq > self.clock[-1][0]:
            return None
        self.last = seq
        while self.clock and self.clock[0][0] < seq:
            self.clock.popleft()
        t = self.clock[0][1]
        while self.events and self.events[0]["seq"] <= seq:
            self.history.add(self.events.popleft())
        view = self.history.view(t)
        if not view:
            return None
        buf = io.BytesIO()
        frame.to_image().save(buf, format="JPEG", quality=84, subsampling=0)
        return dict(seq=seq, image=base64.b64encode(buf.getvalue()).decode("ascii"), **view)
