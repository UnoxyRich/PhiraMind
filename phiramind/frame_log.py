"""Record which video frames were processed. No note or action data goes here."""

from __future__ import annotations

OBSERVE = 1
CLEAR = 2
ACT = 4
RELEASE = 8


class FrameLog:
    """One byte per decoded frame, indexed from the bridge's one-based sequence."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.data = bytearray()

    def mark(self, seq, step):
        if not self.enabled:
            return
        if seq < 1 or seq < len(self.data):
            raise ValueError("Frame sequence moved backwards")
        if step not in (OBSERVE, CLEAR, ACT, RELEASE):
            raise ValueError("Unknown frame step")
        self.data.extend(bytes(seq - len(self.data)))
        self.data[-1] |= step

    def save(self, folder):
        if self.enabled:
            (folder / "screen.steps").write_bytes(self.data)


def check(data, frames, decisions):
    if not data or len(data) > frames or not data[-1] & RELEASE:
        raise ValueError("Missing final release or frame outside video")
    actions = 0
    for step in data:
        if step & ~(OBSERVE | CLEAR | ACT | RELEASE):
            raise ValueError("Unknown frame step")
        if step & ACT and (not step & OBSERVE or step & CLEAR):
            raise ValueError("Controller step without a current observation")
        actions += bool(step & ACT)
    if actions != decisions:
        raise ValueError("Frame count differs from recorded run")
