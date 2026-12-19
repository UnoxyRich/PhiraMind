import socket
import struct
from types import SimpleNamespace

import pytest

from scripts.live_audio import FRAME, RATE, Buffer, packet


def test_original_pcm_survives_jitter():
    buffer = Buffer()
    status = SimpleNamespace(output_underflow=False)
    chunk = bytes(range(192)) * 10
    out = bytearray(len(chunk))
    for _ in range(9):
        buffer.push(chunk)
        buffer.render(out, 480, None, status)
        assert not any(out)
    buffer.push(chunk)
    assert len(buffer.data) == RATE * FRAME // 10
    for _ in range(10):
        buffer.render(out, 480, None, status)
        assert out == chunk
    assert buffer.underruns == 0
    buffer.render(out, 480, None, status)
    assert not any(out)
    assert buffer.underruns == 1


def test_stereo_packet():
    sender, receiver = socket.socketpair()
    with sender, receiver:
        sender.sendall(struct.pack(">QI", 20000, 4) + b"abcd" + struct.pack(">QI", 30000, 3))
        assert packet(receiver) == b"abcd"
        with pytest.raises(ValueError):
            packet(receiver)
