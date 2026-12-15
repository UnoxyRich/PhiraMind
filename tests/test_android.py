import socket
import struct

import pytest

from phiramind.android import Bridge, Phase, Touch, read_exact


def test_touch_packet_includes_stable_id_pressure_and_frame_shape():
    data = Touch(Phase.DOWN, 3, 0.5, 1.0).encode(960, 540)
    assert len(data) == 32
    assert struct.unpack(">BBQiiHHHII", data) == (2, 0, 3, 480, 539, 960, 540, 65535, 0, 0)
    assert Touch(Phase.UP, 3, 0.5, 1.0).encode(960, 540)[22:24] == b"\0\0"
    with pytest.raises(ValueError):
        Touch(Phase.MOVE, 4, float("nan"), 0.1).encode(960, 540)


def test_simultaneous_contacts_released_on_exit():
    a, b = socket.socketpair()
    with b:
        link = Bridge("test", server="test.jar")
        link.ctrl = a
        link.shape = (960, 540)
        link.send(Touch(Phase.DOWN, 0, 0.3, 0.8))
        link.send(Touch(Phase.DOWN, 1, 0.7, 0.8))
        link.send(Touch(Phase.MOVE, 1, 0.71, 0.77))
        with pytest.raises(ValueError):
            link.send(Touch(Phase.DOWN, 1, 0.7, 0.8))
        link.release_all()
        assert link.active == {}
        a.close()
        events = read_exact(b, 32 * 5)
        assert [events[32 * i + 1] for i in range(5)] == [0, 0, 2, 1, 1]
        with pytest.raises(EOFError):
            read_exact(b, 1)
