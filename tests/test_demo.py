import hashlib

import numpy as np
import pytest

from scripts import demo


def test_local_scrcpy_server_must_match_pinned_release(tmp_path, monkeypatch):
    server = tmp_path / demo.SERVER
    server.write_bytes(b"invalid server")
    monkeypatch.setattr(demo, "find_server", lambda: server)
    with pytest.raises(ValueError, match="4.1"):
        demo.video_server(tmp_path)
    monkeypatch.setattr(demo, "SERVER_SHA", hashlib.sha256(server.read_bytes()).hexdigest())
    assert demo.video_server(tmp_path) == server


def test_cached_song_reused_only_after_menu_and_content_verification(tmp_path):
    class Guest:
        def __init__(self):
            self.imports = 0
            self.header = 0
            self.shelf = 0

        def library(self, check_offline=False):
            return self.wait("library")

        def tap(self, x, y, delay):
            assert x in (34, 430, 432)

        def wait(self, state):
            return np.full((540, 960, 3), self.shelf if state == "library" else self.header, np.uint8)

        def load(self, path):
            self.imports += 1
            return self.wait("song")

    device = Guest()
    path = tmp_path / "local.pez"
    path.write_bytes(b"first")
    demo.open_song(device, path, tmp_path)
    demo.open_song(device, path, tmp_path)
    assert device.imports == 1
    device.header = 120
    demo.open_song(device, path, tmp_path)
    assert device.imports == 2
    device.shelf = 220
    demo.open_song(device, path, tmp_path)
    assert device.imports == 3
    path.write_bytes(b"second")
    demo.open_song(device, path, tmp_path)
    assert device.imports == 4
