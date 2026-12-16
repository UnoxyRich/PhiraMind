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


def test_library_selection_rejects_unknown_or_changed_charts(tmp_path):
    import json
    from zipfile import ZipFile

    from phiramind.collect import verify_package

    folder = tmp_path / "packages"
    folder.mkdir()
    file = folder / "12.pez"
    with ZipFile(file, "w") as archive:
        archive.writestr("notes.pec", b"chart" * 30)
    data = verify_package(file, dict(id=12, name="Example", composer="Composer"))
    lock = tmp_path / "lock.jsonl"
    lock.write_text(json.dumps(data))
    assert demo.library_song(12, tmp_path, lock) == file
    with pytest.raises(ValueError, match="outside"):
        demo.library_song(13, tmp_path, lock)
    file.write_bytes(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        demo.library_song(12, tmp_path, lock)


def test_offline_shelf_only_recovers_one_known_menu_stall():
    from unittest.mock import Mock, call

    guest = Mock()
    stall = RuntimeError("Expected ('home',), found unknown")
    guest.library.side_effect = [stall, "shelf"]
    assert demo.offline_shelf(guest) == "shelf"
    assert guest.mock_calls == [
        call.library(check_offline=True),
        call.restart_app(),
        call.library(check_offline=True),
    ]
    guest.reset_mock()
    guest.library.side_effect = [stall, stall]
    with pytest.raises(RuntimeError, match="home"):
        demo.offline_shelf(guest)
    guest.restart_app.assert_called_once()
    guest.reset_mock()
    guest.library.side_effect = RuntimeError("Could not confirm offline mode")
    with pytest.raises(RuntimeError, match="offline"):
        demo.offline_shelf(guest)
    guest.restart_app.assert_not_called()
