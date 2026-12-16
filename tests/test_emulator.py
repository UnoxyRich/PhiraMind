import pytest

from scripts.offline_device import device_config, game_apk


def test_rapid_relaunch_waits_only_for_its_own_android_transport(monkeypatch):
    from scripts import offline_device

    replies = iter(["emulator-5584 offline\nphone device", "phone device\nemulator-5586 device"])
    pauses = []

    def query(command, **kwargs):
        assert command == ["adb", "devices"]
        return next(replies)

    monkeypatch.setattr(offline_device.subprocess, "check_output", query)
    monkeypatch.setattr(offline_device.time, "sleep", pauses.append)
    offline_device.wait_for_removal("emulator-5584")
    assert pauses == [0.1]


def test_private_avd_has_no_cameras_and_stays_under_work(tmp_path):
    home, name = device_config(tmp_path, 5582)
    config = (home / f"{name}.avd" / "config.ini").read_text()
    assert home == tmp_path / "avd"
    assert "hw.camera.front = none" in config and "hw.audioInput = no" in config
    assert "hw.lcd.width = 540" in config and "hw.lcd.height = 960" in config
    assert device_config(tmp_path, 5582) == (home, name)
    (home / f"{name}.avd" / ".phiramind-managed").unlink()
    with pytest.raises(ValueError, match="unmanaged"):
        device_config(tmp_path, 5582)


def test_avd_refuses_wrong_ports_and_unverified_installer(tmp_path):
    with pytest.raises(ValueError, match="even"):
        device_config(tmp_path, 5583)
    pkg = tmp_path / "game.apk"
    pkg.write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="official"):
        game_apk(pkg)


def test_managed_display_is_restored_after_a_wide_screen_run():
    from scripts.offline_device import restore_size

    size = "Physical size: 540x960"
    calls = []

    def virtual(*args):
        calls.append(args)
        return size + "\nOverride size: 540x1200" if len(calls) == 1 else size

    restore_size(virtual)
    assert calls[1] == ("shell", "wm", "size", "reset")
    with pytest.raises(RuntimeError, match="Unexpected"):
        restore_size(lambda *args: "Physical size: 720x1280")
