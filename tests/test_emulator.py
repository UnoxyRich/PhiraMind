import pytest

from scripts.offline_device import device_config, game_apk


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
