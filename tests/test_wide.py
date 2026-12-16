from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts import wide


def test_wide_layout_resets_its_owned_guest_if_the_view_is_wrong(tmp_path, monkeypatch):
    calls = []

    @contextmanager
    def launch(work, port, headless):
        assert port == 5584 and headless
        yield "emulator-5584"

    ui = SimpleNamespace(
        wait=lambda name, timeout: None,
        snapshot=lambda: SimpleNamespace(shape=(540, 960, 3)),
    )
    monkeypatch.setattr(wide, "launch", launch)
    monkeypatch.setattr(wide, "Menus", lambda serial: ui)
    monkeypatch.setattr(wide, "adb", lambda *args: calls.append(args))
    monkeypatch.setattr(wide, "build", lambda *args: None)
    monkeypatch.setattr(wide, "open_song", lambda *args: None)
    monkeypatch.setattr(wide, "video_server", lambda *args: None)
    monkeypatch.setattr(wide.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="20:9"):
        wide.exercise(tmp_path / "new", tmp_path)
    assert calls == [
        ("emulator-5584", "shell", "wm", "size", "540x1200"),
        ("emulator-5584", "shell", "wm", "size", "reset"),
    ]
    with pytest.raises(FileExistsError):
        wide.exercise(tmp_path, tmp_path)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "name,mm,size,margin,notes,downs,packets",
    [
        ("phone", 148, [960, 540], 0, 270, 222, 833),
        ("wide", 120, [960, 432], 96, 168, 137, 624),
    ],
)
def test_live_phone_calibrations(name, mm, size, margin, notes, downs, packets):
    from pathlib import Path

    from scripts.hand_audit import Audit
    from scripts.pixel_check import read_bundle, viewport
    from scripts.presses import approach_metrics, as_trace, attach_approaches, physical_metrics, presses
    from scripts.results import load

    folder = Path(__file__).resolve().parents[1] / "experiments/calibration" / name
    session = read_bundle(folder)
    display = viewport(session["item"])
    assert session["item"]["stream_size"] == size
    assert display.left == margin
    cfg = session["tuning"]
    assert cfg["fingers"] == 4 and cfg["width_mm"] == mm
    assert session["game"]["perfect"] == session["game"]["notes"] == notes
    assert session["game"]["score"] == 1_000_000
    assert session["verification"]["events"] == packets
    raw = (folder / "touch.bin").read_bytes()
    sent = (folder / "touch.sent").read_bytes()
    air = (folder / "touch.air").read_bytes()
    summary = load(folder / "hands.json")
    assert session["trace_sha256"] == summary["sha256"]
    audit = Audit()
    audit.add(as_trace(raw, sent, display), mm, dispatch=display)
    actual = audit.result()
    assert physical_metrics(actual) == physical_metrics(summary["summary"])
    assert not any(actual["checks"].values())
    assert actual["stroke_clearance"]["below_pad_spacing"] == 0
    hits = presses(None, raw, sent, mm, cfg["reach_limit"], display)
    attach_approaches(hits, air, mm, display)
    assert len(hits) == downs
    assert {h.finger for h in hits} == {"L1", "R1", "L2", "R2"}
    assert all(0 <= h.down_x_mm <= mm and 0 <= h.down_y_mm <= mm * 9 / 16 for h in hits)
    assert sum(h.slide_mm for h in hits) == pytest.approx(actual["on_glass_total_mm"], abs=0.001)
    detail = approach_metrics(hits)
    assert detail["with_prior_plan"] > downs * 0.85
    assert detail["above_speed_limit"] == 0
