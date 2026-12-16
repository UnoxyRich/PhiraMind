from pathlib import Path

import pytest

from phiramind.motion import manifest
from scripts.benchmark import play_command, tasks
from scripts.menus import verify_device
from scripts.scores import values


def test_designated_emulator_only():
    with pytest.raises(ValueError, match="dedicated"):
        verify_device("my-usb-device")


def test_live_process_receives_no_ground_truth_or_song_duration():
    cmd = play_command("emulator-5582", Path("run"), Path("policy.onnx"))
    assert "--touch" in cmd and "--record" in cmd
    limit = int(cmd[cmd.index("--duration") + 1])
    assert limit == 900
    assert limit > max(r["duration"] for r in manifest("experiments/manifest.jsonl")) + 60
    assert not any(a.endswith((".npy", ".jsonl", ".pez", ".mp3", ".wav")) for a in cmd)


def test_all_held_out_charts_are_partitioned_once():
    table = manifest("experiments/manifest.jsonl", "test")
    parts = [tasks(table, None, index, 2) for index in [1, 2]]
    assert not set(r["id"] for r in parts[0]) & set(r["id"] for r in parts[1])
    assert sorted(x["id"] for p in parts for x in p) == sorted(x["id"] for x in table)
    with pytest.raises(ValueError):
        tasks(table, [table[0]["id"]] * 2, 1, 1)
    with pytest.raises(ValueError):
        tasks(table, [3591], 1, 1)


def test_judgments_and_combo_must_agree_with_the_score():
    r = values(959826, 1075, 10, 0, 9, 1094)
    assert r["max_combo"] == 767 and round(r["accuracy_pct"], 2) == 98.86
    assert values(1000000, 168, 0, 0, 0)["max_combo"] == 168
    with pytest.raises(ValueError):
        values(959826, 1075, 10, 0, 10, 1094)
    with pytest.raises(ValueError):
        values(999999, 2, 0, 0, 100)


def test_controller_switches_propagate_to_the_player():
    cmd = play_command(
        "emulator-5582",
        Path("out"),
        Path("v.onnx"),
        timing=Path("q.npz"),
        threshold=0.22,
        margin=-0.035,
        repeat=56,
        hands=True,
        anticipate=True,
        smooth_landings=True,
        linked_fingers=True,
        timing_history=True,
        width_mm=173,
        drag_confidence=0.77,
        details=True,
        confirm_holds=True,
    )
    assert cmd[cmd.index("--timing") + 1] == "q.npz"
    assert cmd[cmd.index("--threshold") + 1] == "0.22"
    assert cmd[cmd.index("--q-margin") + 1] == "-0.035"
    assert cmd[cmd.index("--repeat-ms") + 1] == "56"
    assert "--hands" in cmd and cmd[cmd.index("--width-mm") + 1] == "173"
    assert "--anticipate" in cmd
    assert "--smooth-landings" in cmd
    assert "--linked-fingers" in cmd
    assert "--timing-history" in cmd
    assert cmd[cmd.index("--drag-confidence") + 1] == "0.77"
    assert "--details" in cmd and "--confirm-holds" in cmd


def test_wait_for_animated_digits_to_settle(monkeypatch):
    import numpy as np

    from scripts import menus

    class Guest:
        def __init__(self):
            self.vals = iter([10, 40, 42, 42])

        def wait(self, wanted, timeout):
            assert wanted == "results"

        def snapshot(self):
            return np.full((540, 960, 3), next(self.vals), np.uint8)

    monkeypatch.setattr(menus.time, "sleep", lambda dt: None)
    monkeypatch.setattr(menus, "menu", lambda image: "results")
    assert (menus.Menus.settled_result(Guest()) == 42).all()
    monkeypatch.setattr(menus, "menu", lambda image: "song")
    with pytest.raises(RuntimeError, match="left"):
        menus.Menus.settled_result(Guest())
