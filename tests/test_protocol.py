import argparse

import pytest

from scripts import protocol


def test_frozen_design_uses_every_held_out_chart_once():
    plan = protocol.design()
    assert plan["expected_charts"] == 93 and plan["expected_notes"] == 91122
    ids = [i for part in plan["shards"] for i in part["ids"]]
    assert len(ids) == len(set(ids)) == 93
    assert plan["settings"]["timing"] is None
    assert protocol.design(learned=True)["settings"]["timing"]
    with pytest.raises(ValueError):
        protocol.design(0)


def test_protocol_detects_drift_before_touching_device(monkeypatch, tmp_path):
    plan = protocol.design()
    plan["runtime_sha256"]["play.py"] = "changed"
    monkeypatch.setattr(protocol, "check_device", lambda serial: pytest.fail("Device touched"))
    with pytest.raises(ValueError, match="do not agree"):
        protocol.run(plan, "emulator-5582", 1, tmp_path, tmp_path)


def test_launcher_supplies_selected_controller_to_benchmark(monkeypatch, tmp_path):
    plan = protocol.design(learned=True)
    calls = []
    monkeypatch.setattr(protocol, "check_device", lambda serial: None)
    monkeypatch.setattr(protocol, "benchmark", calls.append)
    protocol.run(plan, "emulator-5582", 2, tmp_path, tmp_path)
    (args,) = calls
    assert isinstance(args, argparse.Namespace) and args.shard == 2 and args.shards == 2
    assert args.timing.name == "timing.npz" and args.split == "test"
    assert args.ids is None and args.details and args.threshold == 0.22


def test_scorecard_can_never_silently_drop_or_switch_trials():
    plan = protocol.design()
    report = {key: plan[key] for key in ["settings", "shards", "reader_sha256", "manifest_sha256"]}
    ids = sorted(i for part in plan["shards"] for i in part["ids"])
    report["charts"] = [{"id": i, "status": "recorded"} for i in ids]
    protocol.verify_report(plan, report)
    report["charts"][0]["status"] = "review"
    protocol.verify_report(plan, report, complete=False)
    with pytest.raises(ValueError, match="Unresolved"):
        protocol.verify_report(plan, report)
    report["charts"].pop()
    with pytest.raises(ValueError, match="schedule"):
        protocol.verify_report(plan, report, complete=False)
    report["reader_sha256"] = "changed"
    with pytest.raises(ValueError, match="reader"):
        protocol.verify_report(plan, report)
