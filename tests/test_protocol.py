import argparse

import pytest

from scripts import protocol


def test_frozen_design_uses_every_held_out_chart_once():
    plan = protocol.design()
    assert plan["expected_charts"] == 93 and plan["expected_notes"] == 91122
    ids = [i for part in plan["shards"] for i in part["ids"]]
    assert len(ids) == len(set(ids)) == 93
    assert protocol.design(learned=False)["settings"]["timing"] is None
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
    assert args.ids is None and args.details and args.threshold == 0.30
    assert args.repeat_ms == 65 and args.q_margin == -0.025
    args.before_trial()
    plan["launcher_sha256"]["benchmark.py"] = "different"
    with pytest.raises(ValueError, match="do not agree"):
        args.before_trial()


@pytest.mark.parametrize("drift", ["timing_history", "hand solver"])
def test_schedule_stops_before_next_song_if_a_player_inherited_a_different_default(
    monkeypatch, tmp_path, drift
):
    from scripts import benchmark

    plan = protocol.design()
    played = []

    def changed_default(device, row, args, first):
        played.append(row["id"])
        play = args.out / str(row["id"]) / "play"
        play.mkdir(parents=True)
        cfg = plan["settings"]
        wrong = dict(
            cfg,
            touch=True,
            record=True,
            start="play",
            model_sha256=cfg["model"],
            timing_sha256=cfg["timing"],
            chords_sha256=cfg["chords"],
            hand_sha256=cfg["hand"] if drift == "timing_history" else "wrong",
            timing_history=drift != "timing_history",
        )
        benchmark.save_json(play / "config.json", wrong)
        return dict(status="recorded")

    monkeypatch.setattr(protocol, "check_device", lambda serial: None)
    monkeypatch.setattr(benchmark, "Menus", lambda serial: None)
    monkeypatch.setattr(benchmark, "trial", changed_default)
    with pytest.raises(ValueError, match=drift):
        protocol.run(plan, "emulator-5582", 1, tmp_path, tmp_path)
    assert played == plan["shards"][0]["ids"][:1]


@pytest.mark.parametrize("mode", [[], ["--timing"], ["--fixed"]])
def test_release_options_match_locked_benchmark_and_launcher(mode):
    from phiramind.play import DEFAULT_MODEL, add_policy_options, policy_args
    from scripts.benchmark import play_command

    parser = argparse.ArgumentParser()
    add_policy_options(parser)
    cfg = policy_args(parser, mode)
    plan = protocol.design(learned=bool(cfg.timing)) if mode else protocol.design()
    settings = plan["settings"]
    assert bool(settings["timing"]) == bool(cfg.timing)
    assert settings["chords"] and settings["hands"] and settings["linked_fingers"]
    assert settings["anatomical"] and settings["hand"]
    for key in vars(cfg).keys() - {"model", "timing"}:
        assert getattr(cfg, key) == settings[key], key
    command = play_command("emulator-5580", "out", DEFAULT_MODEL, timing=cfg.timing)
    for key in ("threshold", "q_margin", "repeat_ms"):
        arg = "--" + key.replace("_", "-")
        assert float(command[command.index(arg) + 1]) == settings[key]
    assert "--hands" in command and "--linked-fingers" in command and "--anatomical" in command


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


def test_published_schedule_is_frozen_and_uses_its_own_exact_runtime():
    plan = protocol.load(protocol.PROTOCOL)
    from scripts import reference

    current = protocol.design(shards=len(plan["shards"]))
    changed = {key for key, sha in plan["runtime_sha256"].items() if current["runtime_sha256"][key] != sha}
    assert changed == set(reference.RESTORE) | {"controller.py", "dispatch.py"}
    assert current["settings"]["anatomical"] and not plan["settings"].get("anatomical")
    assert set(current["runtime_sha256"]) - set(plan["runtime_sha256"]) == {"body.py", "anatomical.py"}
    for key in ("manifest_sha256", "platform", "reader_sha256", "shards", "rules", "expected_notes"):
        assert current[key] == plan[key]
    with pytest.raises(ValueError, match="Protocol"):
        protocol.check_lock(plan)
    reference.verify(plan)
    ids = {key for shard in plan["shards"] for key in shard["ids"]}
    assert len(ids) == plan["expected_charts"]
    for split in ("train", "val"):
        assert ids.isdisjoint(row["id"] for row in protocol.manifest(protocol.LOCK, split))


def test_reference_does_not_overwrite_or_accept_an_unrelated_patch(tmp_path):
    import subprocess

    from scripts import reference

    with pytest.raises(FileExistsError):
        reference.materialize(tmp_path)
    corrupt = tmp_path / "altered.patch"
    corrupt.write_text(reference.PATCH.read_text().replace("-    bright_playhead,", "-    not_the_bar,", 1))
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        reference.materialize(tmp_path / "invalid", patch=corrupt)
    assert not (tmp_path / "invalid").exists()


def test_extra_validation_plan_is_the_remaining_validation_split(tmp_path):
    from scripts import extra_validation, reference

    plan = protocol.load(extra_validation.PLAN)
    current = extra_validation.design()
    assert current["settings"]["anatomical"] and not plan["settings"].get("anatomical")
    assert current["ids"] == plan["ids"] and current["shards"] == plan["shards"]
    reference.materialize(tmp_path / "published", validation=True)
    selected = {
        row["id"] for row in protocol.load(extra_validation.PANEL / "transfer-linked.json")["charts"]
    }
    all_ids = {row["id"] for row in protocol.manifest(protocol.LOCK, "val")}
    assert set(plan["ids"]) == all_ids - selected
    assert sorted(i for row in plan["shards"] for i in row["ids"]) == plan["ids"]
    assert len(plan["ids"]) == 94


def test_extended_validation_includes_every_original_result_and_exact_pixel_replays():
    from scripts import extra_validation
    from scripts.check_release import check_games, check_pixels
    from scripts.results import load

    root = extra_validation.PANEL / "extended"
    plan = load(extra_validation.PLAN)
    data = load(root / "results.json")
    extra_validation.verify(plan, data)
    check_games(plan, data, load(root / "results-readings.json"))
    assert data["summary"]["completed"] == 93
    index = load(root / "contacts/index.json")
    assert index["report_sha256"] == protocol.digest(root / "results.json")
    assert index["adapt_light"] and index["tuning"] == plan["tuning"]
    assert [row["id"] for row in index["charts"]] == [
        row["id"] for row in data["charts"] if row["status"] == "recorded"
    ]
    totals = check_pixels(root / "contacts", index, load(root / "pixels.json"))
    assert totals["controller_frames"] == data["summary"]["frames"] == 752256
    assert totals["events"] == sum(data["summary"]["events"].values()) == 239925
    assert totals["presses"] == load(root / "hands.json")["summary"]["counts"]["presses"] == 68311


def test_rejected_inset_candidate_and_original_have_one_paired_trial_each(tmp_path):
    import subprocess

    from scripts import reference
    from scripts.compare import combine
    from scripts.inset_comparison import PANEL, PLAN, check_source, load

    root = PANEL / "bright"
    plan = load(root / "plan.json")
    cfg = load(PLAN)
    restored = tmp_path / "validation"
    reference.materialize(restored, validation=True)
    check_source(restored, cfg, plan["reference"])
    subprocess.run(["git", "apply", "--no-index", str(root / "candidate.patch")], cwd=restored, check=True)
    check_source(restored, cfg, plan["candidate"])
    for variant in ("reference", "candidate"):
        opts, _, records = combine([root / f"{variant}.json"])
        assert dict(opts, shards=cfg["settings"]["shards"]) == cfg["settings"]
        assert list(records) == [plan["id"]]
        assert records[plan["id"]]["game"]["miss"] == 180
