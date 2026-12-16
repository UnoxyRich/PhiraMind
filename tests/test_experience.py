import json

import numpy as np
import pytest

from phiramind.motion import manifest
from phiramind.timing import FEATURES, Timing
from scripts import capture_training as capture


def test_shipped_capture_weights_reproduce_the_schedule_and_are_isolated_from_release():
    plan = capture.load(capture.PLAN)
    assert capture.design() == plan
    assert plan["vision"] == capture.digest(capture.CAPTURE_MODEL)
    assert plan["timing"] == capture.digest(capture.CAPTURE_TIMING)
    validation = capture.load(capture.PLAN.parent.parent / "validation/optics-learned.json")
    assert validation["settings"]["model"] == capture.digest(capture.PLAN.with_name("optics.onnx"))
    assert validation["settings"]["timing"] == capture.digest(capture.PLAN.with_name("optics.npz"))
    val_ids = {r["id"] for r in capture.load(capture.PLAN.with_name("val.json"))["checks"]}
    assert len(val_ids) == 22 and not val_ids.intersection(plan["ids"])
    assert val_ids <= {r["id"] for r in manifest(capture.LOCK, "val")}


def test_transfer_mix_bound_to_aligned_captures_and_original_rendered_windows():
    folder = capture.PLAN.parent
    plan = capture.load(capture.PLAN)
    meta = capture.load(folder.parent / "training.json")
    fit = next(r for r in meta["vision"] if r["stage"] == "transfer")
    base = capture.load(folder.parent / "visual" / (fit["rendered_stage"] + "-examples.json"))
    for row in base:
        split = row["split"]
        path = folder / (split + ".json")
        assert capture.digest(path) == fit["android_" + split + "_sha256"]
        video = capture.load(path)
        assert video["manifest_sha256"] == plan["manifest_sha256"] and video["split"] == split
        assert video["examples"] + row["examples"] == fit[split + "_examples"]
        assert video["examples"] == video["charts"] * video["count_per_chart"]
        usable = [r["id"] for r in video["checks"] if r["usable"]]
        assert usable == [s["id"] for s in video["samples"]]
        assert set(usable) <= {r["id"] for r in manifest(capture.LOCK, split)}
        if split == "train":
            assert [r["id"] for r in video["checks"]] == plan["ids"]
            assert sorted(set(plan["ids"]) - set(usable)) == [56459]
    report = capture.load(folder / "transfer-experience-val.json")
    assert report["model_sha256"] == fit["onnx_sha256"]
    assert report["examples"] == capture.load(folder / "val.json")["examples"]


def test_transfer_timing_uses_disjoint_captures_and_the_highest_validation_return():
    folder = capture.PLAN.parent
    logs = folder.parent / "timing"
    meta = capture.load(folder.parent / "training.json")
    vision = capture.digest(folder / "transfer.onnx")
    reports = {}
    for name in ("rendered", "mixed"):
        item = meta["transfer_timing"][name]
        path = folder / f"transfer-{name}.npz"
        assert capture.digest(path) == item["npz_sha256"]
        assert np.isfinite(Timing(path).values(np.zeros((2, FEATURES)))).all()
        fit = logs / f"transfer-{name}-fit.json"
        history = logs / f"transfer-{name}-history.jsonl"
        assert capture.digest(fit) == item["fit_sha256"]
        assert capture.digest(history) == item["history_sha256"]
        reports[name] = report = capture.load(fit)
        assert report["seed"] == item["seed_fit"] and report["vision"] == vision
        rows = [json.loads(line) for line in history.read_text().splitlines()]
        assert len(rows) == report["epochs"]
        assert max(rows, key=lambda row: row["mean_return"]) == report["best"]
        assert report["best"]["epoch"] == item["selected_epoch"]
        assert report["best"]["mean_return"] > report["baseline"]["mean_return"]

    def measured(name, split, field):
        report = reports[name]
        if split == "val" and field == "tracks":
            return report["best"]["tracks"]
        return report[split + "_" + field]

    for split in ("train", "val"):
        sources = capture.load(logs / f"transfer-{split}-sources.json")
        assert sources["split"] == split and sources["vision"] == vision
        ids = sorted(row["id"] for row in sources["charts"])
        recordings = capture.load(folder / f"{split}.json")
        assert ids == sorted(row["id"] for row in recordings["checks"] if row["usable"])
        assert set(ids) <= {row["id"] for row in manifest(capture.LOCK, split)}
        for field in ("states", "tracks"):
            total = sum(row[field] for row in sources["charts"])
            assert total == sources["android_" + field]
            combined = total + measured("rendered", split, field)
            assert combined == sources["mixed_" + field] == measured("mixed", split, field)


def test_stratified_capture_cannot_mix_song_groups_or_access_validation(monkeypatch, tmp_path):
    plan = capture.load(capture.PLAN)
    rows = capture.select(manifest(capture.LOCK, "train"))
    assert len(rows) == len({r["group"] for r in rows}) == 72
    assert plan["ids"] == [r["id"] for r in rows]
    assert plan["expected_notes"] == sum(r["notes"] for r in rows)
    assert sorted(i for a in plan["shards"] for i in a["ids"]) == plan["ids"]
    with pytest.raises(ValueError, match="Only training"):
        capture.select(manifest(capture.LOCK, "val"))

    monkeypatch.setattr(capture, "check_device", lambda serial: pytest.fail("Device touched"))
    model = tmp_path / "v"
    model.write_bytes(b"vision")
    timing = tmp_path / "t"
    timing.write_bytes(b"timing")
    with pytest.raises(ValueError, match="weights"):
        capture.capture(plan, "anything", 1, tmp_path, tmp_path, model, timing)
    plan.update(vision=capture.digest(model), timing=capture.digest(timing))
    plan["ids"][0] = manifest(capture.LOCK, "test")[0]["id"]
    with pytest.raises(ValueError, match="IDs"):
        capture.capture(plan, "anything", 1, tmp_path, tmp_path, model, timing)


def test_recover_a_hidden_intro_and_reject_incoherent_alignment(monkeypatch):
    from phiramind import experience as ex

    monkeypatch.setattr(ex.audit, "read_trace", lambda path: (None, "observations", None))
    monkeypatch.setattr(ex.audit, "align", lambda a, obs, span=4: (0.4, 0.06) if span == 4 else (7.3, 0.85))
    monkeypatch.setattr(ex, "refine", lambda a, obs, offset: (offset - 0.001, 240, 0.002))
    result = ex.alignment(None, None)
    assert result["usable"] and result["shift_s"] == 7.299
    monkeypatch.setattr(ex, "refine", lambda a, obs, offset: (offset, 240, 0.014))
    assert not ex.alignment(None, None)["usable"]


def test_recorded_windows_do_not_jump_gaps_or_observe_future_frames():
    import numpy as np

    from phiramind import experience as ex
    from phiramind import motion as m

    a = np.zeros((5, 20), dtype="f")
    a[:, m.FRAME] = [10, 20, 30, 40, 50]
    times = np.r_[np.arange(18) / 60, 0.61 + np.arange(19) / 60]
    ends = ex.sample_ends(a, times, np.random.default_rng(42), 24)
    seq = ex.history_indices(times, ends)
    np.testing.assert_array_equal(seq[:, 2], ends)
    assert np.all(seq[:, 0] < seq[:, 1]) and np.all(seq[:, 1] < ends)
    assert np.max(times[ends] - times[seq[:, 0]]) < 0.12


def test_subframe_teacher_interpolates_and_shields_vanishing_taps():
    import numpy as np

    from phiramind import experience as ex
    from phiramind import motion as m
    from phiramind.spec import HOLD, SUSTAIN, TAP

    data = np.zeros((8, 20), dtype="f")
    data[:, m.FRAME] = [2] * 4 + [3] * 4
    data[:, m.UID] = [1, 2, 3, 4] * 2
    data[:, m.KIND] = [TAP, TAP, HOLD, TAP] * 2
    data[:, m.X] = 0.4
    data[:, m.Y] = [0.6] * 4 + [0.7] * 4
    data[:, m.ALPHA] = data[:, m.SCALE] = 1
    data[:, m.FAKE] = [0, 0, 0, 1] * 2
    data[:, m.ETA] = [0.02, 0.18, -0.10, 0.2] * 2
    data[:, m.END] = 0.35
    t = 2.25 / 60
    targets = ex.targets_at(data, data[:, 0], t)
    acted = targets[targets[:, 2] != -1]
    assert sorted(acted[:, 2]) == [-2, TAP, SUSTAIN]
    np.testing.assert_allclose(acted[:, 1], 0.625, rtol=1e-6)
    assert acted[acted[:, 2] == TAP, 3].item() == pytest.approx(0.18 - 0.25 / 60)


def test_real_frame_preparation_cannot_read_held_out_data():
    from scripts.prepare_experience import inputs

    with pytest.raises(ValueError, match="Only training"):
        inputs([], "test")


def test_blend_reads_only_requested_frames_and_rejects_a_foreign_chart():
    import numpy as np

    from phiramind.windows import IMAGE_SHAPE, TARGET_SHAPE, blend

    def data(values, ids):
        images = np.empty((len(ids), *IMAGE_SHAPE), dtype=np.uint8)
        images[:] = np.asarray(values)[:, None, None, None]
        return images, np.zeros((len(ids), *TARGET_SHAPE), dtype="f"), np.array([[key, 1] for key in ids])

    a, b = data([17, 19], [3, 4]), data([71, 78], [4, 4])
    x, _, _ = blend(a, b)
    assert x[[1, 3, 0, 2, 3]][:, 0, 0, 0].tolist() == [19, 78, 17, 71, 78]
    with pytest.raises(ValueError, match="outside"):
        blend(a, data([3], [5]))


def test_recovery_never_replaces_a_finished_training_game_or_a_validation_trial(tmp_path):
    import json

    from scripts.prepare_experience import recording_path

    raw = tmp_path / "8"
    raw.mkdir()
    assert recording_path(tmp_path, 8, "train") == raw
    recovery = tmp_path / "recovery" / "8"
    recovery.mkdir(parents=True)
    (raw / "trial.json").write_text(json.dumps(dict(id=8, split="train", status="recorded")))
    with pytest.raises(ValueError, match="Unexpected recovery"):
        recording_path(tmp_path, 8, "train")
    (raw / "trial.json").write_text(json.dumps(dict(id=8, split="train", status="failed_started")))
    assert recording_path(tmp_path, 8, "train") == recovery
    assert recording_path(tmp_path, 8, "val") == raw


def test_cached_android_inputs_must_match_the_capture_and_selected_labels(monkeypatch, tmp_path):
    import json

    from phiramind.windows import allocate, writable
    from scripts import check_transfer as transfer

    root = tmp_path / "experience" / "train"
    play = tmp_path / "sample/play"
    play.mkdir(parents=True)
    raw = play / "screen.h264"
    raw.write_bytes(b"video")
    trace = play / "trace.jsonl"
    trace.write_bytes(b"trace")
    allocate(root, 1)
    frames, labels, ids = writable(root, 1)
    ids[:] = [7, 4]
    labels[:, :, 2] = -1
    labels[0, 0, 2] = 1
    del frames, labels, ids
    (root / "complete").write_text("1")
    metadata = dict(
        split="train",
        manifest_sha256=transfer.digest(transfer.LOCK),
        checks=[
            dict(id=7, usable=True, trace_sha256=transfer.digest(trace), video_sha256=transfer.digest(raw))
        ],
        samples=[dict(id=7)],
        charts=1,
        examples=1,
        count_per_chart=1,
        visible_labels=1,
        ambiguous=0,
        labels_sha256=transfer.digest(root / "labels.f32"),
        images_sha256=transfer.digest(root / "frames.u8"),
        sources_sha256=transfer.digest(root / "sources.i32"),
    )
    (root / "summary.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(transfer, "inputs", lambda dirs, split: {7: (play.parent, {})})
    assert transfer.check(tmp_path, "train", []) == metadata
    raw.write_bytes(b"newer video")
    with pytest.raises(ValueError, match="capture changed"):
        transfer.check(tmp_path, "train", [])
    raw.write_bytes(b"video")
    (root / "frames.u8").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="cache file"):
        transfer.check(tmp_path, "train", [])


def test_observed_aspect_rebuilds_geometry_in_a_separate_training_array(monkeypatch, tmp_path):
    import hashlib
    import json

    import numpy as np

    from phiramind import experience as ex
    from phiramind import motion as m

    raw = b"chart"
    data = np.zeros((1, 20), dtype="f")
    data[0, [m.X, m.TX, m.HX]] = [0, 0.5, 1]
    cache = tmp_path / "motion"
    cache.mkdir()
    (cache / "7.json").write_text(json.dumps(dict(id=7, sha256=hashlib.sha256(raw).hexdigest(), notes=1)))
    np.save(cache / "7.npy", data)
    monkeypatch.setattr(m, "read_chart", lambda path: raw)
    monkeypatch.setattr(m, "package_info", lambda path: (True, None))

    def teacher(path, source, modern, aspect):
        assert source == raw and modern and aspect == 1.5
        return data.copy()

    monkeypatch.setattr(m, "teacher_labels", teacher)
    projected = ex.recorded_motion(tmp_path, 7, 75)
    np.testing.assert_allclose(projected[0, [m.X, m.TX, m.HX]], [75 / 960, 0.5, 885 / 960])
    np.testing.assert_array_equal(ex.recorded_motion(tmp_path, 7), data)
    with pytest.raises(ValueError, match="inset"):
        ex.recorded_motion(tmp_path, 7, 480)
