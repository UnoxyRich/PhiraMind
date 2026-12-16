import pytest

from scripts import prepare_experience, recordings
from scripts.benchmark import save_json
from scripts.results import digest, load


def test_copy_only_the_frozen_transfer_inputs_and_keep_failure_records(tmp_path, monkeypatch):
    log = tmp_path / "records"
    log.mkdir()
    monkeypatch.setattr(recordings, "LOGS", log)
    monkeypatch.setattr(prepare_experience, "PLAN", log / "plan.json")
    config = dict(model="f" * 64, timing="b" * 64, shards=1, shard=1)
    sha = digest(recordings.LOCK)
    save_json(
        log / "plan.json",
        dict(vision=config["model"], timing=config["timing"], manifest_sha256=sha, ids=[12160, 56459]),
    )

    def one(split, key, folder, recovered=False):
        root = folder / str(key)
        root.mkdir(parents=True)
        trial = dict(
            id=key,
            split=split,
            status="recorded",
            performance=dict(stream_size=[960, 540], content_inset_px=30),
        )
        if recovered:
            save_json(
                root / "trial.json", dict(trial, status="failed_opening", reason="unused local detail")
            )
            root = folder / "recovery" / str(key)
            root.mkdir(parents=True)
        path = root / "play"
        path.mkdir()
        config_out = dict(
            touch=True,
            record=True,
            details=True,
            start="play",
            model_sha256=config["model"],
            timing_sha256=config["timing"],
            out="/private/path",
            server="local",
            serial="device",
        )
        save_json(root / "trial.json", trial)
        save_json(path / "config.json", config_out)
        (path / "trace.jsonl").write_bytes(b"observations")
        (path / "screen.h264").write_bytes(b"film")
        (root / "result.png").write_bytes(b"not used")
        return dict(
            id=key,
            recovered=recovered,
            content_inset_px=30,
            usable=True,
            trace_sha256=digest(path / "trace.jsonl"),
            video_sha256=digest(path / "screen.h264"),
        )

    train = tmp_path / "train"
    val = tmp_path / "val"
    t = one("train", 12160, train, True)
    v = one("val", 3591, val)
    (train / "56459").mkdir()
    save_json(train / "56459/trial.json", dict(id=56459, split="train", status="failed_started"))
    save_json(train / "shard-1.json", dict(config, split="train", ids=[12160, 56459]))
    save_json(val / "shard-1.json", dict(config, split="val", ids=[3591]))
    failed = dict(id=56459, usable=False, reason="failed_started")
    save_json(log / "train.json", dict(manifest_sha256=sha, charts=1, checks=[t, failed]))
    save_json(log / "val.json", dict(manifest_sha256=sha, charts=1, checks=[v]))
    dest = tmp_path / "archive"
    recordings.archive(dest, train, [val])
    assert recordings.collect([dest / "train"], "train") == dict(scheduled=2, usable=1, bytes=16)
    assert recordings.collect([dest / "val"], "val")["usable"] == 1
    assert not list(dest.rglob("*.png"))
    assert "reason" not in load(dest / "train/12160/trial.json")
    cfg = load(dest / "train/recovery/12160/play/config.json")
    assert {"out", "server", "serial"}.isdisjoint(cfg)
    assert load(dest / "train/56459/trial.json")["status"] == "failed_started"
    with pytest.raises(FileExistsError):
        recordings.archive(dest, train, [val])
    with pytest.raises(ValueError, match="development"):
        recordings.collect([val], "test")
    (dest / "val/3591/play/trace.jsonl").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Changed"):
        recordings.collect([dest / "val"], "val")
    (val / "3591/play/screen.h264").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Changed"):
        recordings.archive(tmp_path / "incomplete", train, [val])
    assert not (tmp_path / "incomplete").exists()
