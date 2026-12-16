import io
import json
import threading
from pathlib import Path
from zipfile import ZipFile

import pytest
import requests

from scripts.catalog import Catalog, entries, image_bytes
from scripts.monitor import History, complete_lines
from scripts.report import csv_table, json_for_html, merge
from scripts.results import digest, load, tally
from scripts.studio import Server, Studio, byte_range, launch_command

ROOT = Path(__file__).resolve().parents[1]


def test_live_touch_view_uses_only_finished_rows_and_drops_expired_trails():
    history = History()
    assert history.view(0) is None
    history.add(dict(pts=2.0, ms=3, gestures=[[2, 5]], events=[[0, 5, 0.5, 0.6]]))
    history.add(dict(pts=2.04, ms=4, gestures=[], events=[[2, 5, 0.5, 0.53]]))
    active = history.view(2.04)
    assert active["latency"] == 3.5
    assert active["contacts"] == 1 and active["peak"] == 1
    assert active["counts"] == [0, 0, 1, 0] and active["downs"] == 1
    assert active["pointers"] == [[5, 2, 1.0, [[0.5, 0.6], [0.5, 0.53]]]]
    history.add(dict(pts=2.1, cleanup=True, ms=0, gestures=[], events=[[1, 5, 0.5, 0.49]]))
    assert history.view(2.18)["contacts"] == 0
    assert history.view(2.18)["latency"] == 3.5
    assert history.view(3)["pointers"] == []
    assert history.view(3)["bars"] == [[5, 2, 1.0, 0.9]]
    assert history.view(9)["bars"] == []
    stream = io.BytesIO(b"one\ntwo\npar")
    assert list(complete_lines(stream)) == [b"one\n", b"two\n"]
    assert stream.read() == b"par"


def test_catalog_exposes_only_installed_ids_and_checked_illustrations(tmp_path):
    row = entries()[4]
    folder = tmp_path / "packages"
    folder.mkdir()
    package = folder / "4.pez"
    with ZipFile(package, "w") as z:
        z.writestr("top.png", b"test" * 130)
        z.writestr("effects/large.png", b"large" * 212)
    row["package_sha256"] = digest(package)
    lock = tmp_path / "manifest.jsonl"
    lock.write_text(json.dumps(row))
    cat = Catalog(tmp_path, lock)
    assert set(cat.rows) == {-1, 0, 4}
    assert cat.rows[0]["notes"] == sum(cat.rows[0]["counts"]) == 168
    assert cat.rows[-1]["notes"] == sum(cat.rows[-1]["counts"]) == 270
    assert "--relay" in launch_command(cat, -1, tmp_path / "out", tmp_path / "cache")
    assert cat.art(-1, True) != cat.art(0, True)
    assert not {"sha256", "file", "audio", "events"}.intersection(cat.rows[4])
    assert image_bytes(package, row["package_sha256"]) == b"test" * 130
    package.write_bytes(b"changed")
    with pytest.raises(ValueError):
        image_bytes(package, row["package_sha256"])
    cmd = launch_command(cat, 4, tmp_path / "out", tmp_path / "cache")
    assert cmd[cmd.index("--chart-id") + 1] == "4"
    assert "--headless" in cmd and "--serial" not in cmd
    assert "--hands" in cmd and cmd[cmd.index("--width-mm") + 1] == "210"
    phone = launch_command(cat, 4, tmp_path / "out", tmp_path / "cache", 148, 4)
    assert phone[phone.index("--width-mm") + 1] == "148" and phone[phone.index("--fingers") + 1] == "4"
    with pytest.raises(KeyError):
        cat.art(11, True)


def test_studio_and_launcher_find_the_same_local_collection(tmp_path, monkeypatch):
    from phiramind.collect import verify_package
    from scripts import catalog, demo

    root = tmp_path / "PhiraMind"
    monkeypatch.setattr(catalog, "ROOT", root)
    chart = root / "data/Charts/packages/4.pez"
    chart.parent.mkdir(parents=True)
    with ZipFile(chart, "w") as archive:
        archive.writestr("notes.pec", b"chart" * 30)
    lock = root / "manifest.jsonl"
    lock.write_text(json.dumps(verify_package(chart, catalog.public(entries()[4]))))
    assert Catalog(lock=lock).paths == {4: chart}
    assert demo.library_song(4, lock=lock) == chart
    assert not Catalog(tmp_path / "empty", lock).paths
    with pytest.raises(FileNotFoundError):
        demo.library_song(4, tmp_path / "empty", lock)

    adjacent = tmp_path / "Charts/packages/4.pez"
    adjacent.parent.mkdir(parents=True)
    chart.rename(adjacent)
    assert Catalog(lock=lock).paths == {4: adjacent}
    assert demo.library_song(4, lock=lock) == adjacent


def test_studio_finds_each_video_collection_independently(tmp_path, monkeypatch):
    from scripts import catalog

    root = tmp_path / "PhiraMind"
    monkeypatch.setattr(catalog, "ROOT", root)
    local = root / "data/Evidence"
    adjacent = tmp_path / "Evidence"
    (adjacent / "test").mkdir(parents=True)
    (adjacent / "matched").mkdir()
    (local / "test").mkdir(parents=True)
    assert catalog.evidence_folder("test") == local / "test"
    assert catalog.evidence_folder("matched") == adjacent / "matched"
    (local / "matched").mkdir()
    assert catalog.evidence_folder("matched") == local / "matched"


def test_missing_intro_video_is_flagged_before_arming_android(tmp_path):
    from scripts.catalog import media_issue

    (tmp_path / "packages").mkdir()
    package = tmp_path / "packages" / "4.pez"
    with ZipFile(package, "w") as z:
        z.writestr("info.yml", 'unlockVideo: "opening.mp4"\n')
    original = digest(package)
    lock = tmp_path / "manifest.jsonl"
    lock.write_text(json.dumps({**entries()[4], "package_sha256": original}))
    catalog = Catalog(tmp_path, lock)
    assert "intro video" in catalog.rows[4]["issue"]
    studio = Studio(catalog, tmp_path / "runs", tmp_path / "cache")
    with pytest.raises(ValueError, match="intro video"):
        studio.start(4)
    assert not (tmp_path / "runs").exists() and digest(package) == original
    with ZipFile(package, "a") as z:
        z.writestr("opening.mp4", b"placeholder")
    assert media_issue(package) is None


def test_service_limits_playback_to_the_local_app(tmp_path):
    studio = Studio(Catalog(tmp_path), tmp_path / "runs", tmp_path / "cache")
    with Server(studio) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = requests.Session()
        client.trust_env = False
        try:
            url = server.url
            assert server.server_address[0] == "127.0.0.1"
            assert client.get(server.origin + "/state").status_code == 404
            assert client.get(url + "state", headers={"Host": "example.org"}).status_code == 404
            assert client.get(url + "state").json()["phase"] == "ready"
            assert client.get(url + "library").json()[0]["name"] == "Slipstream"
            assert client.get(url + "play").status_code == 404
            assert client.post(url + "play", json={"id": 0}).status_code == 403
            for origin in ("null", "https://example.org"):
                assert (
                    client.post(url + "play", headers={"Origin": origin}, json={"id": 0}).status_code == 403
                )
            for key in ("4", False, 9999, None):
                res = client.post(url + "play", headers={"Origin": server.origin}, json={"id": key})
                assert res.status_code == 409
            for bad in (
                dict(width=3),
                dict(width=109),
                dict(width=361),
                dict(width=150.5),
                dict(width="210"),
                dict(width=True),
                dict(fingers=10),
                dict(fingers=False),
            ):
                res = client.post(url + "play", headers={"Origin": server.origin}, json=dict(id=-1, **bad))
                assert res.status_code == 409
            assert studio.worker is None and list(tmp_path.iterdir()) == []
        finally:
            client.close()
            server.shutdown()
            thread.join(timeout=2)


def test_replay_byte_ranges_and_output_ownership(tmp_path):
    assert byte_range("bytes=0-9", 20) == (0, 10)
    assert byte_range("bytes=7-", 20) == (7, 20)
    assert byte_range("bytes=-6", 20) == (14, 20)
    for invalid in ("bytes=22-", "bytes=10-7", "bytes=-", "bytes=0-2,4-8"):
        with pytest.raises(ValueError):
            byte_range(invalid, 20)
    studio = Studio(Catalog(tmp_path), tmp_path, tmp_path)
    path = tmp_path / "result.png"
    path.write_bytes(b"abc")
    studio.directory = tmp_path
    studio.state.update(phase="playing", run="a")
    assert studio.artifact("a", "result.png") is None
    studio.state["phase"] = "done"
    assert studio.artifact("a", "result.png") == path
    assert studio.artifact("b", "result.png") is None
    assert studio.artifact("a", "../result.png") is None


def test_report_verifies_numbers_and_treats_titles_as_data(tmp_path):
    raw = load(ROOT / "experiments/validation/texture-learned.json")
    assert raw["summary"] == tally(raw["charts"])
    data = merge(raw, folder=tmp_path)
    assert all(not r["proof"] for r in data["charts"])
    groups = data["patterns"]["groups"]
    assert sorted(k for group in groups for k in group["ids"]) == sorted(r["id"] for r in data["charts"])
    assert sum(g["summary"]["completed"] for g in groups) == raw["summary"]["completed"]
    data["charts"][0]["name"] = "=2+2</script><script>alert(1)</script>"
    assert "</script>" not in json_for_html(data)
    assert "'=2+2" in csv_table(data)
    raw["summary"]["perfect"] += 1
    with pytest.raises(ValueError, match="totals"):
        merge(raw)


def test_chart_angle_and_rate_boundaries_use_the_original_training_strata():
    from scripts.patterns import category

    assert category(dict(notes=540, duration=100, flat=0.75)) == 0
    assert category(dict(notes=541, duration=100, flat=0.75)) == 1
    assert category(dict(notes=540, duration=100, flat=0.7499)) == 2
    assert category(dict(notes=541, duration=100, flat=0.7499)) == 3


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("TimeoutError: No gameplay HUD detected.", "confirm gameplay"),
        ("RuntimeError: Expected ('results',), found unknown", "incomplete"),
        ("RuntimeError: Could not confirm offline mode", "verify offline"),
        ("RuntimeError: Phira lost foreground", "foreground"),
        ("emulator-5584 already exists", "already in use"),
        ("unknown problem", "exited with code 42"),
    ],
)
def test_demo_error_summaries_use_recent_known_messages_only(tmp_path, reason, expected):
    from scripts.studio import failure_reason

    log = tmp_path / "run.log"
    log.write_bytes(
        b"TimeoutError: No gameplay HUD detected" + b"." * 9000 + b"\xff/private/path " + reason.encode()
    )
    message = failure_reason(log, 42)
    assert expected in message
    assert "/private" not in message


def test_live_controller_rate_tracks_input_clock_and_resets_on_cleanup():
    history = History()
    for i in range(121):
        t = i / 60
        history.add(dict(pts=t, ms=3, events=[], gestures=[]))
    assert history.view(2)["controller_hz"] == 60
    for i in range(1, 81):
        history.add(dict(pts=2 + i / 20, ms=3, events=[], gestures=[]))
    assert history.view(6)["controller_hz"] == 20
    history.add(dict(pts=6.1, ms=0, events=[], gestures=[], cleanup=True))
    assert history.view(6.1)["controller_hz"] is None
    assert history.view(6.1)["latency"] == 3


def test_live_glass_only_renders_active_pads_while_old_trails_fade():
    from phiramind.body import Body

    history = History()
    pose = Body(148).snapshot()
    history.add(dict(pts=0.5, ms=3, events=[[0, 0, 0.4, 0.7]], gestures=[[0, 0]], pose=pose))
    assert history.view(0.5)["planted"] == [[0, 0.0]]
    history.add(dict(pts=0.55, ms=3, events=[[1, 0, 0.4, 0.7]], gestures=[], pose=pose))
    frame = history.view(0.56)
    assert frame["pointers"] and not frame["planted"] and frame["pose"] == pose
    history.add(dict(pts=0.60, ms=3, events=[], gestures=[]))
    assert "pose" not in history.view(0.60)
