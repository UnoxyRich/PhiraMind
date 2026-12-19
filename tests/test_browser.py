"""Exercise the actual local web assets without starting Android or contacting external sites."""

import os
import threading
from pathlib import Path

import pytest

from scripts.catalog import Catalog
from scripts.report import build
from scripts.studio import Server, Studio

pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as runtime:
        try:
            chrome = runtime.chromium.launch(channel="chrome", headless=True)
        except pw.Error as exc:
            if os.getenv("STUDIO_BROWSER_TESTS"):
                raise
            pytest.skip(str(exc))
        yield chrome
        chrome.close()


def test_finger_tour_without_movies_rewinds_to_the_chosen_contact(browser, tmp_path):
    from scripts.tour import build as guide

    output = tmp_path / "Start here.html"
    data = guide(output)
    assert len(data["clips"]) == 6 and len(data["songs"]) == 5
    assert not data["available"]
    page = browser.new_page(viewport={"width": 1360, "height": 900})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(output.as_uri())
        pw.expect(page.locator("#native")).to_be_hidden()
        page.get_by_text("Compare finger travel").click()
        fit = page.locator(".fit-detail")
        pw.expect(fit).to_contain_text("Nearest contact is R2, 84.1 mm away")
        page.get_by_role("button", name="Check R1 at this landing").click()
        pw.expect(fit).to_contain_text("R1 would stretch 84.1 mm from R2. Their span limit is 51 mm")
        page.locator("#which").click()
        pw.expect(page.locator("#constraint")).to_contain_text("Their span limit is 51 mm")
        page.locator(".trace-next").click()
        page.locator("#inspect").click()
        pw.expect(page.get_by_role("button", name="Check R1 at this landing")).to_be_focused()
        pw.expect(fit).to_contain_text("R1 would stretch 84.1 mm from R2")
        page.get_by_role("button", name="Check R2 at this landing").click()
        pw.expect(fit).to_contain_text("R2 is already down")
        page.locator("#steps button").nth(1).click()
        page.get_by_text("Compare finger travel").click()
        page.get_by_role("button", name="Check R2 at this landing").click()
        pw.expect(fit).to_contain_text("wrist is 7.4 mm short")
        page.get_by_role("button", name="Check R1 at this landing").click()
        pw.expect(fit).to_contain_text("needs 76.1 ms more")
        page.locator("#steps button").nth(4).click()
        pw.expect(page.locator("#received")).to_contain_text("L4 landed at pixel (238, 351)")
        pw.expect(page.locator("#received")).to_contain_text("all 4 moves in order")
        pw.expect(page.locator("#received")).to_contain_text("116 ms from press to lift")
        pw.expect(page.locator(".trace-count")).to_have_text("8 fingers")
        assert not page.locator("a[href]:not([href^='https:'])").count()
        initial = page.locator(".trace-clock").inner_text()
        page.locator("#preview").click()
        pw.expect(page.locator(".trace-play")).to_have_text("Pause")
        pw.expect(page.locator(".trace-play")).to_have_text("Play", timeout=10000)
        pw.expect(page.locator(".trace-clock")).to_have_text(initial)
        pw.expect(page.locator(".trace-count")).to_have_text("8 fingers")
        page.set_viewport_size({"width": 390, "height": 844})
        page.get_by_text("Compare finger travel").click()
        pw.expect(fit).to_contain_text("Nearest contact is L3, 10.3 mm away")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.locator("#choose").select_option("5")
        pw.expect(page.locator("#title")).to_have_text("Combine a hold and flick")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors
    finally:
        page.close()


def test_browser_local_song_search_and_shutdown(browser, tmp_path):
    studio = Studio(Catalog(tmp_path), tmp_path / "runs", tmp_path / "cache")
    page = browser.new_page(viewport={"width": 390, "height": 844})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    with Server(studio) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            page.goto(server.url)
            page.locator("#action:enabled").wait_for(timeout=5000)
            assert page.locator("#libraryTotal").inner_text() == "2 charts"
            assert page.locator("#statsLabel").inner_text() == "168 notes"
            assert page.evaluate("document.body.scrollWidth === innerWidth")
            page.keyboard.press("/")
            assert page.evaluate("document.activeElement.id") == "find"
            page.locator("#find").fill("missing song")
            assert page.locator(".song").count() == 0
            page.locator("#find").fill("relay")
            page.locator(".song").click()
            assert page.locator("#statsLabel").inner_text() == "270 notes"
            page.get_by_label("Simulated playfield width").select_option("148")
            page.get_by_label("Available fingers").select_option("4")
            assert page.locator("#fingerKeys .unavailable").count() == 4
            assert page.locator("#headline").inner_text() == "Relay"
            page.locator("#find").fill("slip")
            page.locator(".song").click()
            assert page.locator("#headline").text_content() == "Slipstream"
            assert not page.locator("#stopIcon").is_visible()
            page.locator("#quit").click()
            page.locator("#closed").wait_for(timeout=5000)
            assert studio.worker is None and not errors
        finally:
            server.shutdown()
            thread.join(timeout=2)
            page.close()


def test_real_dimensions_drive_simulated_finger_distance(browser, tmp_path, monkeypatch):
    studio = Studio(Catalog(tmp_path), tmp_path / "runs", tmp_path / "cache")
    played = []
    monkeypatch.setattr(studio, "_play", lambda key, dest, mm, fingers: played.append((key, mm, fingers)))
    page = browser.new_page(viewport={"width": 360, "height": 760})
    page.set_default_timeout(5000)
    with Server(studio) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            page.goto(server.url)
            width = page.get_by_label("Simulated playfield width")
            width.select_option("measure")
            assert page.locator("#panelWidth").input_value() == "210"
            apply = page.locator("#measureApply")
            for mm in ("", "109", "361"):
                page.locator("#panelWidth").fill(mm)
                assert apply.is_disabled()
            for mm in ("110", "360"):
                page.locator("#panelWidth").fill(mm)
                assert apply.is_enabled()
            page.locator("#panelWidth").fill("150")
            for height in ("130", "55", "60"):
                page.locator("#panelHeight").fill(height)
                assert apply.is_disabled()
            page.locator("#panelHeight").fill("67.5")
            assert page.locator("#panelSummary").inner_text() == "120 mm playfield · 15 mm on each side"
            screen, field = (page.locator(q).bounding_box() for q in ("#panelPreview", "#panelField"))
            assert screen["x"] > 0 and screen["x"] + screen["width"] < 360
            assert field["width"] / screen["width"] == pytest.approx(0.8, abs=0.002)
            assert field["width"] / field["height"] == pytest.approx(16 / 9, abs=0.002)
            apply.click()
            assert width.input_value() == "120"
            width.select_option("measure")
            page.locator("#panelHeight").fill("75")
            page.keyboard.press("Escape")
            assert width.input_value() == "120"
            width.select_option("measure")
            assert page.locator("#panelHeight").input_value() == "67.5"
            page.locator("#measureCancel").click()
            page.get_by_label("Available fingers").select_option("4")
            with page.expect_response(server.url + "play") as response:
                page.locator("#action").click()
            assert response.value.ok
            studio.worker.join(timeout=2)
            assert played == [(0, 120, 4)]
            page.reload()
            page.get_by_role("button", name="Stop", exact=True).wait_for()
            assert width.input_value() == "120" and width.is_disabled()
        finally:
            server.shutdown()
            thread.join(timeout=2)
            page.close()


def test_standalone_export_sort_filter_and_inspect(browser, tmp_path):
    build(ROOT / "experiments/validation/texture-learned.json", tmp_path)
    page = browser.new_page()
    page.set_default_timeout(6500)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.goto((tmp_path / "Results.html").as_uri())
        assert page.locator("tbody tr").count() == 8
        page.locator(".filter-outcomes").select_option("ap")
        assert page.locator("tbody tr").count() == 1
        page.locator(".filter-outcomes").select_option("all")
        page.locator(".sort-results").select_option("highest")
        page.locator("tbody tr button").first.click()
        assert page.locator("dialog").is_visible()
        assert "1,000,000" in page.locator("dialog").inner_text()
        page.keyboard.press("Escape")
        page.locator(".bar-field button").first.focus()
        page.keyboard.press("ArrowRight")
        page.keyboard.press("Enter")
        assert page.locator("dialog").is_visible()
        page.locator(".close-proof").click()
        assert not errors
    finally:
        page.close()


def test_active_session_exposes_stop_and_recovers_after_cancellation(browser, tmp_path):
    studio = Studio(Catalog(tmp_path), tmp_path / "runs", tmp_path / "cache")
    studio.state.update(phase="boot", run="browser-session", id=0)
    page = browser.new_page()
    page.set_default_timeout(5000)
    with Server(studio) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            page.goto(server.url)
            page.get_by_role("button", name="Stop", exact=True).wait_for()
            assert page.locator("#stopIcon").is_visible()
            assert page.locator("#width").is_disabled() and page.locator("#digits").is_disabled()
            assert not page.locator("#playIcon").is_visible()
            assert page.locator("#quit").is_disabled() and page.locator(".song:enabled").count() == 0
            studio._set(phase="stopped")
            page.get_by_role("button", name="Play with AI", exact=True).wait_for()
            assert page.locator("#playIcon").is_visible() and not page.locator("#stopIcon").is_visible()
            assert page.locator("#quit").is_enabled() and page.locator(".song:enabled").count() == 2
            assert not page.locator("#loading").is_visible()
        finally:
            server.shutdown()
            thread.join(timeout=2)
            page.close()


def test_touch_replay_is_usable_without_local_movie(browser):
    import base64

    from scripts.contact_log import encode, encode_air

    rows = [
        dict(pts=0.4, events=[[0, 0, 0.25, 0.75]], hover=[[1, 0.69, 0.62]]),
        dict(pts=0.46, events=[[1, 0, 0.25, 0.75]]),
        dict(pts=1.5, events=[[0, 1, 0.60, 0.55], [0, 2, 0.14, 0.62]]),
        dict(pts=1.75, events=[[1, 1, 0.60, 0.55], [1, 2, 0.14, 0.62]]),
    ]
    page = browser.new_page()
    page.set_default_timeout(4000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.set_content("<main></main>")
        page.add_script_tag(path=str(ROOT / "scripts/web/contacts.js"))
        page.evaluate(
            """({events,air})=>{
        window.stopTrace=renderContacts(document.querySelector('main'),{events,air,duration:6},null)
        }""",
            dict(
                events=base64.b64encode(encode(rows, 0)).decode("ascii"),
                air=base64.b64encode(encode_air(rows, 0)).decode("ascii"),
            ),
        )
        assert page.locator(".trace-count").inner_text() == "1 finger"
        page.get_by_role("button", name="Plans on").click()
        assert page.get_by_role("button", name="Plans off").get_attribute("aria-pressed") == "false"
        page.get_by_role("button", name="Next press").click()
        assert page.locator(".trace-count").inner_text() == "2 fingers"
        page.get_by_role("button", name="Previous press").click()
        assert page.locator(".trace-count").inner_text() == "1 finger"
        page.get_by_role("button", name="Play", exact=True).click()
        page.wait_for_function("Number(document.querySelector('input').value) > .55")
        page.get_by_role("button", name="Pause", exact=True).click()
        page.evaluate("window.stopTrace()")
        assert not errors
    finally:
        page.close()


def test_step_through_finger_rolls_sweeps_and_distances_at_real_send_times(browser):
    import base64

    from scripts.contact_log import encode, encode_air, encode_sent

    rows = [
        dict(pts=0.92, events=[], hover=[[0, 0.27, 0.7]]),
        dict(pts=0.96, events=[], hover=[[0, 0.36, 0.7]]),
        dict(pts=0.98, events=[], hover=[[0, 0.38, 0.7]]),
        dict(pts=1.0, events=[[0, 0, 0.4, 0.7]], sent_us=[8000]),
        dict(pts=1.05, events=[[1, 0, 0.4, 0.7]], sent_us=[58000]),
        dict(pts=1.10, events=[], hover=[[2, 0.39, 0.7]]),
        dict(pts=1.11, events=[], hover=[[1, 0.61, 0.7]]),
        dict(pts=1.13, events=[[0, 2, 0.41, 0.7]], sent_us=[134000]),
        dict(pts=1.18, events=[[1, 2, 0.41, 0.7]], sent_us=[186000]),
        dict(pts=1.45, events=[[0, 0, 0.1, 0.7]], sent_us=[458000], gestures=[[1, 0]], hold_flicks=[0]),
        dict(pts=1.49, events=[[2, 0, 0.1, 0.5]], sent_us=[500000]),
        dict(pts=1.55, events=[[2, 0, 0.1, 0.7]], sent_us=[560000]),
        dict(pts=1.60, events=[[0, 1, 0.8, 0.3]], sent_us=[610000]),
        dict(pts=1.65, events=[[1, 1, 0.8, 0.3]], sent_us=[660000]),
        dict(pts=1.68, events=[[0, 3, 0.7, 0.2]], sent_us=[690000]),
        dict(pts=1.74, events=[[1, 3, 0.7, 0.2]], sent_us=[750000]),
        dict(pts=2.3, events=[[1, 0, 0.1, 0.7]], sent_us=[1308000]),
    ]
    page = browser.new_page(viewport=dict(width=390, height=860))
    try:
        page.set_content("<main></main>")
        page.add_style_tag(path=str(ROOT / "scripts/web/benchmark.css"))
        page.add_script_tag(path=str(ROOT / "scripts/web/contacts.js"))
        page.evaluate(
            "info=>window.renderContacts(document.querySelector('main'),info,null)",
            dict(
                duration=3,
                events=base64.b64encode(encode(rows, 0)).decode(),
                air=base64.b64encode(encode_air(rows, 0)).decode(),
                sent=base64.b64encode(encode_sent(rows)).decode(),
                width_mm=210,
                fingers=4,
                reach_limit=3.8,
            ),
        )
        assert page.locator(".stroke strong").inner_text() == "L1 · Tap"
        landing, step = page.locator(".trace-placement span").all()
        assert landing.inner_text() == "L1 landed 84.1 mm from left · 82.6 mm from top"
        assert step.inner_text() == "Last planned step · 4.3 mm in 20 ms"
        page.get_by_role("button", name="Plans on").click()
        assert step.is_hidden() and landing.is_visible()
        select = page.get_by_label("Step through technique")
        select.select_option(label="Approaches (1)")
        assert step.is_visible()
        assert page.get_by_role("button", name="Plans on").get_attribute("aria-pressed") == "true"
        select.select_option(label="Finger rolls (1)")
        assert page.locator(".stroke strong").inner_text() == "L1 → L2"
        assert step.inner_text() == "No visible plan before contact"
        assert page.locator(".touch-dwell strong").inner_text() == "52 ms"
        select.select_option(label="Hold + flick (1)")
        assert page.locator(".stroke strong").inner_text() == "L1 · Hold + flick"
        assert page.locator(".touch-flight strong").inner_text() == "400 ms"
        assert page.locator(".touch-reach strong").inner_text() == "63.1 mm"
        # Packet y positions round to 377, 270 and 377 on a 540px screen.
        distance = (377 - 270) * 2 * 210 * 9 / (16 * 539)
        assert page.locator(".touch-slide strong").inner_text() == f"{distance:.1f} mm"
        page.get_by_text("Compare finger travel").click()
        chosen = page.locator(".trace-budget .chosen")
        assert chosen.locator("th").inner_text() == "L1"
        from phiramind.hands import flight_time

        d = (384 - 96) / 959 * 210
        assert chosen.locator("td").all_text_contents() == [
            "63.1 mm",
            "400.0 ms",
            f"{flight_time(d) * 1000:.1f} ms",
            "Played",
        ]
        select.select_option(label="R2 · Right middle (1)")
        assert chosen.locator("th").inner_text() == "R2"
        options = page.locator(".trace-budget tbody tr")
        assert options.count() == 4
        assert "On glass" in options.nth(0).inner_text()
        assert "Too soon" in options.nth(1).inner_text()
        assert "In time" in options.nth(2).inner_text()
        options.nth(2).get_by_role("button").click()
        pw.expect(page.locator(".fit-detail")).to_contain_text("span limit is 51 mm")
        options.nth(0).get_by_role("button").click()
        # Use L1's current position, before its final UP.
        pw.expect(page.locator(".fit-detail")).to_contain_text("L1 is already down")
        assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
    finally:
        page.close()


def test_angle_and_density_group_filter_is_reversible_on_small_screens(browser, tmp_path):
    build(ROOT / "experiments/validation/transfer-smooth.json", tmp_path)
    page = browser.new_page(viewport={"width": 320, "height": 818})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.goto((tmp_path / "Results.html").as_uri())
        toggle = page.locator(".pattern-panel summary")
        toggle.click()
        groups = page.locator(".pattern-grid button")
        assert groups.count() == 4
        assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
        for index, n in enumerate((2, 9, 5, 6)):
            groups.nth(index).click()
            assert page.locator(".logbook tbody tr").count() == n
            assert page.locator(".bar-field .muted-bar").count() == 22 - n
            assert groups.nth(index).get_attribute("aria-pressed") == "true"
        toggle.click()
        pw.expect(page.locator(".logbook tbody tr")).to_have_count(22)
        assert not errors
    finally:
        page.close()


def test_wide_phone_study_measures_from_the_active_field(browser, tmp_path, monkeypatch):
    """A flight between margins is one playfield wide and a half field tall."""
    import csv
    import json

    from scripts import study

    config = dict(
        touch=True,
        record=True,
        details=True,
        model_sha256="0" * 64,
        tuning=dict(hands=True, width_mm=120, fingers=4, reach_limit=3.8),
    )
    stats = dict(stream_size=[960, 432], playfield_left_px=96, peak_contacts=1, downs=2, dispatch={})
    rows = [
        dict(pts=1.0, events=[[0, 0, 96 / 959, 0.0]], sent_us=[8000]),
        dict(pts=1.05, events=[[1, 0, 96 / 959, 0.0]], sent_us=[58000]),
        dict(pts=1.58, events=[], hover=[[0, 800 / 959, 0.5]]),
        dict(pts=1.6, events=[[0, 0, 863 / 959, 216 / 431]], sent_us=[608000]),
        dict(pts=1.65, events=[[1, 0, 863 / 959, 216 / 431]], sent_us=[658000]),
    ]
    (tmp_path / "summary.json").write_text(json.dumps(stats))
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "screen.pts").write_text("1 0.5 9\n2 1.05 10\n3 1.6 11\n4 1.7 12\n")
    monkeypatch.setattr(study, "remux", lambda source, ticks, dest: dest.write_bytes(b"movie"))
    path = tmp_path / "Study.html"
    data = study.build(tmp_path, "Android", path)
    assert data["game"] is None
    page = browser.new_page(viewport=dict(width=390, height=860))
    try:
        page.goto(path.as_uri())
        page.get_by_role("button", name="Next press").click()
        assert "120.0 mm from left · 33.8 mm from top" in page.locator(".trace-placement").inner_text()
        assert "9.9 mm in 20 ms" in page.locator(".trace-placement").inner_text()
        assert page.locator(".touch-reach strong").inner_text() == "124.7 mm"
        assert page.locator(".trace-surface canvas").get_attribute("height") == "432"
        bounds = page.locator(".trace-surface").bounding_box()
        assert bounds["width"] / bounds["height"] == pytest.approx(20 / 9, abs=0.01)
        with page.expect_download() as file:
            page.get_by_role("link", name="Download presses (CSV)").click()
        with file.value.path().open(newline="") as source:
            a, b = csv.DictReader(source)
        assert (a["finger"], a["down_x_px"], a["down_x_mm"]) == ("L1", "96", "0.0")
        assert b["down_x_px"] == "863" and b["down_x_mm"] == "120.0"
        assert float(b["reach_mm"]) == pytest.approx(124.7, abs=0.05)
        assert float(b["planned_step_mm"]) == pytest.approx(9.9, abs=0.05)
        assert b["flight_ms"] == "550.0" and b["contact_ms"] == "50.0"
    finally:
        page.close()


def test_technique_search_jumps_into_matching_contacts_and_restores_order(browser, tmp_path):
    import base64

    from scripts.pixel_check import read_bundle, viewport
    from scripts.presses import presses, techniques
    from scripts.report import merge
    from scripts.results import load

    # Exercise the results controls with the real packet logs from two
    # separate calibration runs. These are isolated, in-memory UI fixtures.
    data = merge(load(ROOT / "experiments/validation/transfer-linked.json"), folder=tmp_path)
    for row, tag in zip(data["charts"][:2], ("phone", "relay"), strict=True):
        p = ROOT / "experiments/calibration" / tag
        doc = read_bundle(p)
        item = doc["item"]
        t = doc["tuning"]
        display = viewport(item)
        raw, sent = (p / "touch.bin").read_bytes(), (p / "touch.sent").read_bytes()
        hits = presses(row["id"], raw, sent, t["width_mm"], t["reach_limit"], display)
        row["name"] = tag
        row["replay"] = dict(
            events=base64.b64encode(raw).decode(),
            sent=base64.b64encode(sent).decode(),
            duration=66,
            width_mm=t["width_mm"],
            reach_limit=t["reach_limit"],
            fingers=t["fingers"],
            video=False,
        )
        row["techniques"] = techniques(hits)
        row["proof"] = True
    page = browser.new_page(viewport=dict(width=370, height=820))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.set_content('<main class="bench"></main>')
        page.add_style_tag(path=str(ROOT / "scripts/web/benchmark.css"))
        for script in ("contacts", "benchmark"):
            page.add_script_tag(path=str(ROOT / f"scripts/web/{script}.js"))
        page.evaluate('data=>renderBenchmark(document.querySelector("main"),data,"","")', data)
        order = page.get_by_label("Sort results", exact=True)
        order.select_option("id")
        toggle = page.locator(".technique-panel summary")
        toggle.click()
        buttons = page.locator(".technique-grid button")
        assert buttons.count() == 6
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        for i, key in enumerate(["rolls", "chords", "anchors", "sweeps", "slides", "reaches"]):
            buttons.nth(i).click()
            expected = sorted(
                (r for r in data["charts"] if r.get("techniques", {}).get(key, 0) > 0),
                key=lambda r: (-r["techniques"][key], r["id"]),
            )
            assert order.input_value() == "examples"
            table = page.locator(".logbook tbody tr")
            assert table.count() == len(expected)
            assert page.locator(".bar-field .muted-bar").count() == len(data["charts"]) - len(expected)
            assert table.first.locator("button").inner_text() == expected[0]["name"]
            table.first.locator("button").click()
            assert page.get_by_role("button", name="Touch replay").get_attribute("aria-pressed") == "true"
            select = page.get_by_label("Step through technique")
            assert select.input_value() == str(i + 1)
            n = expected[0]["techniques"][key]
            assert select.locator("option:checked").inner_text().endswith(f"({n})")
            page.get_by_label("Close details").click()
        toggle.click()
        pw.expect(page.locator(".logbook tbody tr")).to_have_count(len(data["charts"]))
        assert order.input_value() == "id"
        chart = data["charts"][0]["id"]
        page.evaluate("hash=>location.hash=hash", f"#replay-{chart}-27")
        pw.expect(page.locator("dialog[open] .proof-heading")).to_contain_text(f"Chart {chart}")
        assert page.get_by_role("button", name="Touch replay").get_attribute("aria-pressed") == "true"
        pw.expect(page.locator("dialog[open] .trace-clock")).to_be_visible()
        page.get_by_label("Close details").click()
        pw.expect(page.locator("dialog[open]")).to_have_count(0)
        assert errors == []
    finally:
        page.close()


def test_landing_map_steps_between_chord_members_and_cycles_repeated_locations(browser):
    import base64
    import math

    from scripts.contact_log import encode, encode_sent

    rows = [
        dict(pts=0.5, events=[[0, 0, 0.25, 0.75], [0, 1, 0.75, 0.75]], sent_us=[500000, 500080]),
        dict(pts=0.56, events=[[1, 0, 0.25, 0.75], [1, 1, 0.75, 0.75]], sent_us=[560000, 560100]),
        dict(pts=1.5, events=[[0, 2, 0.25, 0.75]], sent_us=[1500000]),
        dict(pts=1.56, events=[[1, 2, 0.25, 0.75]], sent_us=[1560000]),
        dict(pts=2.5, events=[[0, 0, 0.60, 0.55]], sent_us=[2500000]),
        dict(pts=2.55, events=[[1, 0, 0.60, 0.55]], sent_us=[2550000]),
    ]
    p = browser.new_page(viewport=dict(width=390, height=830))
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    try:
        p.set_content("<main></main>")
        p.add_style_tag(path=str(ROOT / "scripts/web/benchmark.css"))
        p.add_script_tag(path=str(ROOT / "scripts/web/contacts.js"))
        p.evaluate(
            'info=>renderContacts(document.querySelector("main"),info,null)',
            dict(
                events=base64.b64encode(encode(rows, 0)).decode(),
                sent=base64.b64encode(encode_sent(rows)).decode(),
                width_mm=210,
                fingers=4,
                duration=4,
                reach_limit=3.8,
            ),
        )
        p.get_by_text("Explore landing positions").click()
        canvas = p.locator(".trace-map canvas")
        counts = p.locator(".map-hands span")
        pw.expect(counts).to_have_text(["Left 3", "Right 1"])
        selected = p.locator(".map-selected")
        assert selected.inner_text().startswith("L1 · 1 of 4")
        stamp = p.locator(".trace-clock").inner_text()
        p.get_by_role("button", name="Next press").click()
        assert selected.inner_text().startswith("R1 · 2 of 4")
        assert p.locator(".trace-clock").inner_text() == stamp
        canvas.press("ArrowLeft")
        assert selected.inner_text().startswith("L1 · 1 of 4")
        box = canvas.bounding_box()
        location = dict(
            x=box["width"] * (24 + 960 * 240 / 959) / 1008, y=box["height"] * (24 + 540 * 404 / 539) / 588
        )
        canvas.click(position=location)
        assert selected.inner_text().startswith("L2 · 3 of 4")
        canvas.click(position=location)
        assert selected.inner_text().startswith("L1 · 1 of 4")
        canvas.press("End")
        reach = 210 * math.hypot((575 - 240) / 959, (404 - 296) * 9 / (16 * 539))
        assert selected.inner_text() == f"L1 · 4 of 4 · {reach:.1f} mm reach"
        p.get_by_label("Step through technique").select_option(label="Chords (2)")
        assert selected.inner_text().startswith("L1 · 1 of 2")
        assert counts.all_inner_texts() == ["Left 1", "Right 1"]
        canvas.press("ArrowRight")
        assert selected.inner_text().startswith("R1 · 2 of 2")
        assert p.evaluate("document.body.scrollWidth<=innerWidth")
        assert errors == []
    finally:
        p.close()


def test_density_map_filters_and_opens_nearest_member_of_a_chord(browser, tmp_path):
    import base64

    from scripts.contact_log import encode, encode_sent
    from scripts.report import merge
    from scripts.results import load

    # Use two songs with similar presses, including two at a shared video time.
    data = merge(load(ROOT / "experiments/validation/transfer-linked.json"), folder=tmp_path)
    data["charts"] = data["charts"][:2]
    data.pop("patterns")
    for row, label, y in zip(data["charts"], ["Near", "Distant"], [0.5, 0.85], strict=True):
        frames = [
            dict(pts=0.5, events=[[0, 1, 0.8, y]], sent_us=[500000]),
            dict(pts=0.56, events=[[1, 1, 0.8, y]], sent_us=[560000]),
            dict(pts=1.5, events=[[0, 0, 0.4, y], [0, 1, 0.5, y]], sent_us=[1500000, 1500140]),
            dict(pts=1.56, events=[[1, 0, 0.4, y], [1, 1, 0.5, y]], sent_us=[1560000, 1560140]),
        ]
        row["name"] = label
        row["replay"] = dict(
            events=base64.b64encode(encode(frames, 0)).decode(),
            sent=base64.b64encode(encode_sent(frames)).decode(),
            width_mm=210,
            fingers=8,
            reach_limit=3.8,
            duration=3,
            video=False,
        )
        row["techniques"] = dict(chords=2, reaches=1)
        row["proof"] = True
    page = browser.new_page(viewport=dict(width=370, height=815))
    page.set_default_timeout(6000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.set_content('<main class="bench"></main>')
        page.add_style_tag(path=str(ROOT / "scripts/web/benchmark.css"))
        for script in ("contacts", "benchmark"):
            page.add_script_tag(path=str(ROOT / f"scripts/web/{script}.js"))
        page.evaluate('data=>renderBenchmark(document.querySelector("main"),data,"","")', data)
        panel = page.locator(".placement-panel")
        panel.locator("summary").click()
        counts = panel.locator("dd")
        pw.expect(counts).to_have_text(["2", "4", "62.8 mm", "62.8 mm"])
        picker = panel.locator("select")
        picker.select_option("L1")
        pw.expect(counts).to_have_text(["2", "0", "—", "—"])
        picker.select_option("all")
        page.locator(".technique-panel summary").click()
        page.locator(".technique-grid button").nth(1).click()
        assert panel.locator("strong").inner_text() == "4 presses in 2 songs"
        canvas = panel.locator("canvas")
        canvas.click()
        assert panel.locator("strong").inner_text().startswith("1 press in 1 song")
        assert panel.locator(".nearby").inner_text().startswith("R1 · Near · 1.50 s")
        canvas.press("Enter")
        assert not errors
        assert page.locator("dialog").is_visible()
        assert page.get_by_label("Step through technique").input_value() == "2"
        assert page.locator(".trace-map").is_visible()
        selected = page.locator(".map-selected")
        page.get_by_text("Explore landing positions").click()
        pw.expect(selected).to_contain_text("R1 · 2 of 2")
        page.keyboard.press("Escape")
        canvas.press("ArrowLeft")
        page.get_by_label("Find a result").fill("Distant")
        assert panel.locator(".open-area").is_disabled()
        canvas.press("Escape")
        assert panel.locator("strong").inner_text() == "2 presses in 1 song"
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert errors == []
    finally:
        page.close()


def test_side_by_side_pair_navigation_without_recordings(browser, tmp_path):
    from scripts.pairs import build as comparison

    output = tmp_path / "Compare.html"
    comparison(output)
    page = browser.new_page(viewport=dict(width=362, height=790))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.goto(output.as_uri())
        assert page.locator(".digit b").all_inner_texts() == ["R2", "R1"]
        assert page.locator(".readings dd").all_inner_texts()[::4] == ["1.1 mm", "37.4 mm"]
        assert page.locator(".glass small:visible").count() == 2
        assert page.locator("#current").inner_text().endswith("/ 38")
        page.locator("#scope").select_option("every")
        page.locator("#position").press("End")
        assert page.locator("#next").is_disabled()
        assert page.locator("#current").inner_text() == "214 / 214"
        page.locator("#tech").select_option("4")
        assert page.locator("#current").inner_text() == "1 / 4"
        page.get_by_role("button", name="Next pair").click()
        assert page.locator("#current").inner_text() == "2 / 4"
        page.locator("#scope").select_option("changed")
        assert page.locator("#tech").input_value() == "0"
        page.locator("#big").click()
        assert page.locator(".digit b").all_inner_texts() == ["R2", "R1"]
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors
    finally:
        page.close()


def test_switch_community_comparison_songs_and_handle_same_fingers_only(browser, tmp_path):
    from copy import deepcopy

    from scripts.pairs import compare, render

    sample = compare(tmp_path)
    for p in ("tablet", "phone"):
        sample[p]["accuracy"] = 97.3
    sample.update(id=12, name="<Trial>", changed=38, matched=214)
    second = deepcopy(sample)
    second.update(id=13, name="Other", changed=0)
    second["rows"] = [r for r in second["rows"] if not r["changed"]]
    second["matched"] = len(second["rows"])
    output = tmp_path / "Two.html"
    render(output, dict(songs=[sample, second], summary=dict(changed=38, matched=390)))
    page = browser.new_page(viewport=dict(width=345, height=780))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.goto(output.as_uri())
        assert page.locator("#song option").first.text_content().startswith("<Trial>")
        assert page.locator("#current").inner_text().endswith("/ 38")
        page.locator("#song").select_option("1")
        assert page.locator("#scope").input_value() == "every"
        assert page.locator("#current").inner_text().endswith("/ 176")
        assert page.locator("canvas").count() == 2
        page.locator("#song").select_option("0")
        assert page.locator("#scope").input_value() == "changed"
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors
    finally:
        page.close()


def test_studio_compare_page_loads_without_gameplay_or_local_videos(browser, tmp_path, monkeypatch):
    from scripts import song_pairs

    monkeypatch.setattr(song_pairs, "MOVIES", tmp_path)
    song_pairs.studio_data.cache_clear()
    studio = Studio(Catalog(tmp_path), tmp_path / "runs", tmp_path / "cache")
    errors = []
    with Server(studio) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        page = browser.new_page(viewport={"width": 365, "height": 870})
        page.set_default_timeout(20000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        try:
            page.goto(server.url)
            link = page.get_by_role("link", name="Compare hands")
            assert link.is_visible() and link.get_attribute("target") == "_blank"
            page.goto(server.url + "compare#song-3591")
            page.locator("#song").wait_for()
            assert page.locator("#song option").count() == 21
            assert "3591" in page.locator("#song option:checked").inner_text()
            assert page.locator(".glass small:visible").count() == 2
            assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
            assert studio.state["phase"] == "ready"
            assert not errors
        finally:
            page.close()
            server.shutdown()
            worker.join(timeout=3)
            song_pairs.studio_data.cache_clear()


def test_3d_offline_orbit_and_step_to_an_eight_note_chord(browser, tmp_path):
    from scripts.hand_view import LIVE
    from scripts.hand_view import build as render

    target = tmp_path / "Hands in 3D.html"
    assert render(target, featured=True) == dict(sessions=7 + len(LIVE), recordings=0)
    page = browser.new_page(viewport={"width": 1240, "height": 790}, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.goto(target.as_uri() + "#44539/press/47")
        pw.expect(page.locator("#loading")).to_be_hidden(timeout=20000)
        pw.expect(page.locator("#gesture")).to_contain_text("#47")
        pw.expect(page.locator("#sourceMode")).to_have_text("Reconstructed")
        pw.expect(page.locator(".fingers .down")).to_have_count(8)
        pw.expect(page.locator("#field")).to_be_visible()
        page.get_by_role("button", name="X-ray").click()
        pw.expect(page.locator("#bones")).to_have_attribute("aria-pressed", "true")
        glass = page.locator("#glass")
        before = glass.get_attribute("style")
        page.get_by_role("button", name="Side", exact=True).click()
        assert glass.get_attribute("style") != before
        page.get_by_role("button", name="Previous press").click()
        pw.expect(page.locator("#gesture")).to_contain_text("#46")
        page.get_by_role("button", name="Next press").click()
        pw.expect(page.locator("#gesture")).to_contain_text("#47")
        recorded = page.get_by_role("link", name="Watch recorded run")
        pw.expect(recorded).to_have_attribute("href", "#live-eight")
        recorded.click()
        pw.expect(page.locator("#recordedRun")).to_be_hidden()
        pw.expect(page.locator("#sourceMode")).to_have_text("Recorded motion")
        pw.expect(page.locator("#facts")).to_contain_text("89.63% accuracy")
        pw.expect(page.locator(".fingers .down")).to_have_count(8)
        pw.expect(page.locator(".fingers .limited")).to_have_count(0)
        pw.expect(page.locator("#mechanics")).to_contain_text("mm")
        pin = page.get_by_role("button", name="Inspect left little")
        pin.click()
        pw.expect(pin).to_have_attribute("aria-pressed", "true")
        page.get_by_role("button", name="Next press").click()
        pw.expect(page.locator("#digit")).to_have_text("Left little")
        pw.expect(page.locator("#velocity")).to_contain_text("mm/s")
        pw.expect(page.locator("#pair")).not_to_contain_text("undefined")
        pin.click()
        pw.expect(pin).to_have_attribute("aria-pressed", "false")
        page.set_viewport_size({"width": 390, "height": 844})
        page.locator("#session").select_option("live-frog-phone")
        pw.expect(page.locator("#facts")).to_contain_text("98.94% accuracy")
        assert page.locator("#facts").evaluate("el => el.scrollWidth <= el.clientWidth")
        before_switch = float(page.locator("#seek").input_value())
        page.get_by_role("button", name="Switch to 210 mm").click()
        pw.expect(page.locator("#facts")).to_contain_text("99.64% accuracy")
        assert float(page.locator("#seek").input_value()) == pytest.approx(before_switch + 0.05, abs=0.002)
        assert "#live-frog-tablet/after/" in page.url
        page.get_by_role("button", name="Switch to 148 mm").click()
        pw.expect(page.locator("#facts")).to_contain_text("98.94% accuracy")
        assert float(page.locator("#seek").input_value()) == pytest.approx(before_switch, abs=0.002)
        page.locator("#session").select_option("six")
        pw.expect(page.locator("#facts")).to_contain_text("736 presses", timeout=12000)
        page.locator("#moments").select_option(index=1)
        pw.expect(page.locator(".fingers .down")).to_have_count(3)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors
    finally:
        page.close()


def test_studio_3d_replay_uses_the_same_local_origin_and_reads_current_run(browser, tmp_path):
    from scripts import hand_view

    studio = Studio(Catalog(tmp_path), tmp_path / "runs", tmp_path / "cache")
    data = hand_view.calibration("two", tmp_path)
    data["title"] = "Test capture"
    studio.directory = tmp_path
    studio.state.update(phase="done", run="new-session")
    (tmp_path / "study.json").write_text(hand_view.json_for_html(data))
    page = browser.new_page(viewport={"width": 1200, "height": 800}, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    with Server(studio) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            page.goto(server.url + "hands?run=new-session#current")
            pw.expect(page.locator("#loading")).to_be_hidden(timeout=30000)
            pw.expect(page.locator("#songName")).to_have_text("Test capture")
            pw.expect(page.locator("#facts")).to_contain_text("137 presses")
            # The simulated run has no movie. The same trace must still play.
            pw.expect(page.locator("#field")).to_be_visible()
            assert page.request.get(server.url + "hand-clip/secret").status == 404
            page.locator("#session").select_option("24135")
            pw.expect(page.locator("#facts")).to_contain_text("707 presses", timeout=12000)
            assert not errors
        finally:
            page.close()
            server.shutdown()
            thread.join(5)


def test_live_3d_follows_the_read_only_stream_and_returns_to_2d(browser, tmp_path):
    import base64
    import io

    from PIL import Image

    from scripts.contact_log import ACTION, POSE
    from scripts.hand_view import PHYSICAL
    from scripts.monitor import History

    directory = PHYSICAL / "live-eight"
    target = 78_926_000
    raw = (directory / "touch.bin").read_bytes()
    state = History()
    for t, flags, x, y in ACTION.iter_unpack(raw):
        if t > target:
            break
        f = (flags >> 2) & 15
        phase = flags & 3
        gestures = [[flags >> 6, f]] if phase in (0, 3) else []
        state.add(
            dict(
                pts=t / 1e6,
                ms=3,
                gestures=gestures,
                events=[[0 if phase == 3 else phase, f, x / 65535, y / 65535]],
            )
        )
    poses = POSE.iter_unpack((directory / "hands.pose").read_bytes())
    at, *pose = max(r for r in poses if r[0] <= target)
    state.add(dict(pts=at / 1e6, ms=3, gestures=[], events=[], pose=pose))
    view = state.view(at / 1e6)
    assert len(view["planted"]) == 8
    image = io.BytesIO()
    Image.new("RGB", (960, 540), (16, 30, 42)).save(image, "JPEG")
    studio = Studio(Catalog(tmp_path), tmp_path / "runs", tmp_path / "cache")
    studio.state.update(phase="playing", id=0, width=210, fingers=8, run="native-preview")
    studio.frame = dict(seq=1, image=base64.b64encode(image.getvalue()).decode(), **view)
    events = []
    page = browser.new_page(viewport={"width": 1310, "height": 860})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: events.append(r.url) if r.method == "POST" else None)
    with Server(studio) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            page.goto(server.url)
            btn = page.get_by_role("button", name="3D hands", exact=True)
            btn.click()
            pw.expect(page.locator("#spatial")).to_be_visible(timeout=15000)
            pw.expect(page.locator("#liveBones")).to_be_visible()
            pw.expect(page.locator("#hoverToggle")).to_be_hidden()
            assert "matrix3d(" in page.locator("#liveGlass").get_attribute("style")
            page.locator("#liveBones").click()
            pw.expect(page.locator("#liveBones")).to_have_attribute("aria-pressed", "true")
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.body.scrollWidth<=innerWidth")
            page.locator("#overlayToggle").click()
            btn.click()
            pw.expect(page.locator("#spatial")).to_be_hidden()
            pw.expect(page.locator("#hoverToggle")).to_be_visible()
            assert not events and not errors
        finally:
            page.close()
            server.shutdown()
            worker.join(timeout=2)


def test_desktop_chart_click_starts_play(browser, tmp_path, monkeypatch):
    studio = Studio(Catalog(tmp_path), tmp_path / "runs", tmp_path / "cache", desktop=True)
    starts = []
    monkeypatch.setattr(studio, "start", lambda key, width, fingers: starts.append(key))
    page = browser.new_page()
    with Server(studio) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            page.goto(server.url)
            page.locator("#action:enabled").wait_for(timeout=5000)
            assert not starts
            with page.expect_response(server.url + "play", timeout=5000):
                page.locator('.song[data-key="-1"]').click()
            assert starts == [-1]
        finally:
            page.close()
            server.shutdown()
            thread.join()
            studio.close()
