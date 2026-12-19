"""A local, single-user chart browser and live monitor for the managed offline demo."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import mimetypes
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .catalog import ROOT, Catalog
from .chart_import import MAX_UPLOAD, Imports
from .monitor import Observer

WEB = ROOT / "scripts/web"
FILES = {
    "",
    "studio.css",
    "studio.js",
    "benchmark.js",
    "contacts.js",
    "study.js",
    "pairs.js",
    "benchmark.css",
    "hand_view.css",
    "hand_model.js",
    "hand_motion.js",
    "hand_scene.js",
    "hand_live.js",
    "hand_view.js",
    "brand.svg",
}
IDLE = {"ready", "done", "failed", "stopped"}


def failure_reason(log, code):
    """Translate known launcher errors without displaying paths or child arguments."""
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 8192))
        tail = stream.read().decode("utf-8", errors="replace")
    for signature, message in (
        (
            "TimeoutError: No gameplay HUD detected",
            "The player could not confirm gameplay. Try a song with a visible pause icon and score",
        ),
        (
            "Expected ('results',)",
            "Playback ended before Phira showed a result. The recording is incomplete",
        ),
        ("Phira lost foreground", "Playback stopped because Phira left the foreground"),
        ("emulator-5584 already exists", "The demo emulator is already in use. Close that session first"),
        (
            "Could not confirm offline mode",
            "The launcher could not verify offline mode, so it stopped before playing",
        ),
    ):
        if signature in tail:
            return message
    return f"Demo exited with code {code}"


def launch_command(catalog, chart_id, out, work, width=210, fingers=8, *, desktop=False):
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.demo",
        "--headless",
        "--hands",
        "--width-mm",
        str(width),
        "--fingers",
        str(fingers),
        "--work",
        str(work),
        "--out",
        str(out),
    ]
    if desktop:
        cmd += [
            "--model",
            str(ROOT / "phiramind/models/judgment.onnx"),
            "--fixed",
            "--threshold",
            ".42",
            "--lead-ms",
            "40",
            "--repeat-ms",
            "79",
            "--drag-confidence",
            ".68",
            "--no-replay",
            "--audio",
        ]
    if catalog.rows[chart_id].get("split") == "imported":
        cmd += ["--chart", str(catalog.paths[chart_id])]
    elif chart_id == -1:
        cmd += ["--relay"]
    elif chart_id:
        cmd += ["--chart-id", str(chart_id), "--library", str(catalog.paths[chart_id].parent.parent)]
    return cmd


def interrupt(proc):
    if proc and proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            # The isolated child session contains only this demo and its own emulator.
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGINT)
            else:
                proc.terminate()


class Studio:
    def __init__(self, catalog, out, work, *, desktop=False):
        self.catalog = catalog
        self.out = out
        self.work = work
        self.desktop = desktop
        self.imports = Imports(out.parent / "imports", catalog) if desktop else None
        self.state = dict(phase="ready", id=0, run=None)
        self.lock = threading.RLock()
        self.frame_ready = threading.Condition(self.lock)
        self.worker = self.proc = self.directory = None
        self.frame = None
        self.cancel = threading.Event()
        self.closed = False
        self.pool = None
        self.guest = contextlib.ExitStack()

    def warm_up(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.ready = self.pool.submit(self._prepare)

    def _prepare(self, reuse=False):
        from phiramind.android import adb

        from .demo import Menus, launch, offline_shelf

        try:
            if reuse:
                device = Menus(self.serial)
                device.restart_app()
            else:
                self.work.mkdir(parents=True, exist_ok=True)
                self.serial = self.guest.enter_context(launch(self.work, 5584))
                device = Menus(self.serial)
                adb(self.serial, "shell", "svc", "power", "stayon", "true")
                device.wait("home", timeout=25)
            offline_shelf(device)
        except Exception:
            self.guest.close()
            raise

    def snapshot(self, after=0, *, wait=False):
        with self.frame_ready:
            if wait and self.state["phase"] == "playing" and self.frame and self.frame["seq"] == after:
                self.frame_ready.wait(timeout=0.1)
            state = self.state.copy()
            if self.frame and self.frame["seq"] > after:
                state["frame"] = self.frame
            return state

    def import_chart(self, source, size):
        with self.lock:
            if not self.imports:
                raise ValueError("Chart importing is available in the desktop app.")
            if self.closed or (self.worker and self.worker.is_alive()):
                raise RuntimeError("Stop the current performance before importing a chart.")
            return self.imports.add(source, size)

    def start(self, key, width=210, fingers=8):
        if type(width) is not int or not 110 <= width <= 360:
            raise ValueError("Use a playfield width of 110 to 360 mm in whole millimeters.")
        if type(fingers) is not int or fingers not in (2, 4, 6, 8):
            raise ValueError("Choose one to four fingers on each hand.")
        if type(key) is not int or key not in self.catalog.rows:
            raise ValueError("Choose a chart installed in this library.")
        if issue := self.catalog.rows[key].get("issue"):
            raise ValueError(issue)
        with self.lock:
            if self.closed or (self.worker and self.worker.is_alive()):
                raise RuntimeError("A session is already running.")
            self.out.mkdir(parents=True, exist_ok=True)
            run = dt.datetime.now().strftime("play-%Y%m%d-%H%M%S-") + secrets.token_hex(3)
            self.directory = self.out / run
            self.cancel.clear()
            self.state = dict(phase="boot", id=key, run=run, width=width, fingers=fingers)
            self.frame = None
            self.worker = threading.Thread(
                target=self._play, args=(key, self.directory, width, fingers), daemon=False
            )
            self.worker.start()

    def stop(self):
        with self.lock:
            if self.state["phase"] in IDLE:
                return
            self.state["phase"] = "stopping"
            self.cancel.set()
            interrupt(self.proc)

    def close(self):
        with self.lock:
            self.closed = True
            self.stop()
        if self.worker:
            self.worker.join(timeout=25)
        if self.pool:
            self.pool.shutdown(cancel_futures=True)
            self.guest.close()

    def _set(self, **fields):
        with self.lock:
            if not self.cancel.is_set():
                self.state.update(fields)

    def _play(self, chart_id, dest, width, fingers):
        observer = Observer(dest)
        log = dest.with_suffix(".log")
        preview = True
        proc = None
        try:
            cmd = launch_command(
                self.catalog, chart_id, dest, self.work, width, fingers, desktop=self.desktop
            )
            if self.pool:
                while not self.ready.done():
                    if self.cancel.wait(0.1):
                        return
                self.ready.result()
                self._set(phase="load")
                cmd.append("--prepared")
            with log.open("xb") as output:
                with self.lock:
                    if self.cancel.is_set():
                        return
                    self.proc = proc = subprocess.Popen(
                        cmd, cwd=ROOT, start_new_session=True, stdout=output, stderr=subprocess.STDOUT
                    )
                while proc.poll() is None:
                    if self.cancel.is_set():
                        try:
                            proc.wait(timeout=16)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            proc.wait(timeout=5)
                        return
                    if not dest.exists():
                        if b"Offline emulator ready" in log.read_bytes():
                            self._set(phase="load")
                    elif (dest / "summary.json").exists():
                        self._set(phase="save")
                    elif preview:
                        try:
                            frame = observer.take()
                        except Exception as exc:
                            # A broken preview must never interrupt the actual song.
                            preview = False
                            self._set(
                                phase="playing", warning=f"Live preview paused ({type(exc).__name__})."
                            )
                        else:
                            if frame:
                                with self.lock:
                                    self.frame = frame
                                    self._set(phase="playing")
                                    self.frame_ready.notify_all()
                            elif not self.frame:
                                self._set(phase="start")
                    # Sample faster than the 60 Hz source to absorb scheduler jitter.
                    self.cancel.wait(0.004 if dest.exists() and preview else 0.1)
            if self.cancel.is_set():
                return
            if proc.returncode:
                raise RuntimeError(failure_reason(log, proc.returncode))
            report = json.loads((dest / "report.json").read_text())
            self._set(
                phase="done",
                report=report,
                result=(dest / "result.png").is_file(),
                replay=(dest / "replay.mp4").is_file(),
                study=(dest / "study.json").is_file() and (dest / "capture.mp4").is_file(),
            )
        except Exception as exc:
            self._set(phase="failed", error=f"{exc}. See {log.name} in the runs folder.")
        finally:
            observer.close()
            if proc and proc.poll() is None:
                interrupt(proc)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
            with self.lock:
                self.proc = None
                if self.pool and not self.closed and self.ready.done():
                    self.ready = self.pool.submit(self._prepare, self.ready.exception() is None)
                if self.cancel.is_set():
                    self.state.update(phase="stopped")

    def artifact(self, run, name):
        if name not in (
            "result.png",
            "report.json",
            "replay.mp4",
            "trace.jsonl",
            "study.json",
            "capture.mp4",
        ):
            return None
        with self.lock:
            if self.directory is None or self.state["phase"] != "done" or run != self.state["run"]:
                return None
            path = self.directory / name
            if path.is_file() and not path.is_symlink():
                return path
        return None


def byte_range(header, size):
    if not header:
        return 0, size
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()):
        raise ValueError("Invalid range")
    a, b = match.groups()
    lo = int(a) if a else max(0, size - int(b))
    hi = min(size, int(b) + 1) if a and b else size
    if not 0 <= lo < hi <= size:
        raise ValueError("Outside file")
    return lo, hi


class Server(ThreadingHTTPServer):
    request_queue_size = 32
    daemon_threads = True

    def __init__(self, app, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.app = app
        self.host = f"127.0.0.1:{self.server_port}"
        self.prefix = "/" + secrets.token_urlsafe(24) + "/"
        self.origin = f"http://{self.host}"
        self.url = self.origin + self.prefix
        self.last = time.monotonic()

    def service_actions(self):
        if time.monotonic() - self.last > 300 and self.app.state["phase"] in IDLE:
            threading.Thread(target=self.shutdown, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'wasm-unsafe-eval'; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        super().end_headers()

    def target(self):
        path = urlsplit(self.path).path
        if self.headers.get("Host") == self.server.host and path.startswith(self.server.prefix):
            self.server.last = time.monotonic()
            return path[len(self.server.prefix) :]
        return None

    def respond(self, data, mime=None, status=200):
        if mime is None:
            mime = "application/json"
            data = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(data)

    def send_file(self, path):
        size = path.stat().st_size
        header = self.headers.get("Range")
        try:
            lo, hi = byte_range(header, size)
        except ValueError:
            self.send_error(416)
            return
        self.send_response(206 if header else 200)
        if header:
            self.send_header("Content-Range", f"bytes {lo}-{hi - 1}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(hi - lo))
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.end_headers()
        with path.open("rb") as source, contextlib.suppress(BrokenPipeError, ConnectionResetError):
            source.seek(lo)
            remaining = hi - lo
            while remaining:
                chunk = source.read(min(remaining, 1 << 18))
                if not chunk:
                    return
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self):
        key = self.target()
        app = self.server.app
        if key is None:
            return self.send_error(404)
        if key in FILES:
            path = WEB / (key or "index.html")
            if path.is_file():
                return self.send_file(path)
        if key == "settings":
            return self.respond(dict(desktop=app.desktop, audio=app.desktop))
        if key == "library":
            from .report import RESULTS

            archived = set()
            if RESULTS.is_file():
                archived = {row["id"] for row in json.loads(RESULTS.read_text())["charts"]}
            return self.respond(
                [dict(row, benchmark=row["id"] in archived) for row in app.catalog.rows.values()]
            )
        if key == "state":
            query = urlsplit(self.path).query
            after = int(query) if re.fullmatch(r"[0-9]{1,10}", query) else 0
            return self.respond(app.snapshot(after, wait=True))
        if match := re.fullmatch(r"(art|thumb)/(-1|[0-9]{1,9})", key):
            chart_id = int(match[2])
            if chart_id in app.catalog.rows:
                return self.respond(app.catalog.art(chart_id, match[1] == "thumb"), "image/jpeg")
        if match := re.fullmatch(r"run/([a-z0-9-]+)/([a-z0-9.]+)", key):
            path = app.artifact(*match.groups())
            if path:
                return self.send_file(path)
        if key == "benchmark":
            from .report import dataset

            return self.respond(dataset())
        if key in {"hands", "hand.glb", "hand-3d.js", "hand-data"} or key.startswith("hand-clip/"):
            from . import hand_view

            if key == "hands":
                return self.respond(hand_view.page().encode(), "text/html;charset=utf-8")
            if key == "hand.glb":
                return self.send_file(hand_view.ASSETS / "hand.glb")
            if key == "hand-3d.js":
                return self.respond(hand_view.runtime(), "text/javascript;charset=utf-8")
            if key == "hand-data":
                try:
                    return self.respond(hand_view.sessions())
                except (ValueError, OSError, KeyError):
                    return self.send_error(500)
            path = hand_view.source(key.removeprefix("hand-clip/"))
            return self.send_file(path) if path else self.send_error(404)
        if key == "compare":
            from .pairs import page

            return self.respond(page().encode(), "text/html;charset=utf-8")
        if key == "comparison-data":
            from .song_pairs import studio_data

            try:
                return self.respond(studio_data(), "application/json")
            except (OSError, ValueError, KeyError):
                return self.send_error(500)
        if match := re.fullmatch(r"paired/(phone|tablet)/([0-9]{1,9})\.mp4", key):
            from .song_pairs import movie as paired_movie

            path = paired_movie(match[1], int(match[2]))
            if path:
                return self.send_file(path)
        if match := re.fullmatch(r"movie/([0-9]{1,9})", key):
            from .report import movie

            path = movie(int(match[1]))
            if path:
                return self.send_file(path)
        if match := re.fullmatch(r"proof/([0-9]{1,9})", key):
            from .report import screen

            path = screen(int(match[1]))
            if path:
                return self.send_file(path)
        self.send_error(404)

    def do_POST(self):
        key = self.target()
        if (
            key not in ("play", "stop", "quit", "import")
            or self.headers.get("Origin") != self.server.origin
        ):
            return self.send_error(403)
        raw = self.headers.get("Content-Length", "")
        if key == "import":
            if self.headers.get("Content-Type") != "application/octet-stream" or not raw.isdecimal():
                return self.send_error(400)
            size = int(raw)
            if not 0 < size <= MAX_UPLOAD:
                return self.respond(dict(error="Chart package must be under 128 MB."), status=413)
            try:
                row = self.server.app.import_chart(self.rfile, size)
                return self.respond(row)
            except (ValueError, RuntimeError) as exc:
                return self.respond(dict(error=str(exc)), status=409)
        if self.headers.get("Content-Type") != "application/json" or not re.fullmatch(r"[0-9]{1,3}", raw):
            return self.send_error(400)
        try:
            data = json.loads(self.rfile.read(int(raw)))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            if key == "play":
                self.server.app.start(data.get("id"), data.get("width", 210), data.get("fingers", 8))
            elif key == "stop":
                self.server.app.stop()
            elif self.server.app.state["phase"] not in IDLE:
                raise RuntimeError("Stop the playback first.")
        except (ValueError, RuntimeError) as exc:
            return self.respond(dict(error=str(exc)), status=409)
        self.respond(dict(ok=True))
        if key == "quit":
            self.server.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--work", type=Path, default=ROOT / "build/demo")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--desktop", action="store_true")
    args = parser.parse_args()
    studio = Studio(
        Catalog(args.library.resolve() if args.library else None),
        args.out.resolve(),
        args.work.resolve(),
        desktop=args.desktop,
    )
    with Server(studio, args.port) as server:
        if args.desktop:
            studio.warm_up()
        print("Open", server.url, flush=True)
        print("Local to this Mac. Control+C stops the viewer and its demo.", flush=True)
        if not args.no_browser:
            webbrowser.open(server.url)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                server.serve_forever()
        finally:
            studio.close()


if __name__ == "__main__":
    main()
