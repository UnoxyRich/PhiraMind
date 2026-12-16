"""Check and display a stopped attempt separately from completed games."""

from __future__ import annotations

import base64
import hashlib

from phiramind import frame_log

from .benchmark import verify_player
from .pixel_check import read_bundle
from .results import digest, load


def evidence(folder, trial, settings, *, tuning=None, media=None):
    status = load(folder / "status.json")
    if (
        trial["status"] != "failed_started"
        or any(trial[key] != status[key] for key in ("id", "started", "status"))
        or "game" in trial
    ):
        raise ValueError("Interrupted session does not match the unscored trial")
    if status.get("kind") == "timeout":
        cfg = load(folder / "config.json")
        verify_player(settings, cfg)
        if (
            (tuning is not None and cfg["tuning"] != tuning)
            or status["trace_sha256"] != hashlib.sha256(b"").hexdigest()
            or status["frames"] <= 0
            or status["duration_us"] < cfg["wait"] * 1e6
            or (folder / "session.json").exists()
            or any(folder.glob("touch.*"))
        ):
            raise ValueError("Expected an empty trace and a complete startup window")
        doc = None
        movie_sha = status["movie_sha256"]
    else:
        doc = stopped(folder, status, settings, tuning)
        movie_sha = doc["item"]["movie_sha256"]
    if media:
        for ext, sha in (("mp4", movie_sha), ("png", status["interruption_sha256"])):
            path = media / f"{int(trial['id'])}.{ext}"
            if not path.is_file() or path.is_symlink() or digest(path) != sha:
                raise ValueError(f"Missing or changed {path.name}")
    return status, doc


def stopped(folder, status, settings, tuning):
    doc = read_bundle(folder)
    if (
        doc["game"] is not None
        or doc["screenshot_sha256"] is not None
        or digest(folder / "session.json") != status["session_sha256"]
    ):
        raise ValueError("Expected an unscored partial recording")
    if any(settings[k] != doc["settings"][k] for k in ("model", "timing", "chords")) or (
        tuning is not None and doc["tuning"] != tuning
    ):
        raise ValueError("Interrupted session policy mismatch")
    hands = load(folder / "hands.json")
    if (
        hands["sha256"] != doc["trace_sha256"]
        or hands["summary"]["counts"]["presses"] != doc["verification"]["presses"]
        or any(hands[k] != settings[k] for k in ("width_mm", "fingers"))
    ):
        raise ValueError("Interrupted session hand audit mismatch")
    log = (folder / "screen.steps").read_bytes()
    stop = status["frame"] - 1
    if not 0 <= stop < len(log) or not 0 < status["at_us"] < status["duration_us"]:
        raise ValueError("Unverified interruption point")
    if status.get("kind") == "lost":
        # Losing all gameplay evidence releases contacts, but the player
        # continues watching the screen for a possible return of the HUD.
        if not (
            stop > 0
            and log[stop - 1] & frame_log.ACT
            and log[stop] & frame_log.RELEASE
            and any(step & frame_log.OBSERVE for step in log[stop + 1 :])
        ):
            raise ValueError("Expected a release followed by passive observation")
    elif status.get("kind") is not None or not log[stop] & frame_log.CLEAR:
        raise ValueError("Unverified interruption point")
    if any(step & frame_log.ACT for step in log[stop:]):
        raise ValueError("Unverified interruption point")
    return doc


def partial(folder, trial, settings, movie, verify_movies):
    status, doc = evidence(folder, trial, settings)
    video = bool(movie and movie.stat().st_size == status["movie_bytes"])
    movie_sha = doc["item"]["movie_sha256"] if doc else status["movie_sha256"]
    if video and verify_movies and digest(movie) != movie_sha:
        raise ValueError("Interrupted movie checksum mismatch")
    if doc is None:
        return dict(reason=status["reason"], at=status["duration_us"] / 1e6, presses=0, video=video)

    def encoded(ext):
        return base64.b64encode((folder / f"touch.{ext}").read_bytes()).decode("ascii")

    return dict(
        reason=status["reason"],
        at=status["at_us"] / 1e6,
        presses=doc["verification"]["presses"],
        replay=dict(
            video=video,
            duration=status["duration_us"] / 1e6,
            events=encoded("bin"),
            sent=encoded("sent"),
            air=encoded("air"),
            width_mm=settings["width_mm"],
            fingers=settings["fingers"],
            reach_limit=settings["reach_limit"],
        ),
    )
