"""Compare the two final timing profiles using only offline validation games."""

from __future__ import annotations

import json

from phiramind.motion import manifest

from . import poses
from .benchmark import save_json
from .compare import VAL, combine, matched_results
from .results import digest, load, tally

FIXED = "transfer-linked"
LEARNED = "mixed-linked"
RULE = (
    "Use the same 22 validation charts and the linked two-hand controller. "
    "Prefer fewer host contact violations, then more completed songs, "
    "then higher mean game accuracy with equal chart weights. A tie keeps fixed lead times."
)


def choose(fixed, learned):
    def rank(item):
        return -sum(item["checks"].values()), item["completed"], item["mean_accuracy_pct"]

    return LEARNED if rank(learned) > rank(fixed) else FIXED


def candidate(name, directory=VAL):
    card = directory / (name + ".json")
    host = directory / (name + "-host.json")
    replay = directory / (name + "-replayed.json")
    cfg, _, games = combine([card])
    expected = {r["id"]: r for r in manifest(directory.parent / "manifest.jsonl", "val")}
    if len(games) != 22 or any(
        key not in expected
        or expected[key]["group"] != row["group"]
        or expected[key]["notes"] != row["expected"]
        for key, row in games.items()
    ):
        raise ValueError("Use the complete validation panel")
    if not all(
        cfg.get(flag)
        for flag in (
            "hands",
            "anticipate",
            "linked_fingers",
            "smooth_landings",
            "timing_history",
            "merge_flicks",
        )
    ):
        raise ValueError("Both policies must use the full hand planner")
    if bool(cfg["timing"]) != (name == LEARNED):
        raise ValueError("Unexpected timing profile")
    sent, repeated = load(host), load(replay)
    if sent["clock"] != "host-send" or not repeated["exact"]:
        raise ValueError("Check host dispatch times and reproduce the original decisions")
    finished = sorted(key for key, row in games.items() if row["status"] == "recorded")
    for data in (sent, repeated):
        if sorted(r["id"] for r in data["charts"]) != finished:
            raise ValueError("Expected one movement check for each completed trial")
    indexed = {r["id"]: r for r in sent["charts"]}
    for row in repeated["charts"]:
        key = row["id"]
        perf = games[key]["performance"]
        actual = indexed[key]
        if (
            actual["sha256"] != row["trace_sha256"]
            or row["decisions"] != row["original"]
            or row["decisions"] != perf["decisions"]
            or row["counts"]["presses"] != actual["counts"]["presses"]
            or row["counts"]["presses"] != perf["downs"]
            or row["playfield_mm"] != actual["width_mm"]
            or row["playfield_mm"] != cfg["width_mm"]
            or row["fingers_available"] != cfg["fingers"]
        ):
            raise ValueError(f"Trace, gesture or press mismatch on {key}")
    tally_games = tally(list(games.values()))
    motion = sent["summary"]
    if (
        tally_games.get("visually_checked") != len(finished)
        or motion["counts"]["presses"] != tally_games["events"]["DOWN"]
        or any(
            count != sum(item["checks"][issue] for item in indexed.values())
            for issue, count in motion["checks"].items()
        )
    ):
        raise ValueError("Score and contact checks do not match")
    stats = dict(
        sources={path.name: digest(path) for path in (card, host, replay)},
        settings=cfg,
        completed=len(finished),
        mean_accuracy_pct=tally_games["mean_accuracy_pct"],
        pooled_accuracy_pct=tally_games["pooled_accuracy_pct"],
        perfect_pct=tally_games["perfect_pct"],
        mean_score=tally_games["mean_score"],
        median_error_ms=tally_games["median_display_error_ms"],
        presses=motion["counts"]["presses"],
        quick_repeats=motion["counts"]["quick_repeats"],
        alternated_repeats=motion["counts"]["alternated_repeats"],
        checks=motion["checks"],
        poses=poses.combine(repeated["charts"]),
        approaches={
            key: sum(r["approach"][key] for r in repeated["charts"])
            for key in ("with_prior_plan", "without_prior_plan", "above_speed_limit")
        },
    )
    return stats, games


def selection(directory=VAL):
    fixed, a = candidate(FIXED, directory)
    learned, b = candidate(LEARNED, directory)
    for key in set(fixed["settings"]) | set(learned["settings"]):
        if key not in ("timing", "repeat_ms", "q_margin", "threshold"):
            if fixed["settings"][key] != learned["settings"][key]:
                raise ValueError(f"Comparison confounded by different {key}")
    return dict(
        rule=RULE,
        candidates={FIXED: fixed, LEARNED: learned},
        learned_minus_fixed=matched_results(b, a),
        selected=choose(fixed, learned),
    )


if __name__ == "__main__":
    data = selection()
    save_json(VAL / "selection.json", data)
    print(data["selected"], json.dumps(data["learned_minus_fixed"]))
