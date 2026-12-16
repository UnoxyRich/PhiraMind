"""Audit the frozen visual benchmark separately from live game outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from phiramind.samples import sample_ticks
from phiramind.spec import NAMES, SUSTAIN
from phiramind.windows import arrays

from .benchmark import save_json
from .protocol import PROTOCOL, check_lock
from .results import digest, load

FILES = ("frames.u8", "labels.f32", "sources.i32", "complete")
EXAMPLES = 48
SEED = 9041


def check_times(cache, root):
    """Recover each frame index directly from the original motion records."""
    _, _, sources = arrays(cache)
    for key in np.unique(sources[:, 0]):
        track = np.load(root / "motion" / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        rng = np.random.default_rng(SEED + int(key) * 1009)
        ticks = sample_ticks(track, EXAMPLES, rng, include_decoys=False)
        if not np.array_equal(ticks, sources[sources[:, 0] == key, 1]):
            raise ValueError(f"Different test frame times for chart {key}")


def inspect(cache, plan):
    """Hash the whole image/label corpus and bind each clip to a scheduled chart."""
    frames, labels, ids = arrays(cache)
    scheduled = sorted(k for shard in plan["shards"] for k in shard["ids"])
    if (
        cache.name != "test"
        or len(scheduled) != plan["expected_charts"]
        or Counter(map(int, ids[:, 0])) != Counter(dict.fromkeys(scheduled, EXAMPLES))
    ):
        raise ValueError("Expected 48 windows from every scheduled song")
    if any(
        a.nbytes != (cache / f).stat().st_size
        for a, f in zip((frames, labels, ids), FILES[:3], strict=True)
    ):
        raise ValueError("Unexpected visual dataset size")
    kinds = labels[:, :, 2]
    if not np.isfinite(labels).all() or not np.isin(kinds, range(-1, len(NAMES))).all():
        raise ValueError("Unexpected visual label")
    eta = labels[:, :, 3].astype(np.float64)
    valid = kinds >= 0
    near = valid & (kinds != SUSTAIN) & (eta >= -0.04) & (eta <= 0.15)
    return dict(
        split="test",
        seed=SEED,
        per_chart=EXAMPLES,
        charts=scheduled,
        manifest_sha256=plan["manifest_sha256"],
        examples=len(ids),
        files={name: digest(cache / name) for name in FILES},
        labels={name: int((kinds == i).sum()) for i, name in enumerate(NAMES)},
        near_contact=int(near.sum()),
    )


def verify(plan, data, results):
    ids = sorted(k for shard in plan["shards"] for k in shard["ids"])
    if (
        data["manifest_sha256"] != plan["manifest_sha256"]
        or results["model_sha256"] != plan["settings"]["model"]
        or results["split"] != data["split"]
        or data["split"] != "test"
        or results["charts"] != len(ids)
        or data["charts"] != ids
        or data["per_chart"] != EXAMPLES
        or data["seed"] != SEED
        or results["examples"] != data["examples"]
        or data["examples"] != EXAMPLES * len(ids)
        or [r["threshold"] for r in results["reports"]] != [0.3, 0.48]
        or results["radius_width"] != 0.03
    ):
        raise ValueError("Visual evaluation differs from the locked data or model")
    for result in results["reports"]:
        overall = result["all"]
        breakdown = result["by_type"]
        near = result["near_contact"]
        if (
            {k: s["labeled"] for k, s in breakdown.items()} != data["labels"]
            or any(
                sum(s[k] for s in breakdown.values()) != overall[k]
                for k in ("labeled", "correct", "predicted")
            )
            or near["labeled"] != data["near_contact"]
            or not 0 <= near["matched"] <= min(near["labeled"], overall["correct"])
            or near["recall"] != round(near["matched"] / near["labeled"], 5)
        ):
            raise ValueError("Visual target counts do not agree")
        for summary in [overall, *breakdown.values()]:
            matches, targets, predictions = (summary[k] for k in ("correct", "labeled", "predicted"))
            if (
                not 0 <= matches <= min(targets, predictions)
                or summary["precision"] != round(matches / max(predictions, 1), 5)
                or summary["recall"] != round(matches / max(targets, 1), 5)
                or summary["f1"] != round(2 * matches / max(targets + predictions, 1), 5)
            ):
                raise ValueError("Visual detection metrics do not agree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Rendered test directory")
    parser.add_argument("repeat", type=Path, help="Second independent render of the same windows")
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"), help="Chart root containing motion/")
    parser.add_argument("--scores", type=Path, default=PROTOCOL.with_name("visual.json"))
    args = parser.parse_args()
    locked = load(PROTOCOL)
    check_lock(locked)
    if any((args.cache / f).samefile(args.repeat / f) for f in FILES):
        raise ValueError("Render to two distinct directories")
    reference = inspect(args.cache, locked)
    if reference != inspect(args.repeat, locked):
        raise ValueError("Test renders differ")
    check_times(args.cache, args.data)
    verify(locked, reference, load(args.scores))
    save_json(args.out, reference)
    print(reference["examples"], "windows, matching source IDs, labels and pixels")
