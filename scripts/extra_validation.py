"""Run the updated live player on the rest of the validation split."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from phiramind.motion import manifest
from phiramind.play import DEFAULT_MODEL

from . import protocol
from .benchmark import benchmark, tasks
from .results import digest, load

PANEL = protocol.ROOT / "experiments/validation"
PLAN = PANEL / "additional-plan.json"


def design():
    base = PANEL / "transfer-linked.json"
    excluded = {r["id"] for r in load(base)["charts"]}
    rows = [r for r in manifest(protocol.LOCK, "val") if r["id"] not in excluded]
    runtime = protocol.design(shards=5)
    plan = {
        k: runtime[k]
        for k in (
            "platform",
            "manifest_sha256",
            "reader_sha256",
            "runtime_sha256",
            "launcher_sha256",
            "tuning",
        )
    }
    cfg = dict(runtime["settings"], split="val")
    return dict(
        **plan,
        settings=cfg,
        adapt_light=True,
        selection="Every validation chart outside the earlier 22-song comparison. One attempt per chart.",
        excluded_panel_sha256=digest(base),
        ids=sorted(r["id"] for r in rows),
        expected_notes=sum(r["notes"] for r in rows),
        shards=[
            dict(shard=i, ids=[r["id"] for r in tasks(rows, None, i, cfg["shards"])])
            for i in range(1, cfg["shards"] + 1)
        ],
    )


def verify(plan, report):
    if design() != plan:
        from . import reference

        if plan != load(PLAN):
            raise ValueError("Live validation sources differ from plan")
        with TemporaryDirectory() as temp:
            reference.materialize(Path(temp) / "validation", validation=True)
    protocol.verify_report(plan, report)


def run(data, out, serial, shard):
    plan = load(PLAN)

    def assert_current():
        if design() != plan:
            raise ValueError("The live validation setup changed")

    assert_current()
    protocol.check_device(serial)
    opts = dict(
        plan["settings"],
        root=data,
        out=out,
        serial=serial,
        shard=shard,
        model=DEFAULT_MODEL,
        ids=plan["ids"],
        manifest=protocol.LOCK,
        details=True,
        before_trial=assert_current,
    )
    benchmark(argparse.Namespace(**opts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--serial", required=True)
    p.add_argument("--shard", type=int, required=True)
    args = p.parse_args()
    run(args.data, args.out, args.serial, args.shard)
