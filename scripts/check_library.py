"""Read-only check of the local chart collection, including excluded downloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phiramind.collect import verify_package

from .catalog import LOCK
from .results import digest, load


def check(folder, lock=LOCK):
    corpus = load(lock.with_name("training.json"))["corpus"]
    for path, key in (
        (lock, "manifest"),
        (folder / "manifest.jsonl", "manifest"),
        (folder / "downloads.jsonl", "downloads"),
        (folder / "library.csv", "library"),
    ):
        if not path.is_file() or digest(path) != corpus[key + "_sha256"]:
            raise ValueError(f"Missing or changed library index {path}")
    rows = list(map(json.loads, (folder / "downloads.jsonl").read_text(encoding="utf-8").splitlines()))
    by_id = {r["id"]: r for r in rows}
    if len(rows) != corpus["distinct_downloads"] or any(
        len({r[k] for r in rows}) != len(rows) for k in ("id", "package_sha256", "sha256")
    ):
        raise ValueError("Expected distinct IDs, archives and chart contents")
    retained = list(map(json.loads, lock.read_text(encoding="utf-8").splitlines()))
    excluded = {k for group in corpus["omitted"].values() for k in group}
    if (
        len(retained) != corpus["retained"]
        or len(excluded) + len(retained) != len(rows)
        or set(by_id) - excluded != {r["id"] for r in retained}
        or any(r != by_id[r["id"]] for r in retained)
    ):
        raise ValueError("Downloaded charts do not match the split and exclusion list")
    size = 0
    for row in rows:
        package = folder / "packages" / f"{row['id']}.pez"
        if not package.is_file() or package.is_symlink():
            raise ValueError(f"Missing original package {package}")
        if verify_package(package, row) != row:
            raise ValueError(f"Package metadata mismatch for {row['id']}")
        size += row["size"]
    return dict(verified=len(rows), retained=len(retained), excluded=sorted(excluded), bytes=size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(check(parser.parse_args().folder), indent=2))
