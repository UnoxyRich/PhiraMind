"""Fetch reviewed public charts for local research. No account or score endpoints."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import random
import threading
import time
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

import requests
import yaml

API = "https://api.phira.cn/chart"
MAX_PACKAGE = 64 << 20
MAX_CHART = 80 << 20
LOCAL = threading.local()
LOCK = threading.Lock()
NEXT_REQUEST = 0.0


def fetch(url, **kwargs):
    global NEXT_REQUEST
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.headers.update({"User-Agent": "PhiraMind/0.1 (offline research)"})
    for i in range(4):
        with LOCK:
            time.sleep(max(0.0, NEXT_REQUEST - time.monotonic()))
            NEXT_REQUEST = time.monotonic() + 0.55
        try:
            response = LOCAL.session.get(url, timeout=(10, 30), **kwargs)
            if response.status_code == 429 or response.status_code >= 500:
                delay = max(3 * 2**i, int(response.headers.get("Retry-After", "0")))
                response.close()
                with LOCK:
                    NEXT_REQUEST = max(NEXT_REQUEST, time.monotonic() + delay)
                continue
            response.raise_for_status()
            return response
        except (requests.Timeout, requests.ConnectionError):
            if i == 3:
                raise
            time.sleep(2**i)
    raise RuntimeError("Service unavailable after retrying")


def catalog(path: Path, count: int) -> list[dict]:
    if path.exists():
        return json.loads(path.read_text())
    found = {}
    for page in range(1, 1 + (count * 2 + 59) // 60):
        for order in ("difficulty", "-rating"):
            params = dict(page=page, pageNum=30, order=order, reviewed="true", division="regular")
            with fetch(API, params=params) as response:
                entries = response.json()["results"]
            for item in entries:
                if item.get("hidden") or not item.get("reviewed") or "regular" not in item.get("tags", []):
                    continue
                if not 1 <= item["difficulty"] <= 18.5:
                    continue
                found[item["id"]] = {
                    k: item.get(k)
                    for k in (
                        "id",
                        "name",
                        "charter",
                        "composer",
                        "difficulty",
                        "file",
                        "chartUpdated",
                        "level",
                    )
                }
        print("catalog", page, len(found), flush=True)
    items = list(found.values())
    random.Random(730).shuffle(items)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=1))
    return items


def chart_member(zf: ZipFile) -> str:
    files = {n.lower(): n for n in zf.namelist() if not n.startswith("__MACOSX/")}
    for key, name in files.items():
        if key.split("/")[-1] in ("info.yml", "info.yaml") and zf.getinfo(name).file_size <= 65536:
            meta = yaml.safe_load(zf.read(name).decode("utf-8-sig"))
            if isinstance(meta, dict) and meta.get("chart"):
                candidate = (str(Path(name).parent) + "/" + str(meta["chart"])).removeprefix("./")
                if candidate.lower() in files:
                    return files[candidate.lower()]
    options = [
        v
        for k, v in files.items()
        if k.endswith((".json", ".pec", ".pbc"))
        and k.split("/")[-1] not in ("info.json", "extra.json", "line.json")
    ]
    if not options:
        raise ValueError("missing chart")
    return max(options, key=lambda n: zf.getinfo(n).file_size)


def read_chart(path: Path) -> bytes:
    with ZipFile(path) as zf:
        member = chart_member(zf)
        if not 32 <= zf.getinfo(member).file_size <= MAX_CHART:
            raise ValueError("chart size outside bounds")
        return zf.read(member)


def verify_package(path: Path, item: dict) -> dict:
    """Reproduce both the chart payload and the associated local media exactly."""
    with path.open("rb") as f:
        package = hashlib.file_digest(f, "sha256").hexdigest()
    if package != item.get("package_sha256", package):
        raise ValueError(f"Archive checksum mismatch for {item['id']}")
    raw = hashlib.sha256(read_chart(path)).hexdigest()
    if raw != item.get("sha256", raw):
        raise ValueError(f"Chart checksum mismatch for {item['id']}")
    return dict(item, sha256=raw, package_sha256=package, size=path.stat().st_size)


def download(directory: Path, item: dict) -> dict:
    url = item["file"]
    endpoint = urlparse(url)
    if endpoint.scheme != "https" or endpoint.hostname not in (
        "phira.5wyxi.com",
        "files.phira.cn",
        "api.phira.cn",
    ):
        raise ValueError("unsupported download host")
    path = directory / f"{int(item['id'])}.pez"
    if not path.exists():
        tmp = path.with_suffix(".part")
        try:
            with fetch(url, stream=True) as response, tmp.open("wb") as out:
                if int(response.headers.get("Content-Length", 0)) > MAX_PACKAGE:
                    raise ValueError("oversized package")
                for chunk in response.iter_content(256 * 1024):
                    if out.tell() + len(chunk) > MAX_PACKAGE:
                        raise ValueError("oversized package")
                    out.write(chunk)
            result = verify_package(tmp, item)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        result = verify_package(path, item)
    return result


def restore(root: Path, manifest: Path, workers: int = 2):
    """Refresh a dataset from the locked revision. Do not silently substitute songs."""
    items = [json.loads(row) for row in manifest.read_text().splitlines() if row.strip()]
    if not items or len({int(r["id"]) for r in items}) != len(items):
        raise ValueError("Expected one manifest record per chart ID")
    if any(not r.get("sha256") or not r.get("package_sha256") for r in items):
        raise ValueError("Expected SHA-256 for both archive and chart")
    directory = root / "packages"
    directory.mkdir(exist_ok=True, parents=True)
    results = {}
    failures = []
    with futures.ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(download, directory, r): r["id"] for r in items}
        for job in futures.as_completed(jobs):
            chart_id = jobs[job]
            try:
                results[chart_id] = job.result()
            except Exception as exc:
                failures.append(chart_id)
                print("unavailable", chart_id, type(exc).__name__, flush=True)
            if len(results) % 50 == 0:
                print(f"{len(results)}/{len(items)} verified", flush=True)
    if failures:
        raise RuntimeError(f"Locked chart IDs missing or changed: {sorted(failures)}")
    path = root / "downloads.jsonl"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as out:
        for row in items:
            print(json.dumps(results[row["id"]], ensure_ascii=False, sort_keys=True), file=out)
    temporary.replace(path)
    print(len(items), "verified packages", flush=True)


def collect(root: Path, count: int, workers: int = 2):
    directory = root / "packages"
    directory.mkdir(exist_ok=True, parents=True)
    choices = iter(catalog(root / "catalog.json", count))
    seen = set()
    with (root / "downloads.jsonl").open("w") as out, futures.ThreadPoolExecutor(workers) as pool:
        jobs = {}
        while len(seen) < count:
            while len(jobs) < min(workers, count - len(seen)) and (item := next(choices, None)):
                jobs[pool.submit(download, directory, item)] = item["id"]
            if not jobs:
                raise RuntimeError(f"Only {len(seen)} distinct files in catalog, request more pages")
            for job in futures.wait(jobs, return_when=futures.FIRST_COMPLETED).done:
                chart_id = jobs.pop(job)
                try:
                    result = job.result()
                except Exception as exc:
                    print("skip", chart_id, type(exc).__name__, flush=True)
                    continue
                if result["sha256"] in seen:
                    continue
                seen.add(result["sha256"])
                print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
                if len(seen) % 10 == 0:
                    print(f"{len(seen)}/{count} distinct charts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="Fetch the exact locked corpus and verify all hashes")
    source.add_argument("--count", type=int, default=1300)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = p.parse_args()
    if args.manifest:
        restore(args.directory, args.manifest, args.workers)
    else:
        collect(args.directory, args.count, args.workers)
