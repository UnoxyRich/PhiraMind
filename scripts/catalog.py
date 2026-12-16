"""Local-only catalog for PhiraMind Studio. Only installed packages can be launched."""

from __future__ import annotations

import functools
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import yaml
from PIL import Image, ImageOps

from phiramind.drill import cover, pattern

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "experiments/manifest.jsonl"
FIELDS = [
    "id",
    "name",
    "level",
    "composer",
    "charter",
    "duration",
    "notes",
    "counts",
    "difficulty",
    "split",
]


def library_folders(override=None):
    """Keep an explicit --library isolated from the default package locations."""
    if override is not None:
        return (override,)
    return ROOT / "data", ROOT / "data/Charts", ROOT.parent / "Charts"


def evidence_folder(name):
    """Find the requested part of a local archive in either installation layout."""
    local = ROOT / "data/Evidence" / name
    return local if local.is_dir() else ROOT.parent / "Evidence" / name


def calibration(relay=False):
    notes = pattern("relay" if relay else "mixed")
    return dict(
        id=-1 if relay else 0,
        name="Relay" if relay else "Slipstream",
        level="PM 03" if relay else "PM 02",
        composer="PhiraMind",
        charter="PhiraMind",
        duration=55,
        notes=len(notes),
        counts=[sum(n[2] == kind for n in notes) for kind in ("tap", "hold", "flick", "drag")],
        difficulty=12 if relay else 7,
        split="demo",
    )


def entries(lock=LOCK):
    with lock.open() as source:
        return {row["id"]: row for row in map(json.loads, source)}


def public(row):
    return {key: row[key] for key in FIELDS}


def media_issue(path):
    """Report a missing introductory movie without modifying the local archive."""
    try:
        with ZipFile(path) as archive:
            files = set(archive.namelist())
            if "info.yml" not in files or archive.getinfo("info.yml").file_size > 128 * 1024:
                return None
            raw = archive.read("info.yml")
            if b"unlockVideo" not in raw or b"\nunlockVideo: null\n" in raw:
                return None
            info = yaml.safe_load(raw)
            movie = info.get("unlockVideo") if isinstance(info, dict) else None
            if isinstance(movie, str) and movie and movie not in files:
                return "Phira needs an intro video missing from this package. Choose another chart."
    except (BadZipFile, OSError, RuntimeError, yaml.YAMLError, RecursionError):
        return "PhiraMind could not read this chart package. Check the local copy."
    return None


def image_bytes(path, expected):
    """Never unpack a chart. Only read a bounded, verified illustration."""
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError("Archive checksum mismatch")
        source.seek(0)
        with ZipFile(source) as archive:
            candidates = [
                item
                for item in archive.infolist()
                if item.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                and 512 < item.file_size <= 12 << 20
                and not item.filename.startswith("__MACOSX/")
            ]
            if not candidates:
                raise ValueError("No cover")
            # Prefer a top-level illustration to an image in a visual effect pack.
            return archive.read(max(candidates, key=lambda i: ("/" not in i.filename, i.file_size)))


def jpeg(data, thumb):
    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("Cover too large")
        dims = (112, 112) if thumb else (1440, 810)
        source.draft("RGB", dims)
        scaled = ImageOps.fit(
            ImageOps.exif_transpose(source).convert("RGB"), dims, Image.Resampling.LANCZOS
        )
        dest = io.BytesIO()
        scaled.save(dest, format="JPEG", quality=84 if thumb else 91)
        return dest.getvalue()


class Catalog:
    def __init__(self, library=None, lock=LOCK):
        folders = library_folders(library)
        self.rows = {0: calibration(), -1: calibration(True)}
        self.paths = {}
        self.hashes = {}
        for key, r in entries(lock).items():
            for root in folders:
                archive = root / "packages" / f"{key}.pez"
                if archive.is_file() and not archive.is_symlink():
                    self.rows[key] = public(r)
                    if issue := media_issue(archive):
                        self.rows[key]["issue"] = issue
                    self.paths[key] = archive
                    self.hashes[key] = r["package_sha256"]
                    break

    def art(self, key, thumb):
        if key in (0, -1):
            return cached_art(None, key, thumb)
        return cached_art(self.paths[key], self.hashes[key], thumb)


@functools.lru_cache(maxsize=128)
def cached_art(path, expected, thumb):
    if path is None:
        return jpeg(cover(True, duet=expected == -1), thumb)
    try:
        return jpeg(image_bytes(path, expected), thumb)
    except (OSError, ValueError, BadZipFile, Image.DecompressionBombError):
        return cached_art(None, None, thumb)
