"""Local-only catalog for PhiraMind Studio. Only installed packages can be launched."""

from __future__ import annotations

import functools
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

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


def calibration():
    notes = pattern()
    return dict(
        id=0,
        name="Slipstream",
        level="PM 02",
        composer="PhiraMind",
        charter="PhiraMind",
        duration=55,
        notes=len(notes),
        counts=[sum(n[2] == kind for n in notes) for kind in ("tap", "hold", "flick", "drag")],
        difficulty=7,
        split="demo",
    )


def entries(lock=LOCK):
    with lock.open() as source:
        return {row["id"]: row for row in map(json.loads, source)}


def public(row):
    return {key: row[key] for key in FIELDS}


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
        folders = [library] if library else [ROOT / "data", ROOT.parent / "Charts"]
        self.rows = {0: calibration()}
        self.paths = {}
        self.hashes = {}
        for key, r in entries(lock).items():
            for root in folders:
                archive = root / "packages" / f"{key}.pez"
                if archive.is_file() and not archive.is_symlink():
                    self.rows[key] = public(r)
                    self.paths[key] = archive
                    self.hashes[key] = r["package_sha256"]
                    break

    def art(self, key, thumb):
        if key == 0:
            return cached_art(None, None, thumb)
        return cached_art(self.paths[key], self.hashes[key], thumb)


@functools.lru_cache(maxsize=128)
def cached_art(path, expected, thumb):
    if path is None:
        return jpeg(cover(True), thumb)
    try:
        return jpeg(image_bytes(path, expected), thumb)
    except (OSError, ValueError, BadZipFile, Image.DecompressionBombError):
        return cached_art(None, None, thumb)
