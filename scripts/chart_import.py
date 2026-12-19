"""Import local Phira archives into a durable, content-addressed desktop library."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import stat
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import av
import yaml

from phiramind.collect import chart_member

MAX_UPLOAD = 128 << 20


def note_counts(archive, chart):
    """Count supported JSON chart formats without passing labels to the live player."""
    if not chart.lower().endswith(".json") or archive.getinfo(chart).file_size > 16 << 20:
        return None
    try:
        data = json.loads(archive.read(chart))
        lines = data["judgeLineList"]
        rpe = "META" in data
        types = {1: 0, 2: 1, 3: 2, 4: 3} if rpe else {1: 0, 2: 3, 3: 1, 4: 2}
        result = [0, 0, 0, 0]
        for line in lines:
            notes = (
                (line.get("notes") or [])
                if rpe
                else (line.get("notesAbove") or []) + (line.get("notesBelow") or [])
            )
            for note in notes:
                if not note.get("isFake"):
                    result[types[note["type"]]] += 1
        return result
    except (KeyError, TypeError, AttributeError, ValueError, RecursionError):
        return None


def metadata(path):
    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
            names = set()
            total = 0
            for member in members:
                name = PurePosixPath(member.filename)
                total += member.file_size
                if (
                    name.is_absolute()
                    or ".." in name.parts
                    or "\\" in member.filename
                    or stat.S_ISLNK(member.external_attr >> 16)
                    or member.flag_bits & 1
                    or member.filename in names
                ):
                    raise ValueError("The archive contains an unsupported or unsafe entry.")
                names.add(member.filename)
            if len(members) > 10000 or total > 512 << 20:
                raise ValueError("The expanded chart is too large.")
            if "info.yml" in names:
                if archive.getinfo("info.yml").file_size > 128 << 10:
                    raise ValueError("Chart metadata is too large.")
                info = yaml.safe_load(archive.read("info.yml"))
            elif "info.txt" in names:
                if archive.getinfo("info.txt").file_size > 128 << 10:
                    raise ValueError("Chart metadata is too large.")
                info = {}
                for line in archive.read("info.txt").decode("utf-8-sig", errors="replace").splitlines():
                    key, sep, value = line.partition(":")
                    if sep:
                        info[key.strip().lower()] = value.strip()
            else:
                raise ValueError("Choose a Phira .pez or .zip package containing info.yml or info.txt.")
            if not isinstance(info, dict):
                raise ValueError("Invalid chart metadata.")
            chart = chart_member(archive)
            if archive.getinfo(chart).file_size < 32:
                raise ValueError("The chart data is empty.")
            counts = note_counts(archive, chart)
            if info.get("unlockVideo") and info["unlockVideo"] not in names:
                raise ValueError("The chart package is missing its required introductory video.")
            music = info.get("music") or info.get("song")
            if not isinstance(music, str) or music not in names:
                raise ValueError("The music file is missing from the chart package.")
            if archive.getinfo(music).file_size > MAX_UPLOAD:
                raise ValueError("The music file is too large.")
            with av.open(io.BytesIO(archive.read(music))) as audio:
                if not audio.streams.audio or audio.duration is None:
                    raise ValueError("The chart music could not be decoded.")
                duration = audio.duration / av.time_base
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("Invalid music duration.")
            level = str(info.get("level") or "Local")
            try:
                difficulty = float(info.get("difficulty"))
            except (ValueError, TypeError):
                numbers = re.findall(r"\d+(?:\.\d+)?", level)
                difficulty = float(numbers[-1]) if numbers else 0
            if not math.isfinite(difficulty):
                difficulty = 0
            return dict(
                name=str(info.get("name") or "Imported chart")[:160],
                level=level[:80],
                composer=str(info.get("composer") or "Unknown")[:160],
                charter=str(info.get("charter") or "Local chart")[:160],
                duration=round(duration, 3),
                notes=sum(counts) if counts is not None else None,
                counts=counts or [0, 0, 0, 0],
                difficulty=difficulty,
                split="imported",
            )
    except (BadZipFile, OSError, av.error.FFmpegError, yaml.YAMLError, KeyError, RecursionError) as exc:
        raise ValueError("Could not read the Phira chart package.") from exc


class Imports:
    def __init__(self, directory, catalog):
        self.directory = directory
        self.catalog = catalog
        directory.mkdir(parents=True, exist_ok=True)
        for path in sorted(directory.glob("*.pez")):
            try:
                self.register(path, metadata(path))
            except ValueError:
                continue

    def register(self, path, row):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        key = 800_000_000 + int(digest[:12], 16) % 199_999_999
        while key in self.catalog.rows and self.catalog.hashes.get(key) != digest:
            key = 800_000_000 + (key - 800_000_000 + 1) % 199_999_999
        row = dict(row, id=key)
        self.catalog.paths[key] = path
        self.catalog.hashes[key] = digest
        self.catalog.rows[key] = row
        return row

    def add(self, source, size):
        if not 0 < size <= MAX_UPLOAD:
            raise ValueError("Choose a chart package smaller than 128 MB.")
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".part", delete=False) as stream:
                tmp = Path(stream.name)
                digest = hashlib.sha256()
                remaining = size
                while remaining:
                    chunk = source.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise ValueError("The chart upload was incomplete.")
                    stream.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
            row = metadata(tmp)
            path = self.directory / (digest.hexdigest() + ".pez")
            tmp.replace(path)
            return self.register(path, row)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
