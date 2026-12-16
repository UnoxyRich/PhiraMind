"""Assemble portable local editions from verified films, recorded gestures and Blender files."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .hand_view import ASSETS, LIVE, PHYSICAL, page, sessions
from .receipt import report_for
from .results import digest, load

SCENES = ("BenzenE", "Eight-finger-study")
BLENDER = ("Read me.txt", "First-chord.png") + tuple(
    name + ext for name in SCENES for ext in (".blend", "-screen.mp4")
)
EXTRAS = (
    "Hands-in-motion.mp4",
    "PhiraMind-Hand.glb",
    "Preview.png",
    "X-ray.png",
    "Android-touches.csv",
    "BenzenE.glb",
    "Eight-finger-study.glb",
)


def archive(dest, prefix, files, markup=None):
    """Keep the previous edition intact if a missing file or a CRC check stops packaging."""
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        with ZipFile(path, "w") as out:
            if markup:
                out.writestr(f"{prefix}/Hands in 3D.html", markup, compress_type=ZIP_DEFLATED)
            for name, source in files.items():
                if not source.is_file() or source.is_symlink():
                    raise ValueError(f"Missing required local file {name}")
                method = ZIP_STORED if source.suffix in (".mp4", ".png", ".blend") else ZIP_DEFLATED
                out.write(source, f"{prefix}/{name}", compress_type=method)
        with ZipFile(path) as check:
            if check.testzip() is not None:
                raise ValueError("Invalid local archive")
        path.replace(dest)


def build(root):
    media = root / "3D"
    records = sessions(root, featured=True, verify=True)
    if not all(r["clip"] for r in records):
        raise ValueError("The portable edition needs all featured movies in the Evidence folder")
    for entry in load(PHYSICAL / "exports.json")["glb"]:
        if digest(media / entry["file"]) != entry["sha256"]:
            raise ValueError("The animation differs from the audited build")
    report = report_for(PHYSICAL / "receiver", csv_path=media / "Android-touches.csv", physical=True)
    if report != load(PHYSICAL / "receiver/summary.json"):
        raise ValueError("Android receiver results have changed")
    shutil.copyfile(ASSETS / "hand.glb", media / "PhiraMind-Hand.glb")
    shutil.copyfile(Path(__file__).with_name("assets") / "hand-guide.txt", media / "Read me.txt")
    files = {name: media / name for name in BLENDER}
    archive(media / "PhiraMind-Blender.zip", "PhiraMind Blender", files)
    files.update({name: media / name for name in EXTRAS})
    for record in records:
        name = record["clip"]
        files[name] = root / name
        if record["key"] in LIVE:
            screenshot = Path(name).with_suffix(".png")
            source = load(PHYSICAL / record["key"] / "session.json")
            if digest(root / screenshot) != source["screenshot_sha256"]:
                raise ValueError("The local result screen differs from the recorded score")
            files[screenshot.as_posix()] = root / screenshot
    archive(media / "PhiraMind-3D.zip", "PhiraMind 3D", files, page(records))
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("data"))
    print(build(parser.parse_args().root), "performances packaged")
