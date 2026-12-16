"""Build the orbitable, local 3D hand replay from verified PhiraMind captures."""

from __future__ import annotations

import argparse
import base64
import functools
import gzip
import re
from pathlib import Path

from phiramind.body import MODEL as KERNEL

from .catalog import ROOT
from .contact_log import ACTION
from .pixel_check import read_bundle
from .report import RESULTS, WEB, dataset, json_for_html, with_contacts
from .results import digest

ASSETS = ROOT / "scripts/assets"
LIBRARY = ROOT / "experiments/calibration"
PHYSICAL = ROOT / "experiments/physical"
LIVE = {
    "live-eight": ("京剧猫", "physical/eight", 78.926),
    "live-six": ("BenzenE", "physical/six", 19.898),
    "live-two": ("Slipstream", "physical/two", 53.984),
    "live-relay": ("Relay", "physical/relay", 54.420),
    "live-phone": ("Relay", "physical/phone", 23.582),
    "live-studio": ("Relay · Studio", "physical/studio", 7.894094),
    "live-frog-phone": ("Frog", "physical/frog-phone", 17.194908),
    "live-frog-tablet": ("Frog", "physical/frog-tablet", 17.678696),
    "live-lay-down": ("Lay Down", "physical/lay-down", 35.412367),
}
SCRIPTS = ("contacts.js", "hand_model.js", "hand_motion.js", "hand_scene.js", "hand_view.js")
DEMOS = {
    "six": ("BenzenE", "Six-finger-study", 19.950),
    "phone": ("Relay", "Phone-study", 7.894),
    "two": ("Slipstream", "Two-finger-study", 14.405),
    "relay": ("Relay", "Finger-study", 7.895),
    "wide": ("Slipstream", "Wide-study", 14.385),
}
FEATURED = {"44539": 12.905, "24135": 35.418}
STUDIES = LIVE | DEMOS


def source(key):
    if key not in STUDIES:
        return None
    for folder in (ROOT / "data", ROOT.parent):
        p = folder / "Evidence" / (STUDIES[key][1] + ".mp4")
        if p.is_file() and not p.is_symlink():
            return p
    return None


def calibration(key, output=None):
    title, stem, start = STUDIES[key]
    folder = (PHYSICAL if key in LIVE else LIBRARY) / key
    doc = read_bundle(folder)
    item = doc["item"]
    raw = (folder / "touch.bin").read_bytes()
    end = ACTION.unpack_from(raw, len(raw) - ACTION.size)[0] / 1_000_000
    replay = dict(
        width_mm=doc["tuning"]["width_mm"],
        fingers=doc["tuning"]["fingers"],
        stream_size=item.get("stream_size", [960, 540]),
        playfield_left_px=item.get("playfield_left_px", 0),
        duration=end + 0.8,
    )
    for field, suffix in (("events", "bin"), ("sent", "sent"), ("air", "air")):
        replay[field] = base64.b64encode((folder / f"touch.{suffix}").read_bytes()).decode("ascii")
    if key in LIVE:
        replay.update(
            pose=base64.b64encode((folder / "hands.pose").read_bytes()).decode("ascii"),
            hand_sha256=doc["settings"]["hand"],
            duration=item["duration_us"] / 1_000_000,
        )
    clip = None
    path = source(key) if output is None else output / "Evidence" / (stem + ".mp4")
    if path and path.is_file() and not path.is_symlink():
        if digest(path) != item["movie_sha256"]:
            raise ValueError(f"Unexpected game capture for {title} ({key})")
        clip = f"hand-clip/{key}" if output is None else path.relative_to(output).as_posix()
    return dict(key=key, title=title, start=start, clip=clip, replay=replay, game=doc.get("game"))


def sessions(output=None, *, featured=False, verify=False):
    """Keep recordings local. Without a capture the virtual glass shows the trace."""
    data = [calibration(k, output) for k in STUDIES]
    report = (
        dataset()
        if output is None
        else with_contacts(RESULTS, output / "Evidence/test", verify_movies=verify)
    )
    other = []
    for chart in report["charts"]:
        replay = chart.get("replay")
        key = str(chart["id"])
        if not replay or "sent" not in replay or (featured and key not in FEATURED):
            continue
        clip = None
        if replay["video"]:
            clip = f"movie/{key}" if output is None else f"Evidence/test/{key}.mp4"
        other.append(dict(key=key, title=chart["name"], clip=clip, replay=replay, start=FEATURED.get(key)))
    return data + sorted(other, key=lambda r: (r["key"] not in FEATURED, r["title"].casefold()))


@functools.lru_cache(maxsize=1)
def runtime():
    three = gzip.decompress((ASSETS / "three.js.gz").read_bytes())
    module = base64.b64encode(KERNEL.read_bytes())
    return three + b'\n;globalThis.HandKernel="' + module + b'";\n'


def page(records=None):
    template = (WEB / "hand_view.html").read_text().replace("__MARK__", (WEB / "brand.svg").read_text())
    if records is None:
        body = "\n".join(f'<script src="{src}"></script>' for src in ("hand-3d.js", *SCRIPTS))
        css = '<link rel="stylesheet" href="hand_view.css">'
        csp = ""
    else:
        hand = base64.b64encode((ASSETS / "hand.glb").read_bytes()).decode("ascii")
        body = f'<script type="application/json" id="archive">{json_for_html(records)}</script>'
        body += f'<script type="application/octet-stream" id="mesh">{hand}</script>'
        for source_code in [runtime().decode(), *((WEB / script).read_text() for script in SCRIPTS)]:
            if re.search("</script", source_code, flags=re.I):
                raise ValueError("Unsafe inline script")
            body += "<script>" + source_code + "</script>\n"
        css = "<style>" + (WEB / "hand_view.css").read_text() + "</style>"
        csp = (
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            "media-src 'self' file:; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; "
            "base-uri 'none'; form-action 'none'\">"
        )
    return template.replace("__CSP__", csp).replace("__CSS__", css).replace("__SCRIPTS__", body)


def build(output, *, featured=False, verify=False):
    output.parent.mkdir(exist_ok=True, parents=True)
    records = sessions(output.parent, featured=featured, verify=verify)
    output.write_text(page(records), encoding="utf-8")
    return dict(sessions=len(records), recordings=sum(bool(r["clip"]) for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--featured", action="store_true", help="Include only selected performances")
    parser.add_argument("--verify", action="store_true", help="Hash the local benchmark recordings too")
    args = parser.parse_args()
    print(build(args.output, featured=args.featured, verify=args.verify))
