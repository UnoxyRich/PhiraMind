"""Build an offline level 16 scorecard with links to real motion and game receipts."""

from __future__ import annotations

import argparse
import csv
from html import escape
from pathlib import Path

from .benchmark import save_json
from .hard_evidence import FREEZE, check_frozen
from .hard_panel import statistics
from .pixel_check import read_bundle
from .results import digest, load

RESULTS = FREEZE.with_name("results.json")


def receipts(directory):
    score = load(RESULTS)
    frozen = check_frozen()
    if score["settings"]["model"] != frozen["model"] or score["summary"] != statistics(score["charts"]):
        raise ValueError("Invalid panel results")
    evidence = {}
    for row in score["charts"]:
        if row["status"] != "recorded":
            continue
        key = row["id"]
        folder = directory / "Evidence" / str(key)
        session = read_bundle(folder)
        audit = load(folder / "movement.json")
        mesh = load(folder / "skin.json")
        if (
            session["settings"]["model"] != frozen["model"]
            or session["settings"]["hand"] != frozen["hand"]
            or session["tuning"] != frozen["settings"]
            or session["game"] != row["game"]
            or session["chart_id"] != key
            or session["screenshot_sha256"] != row["screenshot_sha256"]
            or digest(folder / "result.png") != row["screenshot_sha256"]
            or digest(folder / "capture.mp4") != session["item"]["movie_sha256"]
            or mesh["kernel_sha256"] != frozen["hand"]
            or mesh["runs"][0]["key"] != f"hard-{key}"
            or audit["presses"] != row["movement"]["events"]["DOWN"]
            or audit["packets"] != session["verification"]["events"]
        ):
            raise ValueError(f"Unmatched evidence for {key}")
        evidence[str(key)] = dict(
            movement=audit,
            skin=mesh,
            pixels=session["verification"],
            screenshot_sha256=row["screenshot_sha256"],
        )
    runs = list(evidence.values())
    summary = dict(
        verified=len(runs),
        poses=sum(x["movement"]["poses"] for x in runs),
        packets=sum(x["movement"]["packets"] for x in runs),
        presses=sum(x["movement"]["presses"] for x in runs),
        mesh_samples=sum(x["skin"]["frames"] for x in runs),
        intersections=sum(x["skin"]["intersections"] for x in runs),
        min_clearance_mm=min(x["movement"]["minimum_clearance_mm"] for x in runs),
        min_dwell_ms=min(x["movement"]["minimum_dwell_ms"] for x in runs),
        min_lift_mm=min(x["movement"]["minimum_repeat_lift_mm"] for x in runs),
        peak_contacts=max(x["movement"]["peak_contacts"] for x in runs),
        peak_tip_mm_s=max(x["movement"]["peak_tip_mm_s"] for x in runs),
        peak_wrist_mm_s=max(x["movement"]["peak_wrist_mm_s"] for x in runs),
    )
    return dict(summary=summary, runs=evidence, results_sha256=digest(RESULTS))


def build(directory):
    audit = receipts(directory)
    save_json(directory / "Reports" / "audits.json", audit)
    score = load(RESULTS)
    s = score["summary"]
    hands = audit["summary"]
    body = []
    with (directory / "Results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "chart_id",
                "name",
                "difficulty",
                "status",
                "accuracy_pct",
                "perfect",
                "good",
                "bad",
                "miss",
                "expected_notes",
                "peak_contacts",
            ]
        )
        for row in sorted(score["charts"], key=lambda r: r["difficulty"]):
            k, game = row["id"], row.get("game", {})
            values = [game.get(x, "") for x in ("accuracy_pct", "perfect", "good", "bad", "miss")]
            writer.writerow(
                [
                    k,
                    row["name"],
                    row["difficulty"],
                    row["status"],
                    *values,
                    row["expected"],
                    row.get("performance", {}).get("peak_contacts", ""),
                ]
            )
            if game:
                col = "pass" if game["accuracy_pct"] >= 99 else "score"
                scorelink = f'<a class="{col}" href="Evidence/{k}/result.png">{values[0]:.2f}%</a>'
                replay = f'<a class="open" href="Hands%20in%203D.html#hard-{k}">Watch in 3D ↗</a>'
                counts = "".join(f"<td>{v:,}</td>" for v in values[1:])
            else:
                scorelink = '<a href="Reports/interruption.png">Timed out</a>'
                replay = "No touches"
                counts = '<td colspan="4">No game result</td>'
            body.append(
                f"<tr><th>{escape(row['name'])}</th><td>{row['difficulty']:.1f}</td><td>{scorelink}</td>{counts}<td>{replay}</td></tr>"
            )
    diagnostic = directory / "Reports/diagnostic.json"
    more = ""
    if diagnostic.exists():
        recovery = load(diagnostic)
        more = f' An additional run using the lower progress bar scored <a href="Reports/diagnostic.png">{recovery["accuracy_pct"]:.2f}%</a>. It is excluded from the main scores.'
    bands = score["bands"]
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Level 16+ · PhiraMind</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#101519;color:#f3f4f0;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{width:min(1180px,92vw);margin:auto;padding:26px 0 42px}}
nav,.top,.metrics,footer{{display:flex;align-items:center;justify-content:space-between;gap:22px;flex-wrap:wrap}}
nav{{font-size:14px;letter-spacing:.02em;padding-bottom:22px;border-bottom:1px solid #35414a}}
nav strong{{font-size:20px}}a{{color:#99dfeb;text-decoration:none}}a:hover{{text-decoration:underline}}
.top{{margin:30px 0}}.top>div{{flex:1 1 310px}}.top>a{{flex:1.25 1 400px;min-width:0}}
img{{width:100%;border:1px solid #47575c;border-radius:12px;display:block}}
h1{{font-size:clamp(55px,7.7vw,97px);line-height:1;letter-spacing:-.055em;font-weight:620;margin:8px 0 16px}}
p{{color:#b9c9ce;max-width:78ch}}small,.eyebrow{{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#9db4b9;font-weight:600}}
.button{{display:inline-block;border-radius:6px;padding:11px 18px;background:#b8fa90;font-weight:650;color:#12201d;margin:7px 0 0}}
.metrics{{padding:20px 0;border-block:1px solid #36434b}}.metrics b{{font-size:26px;font-weight:580;display:block}}
h2{{margin:34px 0 5px;font-size:26px;letter-spacing:-.025em}}h2+p{{margin-top:0;font-size:14px}}
.scroll{{overflow:auto}}table{{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right;font-size:15px}}
th,td{{border-bottom:1px solid #303b44;padding:14px 10px;white-space:nowrap}}
th:first-child{{text-align:left;padding-left:0}}th{{font-weight:510}}thead th{{color:#a5b8bc;font-size:13px}}
.pass{{color:#b8fa90;font-weight:700}}.score{{color:#f3f4f0}}.open{{font-size:14px}}footer{{padding-top:24px;margin-top:22px;border-top:1px solid #35414a}}
@media(max-width:650px){{.top{{gap:17px}}.metrics>div{{width:45%}}.metrics b{{font-size:22px}}th,td{{font-size:14px}}}}
</style><main>
<nav><strong>PhiraMind</strong><span>Offline Android &nbsp; / &nbsp; Level 16+</span><a href="Results.csv">Download CSV ↓</a></nav>
<section class="top"><div><div class="eyebrow">Mean game accuracy</div>
<h1>{s["mean_accuracy_pct"]:.2f}%</h1>
<p>{s["completed"]} of {s["scheduled"]} reserved charts finished. {s["accuracy_at_least_99"]} reached 99%. The average stayed below the target.</p>
<a class="button" href="Hands%20in%203D.html">Watch Crystallize in 3D →</a></div>
<a href="Hands%20in%203D.html"><img src="Preview.png" alt="Recorded fingertip movement on Crystallize"></a></section>
<div class="metrics"><div><small>Level 16 · 5 of 5</small><b>{bands["16"]["mean_accuracy_pct"]:.2f}%</b></div>
<div><small>Level 17+ · 3 of 4</small><b>{bands["17+"]["mean_accuracy_pct"]:.2f}%</b></div>
<div><small>All {s["notes"]:,} notes</small><b>{s["pooled_accuracy_pct"]:.2f}%</b></div>
<div><small>Peak contacts</small><b>{hands["peak_contacts"]} of 8 fingers</b></div></div>
<h2>One attempt per chart</h2><p>Select an accuracy to see the original Phira result. Drag in the 3D view to orbit the hands or press X to inspect the joints.</p>
<div class="scroll"><table><thead><tr><th>Song</th><th>Level</th><th>Accuracy</th><th>Perfect</th><th>Good</th><th>Bad</th><th>Miss</th><th>Replay</th></tr></thead>
<tbody>{"".join(body)}</tbody></table></div>
<p>Bismuth hid the usual gameplay indicator. The first attempt timed out before a touch could be sent.{more}</p>
<h2>What the hands did</h2>
<p>Pixel replay reproduced {hands["presses"]:,} presses across {hands["packets"]:,} touchscreen packets. All {hands["poses"]:,} recorded hand poses passed joint, reach and timing checks. A separate surface check found {hands["intersections"]} finger intersections across {hands["mesh_samples"]:,} samples.</p>
<p>The controller used a modeled 210 mm field and a normal-speed Android guest. The simulation approximates a skilled two-handed player. It has not been validated against human motion capture.</p>
<footer><a href="Reports/results.json">Game results</a><a href="Reports/audits.json">Movement checks</a><a href="Model/hard16.onnx">Vision model ↓</a></footer>
</main></html>"""
    (directory / "Results.html").write_text(document, encoding="utf-8")
    return hands


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(build(p.parse_args().directory))
