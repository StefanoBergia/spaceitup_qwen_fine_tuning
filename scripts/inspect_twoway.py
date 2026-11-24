"""Check two-way frames from the generator's two-way mode and build a review page. CPU only.

Two-way frames (spec docs/superpowers/specs/2026-11-20-twoway-frames-design.md) carry two real routes to
the same goal: a shared straight stem from the photo pose, then one side of the obstacle each. This
script measures, per sample, what part 2 of d4 needs:

- shared entry: where each route first enters the image (landmarks.route_entry_uv); the gap between
  the two must be <= 0.05 for the entry point in the prompt not to give the side away;
- describability: route_events.describe_xz reason per route ("ok" = this repo can write a description);
- frac_in_fov of both routes (fpv_paths.json);

and sums each scene's report.json "two_way" reject counts. Writes a JSON (per-sample rows + summary)
and an HTML gallery of random samples with both routes drawn on fpv_enhanced.png (fpv_raw.png if the
SDXL pass has not run yet).

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    uv run python scripts/inspect_twoway.py \
        --root /nfs/home/bergia/Projects/SPACEITUP/spaceitup-habitat/output/twoway_r030/train \
        --root /nfs/home/bergia/Projects/SPACEITUP/spaceitup-habitat/output/twoway_r030/val \
        --out-json outputs/twoway_pilot.json --out-html outputs/twoway_pilot.html
"""

import argparse
import html
import json
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rover_vlm.landmarks import route_entry_uv
from rover_vlm.overlay import draw_goal, draw_polyline, embed_jpeg
from rover_vlm.route_events import (FPV_STEP_M, describe_xz, detect_turn, fpv_hidden_flags,
                                    hidden_tail_m, load_frame)

SHARED_ENTRY_MAX = 0.05
ROUTE_COLORS = ((42, 120, 214), (214, 140, 42))   # route A blue, route B amber


def inspect_sample(sd):
    """One row for a sample dir (pool worker); never raises — an error is a row with "error"."""
    sd = Path(sd)
    row = {"sample_id": sd.name, "sample_dir": str(sd)}
    try:
        meta, frame = load_frame(sd)
        acc = list(meta.get("accepted") or [])
        row["n_accepted"] = len(acc)
        if len(acc) != 2:
            return row
        fp = json.loads((sd / "fpv_paths.json").read_text())
        entries, reasons, fov = [], [], []
        for i in acc:
            route = meta["candidates"][i]["polyline_xz"]
            e = route_entry_uv(frame.cam, route)
            entries.append(None if e is None else [round(float(v), 4) for v in e])
            flags = fpv_hidden_flags(sd, i)
            tail = hidden_tail_m(flags, FPV_STEP_M) if flags else None
            d = describe_xz(meta, frame, route, turn=detect_turn(route), hidden_tail=tail, stops="d2")
            reasons.append(d.get("reason") or "ok")
            fov.append(float(fp["candidates"][i]["frac_in_fov"]))
        gap = (float(np.linalg.norm(np.subtract(entries[0], entries[1])))
               if all(e is not None for e in entries) else None)
        row.update(entries=entries, entry_gap=gap, reasons=reasons, frac_in_fov=fov, accepted=acc)
    except Exception as e:  # noqa: BLE001 — one bad sample is a counted error, not a dead run
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def summarize(rows, reports):
    two = [r for r in rows if r.get("n_accepted") == 2 and "error" not in r]
    gaps = [r["entry_gap"] for r in two if r.get("entry_gap") is not None]
    min_fov = [min(r["frac_in_fov"]) for r in two]
    tw = {k: Counter() for k in ("mining_rejects", "planner_rejects", "sample_rejects")}
    for rep in reports.values():
        for k in tw:
            tw[k].update((rep.get("two_way") or {}).get(k) or {})
    return {
        "samples": len(rows), "two_way_samples": len(two),
        "errors": sum("error" in r for r in rows),
        "not_two_accepted": sum(r.get("n_accepted") not in (None, 2) for r in rows),
        # a route that never enters the image cannot share an entry: it counts as not shared
        "shared_entry_rate": (float(np.mean([r.get("entry_gap") is not None
                                             and r["entry_gap"] <= SHARED_ENTRY_MAX for r in two]))
                              if two else None),
        "entry_gap_quantiles": (np.quantile(gaps, [0.5, 0.9, 0.99]).round(4).tolist() if gaps else None),
        "both_describable_rate": (float(np.mean([all(x == "ok" for x in r["reasons"]) for r in two]))
                                  if two else None),
        "route_reasons": dict(Counter(x for r in two for x in r["reasons"])),
        "min_fov_quantiles": (np.quantile(min_fov, [0.1, 0.5]).round(3).tolist() if min_fov else None),
        "scenes": len(reports),
        "scenes_with_samples": sum((rep.get("n_samples") or 0) > 0 for rep in reports.values()),
        "report_samples": sum(rep.get("n_samples") or 0 for rep in reports.values()),
        "two_way_rejects": {k: dict(v) for k, v in tw.items()},
    }


def render(row, max_px=520):
    sd = Path(row["sample_dir"])
    img_path = sd / "fpv_enhanced.png" if (sd / "fpv_enhanced.png").exists() else sd / "fpv_raw.png"
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    fp = json.loads((sd / "fpv_paths.json").read_text())
    sw, sh = fp["image_size"]
    draw = ImageDraw.Draw(img)
    for color, i in zip(ROUTE_COLORS, row["accepted"]):
        for run in fp["candidates"][i]["runs"]:
            pts = [(x / sw, y / sh) for x, y in run["uv"]]
            draw_polyline(draw, pts, color, W, H, width=3 if run["hidden"] else 6, underlay=not run["hidden"])
    g = fp["goal"]
    draw_goal(draw, [g["uv"][0] / sw, g["uv"][1] / sh, 0 if g["hidden"] else 1], W, H)
    return embed_jpeg(img, max_px=max_px)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Two-way frames review</title>
<style>
:root{{--bg:#fafaf9;--fg:#1c1917;--muted:#57534e;--card:#ffffff;--line:#e7e5e4;--bad:#b91c1c}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#1c1917;--fg:#f5f5f4;--muted:#a8a29e;
--card:#292524;--line:#44403c;--bad:#f87171}}}}
:root[data-theme="dark"]{{--bg:#1c1917;--fg:#f5f5f4;--muted:#a8a29e;--card:#292524;--line:#44403c;--bad:#f87171}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:24px 16px}} h1{{font-size:22px;margin:0 0 4px}}
.muted{{color:var(--muted)}} table{{border-collapse:collapse;margin:12px 0 20px}}
td,th{{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left;vertical-align:top}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}}
figure img{{width:100%;display:block}} figcaption{{padding:8px 10px;font-size:13px}}
.bad{{color:var(--bad);font-weight:600}} code{{font-size:12px}}
</style></head><body><main>
<h1>Two-way frames review</h1>
<p class="muted">Both routes of each frame drawn on the photo: <b style="color:rgb{c0}">route A</b>,
<b style="color:rgb{c1}">route B</b>; thick = in view, thin = hidden behind something. Goal dot green =
visible, red = hidden. They should share one straight start and split in view, one round each side.</p>
<table>{summary}</table>
<div class="grid">{cards}</div></main></body></html>"""


def build_page(summary, gallery):
    keys = ["samples", "two_way_samples", "shared_entry_rate", "entry_gap_quantiles", "both_describable_rate",
            "route_reasons", "min_fov_quantiles", "scenes", "scenes_with_samples", "two_way_rejects", "errors"]
    srows = "".join(f"<tr><th>{html.escape(k)}</th><td><code>{html.escape(json.dumps(summary.get(k)))}"
                    f"</code></td></tr>" for k in keys)
    cards = []
    for r in gallery:
        gap = r.get("entry_gap")
        gap_txt = "n/a" if gap is None else f"{gap:.3f}"
        cls = "bad" if gap is None or gap > SHARED_ENTRY_MAX else ""
        cards.append(f'<figure><img alt="{html.escape(r["sample_id"])}" src="{render(r)}"><figcaption>'
                     f'<code>{html.escape(r["sample_id"])}</code><br>entry gap <span class="{cls}">{gap_txt}</span>'
                     f' · describe {html.escape(" / ".join(r["reasons"]))}'
                     f' · in view {" / ".join(f"{v:.2f}" for v in r["frac_in_fov"])}</figcaption></figure>')
    return PAGE.format(c0=ROUTE_COLORS[0], c1=ROUTE_COLORS[1], summary=srows, cards="".join(cards))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, action="append", required=True,
                   help="a two-way split root holding <scene>/report.json and <scene>/samples/ (repeatable)")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-html", type=Path, required=True)
    p.add_argument("--n-gallery", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="first N samples only (smoke run)")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    reports, dirs = {}, []
    for root in args.root:
        for scene in sorted(d for d in root.iterdir() if d.is_dir()):
            if (scene / "report.json").exists():
                reports[str(scene)] = json.loads((scene / "report.json").read_text())
            dirs += sorted(str(s) for s in (scene / "samples").glob("*") if (s / "meta.json").exists())
    if args.limit:
        dirs = dirs[: args.limit]
    print(f"{len(dirs)} samples in {len(reports)} scenes", flush=True)
    with Pool(args.workers) as pool:
        rows = pool.map(inspect_sample, dirs, chunksize=8)
    summary = summarize(rows, reports)
    print(json.dumps(summary, indent=2))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    two = [r for r in rows if r.get("n_accepted") == 2 and "error" not in r]
    gallery = random.Random(args.seed).sample(two, min(args.n_gallery, len(two)))
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(build_page(summary, gallery))
    print(f"wrote {args.out_json} and {args.out_html} ({len(gallery)} frames)")


if __name__ == "__main__":
    main()
