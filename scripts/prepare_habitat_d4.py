"""d4 dataset stages (spec 2026-11-25-d4-dataset-training-design.md). CPU only, 4 single-threaded workers.

rows: list every accepted route of the two-way frames (the generator clone's twoway_r030 trees) as labelset rows
    in data/prepared_habitat_d4/labelset_{train,eval}.json (root split val -> eval). A root that does not exist yet
    is skipped with a message. twoway_r030_aug/val is skipped by design (eval uses originals only).
v0-names: names_{train,eval}_V0.jsonl = a copy of names_{set}_V1_n2.jsonl (Gemma n2), the C1 chooser's per-object
    fallback (naming_variants.sbatch); refuses to overwrite a V0 file without --force.
events: route events + objects to name for those rows (d2 stops), the same files as prepare_habitat_instr.py events.

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    uv run scripts/prepare_habitat_d4.py rows [--originals-only]
    uv run scripts/prepare_habitat_d4.py events --limit 200      # smoke run
    uv run scripts/prepare_habitat_d4.py events
    uv run scripts/prepare_habitat_d4.py v0-names [--force]     # after the V1 naming run
"""
import argparse
import json
import shutil
import sys
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from rover_vlm.d4 import twoway_label_rows
from rover_vlm.habitat_data import TWOWAY_ROOTS, sample_dirs_by_id
from rover_vlm.route_events import EVENTS_SCHEMA, collect_objects, event_row

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "data" / "prepared_habitat_d4"
LABELS = REPO_ROOT / "outputs" / "instr_labels_d4"
SPLITS = {"train": "train", "eval": "val"}          # labelset name -> root split directory
EVENT_WORKERS = 4


def stage_rows(args):
    roots = TWOWAY_ROOTS[:1] if args.originals_only else TWOWAY_ROOTS
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.labels_dir.mkdir(parents=True, exist_ok=True)
    for name, split in SPLITS.items():
        rows = []
        for root in roots:
            if not Path(root).is_dir():
                print(f"missing root {root} — skipped")
                continue
            if split == "val" and root != TWOWAY_ROOTS[0]:
                print(f"{root.name}/val: skipped by design (eval sets use originals only)")
                continue
            dirs = sorted(sample_dirs_by_id(Path(root) / split).values())
            print(f"{root.name}/{split}: {len(dirs)} frames")
            rows += twoway_label_rows(dirs)
        out = args.out_dir / f"labelset_{name}.json"
        out.write_text(json.dumps(rows))
        print(f"{name}: {len(rows)} rows -> {out}")


def stage_events(args):
    d = args.out_dir
    d.mkdir(parents=True, exist_ok=True)
    meta = {"schema": EVENTS_SCHEMA, "labelset_dir": str(d)}
    for name in SPLITS:
        recs = json.loads((d / f"labelset_{name}.json").read_text())
        if args.limit:
            recs = recs[: args.limit]
        t0 = time.time()
        with Pool(EVENT_WORKERS) as pool:
            rows = pool.map(partial(event_row, stops="d2"), recs, chunksize=16)
        rows, objects = collect_objects(rows)
        (d / f"events_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / f"objects_{name}.jsonl").write_text("".join(json.dumps(o) + "\n" for o in objects))
        ok = [r for r in rows if r["reason"] is None]
        pairs = Counter(r["pair_id"] for r in ok if r["pair_id"])
        meta[name] = {
            "records": len(rows), "described": len(ok),
            "reasons": dict(Counter(r["reason"] for r in rows if r["reason"])),
            "events_per_route": dict(sorted(Counter(len(r["events"]) for r in ok).items())),
            "event_types": dict(Counter(e["type"] for r in ok for e in r["events"])),
            "stop_types": dict(Counter(r["stop"]["type"] for r in ok)),
            "pairs_both_described": sum(1 for n in pairs.values() if n == 2),
            "fpv_missing": sum(not r.get("fpv_flags") for r in rows),
            "reanchored": sum(bool((r.get("stop") or {}).get("reanchored")) for r in ok),
            "objects": len(objects),
            "depth_fallback": round(sum(o["depth_fallback"] for o in objects) / max(1, len(objects)), 3),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{name}: {json.dumps(meta[name])}", flush=True)
    (d / "events_meta.json").write_text(json.dumps(meta, indent=2))


def stage_v0_names(args):
    pairs = [(args.labels_dir / f"names_{n}_V1_n2.jsonl", args.labels_dir / f"names_{n}_V0.jsonl") for n in SPLITS]
    missing = [str(src) for src, _ in pairs if not src.is_file()]
    if missing:
        sys.exit(f"missing V1 names: {', '.join(missing)} — run naming_variants.sbatch first")
    clash = [str(dst) for _, dst in pairs if dst.exists()]
    if clash and not args.force:
        sys.exit(f"refusing to overwrite {', '.join(clash)} (pass --force)")
    for src, dst in pairs:
        shutil.copyfile(src, dst)
        print(f"{src.name} -> {dst.name} ({sum(1 for _ in dst.open())} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows", help="two-way routes -> labelset_{train,eval}.json")
    r.add_argument("--originals-only", action="store_true", help="both splits from twoway_r030 only")
    r.add_argument("--out-dir", type=Path, default=OUT)
    r.add_argument("--labels-dir", type=Path, default=LABELS)
    r.set_defaults(fn=stage_rows)
    e = sub.add_parser("events", help="route events + objects for the labelset rows")
    e.add_argument("--limit", type=int, default=0, help="first N rows per split (smoke run)")
    e.add_argument("--out-dir", type=Path, default=OUT)
    e.set_defaults(fn=stage_events)
    v = sub.add_parser("v0-names", help="names_{train,eval}_V0.jsonl = copy of the V1 (Gemma n2) names")
    v.add_argument("--labels-dir", type=Path, default=LABELS)
    v.add_argument("--force", action="store_true", help="overwrite existing V0 files")
    v.set_defaults(fn=stage_v0_names)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
