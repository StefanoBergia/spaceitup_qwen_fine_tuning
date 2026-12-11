"""d4 dataset stages (spec 2026-11-25-d4-dataset-training-design.md). CPU only, 4 single-threaded workers.

rows: list every accepted route of the two-way frames (the generator clone's twoway_r030 trees) as labelset rows
    in data/prepared_habitat_d4/labelset_{train,eval}.json (root split val -> eval), and the frames per root and
    split in labelset_meta.json. A root that does not exist yet is skipped with a message. twoway_r030_aug/val is
    skipped by design (eval uses originals only).
v0-names: names_{train,eval}_V0.jsonl = a copy of names_{set}_V1_n2.jsonl (Gemma n2), the C1 chooser's per-object
    fallback (naming_variants.sbatch); refuses to overwrite a V0 file without --force.
events: route events + objects to name for those rows (d2 stops), the same files as prepare_habitat_instr.py events;
    events_meta.json records --limit and each labelset's row count.
finalize: the d4 dataset in data/prepared_habitat_d4/ — train_d4.json (the d3 train records in d4 form + every two-way
    record, shuffled), eval_d4_pairs.json (two-way eval frames with both routes described), eval_d4_notext_twoway.json
    (one no-description record per two-way eval frame, ties flagged), eval_d4_d3_text.json / eval_d4_d3_notext.json
    (the d3 eval records, originals only, with the cut text / goal only) and meta_d4.json (every count, reason and
    check). Reads the compose rows desc_{train,eval}_c1_d4.jsonl from outputs/instr_labels_d4/ and the d3 records
    from data/prepared_habitat_instr_v5/. Stops, before writing anything, when
    - the labelset misses frames on disk (labelset_meta.json vs each root's train split and the originals' val);
      a yaw-copy root missing or short only with --originals-only (training without the yaw copies);
    - the events do not cover the labelset (an events --limit run, a labelset of another size, labelset rows with
      no events row) unless --allow-partial-events;
    - > 1% of the described routes have no compose row unless --allow-missing (those routes get no described record).

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    uv run scripts/prepare_habitat_d4.py rows [--originals-only]
    uv run scripts/prepare_habitat_d4.py events --limit 200      # smoke run (finalize refuses it)
    uv run scripts/prepare_habitat_d4.py events
    uv run scripts/prepare_habitat_d4.py v0-names [--force]     # after the V1 naming run
    uv run scripts/prepare_habitat_d4.py finalize [--allow-missing] [--allow-partial-events] [--originals-only]
                                                                  # after the compose job (ROUND=d4 NAMER=c1)
"""
import argparse
import json
import random
import shutil
import sys
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from rover_vlm import d4
from rover_vlm.d4 import twoway_label_rows
from rover_vlm.habitat_data import TWOWAY_ROOTS, sample_dirs_by_id
from rover_vlm.instructions import assert_scene_disjoint
from rover_vlm.route_events import EVENTS_SCHEMA, collect_objects, event_row

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "data" / "prepared_habitat_d4"
LABELS = REPO_ROOT / "outputs" / "instr_labels_d4"
D3_DIR = REPO_ROOT / "data" / "prepared_habitat_instr_v5"
DESC_FILE = "desc_{split}_c1_d4.jsonl"             # compose rows (label_descriptions.sbatch ROUND=d4 NAMER=c1)
SPLITS = {"train": "train", "eval": "val"}          # labelset name -> root split directory
LABELSET_META = "labelset_meta.json"               # rows: frames per root/split + rows per labelset
EVENT_WORKERS = 4
V2_SEED = 7                                         # the train shuffle seed of prepare_habitat_instr.py
MISSING_MAX = 0.01                                  # share of described routes allowed without a compose row


def _root_key(root, split):
    """The labelset_meta.json / meta_d4.json key of one root's split, e.g. "twoway_r030_aug/train"."""
    return f"{Path(root).name}/{split}"


def stage_rows(args):
    roots = TWOWAY_ROOTS[:1] if args.originals_only else TWOWAY_ROOTS
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.labels_dir.mkdir(parents=True, exist_ok=True)
    meta = {"originals_only": bool(args.originals_only), "frames": {}, "rows": {},
            "missing_roots": [str(r) for r in roots if not Path(r).is_dir()]}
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
            meta["frames"][_root_key(root, split)] = len(dirs)
            rows += twoway_label_rows(dirs)
        out = args.out_dir / f"labelset_{name}.json"
        out.write_text(json.dumps(rows))
        meta["rows"][name] = len(rows)
        print(f"{name}: {len(rows)} rows -> {out}")
    (args.out_dir / LABELSET_META).write_text(json.dumps(meta, indent=2))   # finalize compares it with the disk


def stage_events(args):
    d = args.out_dir
    d.mkdir(parents=True, exist_ok=True)
    meta = {"schema": EVENTS_SCHEMA, "labelset_dir": str(d), "limit": args.limit or None}   # finalize refuses a limit
    for name in SPLITS:
        recs = json.loads((d / f"labelset_{name}.json").read_text())
        n_labelset = len(recs)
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
            "labelset_rows": n_labelset, "records": len(rows), "described": len(ok),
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


def _jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def check_labelset_roots(args, labelsets):
    """Refuse a labelset that misses frames on disk (finding 2): `rows` ran before a root was complete, or with
    --originals-only. Compares the frames `rows` recorded per root and split (labelset_meta.json) with the disk now:
    each TWOWAY_ROOT's train split and the originals' val split (twoway_r030_aug/val is never listed, ruling R5).
    A root split with no frames on disk counts as a mismatch too (no yaw copies yet = training without them). The
    originals must always match; a yaw-copy root may differ only with --originals-only. Returns
    {"frames": {key: {"labelset", "on_disk"}}, "originals_only", "mismatch": [keys]} for meta_d4.json."""
    path = args.out_dir / LABELSET_META
    if not path.is_file():
        raise SystemExit(f"no {path} (`rows` writes the frames per root and split there) — rerun `rows`, then "
                         "the stages after it")
    lm = json.loads(path.read_text())
    for name, rows in labelsets.items():
        if lm["rows"].get(name) != len(rows):
            raise SystemExit(f"labelset_{name}.json has {len(rows)} rows but {path.name} records "
                             f"{lm['rows'].get(name)}: the labelset changed after `rows` — rerun `rows`, then the "
                             "stages after it")
    frames, hard, soft = {}, [], []
    for i, root in enumerate(TWOWAY_ROOTS):
        for split in ("train", "val") if i == 0 else ("train",):
            key, d = _root_key(root, split), Path(root) / split
            disk = len(sample_dirs_by_id(d)) if d.is_dir() else 0
            frames[key] = {"labelset": lm["frames"].get(key, 0), "on_disk": disk}
            if frames[key]["labelset"] != disk or not disk:
                (hard if i == 0 else soft).append(key)
    table = "; ".join(f"{k}: labelset {v['labelset']}, on disk {v['on_disk']}" for k, v in frames.items())
    if hard:
        raise SystemExit(f"the labelset does not hold every original frame ({', '.join(hard)}) [{table}] — rerun "
                         "`rows`, then events, naming, choose, compose and finalize")
    if soft and not args.originals_only:
        raise SystemExit(f"the labelset does not hold the yaw copies ({', '.join(soft)}) [{table}] — once "
                         "twoway_r030_aug is complete rerun `rows` and the stages after it, or pass --originals-only "
                         "to train without the yaw copies")
    if soft:
        print(f"--originals-only: building without the yaw copies [{table}]")
    elif args.originals_only:
        print(f"--originals-only passed, but the labelset holds every root's frames [{table}]")
    return {"frames": frames, "originals_only": bool(args.originals_only), "mismatch": soft}


def check_events(args, labelsets):
    """Refuse events files that do not cover the labelset (finding 1b): events_meta.json missing, an events run
    with --limit (the smoke run), or one made on a labelset of another size. --allow-partial-events turns the
    refusal into warnings. Returns {"limit", "labelset_rows", "problems"} for meta_d4.json."""
    path = args.out_dir / "events_meta.json"
    em = json.loads(path.read_text()) if path.is_file() else None
    problems = []
    if em is None:
        problems.append(f"no {path}")
    else:
        if em.get("limit"):
            problems.append(f"events ran with --limit {em['limit']} (a smoke run)")
        for name, rows in labelsets.items():
            got = (em.get(name) or {}).get("labelset_rows")
            if got is None:
                problems.append(f"{name}: events_meta.json records no labelset_rows (an events run older than "
                                "this check)")
            elif got != len(rows):
                problems.append(f"{name}: events ran on {got} labelset rows, labelset_{name}.json has {len(rows)}")
    if problems and not args.allow_partial_events:
        raise SystemExit("the events files do not cover the labelset: " + "; ".join(problems)
                         + " — rerun `events` (no --limit), or pass --allow-partial-events")
    for p in problems:
        print(f"WARNING (--allow-partial-events): {p}")
    em = em or {}
    return {"limit": em.get("limit"), "labelset_rows": {n: (em.get(n) or {}).get("labelset_rows") for n in labelsets},
            "problems": problems}


def _twoway_texts(name, labelset, args):
    """{sample_id: (sample_dir, {candidate index: (text, desc_check)})} for one split's frames in labelset order,
    {route id: instruction_source} and the per-route outcome Counter (cut / kept / why there is no text; a labelset
    row with no events row is "no_events_row")."""
    d = args.out_dir
    events = {r["id"]: r for r in _jsonl(d / f"events_{name}.jsonl")}
    objects = {o["object_id"]: o for o in _jsonl(d / f"objects_{name}.jsonl")}
    path = args.labels_dir / DESC_FILE.format(split=name)
    rows = {r["id"]: r for r in _jsonl(path) if not r.get("error")} if path.is_file() else {}
    if not path.is_file():
        print(f"{name}: no compose rows at {path}")
    frames, sources, routes = {}, {}, Counter()
    for lr in labelset:
        hm = lr["habitat_meta"]
        sd, texts = frames.setdefault(hm["pair_id"], (Path(lr["image"][0]).parent, {}))
        text, check, why = d4.twoway_text(events.get(lr["id"]), rows.get(lr["id"]), objects)
        routes[why] += 1
        if text is not None:
            texts[hm["candidate_index"]] = (text, check)
            sources[lr["id"]] = rows[lr["id"]].get("instruction_source")
    return frames, sources, routes


def _twoway_split(name, frames, sources):
    """(all two-way records of one split, their Counter); a described record gets its compose row's source."""
    recs, n = [], Counter()
    for sd, texts in frames.values():
        out, c = d4.twoway_records(sd, texts, split=name)
        for r in out:
            if r["habitat_meta"]["kind"] == "twoway":
                r["habitat_meta"]["instruction_source"] = sources[r["id"]]
        recs += out
        n += c
    if n["eval_yaw_copy"]:
        print(f"{name}: {n['eval_yaw_copy']} yaw-copy frames in the eval labelset left out (eval = originals only)")
    return recs, n


def stage_finalize(args):
    d = args.out_dir
    meta = {"inputs": {"labels_dir": str(args.labels_dir), "d3_dir": str(args.d3_dir), "out_dir": str(d)},
            "twoway": {}, "d3": {}}
    labelsets = {name: json.loads((d / f"labelset_{name}.json").read_text()) for name in SPLITS}
    # the input checks, each before anything is written: labelset vs disk, events vs labelset, compose rows
    meta["labelset"] = check_labelset_roots(args, labelsets)
    meta["events"] = check_events(args, labelsets)
    texts = {}
    for name in SPLITS:
        frames, sources, routes = texts[name] = _twoway_texts(name, labelsets[name], args)
        if routes["no_events_row"] and not args.allow_partial_events:
            raise SystemExit(f"{name}: {routes['no_events_row']} of {len(labelsets[name])} labelset rows have no "
                             "events row (a partial or stale events run) — rerun `events`, or pass "
                             "--allow-partial-events")
        described = sum(routes.values()) - routes["not_described"] - routes["no_events_row"]
        if routes["unlabelled"] > MISSING_MAX * max(1, described) and not args.allow_missing:
            raise SystemExit(f"{name}: {routes['unlabelled']} of {described} described two-way routes have no "
                             f"compose row (> {MISSING_MAX:.0%}) — finish slurm/label_descriptions.sbatch "
                             "(ROUND=d4 NAMER=c1) or pass --allow-missing")
    twoway = {}
    for name in SPLITS:
        frames, sources, routes = texts[name]
        recs, n = twoway[name] = _twoway_split(name, frames, sources)
        pairs = Counter(r["habitat_meta"]["pair_id"] for r in recs if r["habitat_meta"]["kind"] == "twoway")
        meta["twoway"][name] = {
            "frames": len(frames), "routes": dict(routes), "records": dict(n),
            "pairs": sum(v == 2 for v in pairs.values()), "single_described": sum(v == 1 for v in pairs.values()),
            "notext_ties": sum(bool(r["habitat_meta"].get("tie")) for r in recs),
            "sources": dict(Counter(r["habitat_meta"]["source"] for r in recs))}
        print(f"two-way {name}: {json.dumps(meta['twoway'][name])}", flush=True)

    # d3: train in d4 form (stable 50/50 text draw per view); eval in both forms, originals only
    d3_train, reasons, outcome = [], Counter(), Counter()
    for rec in json.loads((args.d3_dir / "train_desc.json").read_text()):
        new, why = d4.d3_record_d4(rec)
        reasons[why] += 1
        if new is not None:
            d3_train.append(new)
            if why == "text":
                outcome["cut" if new["habitat_meta"]["instruction"] != rec["habitat_meta"]["instruction"]
                        else "kept"] += 1
    meta["d3"]["train"] = {"reasons": dict(reasons), "text": dict(outcome)}
    d3_text, d3_notext, ev_n = [], [], Counter()
    for rec in json.loads((args.d3_dir / "eval_desc_entry.json").read_text()):
        if d4.is_yaw_copy(rec):
            ev_n["yaw_copy"] += 1
            continue
        text_rec, notext_rec = d4.d3_eval_forms(rec)
        if notext_rec is None:
            ev_n["opposite"] += 1
            continue
        d3_notext.append(notext_rec)
        ev_n["notext"] += 1
        if text_rec is None:
            ev_n["emptied"] += 1
        else:
            d3_text.append(text_rec)
            ev_n["text"] += 1
    meta["d3"]["eval"] = dict(ev_n)
    print(f"d3: {json.dumps(meta['d3'])}", flush=True)

    tw_eval = twoway["eval"][0]
    paired = {p for p, v in Counter(r["habitat_meta"]["pair_id"] for r in tw_eval
                                    if r["habitat_meta"]["kind"] == "twoway").items() if v == 2}
    files = {"eval_d4_pairs": [r for r in tw_eval if r["habitat_meta"].get("pair_id") in paired],
             "eval_d4_notext_twoway": [r for r in tw_eval if r["habitat_meta"]["kind"] == "twoway_notext"],
             "eval_d4_d3_text": d3_text, "eval_d4_d3_notext": d3_notext}
    train = d3_train + twoway["train"][0]

    # the anti-goal checks: each raises before anything is written
    d4.assert_no_conflicts(train)
    for recs in files.values():
        d4.assert_no_conflicts(recs)
    d4.assert_pairs(twoway["train"][0])
    d4.assert_pairs(files["eval_d4_pairs"])
    for recs in files.values():
        assert_scene_disjoint(train, recs)
    yaw = [r["id"] for recs in files.values() for r in recs if d4.is_yaw_copy(r)]
    if yaw:
        raise ValueError(f"{len(yaw)} eval records come from yaw copies, e.g. {yaw[:3]}")
    meta["checks"] = {"no_conflicts": True, "pairs_differ_only_in_text": True, "scene_disjoint": True,
                      "eval_originals_only": True}

    random.Random(V2_SEED).shuffle(train)
    d.mkdir(parents=True, exist_ok=True)
    (d / "train_d4.json").write_text(json.dumps(train, indent=1))
    for stem, recs in files.items():
        (d / f"{stem}.json").write_text(json.dumps(recs, indent=1))
    meta["files"] = {"train_d4": len(train), **{stem: len(recs) for stem, recs in files.items()}}
    (d / "meta_d4.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"files": meta["files"], "checks": meta["checks"]}, indent=2))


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
    f = sub.add_parser("finalize", help="d4 train + eval files from the compose rows and the d3 records")
    f.add_argument("--out-dir", type=Path, default=OUT, help="labelset/events/objects in, the d4 files out")
    f.add_argument("--labels-dir", type=Path, default=LABELS, help=f"compose rows ({DESC_FILE})")
    f.add_argument("--d3-dir", type=Path, default=D3_DIR, help="train_desc.json + eval_desc_entry.json (d3)")
    f.add_argument("--allow-missing", action="store_true",
                   help="go on when > 1%% of the described routes have no compose row")
    f.add_argument("--allow-partial-events", action="store_true",
                   help="go on when the events files do not cover the labelset (an events --limit run, a labelset "
                        "rebuilt after events, labelset rows with no events row); those routes get no text")
    f.add_argument("--originals-only", action="store_true",
                   help="go on when the labelset lacks the yaw copies on disk (or none exist yet): train without them")
    f.set_defaults(fn=stage_finalize)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
