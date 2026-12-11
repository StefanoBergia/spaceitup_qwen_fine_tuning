"""Build a human audit page for v2 instruction labels, or for their grounded-landmark targets.

Draws N kept instructed records from train_general.json (fixed seed, stratified between
single-route "instructed" records and the "opposite" side of two-route pairs), renders
each frame with the labelled route in magenta (alternative in grey, as Cosmos saw it), and
writes a self-contained HTML page where each label is marked OK / wrong landmark / wrong
side / unsure. Marks are stored in the published artifact's db (collection "marks", doc
id = record id), so they can be read back with the Artifact tool's read_db.

--mode geometry (2026-09-28): the page shows each labelset record's route, its straight
entry->goal line and the target rover_vlm.landmarks chose (cyan outline), and asks whether
that target is right. 30 pair records + 70 single-route records from labelset_train.json.

--labels (i4 gate, 2026-09-28): labels mode reads label rows instead of train_general.json —
the passed rows' instructions on their labelset_eval records, target outline drawn.

--mode semantic: no page; for passed i4 rows in scenes with HM3D semantics
(outputs/landmark_semantics/, from scripts/render_semantic_frames.py) compare the name with
the HM3D category under the target; writes outputs/landmark_name_check.json and
outputs/landmark_name_mismatches.jsonl.

--mode events (d1 geometry gate, 2026-09-30): 100 routes from events_train.jsonl (30 from
pairs), each drawn with its route, the straight line, numbered event outlines (orange) and the
stop object (green), plus the template sentence with "object N" for names. Question: is the
description TRUE of this route, and does it name what a person would? Gate >= 90% true.

    uv run scripts/audit_instruction_labels.py --mode events \
        --events data/prepared_habitat_instr_v2/events_train.jsonl \
        --objects data/prepared_habitat_instr_v2/objects_train.jsonl     # -> outputs/instr_events_audit.html

--mode d1 (label gate): 100 passed descriptions from desc_*_d1.jsonl drawn with their numbered
objects. Gate >= 90% correct.
    uv run scripts/audit_instruction_labels.py --mode d1 \
        --events data/prepared_habitat_instr_v2/events_eval.jsonl \
        --objects data/prepared_habitat_instr_v2/objects_eval.jsonl \
        --desc outputs/instr_labels_v3/desc_gate_d1.jsonl

--mode endings (G1e, d2 Addendum T2, 2026-10-14): 30 routes that end out of sight with their REWRITTEN text ("…, then
carry on behind it"), 15 hidden-turn endings, 10 re-anchored and 5 unchanged visible stops, 10 no_behind_anchor
drops; the route solid where visible, dashed where out of sight, a red ring where it goes out of sight. Gate >= 90% true.
    uv run scripts/audit_instruction_labels.py --mode endings --events data/prepared_habitat_instr_v4/events_train.jsonl \
        --objects data/prepared_habitat_instr_v4/objects_train.jsonl \
        --desc outputs/instr_labels_v3/desc_train_mix_d2.jsonl --out outputs/endings_audit.html
--mode d1 --round d2 (G3, the label audit before the full job): ~40% rewritten d1 texts and the rest composed with the
current prompt (half with a turn); pass the gate file AND the seeded eval desc file:
    --desc outputs/instr_labels_v3/desc_gate_mix_d2.jsonl outputs/instr_labels_v3/desc_eval_mix_d2.jsonl

--mode steer (steering Gate 1, 2026-10-08): stop pairs from steer/events_steer_eval.jsonl; both cuts of the
route on the frame (magenta = first text, cyan = second), the stop objects outlined yellow, both template
texts. Is each text true of its own route (steps and stop), and are the two stops clearly apart?
Gate >= 90% of pairs true.
    uv run scripts/audit_instruction_labels.py --mode steer --n 50     # -> outputs/steer_audit.html

--mode d4 (the d4 compose gate, 2026-11-25): (a) 40 two-way frames whose two routes both passed, the two routes as tiles
side by side with the FINAL text under each (rover_vlm.d4.twoway_final_text, as finalize: the cut plus the R2 re-check;
a text finalize drops shows as dropped), marks OK / wrong side / wrong name / unsure per route,
gate >= 90% OK; (b) 30 d3 texts that end in an in-view stop, shown before -> after the cut, marks reads fine / broken,
gate >= 95% reads fine. Same marks collection and doc ids as --mode d1.
    uv run scripts/audit_instruction_labels.py --mode d4 \
        --events data/prepared_habitat_d4/events_eval.jsonl --objects data/prepared_habitat_d4/objects_eval.jsonl \
        --desc outputs/instr_labels_d4/desc_gate_c1_d4.jsonl --out outputs/d4_label_audit.html
    (--d3-texts data/prepared_habitat_instr_v5/eval_desc_entry.json, --n-frames 40, --n-texts 30, --seed 0)

Route checker manifests (spec docs/superpowers/specs/2026-11-16-route-checker-design.md), no page:
--mode check-calibration: the saved audit pages + the user's marks -> manifest.jsonl + the pages' own JPEGs (what the
user judged); --mode check-manifest: every passed d3 text of a split, its image drawn like the d3 label audit.
    uv run scripts/audit_instruction_labels.py --mode check-calibration --out outputs/route_check/calibration \
        --pages d3_g3=outputs/instr_d3_audit.html=outputs/audit_marks/d3_g3 ...
    uv run scripts/audit_instruction_labels.py --mode check-manifest --out outputs/route_check/train \
        --events data/prepared_habitat_instr_v5/events_train.jsonl \
        --objects data/prepared_habitat_instr_v5/objects_train.jsonl --desc outputs/instr_labels_v3/desc_train_mix_d3.jsonl

Run (CPU, login node is fine):
    uv run scripts/audit_instruction_labels.py            # -> outputs/instr_label_audit.html
    uv run scripts/audit_instruction_labels.py --n 150 --seed 1
    uv run scripts/audit_instruction_labels.py --mode geometry \
        --landmarks data/prepared_habitat_instr_v2/landmarks_train.jsonl   # -> outputs/instr_geometry_audit.html
    uv run scripts/audit_instruction_labels.py --labels outputs/instr_labels_v2/gate_i4.jsonl \
        --landmarks data/prepared_habitat_instr_v2/landmarks_eval.jsonl --out outputs/instr_i4_audit.html
    uv run scripts/audit_instruction_labels.py --mode semantic --labels outputs/instr_labels_v2/gate_i4.jsonl \
        --landmarks data/prepared_habitat_instr_v2/landmarks_eval.jsonl
"""

import argparse
import base64
import io
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

import numpy as np

from rover_vlm import d4
from rover_vlm.descriptions import PROMPT_VERSION, naming_image, summarize_d1, template_description
from rover_vlm.habitat_choice import _draw_badge, _font
from rover_vlm.habitat_data import build_record
from rover_vlm.instructions import _answer_path, render_generation_jpeg, with_instruction
from rover_vlm.landmarks import Camera
from rover_vlm.landmark_check import OPENING_WORDS, beside_categories, name_matches, target_categories
from rover_vlm.overlay import draw_polyline
from rover_vlm.route_events import check_events_schema, stop_kind

REPO_ROOT = Path(__file__).resolve().parent.parent
V2 = REPO_ROOT / "data" / "prepared_habitat_instr_v2"
DATA = V2 / "train_general.json"
OUT = REPO_ROOT / "outputs" / "instr_label_audit.html"
TEMPLATE = Path(__file__).with_name("audit_instruction_labels.html")
V3 = REPO_ROOT / "data" / "prepared_habitat_instr_v3"
STEER_A, STEER_B, ANCHOR_COLOR = (255, 0, 200), (0, 200, 255), (255, 230, 0)
IMG_PX = 640
TARGET_OUTLINE = (0, 230, 255)
VERDICTS = {
    "steer": [
        {"v": "ok", "label": "True pair", "help": "Both texts are true of their own route, and the two stops are clearly apart"},
        {"v": "stop", "label": "Wrong stop", "help": "A stop phrase does not match where its route ends"},
        {"v": "event", "label": "Wrong step", "help": "A step (pass / between / through / keep on your side) is not true of its route"},
        {"v": "object", "label": "Wrong object", "help": "A name does not fit the thing it refers to"},
        {"v": "same", "label": "Not visibly different", "help": "The two stops are too close to tell apart in the image"},
        {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous from this frame"},
    ],
    "labels": [
        {"v": "ok", "label": "Correct", "help": "Landmark is there and the route goes that side of it"},
        {"v": "landmark", "label": "Wrong landmark", "help": "Object not in the frame, misnamed, or not what the route bends around"},
        {"v": "side", "label": "Wrong side", "help": "Route goes the other way round the named object"},
        {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous to judge from this frame"},
    ],
    # round 3 (2026-09-28): the question is whether the instruction would be TRUE, not whether
    # the outline is the one object a person would pick — several are often defensible
    "geometry": [
        {"v": "ok", "label": "True instruction", "help": "\"Go <side> around the outlined object\" is correct for this route"},
        {"v": "wrong", "label": "False instruction", "help": "Wrong object (not something the route goes around) or wrong side"},
        {"v": "none_ok", "label": "No target, correctly", "help": "Nothing nameable; dropping this record is right"},
        {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous from this frame"},
    ],
    "events": [
        {"v": "ok", "label": "True", "help": "Every step and the stop are true, and it names what you would"},
        {"v": "object", "label": "Wrong object", "help": "A step names something the route does not pass that way"},
        {"v": "missing", "label": "Misses an obstacle", "help": "An obvious obstacle the route goes around is left out"},
        {"v": "stop", "label": "Wrong stop", "help": "The stop phrase does not match where the route ends"},
        {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous from this frame"},
    ],
    "d1": [
        {"v": "ok", "label": "Correct", "help": "Names, sides and the stop are all right, and it reads naturally"},
        {"v": "name", "label": "Wrong name", "help": "An object is misnamed or is not the numbered thing"},
        {"v": "side", "label": "Wrong side", "help": "A side word does not match how the route passes"},
        {"v": "stop", "label": "Wrong stop", "help": "The stop phrase is wrong"},
        {"v": "unnatural", "label": "Unnatural", "help": "True, but nobody would say it like that"},
        {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous from this frame"},
    ],
}


VERDICTS["turns"] = [
    {"v": "ok", "label": "True", "help": "Every step (the turn included) and the stop are true; for a dropped route, dropping it is right"},
    {"v": "turn", "label": "Wrong turn", "help": "There is no such turn, or it goes the other way"},
    {"v": "anchor", "label": "Wrong turn object", "help": "'behind / round' the outlined object is not true"},
    {"v": "step", "label": "Other step wrong", "help": "A pass / wall / between / through step is wrong"},
    {"v": "stop", "label": "Wrong stop", "help": "Only the stop is wrong (d1's stop rules; not counted in the turn gate)"},
    {"v": "keep", "label": "Should not be dropped", "help": "A spur or bent drop of a route that is fine"},
    {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous from this frame"},
]
TURN_MARK = (255, 60, 60)
VERDICTS["endings"] = [
    {"v": "ok", "label": "True", "help": "Every step and the ending are true; for a dropped route, dropping it is right"},
    {"v": "object", "label": "Wrong object", "help": "The route does not go out of sight behind the green object (or does not stop by it)"},
    {"v": "stop", "label": "Should stop in view", "help": "The end is in view: the text should say where it stops"},
    {"v": "wording", "label": "Wording broken", "help": "The sentence is ungrammatical, or its ending does not fit the rest"},
    {"v": "keep", "label": "Should not be dropped", "help": "A dropped route that could be described"},
    {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous from this frame"},
]
VERDICTS["stops"] = [
    {"v": "ok", "label": "True", "help": "The stop says where the route ends (and every step is true); for a dropped route, dropping it is right"},
    {"v": "relation", "label": "Wrong relation", "help": "The route ends by the green object, but not behind / in front of / next to it as the text says"},
    {"v": "place", "label": "Wrong place", "help": "The end is not in the doorway / corner / at the end of the hallway / in the hallway / by the wall / in the middle of the room as said"},
    {"v": "object", "label": "Wrong object", "help": "The green object is not what the end is by, or its outline is wrong"},
    {"v": "keep", "label": "Should not be dropped", "help": "A dropped route whose end could be described"},
    {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous from this frame"},
]
VERDICTS["d2"] = [dict(v, label="Wrong ending", help="The stop, 'behind X' or final turn is wrong") if v["v"] == "stop"
                  else v for v in VERDICTS["d1"]]
HIDE_MARK = (255, 60, 60)
ROUTE_COLOR = (255, 0, 200)


def draw_route(img, path, colour=ROUTE_COLOR, dash=12):
    """An answer path: solid where both ends of a segment are in view, dashed where it is out of sight."""
    W, H = img.size
    draw = ImageDraw.Draw(img)
    for a, b in zip(path[:-1], path[1:]):
        p, q = (a[0] * W, a[1] * H), (b[0] * W, b[1] * H)
        if a[2] and b[2]:
            draw.line([p, q], fill=colour, width=6)
            continue
        n = max(1, int(((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2) ** 0.5 // dash))
        for i in range(0, n, 2):
            draw.line([(p[0] + (q[0] - p[0]) * t / n, p[1] + (q[1] - p[1]) * t / n) for t in (i, min(i + 1, n))],
                      fill=colour, width=4)


def first_hidden_point(path):
    """The first waypoint of the path's final hidden run (where it goes out of sight), or None when it ends in view."""
    if not path or path[-1][2]:
        return None
    k = len(path) - 1
    while k > 0 and not path[k - 1][2]:
        k -= 1
    return path[k]


def _ring(img, p, colour=HIDE_MARK):
    if p is not None:
        x, y = p[0] * img.size[0], p[1] * img.size[1]
        ImageDraw.Draw(img).ellipse([x - 10, y - 10, x + 10, y + 10], outline=colour, width=4)


def sample_endings(rows, desc_by_id, seed, n_behind=30, n_turn=15, n_reanchored=10, n_visible=5, n_drop=10):
    """G1e (Addendum T2): behind endings whose route has a rewritten text, hidden-turn endings, re-anchored visible
    stops, unchanged visible stops with their reused text, and no_behind_anchor drops. Shuffled."""
    rng = random.Random(seed)
    ok = [r for r in rows if r["reason"] is None]
    pools = [("behind", [r for r in ok if r["stop"]["type"] == "behind"
                         and (desc_by_id.get(r["id"]) or {}).get("rewritten_from")], n_behind),
             ("turn_end", [r for r in ok if r["stop"]["type"] == "turn"], n_turn),
             ("reanchored", [r for r in ok if r["stop"].get("reanchored")], n_reanchored),
             ("visible", [r for r in ok if r["stop"]["type"] not in ("behind", "turn") and not r["stop"].get("reanchored")
                          and (desc_by_id.get(r["id"]) or {}).get("reused_from")], n_visible),
             ("drop", [r for r in rows if r["reason"] == "no_behind_anchor"], n_drop)]
    picked = [(g, r) for g, pool, n in pools for r in rng.sample(pool, min(n, len(pool)))]
    rng.shuffle(picked)
    return picked, {g: len(pool) for g, pool, _ in pools}


def endings_item(rec, row, objects, group, text=None):
    """One G1e item: the frame, the route (dashed out of sight, red ring where it goes out of sight), numbered
    objects (green = the ending's object) and the text; a drop shows the route alone."""
    path = _answer_path(rec)
    img = Image.open(rec["image"][0]).convert("RGB").resize((IMG_PX, IMG_PX), Image.LANCZOS)
    draw_route(img, path)
    if group == "drop":
        instruction = "DROPPED: nothing nameable hides the end of this route. Is dropping it right?"
    else:
        draw_numbered(img, objects, placeholder_names(row), stop_id=row["stop"]["object"])
        instruction = text or template_text(row, objects)
    _ring(img, first_hidden_point(path))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    m = rec["habitat_meta"]
    return {"id": rec["id"], "instruction": instruction, "side": m.get("side"), "kind": m.get("kind"),
            "has_alt": False, "scene": m.get("scene_id"), "target": "object", "reason": row.get("reason"),
            "group": group, "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}


STOP_KIND_LABELS = {"object:behind": "stops behind an object", "object:in front of": "stops in front of an object",
                    "object:next to": "stops next to an object", "place:doorway": "place: in a doorway",
                    "place:corner": "place: in a corner", "place:hallway_end": "place: at the end of the hallway",
                    "place:hallway": "place: in the hallway", "place:wall": "place: by the wall",
                    "place:room_middle": "place: in the middle of the room",
                    "wall:in front of": "in front of a wall (no place fitted)",
                    "drop": "dropped: no place fits"}


def sample_stops(rows, seed, n=100, min_per_kind=10, n_drop=10):
    """G1 of d3 (spec 2026-11-10): routes with a d3 stop in view, at least min_per_kind of every stop kind that has
    them, the rest at random up to n, plus n_drop routes dropped as "no_stop_place". Shuffled, seeded.
    Returns ([(kind or "drop", row)], {kind: population})."""
    rng = random.Random(seed)
    ok = [r for r in rows if r["reason"] is None and stop_kind(r["stop"])]
    pools = {}
    for r in ok:
        pools.setdefault(stop_kind(r["stop"]), []).append(r)
    picked = [r for k in sorted(pools) for r in rng.sample(pools[k], min(min_per_kind, len(pools[k])))]
    taken = {r["id"] for r in picked}
    rest = [r for r in ok if r["id"] not in taken]
    picked += rng.sample(rest, max(0, min(n - len(picked), len(rest))))
    drops = [r for r in rows if r["reason"] == "no_stop_place"]
    out = [(stop_kind(r["stop"]), r) for r in picked] + [("drop", r) for r in rng.sample(drops, min(n_drop, len(drops)))]
    rng.shuffle(out)
    return out, {**{k: len(v) for k, v in sorted(pools.items())}, "drop": len(drops)}


def stops_item(rec, row, objects, kind):
    """One G1 item of d3: the route, the stop object outlined green (object stops) or the end ringed (place stops),
    the template text and, in the caption, the stop kind and the geometry the rule measured; a drop shows the route
    alone and asks whether dropping it is right."""
    path = _answer_path(rec)
    img = Image.open(rec["image"][0]).convert("RGB").resize((IMG_PX, IMG_PX), Image.LANCZOS)
    draw_route(img, path)
    caption = STOP_KIND_LABELS.get(kind, kind)
    if kind == "drop":
        instruction = "DROPPED: no place fits the end of this route. Is dropping it right?"
    else:
        draw_numbered(img, objects, placeholder_names(row), stop_id=row["stop"]["object"])
        instruction = template_text(row, objects)
        if row["stop"]["type"] == "place":
            _ring(img, path[-1])
        measures = row["stop"].get("measures") or {}
        if measures:
            caption += " (" + ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in measures.items()) + ")"
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    m = rec["habitat_meta"]
    return {"id": rec["id"], "instruction": instruction, "side": m.get("side"), "kind": m.get("kind"),
            "has_alt": False, "scene": m.get("scene_id"), "target": "object", "reason": row.get("reason"),
            "group": kind, "caption": caption,
            "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}


STOPS_GATE = 0.9


def score_stops(items, marks):
    """Per stop kind and overall: marked items that are not "can't tell" (n), how many are "True" (ok), the rate;
    the G1 gate is the overall rate >= STOPS_GATE."""
    acc = {}
    for it in items:
        v = (marks.get(it["id"]) or {}).get("verdict")
        if not v or v == "unsure":
            continue
        a = acc.setdefault(it["group"], [0, 0])
        a[0] += 1
        a[1] += v == "ok"
    kinds = {k: {"n": n, "ok": ok, "rate": round(ok / n, 4)} for k, (n, ok) in sorted(acc.items())}
    n, ok = sum(v["n"] for v in kinds.values()), sum(v["ok"] for v in kinds.values())
    rate = round(ok / n, 4) if n else 0.0
    return {"kinds": kinds, "all": {"n": n, "ok": ok, "rate": rate}, "gate": "PASS" if n and rate >= STOPS_GATE else "FAIL"}


def _turn(row):
    return next(e for e in row["events"] if e["type"] == "turn")


def sample_turns(rows_d2, rows_d1, seed, n_visible=20, n_hidden=30, n_bent=20, n_spur=30):
    """G1 (spec "Success criteria"): ~20 visible + ~30 hidden turn routes (hidden fills what visible lacks),
    20 routes d1 dropped as no_events_bent that d2 describes, 30 routes d2 drops as spur. Shuffled."""
    rng = random.Random(seed)
    d1 = {r["id"]: r for r in rows_d1}
    turns = [r for r in rows_d2 if r["reason"] is None and any(e["type"] == "turn" for e in r["events"])]
    hidden = [r for r in turns if _turn(r)["relation"] == "behind"]
    visible = [r for r in turns if _turn(r)["relation"] != "behind"]
    bent = [r for r in rows_d2 if r["reason"] is None and (d1.get(r["id"]) or {}).get("reason") == "no_events_bent"]
    spur = [r for r in rows_d2 if r["reason"] == "spur"]
    k_vis = min(n_visible, len(visible))
    k_hid = min(n_hidden + n_visible - k_vis, len(hidden))
    picked = ([("turn_visible", r) for r in rng.sample(visible, k_vis)]
              + [("turn_hidden", r) for r in rng.sample(hidden, k_hid)]
              + [("bent", r) for r in rng.sample(bent, min(n_bent, len(bent)))]
              + [("spur", r) for r in rng.sample(spur, min(n_spur, len(spur)))])
    rng.shuffle(picked)
    return picked, {"turn_visible": len(visible), "turn_hidden": len(hidden), "rescued_bent": len(bent), "spur": len(spur)}


def sample(records, n, opposite_share, seed):
    by_kind = {"instructed": [], "opposite": []}
    for r in records:
        kind = r["habitat_meta"].get("kind")
        if kind in by_kind and r["habitat_meta"].get("instruction"):
            by_kind[kind].append(r)
    rng = random.Random(seed)
    n_opp = round(n * opposite_share)
    picked = rng.sample(by_kind["opposite"], n_opp) + rng.sample(by_kind["instructed"], n - n_opp)
    rng.shuffle(picked)
    pop = {k: len(v) for k, v in by_kind.items()}
    return picked, pop


def draw_reference_line(img, path, dash=12):
    """Dashed straight line entry -> goal: the side label says which way the route bows from it."""
    (x0, y0, _), (x1, y1, _) = path[0], path[-1]
    W, H = img.size
    a, b = (x0 * W, y0 * H), (x1 * W, y1 * H)
    n = max(1, int(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 // dash))
    draw = ImageDraw.Draw(img)
    for i in range(0, n, 2):
        p = [(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in (i, min(i + 1, n))]
        draw.line(p, fill=(0, 0, 0), width=5)
        draw.line(p, fill=(255, 255, 255), width=3)
    for (x, y) in (a, b):
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 255, 255), outline=(0, 0, 0), width=2)


def sample_geometry(records, landmarks, n_pair, n_single, seed):
    """Labelset records that have a landmark row: n_pair from pairs (both kinds), n_single others."""
    have = [r for r in records if r["id"] in landmarks]
    pairs = [r for r in have if r["habitat_meta"].get("pair_id")]
    single = [r for r in have if not r["habitat_meta"].get("pair_id")]
    rng = random.Random(seed)
    picked = rng.sample(pairs, min(n_pair, len(pairs))) + rng.sample(single, min(max(0, n_single), len(single)))
    rng.shuffle(picked)
    return picked, {"pair": len(pairs), "single": len(single)}


def item(rec, landmark=None):
    m = rec["habitat_meta"]
    img = Image.open(io.BytesIO(render_generation_jpeg(rec))).resize((IMG_PX, IMG_PX), Image.LANCZOS)
    draw_reference_line(img, _answer_path(rec))
    if landmark and landmark.get("polygon"):
        ImageDraw.Draw(img).polygon([(u * IMG_PX, v * IMG_PX) for u, v in landmark["polygon"]],
                                    outline=TARGET_OUTLINE, width=4)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    out = {"id": rec["id"], "instruction": m.get("instruction"), "side": m["side"], "kind": m["kind"],
           "has_alt": bool(m.get("alt_path")), "scene": m["scene_id"],
           "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}
    if landmark:
        out.update(target=landmark["target"], reason=landmark["reason"])
    return out


def label_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sample_labelled(records, rows, n, seed):
    """A uniform random sample of the passed i4 rows, as records carrying their instruction.

    (Pairs used to come first so both sides showed; after the route_bends_both_ways drop
    almost no pair keeps both sides, and over-sampling them would skew a spot check.)
    """
    by_id = {r["id"]: r for r in records}
    ok = [r for r in rows if r.get("passed") and r["id"] in by_id]
    rng = random.Random(seed)
    picked = [with_instruction(by_id[r["id"]], r["instruction"], r.get("instruction_source") or "cosmos")
              for r in rng.sample(ok, min(n, len(ok)))]
    n_pair = sum(1 for r in ok if by_id[r["id"]]["habitat_meta"].get("pair_id"))
    return picked, {"passed_pair": n_pair, "passed_single": len(ok) - n_pair, "rows": len(rows)}


def semantic_report(rows, landmarks, sem_dir):
    """Agreement between i4 names and HM3D categories, by target type and pair/single."""
    table, mismatches, no_frame = {}, [], 0
    for r in rows:
        lm = landmarks.get(r["id"])
        if not (r.get("passed") and lm and r.get("reply")):
            continue
        f = sem_dir / f"{Path(lm['sample_dir']).name}.npz"
        if not f.exists():
            no_frame += 1
            continue
        z = np.load(f)
        ids, cats = z["ids"], str(z["categories"])
        if not json.loads(cats):     # scene replayed without HM3D labels (some val scenes)
            no_frame += 1
            continue
        name, beside = r["reply"]["name"], r["reply"].get("beside")
        key = f"{lm['target']}/{'pair' if r.get('pair_id') else 'single'}"
        if lm["target"] == "object":
            # any sizeable object in the outline counts: composite objects (a table ringed by
            # chairs, an island with a dishwasher) are rarely the majority-pixel category
            found = target_categories(ids, cats, lm["polygon"], name=name)
            ok, ref = any(name_matches(name, c) for c in found), sorted(found) or None
        else:
            near = sorted(beside_categories(ids, cats, lm["bbox"]))
            ok = any(w in OPENING_WORDS for w in name.split()) and (
                not beside or any(name_matches(beside, c) for c in near))
            ref = near
        cell = table.setdefault(key, {"n": 0, "agree": 0})
        cell["n"] += 1
        cell["agree"] += int(ok)
        if not ok:
            mismatches.append({"id": r["id"], "target": lm["target"], "name": name, "beside": beside,
                               "hm3d": ref, "instruction": r.get("instruction")})
    for cell in table.values():
        cell["rate"] = round(cell["agree"] / cell["n"], 3)
    return {"cells": table, "no_semantic_frame": no_frame}, mismatches


def load_landmarks_rows(paths):
    rows = {}
    for p in paths or []:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


EVENT_COLOR, STOP_COLOR = (255, 170, 0), (60, 220, 60)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sample_events(rows, n_pair, n_single, seed):
    ok = [r for r in rows if r["reason"] is None]
    pairs = [r for r in ok if r["pair_id"]]
    single = [r for r in ok if not r["pair_id"]]
    rng = random.Random(seed)
    picked = rng.sample(pairs, min(n_pair, len(pairs))) + rng.sample(single, min(max(0, n_single), len(single)))
    rng.shuffle(picked)
    return picked, {"described_pair": len(pairs), "described_single": len(single), "rows": len(rows)}


def placeholder_names(row):
    """{object_id: "object N"} in drawing order (events, then the stop object)."""
    ids = [o for e in row["events"] for o in e["objects"]] + ([row["stop"]["object"]] if row["stop"]["object"] else [])
    return {oid: f"object {i + 1}" for i, oid in enumerate(dict.fromkeys(ids))}


def row_kinds(row, objects):
    """{object_id: kind_hint} for the ids this row uses (the template marks walls with it)."""
    return {o: objects[o]["kind_hint"] for o in placeholder_names(row)}


def template_text(row, objects):
    """The template sentence with "object N" names and the row's kinds."""
    return template_description(row["events"], row["stop"], placeholder_names(row), kinds=row_kinds(row, objects))


def draw_numbered(img, objects, names, stop_id=None):
    """Outline each named object with its number; the stop object in green, events orange."""
    draw = ImageDraw.Draw(img)
    font = _font(max(16, IMG_PX // 30))
    for oid, label in names.items():
        colour = STOP_COLOR if oid == stop_id else EVENT_COLOR
        pts = [(u * IMG_PX, v * IMG_PX) for u, v in objects[oid]["polygon"]]
        if len(pts) >= 3:
            draw.polygon(pts, outline=colour, width=4)
            cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            _draw_badge(draw, (cx, cy), label.split()[-1], colour, font, 14)


def events_item(rec, row, objects, text=None, dashed=False):
    names = placeholder_names(row)
    if dashed:   # d2 label audit: the route solid in view, dashed out of sight, a ring where it goes out of sight
        img = Image.open(rec["image"][0]).convert("RGB").resize((IMG_PX, IMG_PX), Image.LANCZOS)
        draw_route(img, _answer_path(rec))
    else:
        img = Image.open(io.BytesIO(render_generation_jpeg(rec))).resize((IMG_PX, IMG_PX), Image.LANCZOS)
        draw_reference_line(img, _answer_path(rec))
    draw_numbered(img, objects, names, stop_id=row["stop"]["object"])
    if dashed:
        _ring(img, first_hidden_point(_answer_path(rec)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    m = rec["habitat_meta"]
    return {"id": rec["id"], "instruction": text or template_text(row, objects),
            "side": m["side"], "kind": m["kind"], "has_alt": bool(m.get("alt_path")), "scene": m["scene_id"],
            "target": "object", "reason": None,
            "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}


def turns_item(rec, row, objects, group):
    """One G1 item: the GT route, numbered objects and the turn point; a spur drop shows the route alone."""
    if group == "spur":
        img = Image.open(io.BytesIO(render_generation_jpeg(rec))).resize((IMG_PX, IMG_PX), Image.LANCZOS)
        draw_reference_line(img, _answer_path(rec))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=80)
        m = rec["habitat_meta"]
        return {"id": rec["id"], "instruction": "DROPPED as an out-and-back spur. Is dropping this route right?",
                "side": m["side"], "kind": m["kind"], "has_alt": False, "scene": m["scene_id"], "target": "spur",
                "reason": "spur", "group": group,
                "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}
    item = events_item(rec, row, objects)
    t = next((e for e in row["events"] if e["type"] == "turn"), None)
    if t is not None:
        img = Image.open(io.BytesIO(base64.b64decode(item["img"].split(",", 1)[1])))
        uv, fwd = Camera(row["pose_xz"], row["heading_xz"]).uv(np.array([t["turn_xz"]], float))
        if fwd[0] > 0:
            x, y = float(uv[0, 0]) * IMG_PX, float(uv[0, 1]) * IMG_PX
            ImageDraw.Draw(img).ellipse([x - 10, y - 10, x + 10, y + 10], outline=TURN_MARK, width=4)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=80)
        item["img"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    item["group"] = group
    return item


def select_d2_rows(ok, events_by_id, n, seed, rewritten_share=0.4):
    """G3, the label audit before the full job (d2 T2): passed d2 rows, ~rewritten_share of them d1 texts with a
    rewritten ending and the rest composed with the current prompt, half of those with a turn (turn rows fill what
    the no-turn pool cannot); reused d1 rows and rows of older prompts are left out."""
    rng = random.Random(seed)
    rows = [r for r in ok if r["id"] in events_by_id]
    rewritten = [r for r in rows if r.get("rewritten_from")]
    new = [r for r in rows if r.get("prompt_version") == PROMPT_VERSION and not r.get("rewritten_from")
           and not r.get("reused_from")]
    k_rw = min(len(rewritten), round(n * rewritten_share) if new else n)
    m = n - k_rw
    has = [r for r in new if any(e["type"] == "turn" for e in events_by_id[r["id"]]["events"])]
    has_ids = {r["id"] for r in has}
    no = [r for r in new if r["id"] not in has_ids]
    k = min(len(has), max(m // 2, m - len(no)))
    picked = rng.sample(rewritten, k_rw) + rng.sample(has, k) + rng.sample(no, min(m - k, len(no)))
    rng.shuffle(picked)
    return picked


def select_d3_rows(ok, events_by_id, n, seed, rewritten_share=0.4):
    """G3 of d3: passed d3 rows, ~rewritten_share of them d2 texts whose stop clause was rewritten (rewritten_from
    "d2"; reused rows are left out even when they carry an older rewritten_from "d1") and the rest composed with the
    current prompt, split evenly between object and place stops where both pools allow."""
    rng = random.Random(seed)
    rows = [r for r in ok if r["id"] in events_by_id and not r.get("reused_from")]
    rewritten = [r for r in rows if r.get("rewritten_from") == "d2"]
    new = [r for r in rows if r.get("prompt_version") == PROMPT_VERSION and not r.get("rewritten_from")]
    k_rw = min(len(rewritten), round(n * rewritten_share) if new else n)
    m = n - k_rw
    obj = [r for r in new if (stop_kind(events_by_id[r["id"]]["stop"]) or "").startswith("object:")]
    obj_ids = {r["id"] for r in obj}
    rest = [r for r in new if r["id"] not in obj_ids]
    k = min(len(obj), max(m // 2, m - len(rest)))
    picked = rng.sample(rewritten, k_rw) + rng.sample(obj, k) + rng.sample(rest, min(m - k, len(rest)))
    rng.shuffle(picked)
    return picked


def read_ids(path):
    """Route ids from a text file, one per line; blank lines and surrounding whitespace ignored."""
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def select_d1_rows(ok, ids, n, seed):
    """The passed d1 rows to audit: exactly `ids` in order (n ignored) if given, else a random n.
    Returns (rows, number of ids that are not among the passed rows)."""
    if ids is None:
        return random.Random(seed).sample(ok, min(n, len(ok))), 0
    by_id = {r["id"]: r for r in ok}
    rows = [by_id[i] for i in ids if i in by_id]
    return rows, len(ids) - len(rows)


def sample_steer(rows, n, seed, n_turn=0):
    """Up to n pairs (both rows, id order), shuffled; and the number of pairs available.
    n_turn of them come from the turn slice first, the rest from the other pairs."""
    by = {}
    for r in rows:
        by.setdefault(r["pair_id"], []).append(r)
    pairs = sorted((sorted(v, key=lambda r: r["id"]) for v in by.values() if len(v) == 2), key=lambda p: p[0]["pair_id"])
    rng = random.Random(seed)
    turn = [p for p in pairs if p[0].get("slice") == "turn"]
    other = [p for p in pairs if p[0].get("slice") != "turn"]
    first = rng.sample(turn, min(n_turn, len(turn)))
    picked = first + rng.sample(other, min(max(0, n - len(first)), len(other)))
    rng.shuffle(picked)
    return picked, len(pairs)


def steer_item(a, b):
    """One audit item: the frame with both routes and the stop objects outlined, both texts."""
    img = Image.open(a["image"]).convert("RGB").resize((IMG_PX, IMG_PX), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    font = _font(max(16, IMG_PX // 30))
    for k, oid in enumerate(o for o in dict.fromkeys([a["anchor"], b["anchor"]] + [o for e in b.get("events", []) if e["type"] == "turn" for o in e["objects"]]) if o):
        poly = a["outlines"].get(oid) or b["outlines"].get(oid) or []
        pts = [(u * IMG_PX, v * IMG_PX) for u, v in poly]
        if len(pts) >= 3:
            draw.polygon(pts, outline=ANCHOR_COLOR, width=4)
            _draw_badge(draw, (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)),
                        str(k + 1), ANCHOR_COLOR, font, 14)
    # A is a prefix of B: draw B first so A stays visible on top, and mark each route's end
    for row, colour in ((b, STEER_B), (a, STEER_A)):
        draw_polyline(draw, [(p[0], p[1]) for p in row["path"]], colour, IMG_PX, IMG_PX, width=6)
    for row, colour in ((b, STEER_B), (a, STEER_A)):
        x, y = row["path"][-1][0] * IMG_PX, row["path"][-1][1] * IMG_PX
        draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=colour, outline=(255, 255, 255), width=2)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return {"id": a["pair_id"], "instruction": f"MAGENTA: {a['template']}   \u00b7   CYAN: {b['template']}",
            "slice": a["slice"], "side": a["slice"], "kind": "steer", "has_alt": False, "scene": a["scene_id"],
            "target": "object", "reason": None,
            "pure": bool(a.get("prefix_events", True) and b.get("prefix_events", True)),
            "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}


def d1_title(desc):
    """Page title for --mode d1: names the desc file unless it is the default gate file."""
    stem = Path(desc).stem
    return "Route Description Audit" if Path(desc).name == "desc_gate_d1.jsonl" else f"Route Description Audit \u2014 {stem}"


VERDICTS["names"] = [
    {"v": "done", "label": "Done", "help": "Save the names you ticked as right and go to the next object"},
    {"v": "none", "label": "None is right", "help": "No candidate name fits the outlined thing (type the right one in the note)"},
]
NAMES_PX, NAMES_Q = 768, 75     # page budget: ~120 two-panel images under 16 MB


def _naming_jpeg(row):
    """The two-panel naming image the namer saw, re-encoded small for the page."""
    raw = naming_image(row["image"], row["polygon"], row["crop_box"] or row["bbox"])
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((NAMES_PX, NAMES_PX), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=NAMES_Q)
    return buf.getvalue()


def _key(name):
    return " ".join((name or "").lower().split())


def names_items(sample_rows, variant_names, seed=0):
    """One audit item per sampled object: the naming image and the distinct names (case-insensitive) the variants gave,
    shuffled per object with no variant labels."""
    rng = random.Random(seed)
    items = []
    for row in sample_rows:
        oid, names = row["object_id"], {}
        for v in sorted(variant_names):
            n = variant_names[v].get(oid)
            if n:
                names.setdefault(_key(n), n)
        shown = list(names.values())
        rng.shuffle(shown)
        items.append({"id": oid, "img": "data:image/jpeg;base64," + base64.b64encode(_naming_jpeg(row)).decode(),
                      "names": shown, "group": row["group"], "kind_hint": row["kind_hint"],
                      "instruction": "Which names fit the outlined thing?", "side": "", "kind": f"{row['kind_hint']} · {row['group']}",
                      "has_alt": False, "target": "object", "reason": None})
    return items


def score_names(sample_rows, variant_names, marks):
    """Per-variant accuracy from the names-audit marks (spec 2026-10-15): a variant is right on an object when its name
    (case-insensitive) is among the ticked names; "none", or "done" with nothing ticked, makes every variant wrong; a
    variant with no name is wrong. An object is marked once it has a verdict or a ticked name (a note alone is not a
    mark). Random objects give the accuracy (by kind_hint) and the gate (only once every random object is marked);
    flagged ones a count."""
    out = {"random": {}, "flagged": {}}
    marked = [r for r in sample_rows if (marks.get(r["object_id"]) or {}).get("verdict")
              or (marks.get(r["object_id"]) or {}).get("right")]
    for v in sorted(variant_names):
        for group in ("random", "flagged"):
            rows = [r for r in marked if r["group"] == group]
            ok = []
            for r in rows:
                m = marks[r["object_id"]]
                right = set() if m.get("verdict") == "none" else {_key(x) for x in m.get("right") or []}
                ok.append(bool(variant_names[v].get(r["object_id"])) and _key(variant_names[v].get(r["object_id"])) in right)
            cell = {"n": len(rows), "correct": sum(ok)}
            if group == "random":
                by = {}
                for r, k in zip(rows, ok):
                    b = by.setdefault(r["kind_hint"], {"n": 0, "correct": 0})
                    b["n"] += 1
                    b["correct"] += int(k)
                cell.update(accuracy=cell["correct"] / cell["n"] if cell["n"] else 0.0, by_kind=by)
            out[group][v] = cell
    best = max(out["random"], key=lambda v: out["random"][v]["accuracy"])
    random_unmarked = sum(r["group"] == "random" for r in sample_rows) - sum(r["group"] == "random" for r in marked)
    out.update(best=best, best_accuracy=out["random"][best]["accuracy"], unmarked=len(sample_rows) - len(marked),
               gate=random_unmarked == 0 and out["random"][best]["accuracy"] >= 0.95)   # no reading on a partial audit
    return out


def _variant_names(sample_dir, glob="names_V*.jsonl"):
    """{variant: {object_id: name or None}} from the <sample_dir> files matching `glob` (passed rows only); the key is
    the file stem after its first "_" (names_V2 -> V2, choose_C1 -> C1)."""
    out = {}
    for p in sorted(Path(sample_dir).glob(glob)):
        out[p.stem.split("_", 1)[1]] = {r["id"]: (r.get("name") if r.get("passed") else None) for r in jsonl(p)}
    return out


def score_dir(sample_dir, marks, glob="names_V*.jsonl"):
    """score_names over the <sample_dir> files matching `glob`; chooser files (rows with "choice", Addendum C) also
    report how each object got its name. A chooser row's name is already the final one (the pick, or V0)."""
    rows = jsonl(Path(sample_dir) / "objects_sample.jsonl")
    out = score_names(rows, _variant_names(sample_dir, glob), marks)
    for p in sorted(Path(sample_dir).glob(glob)):
        file_rows = jsonl(p)
        if p.stem.startswith("choose_") or any("choice" in r for r in file_rows):
            st = summarize_d1(file_rows, "choose")
            answered = {r["id"] for r in file_rows if not r.get("error")}
            # an object with an error row or no row scores as wrong: say how many, so a crashed chooser is visible
            out.setdefault("choosers", {})[p.stem.split("_", 1)[1]] = {
                **st["choices"], "from": st["from"], "errors": st["errors"],
                "missing": sum(1 for r in rows if r["object_id"] not in answered)}
    return out


def _read_marks(marks_dir):
    """Marks saved by the Artifact database read: <dir>/marks/<doc id>.json, each the document itself (as the G3 marks
    were saved on 2026-10-14). The page writes the object id into the mark ("oid"), so a doc id the save mangled
    (object ids hold ':') still maps back; older marks fall back to the file stem."""
    out = {}
    for p in sorted(Path(marks_dir).rglob("*.json")):
        d = json.loads(p.read_text())
        out[d.get("oid", p.stem)] = d
    return out


def check_manifest_main(args):
    """Route checker manifests (spec 2026-11-16): calibration rows from saved pages + marks, or one row per passed d3
    text with its d3-label-audit image. Images already on disk are kept (a re-run only draws what is missing)."""
    from rover_vlm.route_check import audit_page_items, calibration_rows
    if not args.out:
        raise SystemExit("--mode check-* needs --out DIR")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.mode == "check-calibration":
        if not args.pages:
            raise SystemExit("--mode check-calibration needs --pages SLUG=HTML=MARKS_DIR ...")
        for spec in args.pages:
            slug, html, marks_dir = spec.split("=", 2)
            got = calibration_rows(slug, audit_page_items(Path(html).read_text()), _read_marks(marks_dir), out / "images")
            print(f"{slug}: {len(got)} rows, {sum(r['wrong'] for r in got)} wrong")
            rows += got
    else:
        if not (args.events and args.objects and args.desc):
            raise SystemExit("--mode check-manifest needs --events, --objects and --desc")
        check_events_schema(args.events)
        split = "eval" if "eval" in args.events.name else "train"
        by_id = {r["id"]: r for r in json.loads((args.labelset_dir / f"labelset_{split}.json").read_text())}
        ev = {r["id"]: r for r in jsonl(args.events) if r.get("reason") is None}
        objects = {o["object_id"]: o for o in jsonl(args.objects)}
        texts = {r["id"]: r["description"] for p in args.desc for r in jsonl(p) if r.get("passed") and r["id"] in ev}
        (out / "images").mkdir(exist_ok=True)
        for i, (rid, text) in enumerate(sorted(texts.items()), 1):
            path = out / "images" / f"{rid}.jpg"
            if not path.exists():
                item = events_item(by_id[rid], ev[rid], objects, text=text, dashed=True)
                path.write_bytes(base64.b64decode(item["img"].split(",", 1)[1]))
            rows.append({"id": rid, "route_id": rid, "image": str(path.resolve()), "text": text})
            if i % 1000 == 0:
                print(f"  {i}/{len(texts)}", flush=True)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} rows -> {out / 'manifest.jsonl'}")


VERDICTS["d4"] = [
    {"v": "ok", "label": "OK", "help": "The text is true of this route (sides, names) and reads naturally; the goal pins the end"},
    {"v": "side", "label": "Wrong side", "help": "A side word does not match how the route passes"},
    {"v": "name", "label": "Wrong name", "help": "An object is misnamed or is not the numbered thing"},
    {"v": "unsure", "label": "Can't tell", "help": "Too ambiguous from this frame"},
]
VERDICTS["d4_text"] = [
    {"v": "fine", "label": "Reads fine", "help": "The cut text is a complete, natural sentence"},
    {"v": "broken", "label": "Broken", "help": "The cut left a dangling or ungrammatical text"},
]
D4_GATES = {"route": 0.90, "text": 0.95}
D4_NO_TEXT = "(no description \u2014 goes to the no-description pool)"
D4_DROPPED = "(dropped by finalize's re-check \u2014 no described record; the frame keeps its no-description record)"


def d4_audit_sample(desc_rows, events_rows, n_frames=40, seed=0):
    """Pairs of rows (the gate file's rows) of one two-way frame, both passed and both with a described events row,
    at most n_frames of them, deterministic per seed. Each pair is ordered by route id."""
    ev = {r["id"]: r for r in events_rows if r.get("reason") is None}
    frames = {}
    for r in desc_rows:
        if r.get("passed") and r["id"] in ev:
            frames.setdefault(r.get("pair_id") or ev[r["id"]].get("pair_id"), []).append(r)
    both = sorted(k for k, v in frames.items() if k and len(v) == 2)
    picked = random.Random(seed).sample(both, min(n_frames, len(both)))
    return [tuple(sorted(frames[k], key=lambda r: r["id"])) for k in picked]


def d4_cut(row, ev_row):
    """(text the model will see, None) for a passed two-way compose row, or (None, why): "emptied" (the cut leaves
    nothing) or "recheck_failed" (finalize's R2 re-check drops it). The same function finalize builds from
    (rover_vlm.d4.twoway_final_text), so the page never shows a text the dataset drops."""
    text, why = d4.twoway_final_text(ev_row, row)
    return (text, None) if text is not None else (None, why)


def d4_route_items(pair, ev, objects):
    """The two route items of one frame: tiles drawn like --mode d3, the final text (cut + re-checked) as the
    caption; a text finalize drops is shown as dropped (item "dropped" = why, None when kept)."""
    items = []
    for slot, row in enumerate(pair):
        e = ev[row["id"]]
        rec = build_record(Path(e["sample_dir"]), framing="endpoints", candidate=e["candidate_index"],
                           meta_extra={"side": "", "kind": "twoway"})
        if rec is None:
            return []
        rec["id"] = row["id"]
        cut, dropped = d4_cut(row, e)
        shown = cut or (D4_DROPPED if dropped == "recheck_failed" else D4_NO_TEXT)
        it = events_item(rec, e, objects, text=shown, dashed=True)
        src = f"two-way frame {row.get('pair_id')} \u00b7 text from {row['instruction_source']}"
        if dropped == "recheck_failed":
            src += f" \u00b7 dropped by the re-check (turn / ending rules): {row['description']}"
        elif cut != row["description"]:
            src += f" \u00b7 cut from: {row['description']}"
        it.update(group="route", slot=slot, partner=pair[1 - slot]["id"], verdicts=VERDICTS["d4"],
                  panel=it["instruction"], caption=src, dropped=dropped)
        items.append(it)
    return items


def d4_text_items(records, n, seed):
    """n d3 texts whose ending is an in-view stop: before -> after the cut. Text only, no image."""
    stops = [r for r in records if ((r["habitat_meta"].get("desc_check") or {}).get("ending") or {}).get("type") == "stop"]
    picked = random.Random(seed).sample(stops, min(n, len(stops)))
    items = []
    for r in picked:
        before = r["habitat_meta"]["instruction"]
        after = d4.d4_text(before, "stop")[0]
        items.append({"id": r["id"], "group": "text", "before": before, "after": after, "verdicts": VERDICTS["d4_text"],
                      "panel": f"\u201c{before}\u201d \u2192 " + (f"\u201c{after}\u201d" if after else D4_NO_TEXT),
                      "caption": "d3 text with an in-view stop, before \u2192 after the cut", "instruction": after or D4_NO_TEXT,
                      "img": ""})
    return items


def d4_main(args):
    if not (args.events and args.objects and args.desc):
        raise SystemExit("--mode d4 needs --events events_eval.jsonl, --objects objects_eval.jsonl and --desc desc_gate_c1_d4.jsonl")
    check_events_schema(args.events)
    ev_rows = jsonl(args.events)
    ev = {r["id"]: r for r in ev_rows}
    objects = {o["object_id"]: o for o in jsonl(args.objects)}
    desc = [r for p in args.desc for r in jsonl(p)]
    pairs = d4_audit_sample(desc, ev_rows, n_frames=args.n_frames, seed=args.seed)
    route_items, skipped = [], 0
    for pair in pairs:
        got = d4_route_items(pair, ev, objects)
        route_items += got
        skipped += not got
    text_items = d4_text_items(json.loads(args.d3_texts.read_text()), args.n_texts, args.seed)
    items = route_items + text_items
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), "route and text item ids collide: marks are keyed by id"
    n_passed = sum(bool(r.get("passed")) for r in desc)
    pop = {"rows": len(desc), "passed": n_passed, "frames_both_passed": len(pairs), "frames_skipped": skipped,
           "routes_dropped": dict(Counter(i["dropped"] for i in route_items if i["dropped"])),
           "no_text_after_cut": sum(not i["after"] for i in text_items)}
    title = "d4 Label Audit"
    sub = ("(a) Each frame shows its two routes side by side (magenta route, orange numbered steps, green stop object); "
           "under each tile is the text the model will see after the stop clause is cut and the text is re-checked (a text the re-check drops says so). "
           "Mark the highlighted route: is the text true of it? "
           f"Gate: at least {D4_GATES['route']:.0%} OK. (b) Text-only items show a d3 text before and after the cut: does the cut text read fine? "
           f"Gate: at least {D4_GATES['text']:.0%} reads fine. Scoring happens later from the marks.")
    payload = {"items": items, "population": pop, "seed": args.seed, "mode": "d4", "verdicts": VERDICTS["d4"] + VERDICTS["d4_text"],
               "source": " ".join(map(str, args.desc)), "title": title, "sub": sub, "gates": D4_GATES}
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
    html = html.replace("<title>Instruction Label Audit</title>", f"<title>{title}</title>", 1)
    out = args.out or REPO_ROOT / "outputs" / "d4_label_audit.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"d4 audit: {len(route_items)} route tiles ({len(pairs) - skipped} frames, {skipped} skipped), "
          f"{len(text_items)} texts (population {pop}) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--opposite-share", type=float, default=0.2,
                    help="fraction drawn from the 'opposite' side of pairs (weighted back when scoring)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["labels", "geometry", "semantic", "events", "d1", "steer", "turns", "endings", "names",
                                       "stops", "d4", "check-calibration", "check-manifest"],
                    default="labels")
    ap.add_argument("--pages", nargs="+", default=None, metavar="SLUG=HTML=MARKS_DIR",
                    help="--mode check-calibration: saved audit pages with their marks dirs")
    ap.add_argument("--labels", type=Path, default=None,
                    help="i4 label rows (JSONL): labels mode shows them; semantic mode checks them")
    ap.add_argument("--split", type=Path, default=V2 / "labelset_eval.json",
                    help="labelset the --labels rows came from")
    ap.add_argument("--semantics", type=Path, default=REPO_ROOT / "outputs" / "landmark_semantics")
    ap.add_argument("--landmarks", type=Path, nargs="+", default=None,
                    help="landmarks_*.jsonl: draw each record's target (required for --mode geometry)")
    ap.add_argument("--events", type=Path, default=None, help="events_*.jsonl (--mode events)")
    ap.add_argument("--objects", type=Path, default=None, help="objects_*.jsonl (--mode events)")
    ap.add_argument("--desc", type=Path, nargs="+", default=None,
                    help="desc_*.jsonl (--mode d1: label rows; --mode endings: the seeded desc file with rewritten rows)")
    ap.add_argument("--ids", type=Path, default=None,
                    help="route ids, one per line (--mode d1): audit exactly these passed routes, in order; ignores --n")
    ap.add_argument("--d1-events", type=Path, default=None, help="d1 events_*.jsonl (--mode turns: the rescued-bent group)")
    ap.add_argument("--labelset-dir", type=Path, default=V2, help="dir holding labelset_<split>.json")
    ap.add_argument("--round", default="d1", help="--mode d1: 'd2' samples half turn routes, d4 prompt only; "
                    "'d3' d2 texts with a rewritten stop + d6 texts, half object / half place stops")
    ap.add_argument("--n-turn", type=int, default=0, help="--mode steer: pairs taken from the turn slice")
    ap.add_argument("--n-visible", type=int, default=20, help="--mode turns: visible turn routes")
    ap.add_argument("--n-hidden", type=int, default=30, help="--mode turns: hidden turn routes (fills what visible lacks)")
    ap.add_argument("--n-bent", type=int, default=20, help="--mode turns: routes d1 dropped as no_events_bent that d2 describes")
    ap.add_argument("--n-spur", type=int, default=30, help="--mode turns: routes dropped as spur")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-frames", type=int, default=40, help="--mode d4: two-way frames (two route tiles each)")
    ap.add_argument("--n-texts", type=int, default=30, help="--mode d4: d3 stop texts before -> after the cut")
    ap.add_argument("--d3-texts", type=Path, default=REPO_ROOT / "data" / "prepared_habitat_instr_v5" / "eval_desc_entry.json",
                    help="--mode d4: the d3 eval records whose stop-ending texts are cut")
    ap.add_argument("--sample-dir", type=Path, default=REPO_ROOT / "data" / "prepared_habitat_instr_v4" / "naming_ab",
                    help="--mode names / --score-marks: objects_sample.jsonl + names_V*.jsonl (naming fix)")
    ap.add_argument("--names-glob", default="names_V*.jsonl",
                    help='--mode names / --score-marks: which name files of --sample-dir ("choose_*.jsonl": choosers)')
    ap.add_argument("--score-marks", type=Path, default=None,
                    help="dir of mark files: names audit (per-variant accuracy) or, with --mode stops, the stop audit "
                         "(per stop kind, with the same --events / --seed as the page)")
    args = ap.parse_args()

    if args.mode in ("check-calibration", "check-manifest"):
        check_manifest_main(args)
        return
    if args.mode == "d4":
        d4_main(args)
        return
    if args.mode == "stops":
        if not (args.events and args.objects):
            raise SystemExit("--mode stops needs --events and --objects (the d3 events_<split>.jsonl / objects_<split>.jsonl)")
        check_events_schema(args.events)
        split = "eval" if "eval" in args.events.name else "train"
        by_id = {r["id"]: r for r in json.loads((args.labelset_dir / f"labelset_{split}.json").read_text())}
        objects = {o["object_id"]: o for o in jsonl(args.objects)}
        picked, pop = sample_stops(jsonl(args.events), args.seed, n=args.n)
        if args.score_marks:
            items = [{"id": r["id"], "group": g} for g, r in picked]
            s = score_stops(items, _read_marks(args.score_marks))
            print(json.dumps(s, indent=2))
            print(f"GATE (true >= {STOPS_GATE:.0%} of judged): {s['all']['ok']}/{s['all']['n']} = {s['all']['rate']:.1%} "
                  f"-> {s['gate']}")
            return
        items = [stops_item(by_id[r["id"]], r, objects, g) for g, r in picked]
        payload = {"items": items, "population": pop, "seed": args.seed, "mode": "stops",
                   "verdicts": VERDICTS["stops"], "source": str(args.events)}
        html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
        html = html.replace("<title>Instruction Label Audit</title>", "<title>Stop Phrases Audit</title>", 1)
        out = args.out or REPO_ROOT / "outputs" / "stops_audit.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        print(f"{len(items)} items (population {pop}) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return
    if args.score_marks:
        print(json.dumps(score_dir(args.sample_dir, _read_marks(args.score_marks), args.names_glob), indent=2))
        return
    if args.mode == "names":
        rows = jsonl(args.sample_dir / "objects_sample.jsonl")
        items = names_items(rows, _variant_names(args.sample_dir, args.names_glob), args.seed)
        payload = {"items": items, "population": {"random": sum(r["group"] == "random" for r in rows),
                                                  "flagged": sum(r["group"] == "flagged" for r in rows)},
                   "seed": args.seed, "mode": "names", "verdicts": VERDICTS["names"], "source": str(args.sample_dir)}
        html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
        html = html.replace("<title>Instruction Label Audit</title>", "<title>Object Names Audit</title>", 1)
        out = args.out or REPO_ROOT / "outputs" / "names_audit.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        print(f"{len(items)} objects -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return
    landmarks = load_landmarks_rows(args.landmarks)
    if args.mode == "steer":
        events = args.events or V3 / "steer" / "events_steer_eval.jsonl"
        check_events_schema(events)
        picked, pop = sample_steer(jsonl(events), args.n, args.seed, n_turn=args.n_turn)
        items = [steer_item(a, b) for a, b in picked]
        payload = {"items": items, "population": pop, "seed": args.seed, "mode": "steer",
                   "verdicts": VERDICTS["steer"], "source": str(events)}
        html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
        html = html.replace("<title>Instruction Label Audit</title>", "<title>Steering Pair Audit</title>", 1)
        out = args.out or REPO_ROOT / "outputs" / "steer_audit.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        print(f"{len(items)} pairs (population {pop}) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return
    if args.mode == "events":
        if not (args.events and args.objects):
            raise SystemExit("--mode events needs --events events_train.jsonl --objects objects_train.jsonl")
        check_events_schema(args.events)
        by_id = {r["id"]: r for r in json.loads((V2 / "labelset_train.json").read_text())}
        objects = {o["object_id"]: o for o in jsonl(args.objects)}
        rows, pop = sample_events(jsonl(args.events), 30, args.n - 30, args.seed)
        items = [events_item(by_id[r["id"]], r, objects) for r in rows]
        payload = {"items": items, "population": pop, "seed": args.seed, "mode": "events",
                   "verdicts": VERDICTS["events"], "source": str(args.events)}
        html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
        html = html.replace("<title>Instruction Label Audit</title>", "<title>Route Events Audit</title>", 1)
        out = args.out or REPO_ROOT / "outputs" / "instr_events_audit.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        print(f"{len(items)} items (population {pop}) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return
    if args.mode == "turns":
        if not (args.events and args.objects and args.d1_events):
            raise SystemExit("--mode turns needs --events, --objects and --d1-events (the d1 events_train.jsonl)")
        check_events_schema(args.events)
        split = "eval" if "eval" in args.events.name else "train"
        by_id = {r["id"]: r for r in json.loads((args.labelset_dir / f"labelset_{split}.json").read_text())}
        objects = {o["object_id"]: o for o in jsonl(args.objects)}
        picked, pop = sample_turns(jsonl(args.events), jsonl(args.d1_events), args.seed, n_visible=args.n_visible,
                                   n_hidden=args.n_hidden, n_bent=args.n_bent, n_spur=args.n_spur)
        items = [turns_item(by_id[r["id"]], r, objects, g) for g, r in picked]
        payload = {"items": items, "population": pop, "seed": args.seed, "mode": "turns",
                   "verdicts": VERDICTS["turns"], "source": str(args.events)}
        html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
        html = html.replace("<title>Instruction Label Audit</title>", "<title>Turn Events Audit</title>", 1)
        out = args.out or REPO_ROOT / "outputs" / "turn_events_audit.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        print(f"{len(items)} items (population {pop}) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return
    if args.mode == "endings":
        if not (args.events and args.objects and args.desc):
            raise SystemExit("--mode endings needs --events, --objects and --desc (the seeded desc_<split>_mix_d2.jsonl)")
        check_events_schema(args.events)
        split = "eval" if "eval" in args.events.name else "train"
        by_id = {r["id"]: r for r in json.loads((args.labelset_dir / f"labelset_{split}.json").read_text())}
        objects = {o["object_id"]: o for o in jsonl(args.objects)}
        desc = {r["id"]: r for p in args.desc for r in jsonl(p)}
        picked, pop = sample_endings(jsonl(args.events), desc, args.seed)
        items = [endings_item(by_id[r["id"]], r, objects, g,
                              text=desc[r["id"]]["description"] if g in ("behind", "visible") else None)
                 for g, r in picked]
        payload = {"items": items, "population": pop, "seed": args.seed, "mode": "endings",
                   "verdicts": VERDICTS["endings"], "source": str(args.events)}
        html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
        html = html.replace("<title>Instruction Label Audit</title>", "<title>Endings Audit</title>", 1)
        out = args.out or REPO_ROOT / "outputs" / "endings_audit.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        print(f"{len(items)} items (population {pop}) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return
    if args.mode == "d1":
        if not (args.events and args.objects and args.desc):
            raise SystemExit("--mode d1 needs --events, --objects and --desc desc_*_d1.jsonl")
        check_events_schema(args.events)
        split = args.labelset_dir / ("labelset_eval.json" if "eval" in args.events.name else "labelset_train.json")
        by_id = {r["id"]: r for r in json.loads(split.read_text())}
        ev = {r["id"]: r for r in jsonl(args.events)}
        objects = {o["object_id"]: o for o in jsonl(args.objects)}
        ok = [r for p in args.desc for r in jsonl(p) if r.get("passed")]
        if args.round == "d2":
            rows, missing = select_d2_rows(ok, ev, args.n, args.seed), 0
            n_turn = sum(any(e["type"] == "turn" for e in ev[r["id"]]["events"]) for r in rows)
            print(f"G3: {n_turn} with a turn, {len(rows) - n_turn} without (population {len(ok)} passed)")
        elif args.round == "d3":
            rows, missing = select_d3_rows(ok, ev, args.n, args.seed), 0
            kinds = Counter(stop_kind(ev[r["id"]]["stop"]) or ev[r["id"]]["stop"]["type"] for r in rows)
            print(f"G3 d3: {dict(kinds)} (population {len(ok)} passed)")
        else:
            rows, missing = select_d1_rows(ok, read_ids(args.ids) if args.ids else None, args.n, args.seed)
        if args.ids:
            print(f"--ids: {len(rows)} shown, {missing} id(s) missing or not passed in {args.desc}")
        items = [events_item(by_id[r["id"]], ev[r["id"]], objects, text=r["description"], dashed=args.round in ("d2", "d3"))
                 for r in rows]
        for it, r in zip(items, rows):
            it["source"] = f"rewritten {r['rewritten_from']} text" if r.get("rewritten_from") else r["instruction_source"]
        pop = {"passed": len(ok), "template": sum(r["instruction_source"] == "template" for r in ok)}
        title = {"d2": "d2 Label Audit", "d3": "d3 Label Audit"}.get(args.round) or d1_title(args.desc[0])
        payload = {"items": items, "population": pop, "seed": args.seed, "mode": "d1",
                   "verdicts": VERDICTS["d2" if args.round in ("d2", "d3") else "d1"], "source": " ".join(map(str, args.desc)),
                   "title": title}
        html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
        html = html.replace("<title>Instruction Label Audit</title>", f"<title>{title}</title>", 1)
        out = args.out or REPO_ROOT / "outputs" / "instr_d1_audit.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html)
        print(f"{len(items)} items (population {pop}) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return

    if args.mode == "semantic":
        if not (args.labels and landmarks):
            raise SystemExit("--mode semantic needs --labels <i4 rows> and --landmarks <landmarks jsonl>")
        report, mismatches = semantic_report(label_rows(args.labels), landmarks, args.semantics)
        out_dir = REPO_ROOT / "outputs"
        (out_dir / "landmark_name_check.json").write_text(json.dumps(report, indent=2))
        (out_dir / "landmark_name_mismatches.jsonl").write_text("".join(json.dumps(m) + "\n" for m in mismatches))
        for key, cell in sorted(report["cells"].items()):
            print(f"{key:16s} n={cell['n']:4d}  agree {cell['rate']:.1%}")
        print(f"{report['no_semantic_frame']} passed rows have no semantic frame (scene without HM3D semantics)")
        print(f"{len(mismatches)} mismatches -> outputs/landmark_name_mismatches.jsonl")
        return
    if args.mode == "geometry":
        if not landmarks:
            raise SystemExit("--mode geometry needs --landmarks data/prepared_habitat_instr_v2/landmarks_train.jsonl")
        source = V2 / "labelset_train.json"
        picked, pop = sample_geometry(json.loads(source.read_text()), landmarks, 30, args.n - 30, args.seed)
        out = args.out or REPO_ROOT / "outputs" / "instr_geometry_audit.html"
    elif args.labels:
        source = args.split.resolve()
        picked, pop = sample_labelled(json.loads(source.read_text()), label_rows(args.labels), args.n, args.seed)
        out = args.out or REPO_ROOT / "outputs" / "instr_i4_audit.html"
    else:
        source = DATA
        picked, pop = sample(json.loads(source.read_text()), args.n, args.opposite_share, args.seed)
        out = args.out or OUT
    items = [item(r, landmarks.get(r["id"])) for r in picked]
    payload = {"items": items, "population": pop, "seed": args.seed, "mode": args.mode,
               "verdicts": VERDICTS[args.mode], "source": str(source.relative_to(REPO_ROOT))}
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
    if args.mode == "geometry":   # the gallery names an artifact by its <title>
        html = html.replace("<title>Instruction Label Audit</title>", "<title>Landmark Geometry Audit</title>", 1)
    elif args.labels:             # i4 labels: Cosmos's sentence on the geometry-chosen target
        html = html.replace("<title>Instruction Label Audit</title>", "<title>Grounded Label Audit</title>", 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"{len(items)} items (population {pop}) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
