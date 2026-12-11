"""d4 records (spec 2026-11-25-d4-dataset-training-design.md): the goal is always in the prompt, the route
description optional. This module turns d3 records into d4 form: the stop clause is cut from the text (the goal pins
the end), half the views lose their text, the opposite-route rows are dropped. It also builds the two-way frames'
records (a described record per route + one no-description record of the shorter route) and the checks that guard the
anti-goals (one image + prompt with two answers; a pair whose prompts differ in more than the text). Pure logic; the
only files read are the generator's sample dirs."""
import copy
import json
import re
from collections import Counter
from pathlib import Path

from rover_vlm.descriptions import _CONNECTOR, _STOP, d2_rejects, desc_check
from rover_vlm.habitat_data import IMAGE_NAME, build_record, endpoints_prompt, instruction_endpoints_prompt
from rover_vlm.instructions import _answer_path, _stable_index

TIE_FRAC = 0.05          # two-way frames: the two routes count as tied within this share
D3_TEXT_SHARE = 50       # percent of views that keep their description
RADIUS_TWOWAY = 0.3      # rover radius (m) of the two-way frames
RADIUS_D3 = 0.5          # rover radius (m) of the d3 data


def cut_stop_clause(text):
    """(text without its final stop clause and the connector before it, None), or (None, reason): "no_stop_word",
    "only_stop_clause" (nothing before the stop clause), "no_connector" (no connector right before the last stop
    word, e.g. "..., then carefully stop ..." -- the span descriptions._replace_final_clause refuses too; keeping the
    head would leave "..., then carefully.")."""
    stops = list(_STOP.finditer(text or ""))
    if not stops:
        return None, "no_stop_word"
    before = text[: stops[-1].start()]
    if not before.strip(" ,;"):
        return None, "only_stop_clause"
    c = _CONNECTOR.search(before)
    head = before[: c.start()].strip(" ,;") if c else ""
    if not head:
        return None, "no_connector"
    return head + ".", None


def d4_text(text, ending_type):
    """(new text, outcome): "cut" (a stop ending loses its stop clause), "kept" (a behind/turn ending stays as is),
    "emptied" (a stop ending whose clause cannot be cut: the record loses its text)."""
    if ending_type != "stop":
        return text, "kept"
    new, _ = cut_stop_clause(text)
    return (new, "cut") if new else (None, "emptied")


def d4_check(check):
    """A copy of a description check with no ending check (the goal pins the end); event checks stay."""
    return {**copy.deepcopy(check), "ending": {"type": "none"}}


def keeps_text(view_id):
    """Whether the view keeps its description: a stable draw by view id, D3_TEXT_SHARE percent keep it."""
    return _stable_index("d4text:" + view_id, 100) < D3_TEXT_SHARE


def _d4_rec(rec, prompt, **meta):
    new = copy.deepcopy(rec)
    new["conversations"][0]["value"] = prompt
    new["habitat_meta"].update(goal_in_prompt=True, pair_id=None, **meta)
    return new


def with_text(rec, text, check):
    """A deep copy of rec with the d4 prompt carrying the description text and its check."""
    path = _answer_path(rec)
    return _d4_rec(rec, instruction_endpoints_prompt(path[0], path[-1], text), instruction=text,
                   prompt_form="d4_text", desc_check=check)


def without_text(rec):
    """A deep copy of rec with the d4 prompt of start and goal only; instruction and desc_check removed."""
    path = _answer_path(rec)
    new = _d4_rec(rec, endpoints_prompt(path[0], path[-1]), instruction=None, prompt_form="d4_notext")
    new["habitat_meta"].pop("desc_check", None)
    return new


def _d3(new):
    new["habitat_meta"].update(rover_radius=RADIUS_D3, source_round="d3")
    return new


def _d3_text_rec(rec):
    """The d3 record with its text cut to d4 form, or None when the cut leaves no text."""
    meta = rec["habitat_meta"]
    check = meta["desc_check"]
    text, outcome = d4_text(meta["instruction"], (check.get("ending") or {}).get("type") or "stop")
    return None if outcome == "emptied" else _d3(with_text(rec, text, d4_check(check)))


def d3_record_d4(rec):
    """(d4 record, reason) for a d3 record, or (None, "opposite"). Reasons: "text", "notext_draw" (the view drew no
    text), "notext_emptied" (the text had no cuttable stop clause). A yaw copy follows its parent's draw."""
    meta = rec["habitat_meta"]
    if meta.get("kind") == "opposite":
        return None, "opposite"
    if not keeps_text(meta.get("parent_sample_id") or meta["sample_id"]):
        return _d3(without_text(rec)), "notext_draw"
    new = _d3_text_rec(rec)
    return (new, "text") if new else (_d3(without_text(rec)), "notext_emptied")


def d3_eval_forms(rec):
    """Both eval forms of a d3 record, no draw: (record with the cut text, or None when the cut empties it; record
    without text). (None, None) for an opposite record (pair frames keep their labelled route only)."""
    if rec["habitat_meta"].get("kind") == "opposite":
        return None, None
    return _d3_text_rec(rec), _d3(without_text(rec))


def is_yaw_copy(rec):
    """Whether a record comes from a yaw copy (eval sets hold originals only)."""
    m = rec["habitat_meta"]
    return bool(m.get("parent_sample_id")) or m.get("source") in ("augmented", "twoway_aug")


def twoway_view(sample_dir):
    """One two-way frame: {"sample_id", "scene_id", "view_id", "routes": [{"index", "side", "length_m"}, ...]}, one
    route per meta["accepted"] index. view_id is the parent frame of a yaw copy (else the frame itself); side is the
    candidate's own label (`direct` on a few frames)."""
    sample_dir = Path(sample_dir)
    meta = json.loads((sample_dir / "meta.json").read_text())
    sid = meta.get("sample_id", sample_dir.name)
    cands = meta["candidates"]
    return {"sample_id": sid, "scene_id": meta.get("scene_id"),
            "view_id": (meta.get("aug") or {}).get("parent_sample_id") or sid,
            "routes": [{"index": i, "side": cands[i].get("label"), "length_m": cands[i].get("length_m")}
                       for i in meta.get("accepted") or []]}


def twoway_label_rows(sample_dirs):
    """Labelset rows (the format route_events.event_row reads) for every accepted route of every two-way frame."""
    rows = []
    for sd in sample_dirs:
        sd = Path(sd)
        v = twoway_view(sd)
        for r in v["routes"]:
            rows.append({"id": f"{v['sample_id']}_r{r['index']}", "image": [str(sd / IMAGE_NAME)],
                         "habitat_meta": {"candidate_index": r["index"], "pair_id": v["sample_id"],
                                          "sample_id": v["sample_id"], "kind": "twoway", "side": r["side"],
                                          "scene_id": v["scene_id"]}})
    return rows


def ending_type(stop):
    """The d4_text ending of an events row's stop: "behind" / "turn" as they are; every in-view stop (the d2 rule's
    "distance" / "near" / "after_last", the d3 rule's "object" / "wall" / "place") is "stop"."""
    t = (stop or {}).get("type")
    return t if t in ("behind", "turn") else "stop"


def twoway_final_text(ev, row):
    """(final text, "cut" | "kept") for one two-way route, or (None, reason): the text the model will see. The
    compose row's description if it passed, cut to d4 form (d4_text by the events' stop), then re-checked against
    the events (ruling R2 = d2_rejects on the final text: the turn rules always, the ending rules on a behind/turn
    ending; a cut in-view stop clause is gone, so nothing in it can reject). Reasons: "no_events_row" (the events
    files do not cover this labelset row: a partial or stale events run), "not_described" (the events stage dropped
    the route), "unlabelled" (no compose row), "rejected" (the compose job's own rejects), "emptied" (no cuttable
    stop clause: nothing before it, or no connector), "recheck_failed". finalize (twoway_text) and the d4 audit page
    both call this."""
    if ev is None:
        return None, "no_events_row"
    if ev.get("reason") is not None:
        return None, "not_described"
    if row is None:
        return None, "unlabelled"
    if not row.get("passed") or not row.get("description"):
        return None, "rejected"
    text, outcome = d4_text(row["description"], ending_type(ev["stop"]))
    if text is None:
        return None, outcome
    if d2_rejects(text, ev):
        return None, "recheck_failed"
    return text, outcome


def twoway_text(ev, row, objects):
    """(final text, desc_check, "cut" | "kept") for one two-way route, or (None, None, reason): twoway_final_text
    plus the route's desc_check (through d4_check)."""
    text, why = twoway_final_text(ev, row)
    if text is None:
        return None, None, why
    return text, d4_check(desc_check(ev, objects)), why


def _same_text(a, b):
    """Two descriptions the model would read as the same (instruction_endpoints_prompt's flattening, any case)."""
    norm = lambda t: " ".join(str(t).split()).replace('"', "'").rstrip(".").lower()     # noqa: E731
    return norm(a) == norm(b)


def twoway_records(sample_dir, texts, *, split):
    """(records, Counter) for one two-way frame. `texts` maps candidate index -> (final text, desc_check) for the
    routes that have a description. Records:
    - per described route `{sid}_r{index}`: kind "twoway", pair_id = the frame's sample id, side, alt_path = the
      other route's answer path, desc_check;
    - `{sid}_n`: kind "twoway_notext", the shorter route with no text, alt_path = the longer route, tie = lengths
      within TIE_FRAC (train: a tie frame gets no such record), pair_id None.
    All carry rover_radius RADIUS_TWOWAY and source "twoway" / "twoway_aug". The described records are dropped when
    the two routes' no-text prompts differ ("prompt_mismatch", counted per frame whether or not a route has a text:
    the entry point would tell the side) or their texts are the same ("same_text"). Counter keys: described, notext, tie_no_notext, prompt_mismatch, same_text,
    build_failed (a route build_record refuses: the frame gives nothing), eval_yaw_copy (an eval frame from a yaw
    copy gives nothing: eval sets hold originals only)."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    sample_dir = Path(sample_dir)
    view = twoway_view(sample_dir)
    sid, routes, n = view["sample_id"], view["routes"], Counter()
    if len(routes) != 2:
        raise ValueError(f"{sid}: {len(routes)} accepted routes, a two-way frame has 2")
    base = {}
    for r in routes:
        rec = build_record(sample_dir, framing="endpoints", candidate=r["index"])
        if rec is None:
            n["build_failed"] += 1
            return [], n
        base[r["index"]] = rec
    aug = any(rec["habitat_meta"]["source"] == "augmented" for rec in base.values())
    if split == "eval" and aug:
        n["eval_yaw_copy"] += 1
        return [], n
    paths = {i: _answer_path(rec) for i, rec in base.items()}
    other = {routes[0]["index"]: routes[1], routes[1]["index"]: routes[0]}
    common = {"sample_id": sid, "rover_radius": RADIUS_TWOWAY, "source": "twoway_aug" if aug else "twoway"}

    described = [r for r in routes if r["index"] in texts]
    if base[routes[0]["index"]]["conversations"][0]["value"] != base[routes[1]["index"]]["conversations"][0]["value"]:
        n["prompt_mismatch"] += 1
        described = []
    elif len(described) == 2 and _same_text(texts[routes[0]["index"]][0], texts[routes[1]["index"]][0]):
        n["same_text"] += 1
        described = []
    out = []
    for r in described:
        text, check = texts[r["index"]]
        rec = build_record(sample_dir, framing="endpoints", candidate=r["index"], instruction=text, meta_extra={
            **common, "kind": "twoway", "pair_id": sid, "side": r["side"],
            "alt_path": paths[other[r["index"]]["index"]], "desc_check": check, "prompt_form": "d4_text"})
        rec["id"] = f"{sid}_r{r['index']}"
        out.append(rec)
        n["described"] += 1

    a, b = routes
    tie = abs(a["length_m"] - b["length_m"]) / min(a["length_m"], b["length_m"]) < TIE_FRAC
    if tie and split == "train":
        n["tie_no_notext"] += 1
        return out, n
    short = a if a["length_m"] <= b["length_m"] else b
    z = copy.deepcopy(base[short["index"]])
    z["id"] = f"{sid}_n"
    z["habitat_meta"].update(**common, kind="twoway_notext", pair_id=None, side=short["side"],
                             alt_path=paths[other[short["index"]]["index"]], tie=tie, prompt_form="d4_notext")
    out.append(z)
    n["notext"] += 1
    return out, n


def assert_no_conflicts(records):
    """ValueError naming two record ids when one (image, prompt) has two different answers (the model would
    average them)."""
    seen = {}
    for r in records:
        prev = seen.setdefault((tuple(r["image"]), r["conversations"][0]["value"]), r)
        if prev is not r and prev["conversations"][1]["value"] != r["conversations"][1]["value"]:
            raise ValueError(f"{prev['id']} and {r['id']}: same image and prompt, different answers")


# the sentence instruction_endpoints_prompt adds to the endpoints prompt (its text is flattened: no double quotes)
_INSTR_SENTENCE = re.compile(r' Drive it as this instruction says: "([^"]*)"\.')


def assert_pairs(records):
    """ValueError unless every pair (records sharing a pair_id) has at most two records whose image and prompt are
    the same once the description sentence is taken out, and whose descriptions differ."""
    groups = {}
    for r in records:
        if r["habitat_meta"].get("pair_id"):
            groups.setdefault(r["habitat_meta"]["pair_id"], []).append(r)
    for pid, g in groups.items():
        if len(g) > 2:
            raise ValueError(f"pair {pid}: {len(g)} records")
        if len(g) < 2:
            continue
        (pa, pb) = (r["conversations"][0]["value"] for r in g)
        ta, tb = _INSTR_SENTENCE.search(pa), _INSTR_SENTENCE.search(pb)
        if g[0]["image"] != g[1]["image"] or not (ta and tb) or \
                _INSTR_SENTENCE.sub("", pa) != _INSTR_SENTENCE.sub("", pb):
            raise ValueError(f"pair {pid}: {g[0]['id']} and {g[1]['id']} differ beyond the text")
        if _same_text(ta.group(1), tb.group(1)):
            raise ValueError(f"pair {pid}: {g[0]['id']} and {g[1]['id']} have the same text")
