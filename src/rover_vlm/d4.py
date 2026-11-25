"""d4 records (spec 2026-11-25-d4-dataset-training-design.md): the goal is always in the prompt, the route
description optional. This module turns d3 records into d4 form: the stop clause is cut from the text (the goal pins
the end), half the views lose their text, the opposite-route rows are dropped. Pure logic, no I/O."""
import copy
import json
from pathlib import Path

from rover_vlm.descriptions import _CONNECTOR, _STOP
from rover_vlm.habitat_data import IMAGE_NAME, endpoints_prompt, instruction_endpoints_prompt
from rover_vlm.instructions import _answer_path, _stable_index

TIE_FRAC = 0.05          # two-way frames: the two routes count as tied within this share
D3_TEXT_SHARE = 50       # percent of views that keep their description
RADIUS_TWOWAY = 0.3      # rover radius (m) of the two-way frames
RADIUS_D3 = 0.5          # rover radius (m) of the d3 data


def cut_stop_clause(text):
    """(text without its final stop clause and the connector before it, None), or (None, reason): "no_stop_word",
    "only_stop_clause" (nothing before the stop clause)."""
    stops = list(_STOP.finditer(text or ""))
    if not stops:
        return None, "no_stop_word"
    before = text[: stops[-1].start()]
    c = _CONNECTOR.search(before)
    head = (before[: c.start()] if c else before).strip(" ,;")
    if not head:
        return None, "only_stop_clause"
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


def d3_record_d4(rec):
    """(d4 record, reason) for a d3 record, or (None, "opposite"). Reasons: "text", "notext_draw" (the view drew no
    text), "notext_emptied" (the text had no cuttable stop clause). A yaw copy follows its parent's draw."""
    meta = rec["habitat_meta"]
    if meta.get("kind") == "opposite":
        return None, "opposite"
    if not keeps_text(meta.get("parent_sample_id") or meta["sample_id"]):
        new, why = without_text(rec), "notext_draw"
    else:
        check = meta["desc_check"]
        text, outcome = d4_text(meta["instruction"], (check.get("ending") or {}).get("type") or "stop")
        if outcome == "emptied":
            new, why = without_text(rec), "notext_emptied"
        else:
            new, why = with_text(rec, text, d4_check(check)), "text"
    new["habitat_meta"].update(rover_radius=RADIUS_D3, source_round="d3")
    return new, why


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
