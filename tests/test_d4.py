"""d4 records (spec 2026-11-25-d4-dataset-training-design.md): the stop-clause cut and the d3 records in d4 form."""
import copy
import json

import pytest

from conftest import write_sample
from rover_vlm import d4
from rover_vlm.habitat_data import build_record, endpoints_prompt, instruction_endpoints_prompt

PATH = [[1.0, 0.943, 1], [0.8, 0.7, 1], [0.739, 0.613, 0]]
CHK = {"pose_xz": [0.0, 0.0], "heading_xz": [0.0, 1.0], "goal_xz": [0.0, 5.0], "events": [], "ending": {"type": "none"}}
TEXTS = {0: ("Go left of the sofa.", CHK), 1: ("Go right of the sofa.", CHK)}


def first_last(rec):
    path = json.loads(rec["conversations"][1]["value"])["path"]
    return path[0], path[-1]


@pytest.fixture
def d3_rec():
    return {
        "id": "00437-S3BfyR31Wc9_c010_y1_R",
        "image": ["/x/fpv_enhanced.png"],
        "conversations": [
            {"from": "human", "value": instruction_endpoints_prompt(
                PATH[0], PATH[0], "Go right of the white door, then stop by the wall.").replace("<image>", "<image>")},
            {"from": "gpt", "value": json.dumps({"path": PATH}, separators=(",", ":"))},
        ],
        "habitat_meta": {
            "kind": "instructed", "pair_id": "p1", "sample_id": "00437-S3BfyR31Wc9_c010_y1",
            "parent_sample_id": "00437-S3BfyR31Wc9_c010", "goal_in_prompt": False, "prompt_form": "entry",
            "instruction": "Go right of the white door, then stop by the wall.",
            "desc_check": {"events": [{"type": "pass"}], "ending": {"type": "stop", "outline": [[0, 0]]}},
        },
    }


def _find_text_rec(base, want):
    """A copy of base whose view id draws `want` (keeps text or not)."""
    for i in range(500):
        r = copy.deepcopy(base)
        r["habitat_meta"]["parent_sample_id"] = f"p{i}"
        if d4.keeps_text(f"p{i}") == want:
            return r
    raise AssertionError


def test_cut_drops_final_stop_clause_and_connector():
    assert d4.cut_stop_clause("Keep the potted leafy plant on your left, then stop by the wall.") == (
        "Keep the potted leafy plant on your left.", None)
    assert d4.cut_stop_clause("Please keep the ornate sculpture on your left. Then stop next to the dining table.")[0] == (
        "Please keep the ornate sculpture on your left.")


def test_cut_reasons():
    assert d4.cut_stop_clause("Go left of the sofa.") == (None, "no_stop_word")
    assert d4.cut_stop_clause("Stop in the corner.") == (None, "only_stop_clause")


def test_cut_without_a_connector_before_the_stop_word_refuses():
    # descriptions._replace_final_clause refuses these ("no_connector"); keeping the head gave "..., then carefully."
    for t in ("Go left of the sofa, then carefully stop by the wall.",
              "Go left of the sofa, and finally stop in the corner."):
        assert d4.cut_stop_clause(t) == (None, "no_connector")
        assert d4.d4_text(t, "stop") == (None, "emptied")


def test_d4_text_keeps_behind_and_turn_endings():
    t = "Keep the kitchen island on your left, then proceed behind it."
    assert d4.d4_text(t, "behind") == (t, "kept")
    assert d4.d4_text("Go left of the gray wall. Then turn right.", "turn")[1] == "kept"


def test_d4_text_stop_ending_cut_and_emptied():
    assert d4.d4_text("Go left of the sofa, then stop by the wall.", "stop") == ("Go left of the sofa.", "cut")
    assert d4.d4_text("Go left of the sofa, then wait by the wall.", "stop") == (None, "emptied")
    assert d4.d4_text("Stop in the corner.", "stop") == (None, "emptied")


def test_d4_check_drops_the_ending_check_without_touching_the_input():
    chk = {"events": [{"type": "turn"}], "ending": {"type": "behind", "outline": [[0, 0]]}}
    new = d4.d4_check(chk)
    assert new["ending"] == {"type": "none"} and new["events"] == chk["events"] and chk["ending"]["type"] == "behind"


def test_keeps_text_is_stable_and_about_half():
    ids = [f"00{i:03d}-x_c{i:03d}" for i in range(2000)]
    share = sum(map(d4.keeps_text, ids)) / len(ids)
    assert 0.45 < share < 0.55 and d4.keeps_text(ids[0]) == d4.keeps_text(ids[0])


def test_d3_record_opposite_dropped_and_no_pair_id(d3_rec):
    opp = {**d3_rec, "habitat_meta": {**d3_rec["habitat_meta"], "kind": "opposite"}}
    assert d4.d3_record_d4(opp) == (None, "opposite")
    new, why = d4.d3_record_d4(d3_rec)
    assert new["habitat_meta"]["pair_id"] is None and new["habitat_meta"]["rover_radius"] == 0.5
    assert new["habitat_meta"]["source_round"] == "d3" and d3_rec["habitat_meta"]["pair_id"] == "p1"


def test_d3_record_yaw_copy_follows_parent_draw(d3_rec):
    a, b = copy.deepcopy(d3_rec), copy.deepcopy(d3_rec)
    a["habitat_meta"]["sample_id"], b["habitat_meta"]["sample_id"] = "P_y1", "P_y2"
    for rec in (a, b):
        rec["habitat_meta"]["parent_sample_id"] = "P"
    assert d4.d3_record_d4(a)[1] == d4.d3_record_d4(b)[1]
    # an original (no parent) is drawn by its own sample_id
    orig = copy.deepcopy(d3_rec)
    orig["habitat_meta"]["parent_sample_id"] = None
    orig["habitat_meta"]["sample_id"] = "P"
    assert d4.d3_record_d4(orig)[1] == d4.d3_record_d4(a)[1]


def test_d3_record_prompts(d3_rec):
    text_rec = _find_text_rec(d3_rec, True)
    new, why = d4.d3_record_d4(text_rec)
    assert why == "text"
    assert new["conversations"][0]["value"] == instruction_endpoints_prompt(
        PATH[0], PATH[-1], "Go right of the white door.")
    m = new["habitat_meta"]
    assert m["instruction"] == "Go right of the white door." and m["prompt_form"] == "d4_text"
    assert m["goal_in_prompt"] is True and m["desc_check"]["ending"] == {"type": "none"}
    assert new["conversations"][1] == d3_rec["conversations"][1]

    new, why = d4.d3_record_d4(_find_text_rec(d3_rec, False))
    assert why == "notext_draw"
    assert new["conversations"][0]["value"] == endpoints_prompt(PATH[0], PATH[-1])
    m = new["habitat_meta"]
    assert m["instruction"] is None and m["prompt_form"] == "d4_notext" and "desc_check" not in m
    assert m["goal_in_prompt"] is True and new["conversations"][1] == d3_rec["conversations"][1]


def test_d3_record_emptied_text_becomes_notext(d3_rec):
    rec = _find_text_rec(d3_rec, True)
    rec["habitat_meta"]["instruction"] = "Go right of the white door, then wait by the wall."
    new, why = d4.d3_record_d4(rec)
    assert why == "notext_emptied" and new["habitat_meta"]["prompt_form"] == "d4_notext"


def twoway_sample(tmp_path, len_left, len_right, aug=None, name="scene_a_t000", right_entry=None):
    """A two-way frame: conftest.write_sample plus length_m per candidate and an optional meta["aug"].
    right_entry replaces the right route's first uv point (the two routes then enter the image apart)."""
    right = [right_entry or (256, 512), (370, 400), (256, 300)]
    sd = write_sample(tmp_path / name, left_uv=[(256, 512), (140, 400), (256, 300)], right_uv=right)
    meta = json.loads((sd / "meta.json").read_text())
    for c, n in zip(meta["candidates"], (len_left, len_right)):
        c["length_m"] = n
    if aug:
        meta["aug"] = aug
    (sd / "meta.json").write_text(json.dumps(meta))
    return sd


def test_twoway_label_rows_one_per_accepted_route(tmp_path):
    sd = twoway_sample(tmp_path, len_left=6.4, len_right=6.1)
    rows = d4.twoway_label_rows([sd])
    assert [r["habitat_meta"]["candidate_index"] for r in rows] == [0, 1]
    assert [r["id"] for r in rows] == [f"{sd.name}_r0", f"{sd.name}_r1"]
    assert rows[0]["image"] == [str(sd / "fpv_enhanced.png")]
    assert {r["habitat_meta"]["pair_id"] for r in rows} == {sd.name}
    assert [r["habitat_meta"]["side"] for r in rows] == ["left", "right"]
    assert {r["habitat_meta"]["kind"] for r in rows} == {"twoway"}


def test_twoway_view_lists_routes_and_uses_parent_for_yaw_copies(tmp_path):
    sd = twoway_sample(tmp_path, 6.4, 6.1)
    v = d4.twoway_view(sd)
    assert v["view_id"] == sd.name and v["scene_id"] == "scene_a"
    assert v["routes"] == [{"index": 0, "side": "left", "length_m": 6.4},
                           {"index": 1, "side": "right", "length_m": 6.1}]
    sd = twoway_sample(tmp_path, 6.4, 6.1, aug={"parent_sample_id": "scene_a_t000", "yaw_deg": 12.0},
                       name="scene_a_t000_y1")
    assert d4.twoway_view(sd)["view_id"] == "scene_a_t000"


# --- two-way records (Task 4): a pair of described routes + one no-description record of the shorter route ---

def test_twoway_records_pair_plus_shorter_notext(tmp_path):
    sd = twoway_sample(tmp_path, len_left=6.4, len_right=6.0)
    recs, n = d4.twoway_records(sd, {0: ("Go left of the sofa.", CHK), 1: ("Go right of the sofa.", CHK)}, split="train")
    by = {r["id"]: r for r in recs}
    a, b, z = by[f"{sd.name}_r0"], by[f"{sd.name}_r1"], by[f"{sd.name}_n"]
    assert a["habitat_meta"]["alt_path"] == json.loads(b["conversations"][1]["value"])["path"]
    assert z["conversations"][1]["value"] == b["conversations"][1]["value"]          # 6.0 < 6.4 -> right is shorter
    assert z["conversations"][0]["value"] == endpoints_prompt(*first_last(z))        # no text
    assert a["habitat_meta"]["rover_radius"] == 0.3
    assert n == {"described": 2, "notext": 1}


def test_twoway_records_meta_and_prompts(tmp_path):
    sd = twoway_sample(tmp_path, 6.4, 6.0)
    recs, _ = d4.twoway_records(sd, TEXTS, split="eval")
    a, b, z = recs
    for r, (text, _), side in ((a, TEXTS[0], "left"), (b, TEXTS[1], "right")):
        m = r["habitat_meta"]
        assert r["conversations"][0]["value"] == instruction_endpoints_prompt(*first_last(r), text)
        assert (m["kind"], m["pair_id"], m["side"], m["source"]) == ("twoway", sd.name, side, "twoway")
        assert m["desc_check"] == CHK and m["instruction"] == text and m["prompt_form"] == "d4_text"
    assert first_last(a) == first_last(b) and a["image"] == b["image"] == z["image"]
    m = z["habitat_meta"]
    assert (m["kind"], m["pair_id"], m["tie"], m["side"]) == ("twoway_notext", None, False, "right")
    assert m["alt_path"] == json.loads(a["conversations"][1]["value"])["path"]          # the longer route
    assert "desc_check" not in m and m["instruction"] is None and m["prompt_form"] == "d4_notext"
    assert z["id"] == f"{sd.name}_n" and m["rover_radius"] == 0.3 and m["goal_in_prompt"] is True


def test_tie_frame_no_notext_in_train_flagged_in_eval(tmp_path):
    sd = twoway_sample(tmp_path, 6.20, 6.00)                                          # 3.3% apart
    recs, n = d4.twoway_records(sd, TEXTS, split="train")
    assert "_n" not in {r["id"][-2:] for r in recs} and n["tie_no_notext"] == 1
    z = [r for r in d4.twoway_records(sd, TEXTS, split="eval")[0] if r["id"].endswith("_n")][0]
    assert z["habitat_meta"]["tie"] is True


def test_one_described_route_keeps_it_and_notext(tmp_path):                         # Review Focus 3
    recs, n = d4.twoway_records(twoway_sample(tmp_path, 6.4, 6.0), {0: ("Go left of the sofa.", CHK)}, split="eval")
    assert sorted(r["habitat_meta"]["kind"] for r in recs) == ["twoway", "twoway_notext"]


def test_no_described_route_keeps_notext(tmp_path):
    recs, n = d4.twoway_records(twoway_sample(tmp_path, 6.4, 6.0), {}, split="train")
    assert [r["habitat_meta"]["kind"] for r in recs] == ["twoway_notext"] and n == {"notext": 1}


def test_prompt_mismatch_drops_described_keeps_notext(tmp_path):                   # Review Focus 1
    sd = twoway_sample(tmp_path, 6.4, 6.0, right_entry=(300, 512))                  # routes enter at different points
    recs, n = d4.twoway_records(sd, TEXTS, split="train")
    assert n["prompt_mismatch"] == 1 and [r["habitat_meta"]["kind"] for r in recs] == ["twoway_notext"]


def test_same_text_drops_both_described(tmp_path):
    recs, n = d4.twoway_records(twoway_sample(tmp_path, 6.4, 6.0),
                                {0: ("Go straight ahead.", CHK), 1: ("Go straight ahead.", CHK)}, split="train")
    assert n["same_text"] == 1 and len(recs) == 1
    recs, n = d4.twoway_records(twoway_sample(tmp_path, 6.4, 6.0, name="scene_a_t001"),
                                {0: ("Go straight  ahead", CHK), 1: ("go straight ahead.", CHK)}, split="train")
    assert n["same_text"] == 1                                                      # same once normalized


def test_twoway_yaw_copy_never_in_eval_but_trained(tmp_path):
    sd = twoway_sample(tmp_path, 6.4, 6.0, aug={"parent_sample_id": "scene_a_t000", "yaw_deg": 12.0},
                       name="scene_a_t000_y1")
    recs, n = d4.twoway_records(sd, TEXTS, split="eval")
    assert recs == [] and n == {"eval_yaw_copy": 1}
    recs, _ = d4.twoway_records(sd, TEXTS, split="train")
    assert {r["habitat_meta"]["source"] for r in recs} == {"twoway_aug"} and all(map(d4.is_yaw_copy, recs))
    assert {r["id"] for r in recs} == {"scene_a_t000_y1_r0", "scene_a_t000_y1_r1", "scene_a_t000_y1_n"}


def test_twoway_records_accepted_pair_not_0_1_keeps_answer_side_text_alt_together(tmp_path):
    # real frames: 98.6% accept a pair other than (0, 1); here (2, 0), with an infeasible candidate 1 and a 4th one
    sd = write_sample(tmp_path / "scene_a_t007", left_uv=[(256, 512), (140, 400), (256, 300)],
                      right_uv=[(256, 512), (300, 380), (256, 300)], accepted=(2, 0), labels=("left", "right"),
                      extra=[([(256, 512), (390, 420), (256, 300)], "right", True),
                             ([(256, 512), (200, 450), (256, 300)], "left", False)])
    meta = json.loads((sd / "meta.json").read_text())
    for c, n in zip(meta["candidates"], (6.0, 9.9, 6.6, 8.0)):
        c["length_m"] = n
    (sd / "meta.json").write_text(json.dumps(meta))
    path_of = {i: json.loads(build_record(sd, framing="endpoints", candidate=i)["conversations"][1]["value"])["path"]
               for i in range(4)}
    assert len({json.dumps(p) for p in path_of.values()}) == 4                       # four distinct routes
    texts = {2: ("Go right of the sofa.", CHK), 0: ("Go left of the sofa.", CHK)}
    recs, n = d4.twoway_records(sd, texts, split="eval")
    assert n == {"described": 2, "notext": 1}
    by = {r["id"]: r for r in recs}
    assert set(by) == {"scene_a_t007_r2", "scene_a_t007_r0", "scene_a_t007_n"}
    for rid, ci, other, side in (("scene_a_t007_r2", 2, 0, "right"), ("scene_a_t007_r0", 0, 2, "left")):
        r, m = by[rid], by[rid]["habitat_meta"]
        assert json.loads(r["conversations"][1]["value"])["path"] == path_of[ci]
        assert m["side"] == side and m["instruction"] == texts[ci][0] and m["alt_path"] == path_of[other]
        assert r["conversations"][0]["value"] == instruction_endpoints_prompt(*first_last(r), texts[ci][0])
    z = by["scene_a_t007_n"]["habitat_meta"]                                         # 6.0 < 6.6: candidate 0
    assert json.loads(by["scene_a_t007_n"]["conversations"][1]["value"])["path"] == path_of[0]
    assert z["side"] == "left" and z["alt_path"] == path_of[2] and z["tie"] is False
    d4.assert_pairs(recs)


def test_twoway_records_build_failed_drops_frame(tmp_path):
    sd = twoway_sample(tmp_path, 6.4, 6.0)
    meta = json.loads((sd / "meta.json").read_text())
    meta["correct_path_in_fov"] = False                                             # build_record refuses
    (sd / "meta.json").write_text(json.dumps(meta))
    assert d4.twoway_records(sd, TEXTS, split="train") == ([], {"build_failed": 1})


def test_assert_no_conflicts():
    r = {"image": ["x.png"], "conversations": [{"value": "p"}, {"value": "a"}], "id": "1"}
    d4.assert_no_conflicts([r, {**r, "id": "2"}])                                    # same answer: fine
    d4.assert_no_conflicts([r, {**r, "id": "2", "image": ["y.png"], "conversations": [{"value": "p"}, {"value": "b"}]}])
    with pytest.raises(ValueError, match="1.*2"):
        d4.assert_no_conflicts([r, {**r, "id": "2", "conversations": [{"value": "p"}, {"value": "b"}]}])


def test_assert_pairs_differ_only_in_text(tmp_path):
    recs, _ = d4.twoway_records(twoway_sample(tmp_path, 6.4, 6.0), TEXTS, split="eval")
    d4.assert_pairs(recs)
    moved = copy.deepcopy(recs)
    start, goal = first_last(moved[1])
    moved[1]["conversations"][0]["value"] = instruction_endpoints_prompt(
        [0.6, 1.0, 1], goal, moved[1]["habitat_meta"]["instruction"])
    with pytest.raises(ValueError, match="beyond the text"):
        d4.assert_pairs(moved)
    same = copy.deepcopy(recs)
    same[1]["conversations"][0]["value"] = same[0]["conversations"][0]["value"]
    with pytest.raises(ValueError, match="same text"):
        d4.assert_pairs(same)


# --- one two-way route's text: compose row -> R2 re-check -> stop-clause cut ---

def _ev(stop_type="distance", events=(), obj=None):
    return {"id": "f_r0", "reason": None, "events": list(events), "stop": {"type": stop_type, "object": obj},
            "pose_xz": [0.0, 0.0], "heading_xz": [0.0, 1.0], "goal_xz": [0.0, 5.0]}


OBJECTS = {"o1": {"object_id": "o1", "polygon": [[0, 0], [10, 0], [10, 10]], "cells_xz": [[0.0, 2.0]]}}
TURN = {"type": "turn", "side": "left", "relation": None, "objects": [], "arc_m": 2.0,
        "turn_xz": [0.0, 2.0], "pre_heading_xz": [0.0, 1.0], "gt_lateral_m": 1.0}


def _row(text, passed=True):
    return {"id": "f_r0", "passed": passed, "description": text, "instruction_source": "cosmos"}


def test_ending_type_maps_every_in_view_stop_to_stop():
    for t in ("distance", "near", "after_last", "object", "wall", "place"):
        assert d4.ending_type({"type": t}) == "stop"
    assert d4.ending_type({"type": "behind"}) == "behind" and d4.ending_type({"type": "turn"}) == "turn"


def test_twoway_text_cuts_in_view_stop_and_keeps_behind():
    text, chk, why = d4.twoway_text(_ev(), _row("Go left of the sofa, then stop just past the lamp."), OBJECTS)
    assert (text, why) == ("Go left of the sofa.", "cut") and chk["ending"] == {"type": "none"}
    t = "Go left of the sofa, then proceed behind the table."
    text, chk, why = d4.twoway_text(_ev("behind", obj="o1"), _row(t), OBJECTS)
    assert (text, why) == (t, "kept") and chk["ending"] == {"type": "none"} and chk["pose_xz"] == [0.0, 0.0]
    assert d4.twoway_text(_ev(), _row("Stop just past the lamp."), OBJECTS) == (None, None, "emptied")


def test_twoway_text_reasons():
    assert d4.twoway_text(None, _row("Go left."), OBJECTS)[2] == "no_events_row"      # partial events, not a drop
    assert d4.twoway_text({**_ev(), "reason": "spur"}, _row("Go left."), OBJECTS)[2] == "not_described"
    assert d4.twoway_text(_ev(), None, OBJECTS)[2] == "unlabelled"
    assert d4.twoway_text(_ev(), _row(None, passed=False), OBJECTS)[2] == "rejected"


def test_twoway_text_recheck_r2():
    # a behind ending must say behind and never where it stops (ending_rejects)
    bad = "Go left of the sofa, then stop behind the table."
    assert d4.twoway_text(_ev("behind", obj="o1"), _row(bad), OBJECTS)[2] == "recheck_failed"
    # a turn the events do not have (turn_rejects), and a turn the text leaves out
    stray = "Go left of the sofa, then turn right, then stop just past the lamp."       # checked after the cut
    assert d4.twoway_text(_ev(), _row(stray), OBJECTS)[2] == "recheck_failed"
    assert d4.twoway_text(_ev("turn", events=[TURN]), _row("Go left of the sofa."), OBJECTS)[2] == "recheck_failed"
    assert d4.twoway_text(_ev("turn", events=[TURN]), _row("Go left of the sofa, then turn left."),
                          OBJECTS)[2] == "kept"


def test_twoway_final_text_is_the_text_twoway_text_keeps():
    # the audit page shows twoway_final_text; finalize builds from twoway_text: one code path for the text
    cases = [(_ev(), _row("Go left of the sofa, then stop just past the lamp.")),
             (_ev("behind", obj="o1"), _row("Go left of the sofa, then stop behind the table.")),
             (_ev("behind", obj="o1"), _row("Go left of the sofa, then proceed behind the table.")),
             (_ev(), _row("Stop just past the lamp.")), (None, _row("Go left.")), (_ev(), None)]
    for ev, row in cases:
        text, _, why = d4.twoway_text(ev, row, OBJECTS)
        assert d4.twoway_final_text(ev, row) == (text, why)


def test_texts_made_equal_by_the_cut_count_as_same(tmp_path):
    texts = {i: d4.twoway_text(_ev(), _row(t), OBJECTS)[:2] for i, t in enumerate((
        "Go left of the sofa, then stop just past the lamp.", "Go left of the sofa, then stop by the wall."))}
    recs, n = d4.twoway_records(twoway_sample(tmp_path, 6.4, 6.0), texts, split="train")
    assert n["same_text"] == 1 and [r["habitat_meta"]["kind"] for r in recs] == ["twoway_notext"]


# --- d3 eval: both forms of every view ---

def test_d3_eval_forms(d3_rec):
    assert d4.d3_eval_forms({**d3_rec, "habitat_meta": {**d3_rec["habitat_meta"], "kind": "opposite"}}) == (None, None)
    text_rec, notext_rec = d4.d3_eval_forms(d3_rec)
    assert text_rec["habitat_meta"]["instruction"] == "Go right of the white door."
    assert text_rec["conversations"][0]["value"] == instruction_endpoints_prompt(PATH[0], PATH[-1],
                                                                                 "Go right of the white door.")
    assert notext_rec["conversations"][0]["value"] == endpoints_prompt(PATH[0], PATH[-1])
    for r in (text_rec, notext_rec):
        assert r["habitat_meta"]["pair_id"] is None and r["habitat_meta"]["rover_radius"] == 0.5
    emptied = copy.deepcopy(d3_rec)
    emptied["habitat_meta"]["instruction"] = "Go right of the white door, then wait by the wall."
    text_rec, notext_rec = d4.d3_eval_forms(emptied)
    assert text_rec is None and notext_rec["habitat_meta"]["prompt_form"] == "d4_notext"


def test_is_yaw_copy(d3_rec):
    assert d4.is_yaw_copy(d3_rec)
    orig = copy.deepcopy(d3_rec)
    orig["habitat_meta"].update(parent_sample_id=None, source="original")
    assert not d4.is_yaw_copy(orig)
