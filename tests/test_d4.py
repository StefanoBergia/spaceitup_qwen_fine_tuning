"""d4 records (spec 2026-11-25-d4-dataset-training-design.md): the stop-clause cut and the d3 records in d4 form."""
import copy
import json

import pytest

from conftest import write_sample
from rover_vlm import d4
from rover_vlm.habitat_data import endpoints_prompt, instruction_endpoints_prompt

PATH = [[1.0, 0.943, 1], [0.8, 0.7, 1], [0.739, 0.613, 0]]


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


def twoway_sample(tmp_path, len_left, len_right, aug=None, name="scene_a_t000"):
    """A two-way frame: conftest.write_sample plus length_m per candidate and an optional meta["aug"]."""
    sd = write_sample(tmp_path / name, left_uv=[(256, 512), (140, 400), (256, 300)],
                      right_uv=[(256, 512), (370, 400), (256, 300)])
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
