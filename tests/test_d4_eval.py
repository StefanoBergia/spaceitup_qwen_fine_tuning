"""Two-way eval metrics: shorter-route rate and through-the-obstacle rate on d4 records."""
import pytest

from rover_vlm.eval import aggregate_twoway_metrics, through_obstacle

A = [[0.5, 1.0, 1], [0.5, 0.8, 1], [0.3, 0.6, 1], [0.3, 0.4, 1], [0.5, 0.2, 1]]    # round the left
B = [[0.5, 1.0, 1], [0.5, 0.8, 1], [0.7, 0.6, 1], [0.7, 0.4, 1], [0.5, 0.2, 1]]    # round the right
LINE = [[0.5, 1.0, 1], [0.5, 0.2, 1]]


def notext(pred, gt, alt, tie, kind="twoway_notext"):
    return {"id": 0, "parsed": {"path": pred} if pred else None, "gt": {"path": gt},
            "habitat_meta": {"kind": kind, "alt_path": alt, "tie": tie, "pair_id": None}}


def test_through_obstacle_gt_routes_false_straight_line_true():
    assert not through_obstacle(A, A, B) and not through_obstacle(B, A, B)
    assert through_obstacle(LINE, A, B)


def test_notext_rates_with_tie_and_unparsed():
    recs = [notext(B, B, A, False), notext(A, B, A, False),
            notext(None, B, A, False), notext(B, B, A, True)]
    m = aggregate_twoway_metrics(recs)["notext"]
    assert m["shorter_rate"] == pytest.approx(1 / 3) and m["n_unparsed"] == 1
    assert m["through_rate"] == 0.0 and m["n_ties"] == 1
    assert m["n"] == 4 and m["shorter_rate_ties"] == 1.0 and m["n_unparsed_nontie"] == 1


def test_described_through_rate_and_absent_parts():
    assert aggregate_twoway_metrics([]) is None
    rec = notext(LINE, A, B, None, kind="twoway")
    out = aggregate_twoway_metrics([rec, notext(A, A, B, None, kind="twoway")])
    assert out["notext"] is None and out["described"] == {"n": 2, "through_rate": 0.5}


def test_route_nudged_inward_is_not_through_and_one_point_path_is_not():
    a = [[0.5, 1.0, 1], [0.5, 0.8, 1], [0.2, 0.6, 1], [0.2, 0.4, 1], [0.5, 0.2, 1]]
    b = [[0.5, 1.0, 1], [0.5, 0.8, 1], [0.8, 0.6, 1], [0.8, 0.4, 1], [0.5, 0.2, 1]]
    nudged = [a[0], a[1], [0.23, 0.6, 1], [0.23, 0.4, 1], a[4]]
    assert not through_obstacle(nudged, a, b)
    assert not through_obstacle([[0.5, 0.6, 1]], a, b)
    assert not through_obstacle([[0.5, 0.6, 1], [0.5, 0.6, 1]], a, b)


# --- report page (scripts/visualize_d4.py) ---
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("visualize_d4", Path(__file__).parent.parent / "scripts" / "visualize_d4.py")
vd4 = importlib.util.module_from_spec(_spec)


def _load():
    _spec.loader.exec_module(vd4)


def test_paired_diff_ci_known_difference_and_identical():
    _load()
    groups = {f"{s}{i}": s for s in "xyz" for i in range(4)}
    b = {k: 0.0 for k in groups}
    a = {k: (1.0 if g == "x" else 0.5 if g == "y" else 0.0) for k, g in groups.items()}
    mean, lo, hi = vd4.paired_diff_ci(a, b, groups)
    assert mean == pytest.approx(0.5)
    assert lo <= mean <= hi and hi > lo
    assert vd4.paired_diff_ci(b, dict(b), groups) == (0.0, 0.0, 0.0)


def test_paired_diff_ci_uses_only_common_keys():
    _load()
    groups = {"a": "s1", "b": "s2", "c": "s3"}
    mean, _, _ = vd4.paired_diff_ci({"a": 1.0, "b": 1.0}, {"b": 0.0, "c": 5.0}, groups)
    assert mean == pytest.approx(1.0)


def _row(id_, pred, gt, alt, kind, scene, pair_id=None, side=None, tie=None, err=0.01):
    return {"id": id_, "generated": str(pred), "parsed": {"path": pred} if pred else None,
            "gt": {"path": gt, "goal": gt[-1]}, "metrics": {"mean_point_error": err} if pred else None,
            "habitat_meta": {"scene_id": scene, "kind": kind, "pair_id": pair_id, "side": side,
                             "alt_path": alt, "tie": tie, "instruction": f"go {side}"}}


def test_build_page_from_synthetic_dir_with_missing_set(tmp_path):
    _load()
    root = tmp_path / "eval_d4"
    for tag, good in (("d4", True), ("d3", False)):          # r4 missing everywhere
        pairs, nt = [], []
        for i, scene in enumerate(["s1", "s2", "s3"]):
            for side, gt, alt in (("left", A, B), ("right", B, A)):
                pred = gt if good else A
                pairs.append(_row(f"p{i}{side}", pred, gt, alt, "twoway", scene, f"pair{i}", side))
            nt.append(_row(f"n{i}", B if good else LINE, B, A, "twoway_notext", scene, tie=False))
        for set_, rows in (("eval_d4_pairs", pairs), ("eval_d4_notext_twoway", nt)):   # d3 sets: absent
            d = root / set_ / tag
            d.mkdir(parents=True)
            (d / "predictions.json").write_text(json.dumps(rows))
    page = vd4.build_page(root, tmp_path / "no_data")
    assert "not run yet" in page and "<html" in page
    assert "100.0%" in page and "0.0%" in page          # d4 pair success 100%, d3's 0%
    assert "batch layout" in page
    assert vd4.build_page(tmp_path / "empty", tmp_path / "no_data").count("not run yet") >= 4
