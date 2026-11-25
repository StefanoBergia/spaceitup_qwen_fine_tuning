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
