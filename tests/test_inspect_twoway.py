"""inspect_twoway: the pilot summary (no sample files needed)."""
import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "inspect_twoway", Path(__file__).resolve().parent.parent / "scripts" / "inspect_twoway.py")
itw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(itw)


def _row(gap):
    return {"sample_id": "s", "n_accepted": 2, "entry_gap": gap, "reasons": ["ok", "ok"], "frac_in_fov": [0.9, 0.8]}


def test_shared_entry_rate_counts_a_route_that_never_enters_as_not_shared():
    s = itw.summarize([_row(0.01), _row(0.02), _row(None), _row(0.3)], {})
    assert s["shared_entry_rate"] == 0.5          # 2 of 4, not 2 of 3


def test_summary_sums_report_rejects():
    reports = {"a": {"n_samples": 3, "two_way": {"planner_rejects": {"one_sided": 2}}},
               "b": {"n_samples": 0, "two_way": {"planner_rejects": {"one_sided": 1, "same_side": 1}}}}
    s = itw.summarize([_row(0.0)], reports)
    assert s["two_way_rejects"]["planner_rejects"] == {"one_sided": 3, "same_side": 1}
    assert s["scenes_with_samples"] == 1 and s["report_samples"] == 3
