"""prepare_habitat_d4.py: the rows stage lists the two-way routes and skips a root that does not exist yet."""
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

from conftest import write_sample

_SPEC = importlib.util.spec_from_file_location(
    "prepare_habitat_d4", Path(__file__).resolve().parent.parent / "scripts" / "prepare_habitat_d4.py")
prep = importlib.util.module_from_spec(_SPEC)
sys.modules["prepare_habitat_d4"] = prep
_SPEC.loader.exec_module(prep)

UV = dict(left_uv=[(256, 512), (140, 400), (256, 300)], right_uv=[(256, 512), (370, 400), (256, 300)])


def _root(tmp_path):
    root = tmp_path / "twoway_r030"
    write_sample(root / "train" / "scene_a" / "samples" / "scene_a_t000", **UV)
    write_sample(root / "val" / "scene_b" / "samples" / "scene_b_t000", **UV)
    return root


def _run(tmp_path, monkeypatch, roots, originals_only=False):
    monkeypatch.setattr(prep, "TWOWAY_ROOTS", roots)
    out, labels = tmp_path / "out", tmp_path / "labels"
    prep.stage_rows(Namespace(out_dir=out, labels_dir=labels, originals_only=originals_only))
    return out, labels


def test_rows_stage_skips_a_missing_root(tmp_path, monkeypatch, capsys):
    out, labels = _run(tmp_path, monkeypatch, (_root(tmp_path), tmp_path / "absent"))
    text = capsys.readouterr().out
    assert "missing root" in text and "absent" in text
    train = json.loads((out / "labelset_train.json").read_text())
    ev = json.loads((out / "labelset_eval.json").read_text())
    assert [r["id"] for r in train] == ["scene_a_t000_r0", "scene_a_t000_r1"]
    assert [r["id"] for r in ev] == ["scene_b_t000_r0", "scene_b_t000_r1"]
    assert labels.is_dir()


def test_rows_stage_never_lists_aug_val(tmp_path, monkeypatch, capsys):
    aug = tmp_path / "twoway_r030_aug"
    write_sample(aug / "train" / "scene_a" / "samples" / "scene_a_t000_y1", **UV)
    write_sample(aug / "val" / "scene_b" / "samples" / "scene_b_t000_y1", **UV)
    out, _ = _run(tmp_path, monkeypatch, (_root(tmp_path), aug))
    assert "skipped by design" in capsys.readouterr().out
    train = {r["id"] for r in json.loads((out / "labelset_train.json").read_text())}
    ev = {r["id"] for r in json.loads((out / "labelset_eval.json").read_text())}
    assert "scene_a_t000_y1_r0" in train and len(ev) == 2


def test_originals_only_restricts_both_splits(tmp_path, monkeypatch):
    aug = tmp_path / "twoway_r030_aug"
    write_sample(aug / "train" / "scene_a" / "samples" / "scene_a_t000_y1", **UV)
    out, _ = _run(tmp_path, monkeypatch, (_root(tmp_path), aug), originals_only=True)
    train = json.loads((out / "labelset_train.json").read_text())
    assert len(train) == 2
