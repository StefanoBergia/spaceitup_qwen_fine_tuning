"""prepare_habitat_d4.py: the rows stage lists the two-way routes and skips a root that does not exist yet."""
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest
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


# --- v0-names: the C1 chooser's per-object fallback is a copy of the V1 (Gemma n2) names ---

def _v1(labels, split, n):
    labels.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"{split}:b{i}", "name": f"obj{i}", "passed": True} for i in range(n)]
    (labels / f"names_{split}_V1_n2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def test_v0_names_copies_v1_rows_and_refuses_overwrite(tmp_path):
    labels = tmp_path / "labels"
    train, ev = _v1(labels, "train", 2), _v1(labels, "eval", 1)
    prep.stage_v0_names(Namespace(labels_dir=labels, force=False))
    for split, rows in (("train", train), ("eval", ev)):
        got = [json.loads(l) for l in (labels / f"names_{split}_V0.jsonl").read_text().splitlines()]
        assert got == rows
    with pytest.raises(SystemExit) as exc:
        prep.stage_v0_names(Namespace(labels_dir=labels, force=False))
    assert exc.value.code not in (0, None)
    prep.stage_v0_names(Namespace(labels_dir=labels, force=True))      # --force overwrites


def test_v0_names_missing_v1_fails_without_writing(tmp_path):
    labels = tmp_path / "labels"
    _v1(labels, "train", 1)                                            # eval V1 absent
    with pytest.raises(SystemExit):
        prep.stage_v0_names(Namespace(labels_dir=labels, force=False))
    assert not list(labels.glob("*_V0.jsonl"))


def test_choose_rows_serve_as_compose_names():
    from rover_vlm.descriptions import name_rows_split
    named, rejected = name_rows_split([
        {"id": "f:b1", "name": "sofa", "passed": True, "name_source": ["V2"]},
        {"id": "f:b2", "name": None, "passed": False, "name_source": ["V0_fallback"]}])
    assert named == {"f:b1": "sofa"} and rejected == {"f:b2"}


# --- label_descriptions.sbatch: d4 round + compose-only C1 names (never sourced: it probes ports and serves) ---

LAUNCHER = Path(__file__).resolve().parent.parent / "slurm" / "label_descriptions.sbatch"


def _round_case():
    return next(l for l in LAUNCHER.read_text().splitlines() if l.startswith('case "$ROUND" in'))


def _check_round(value):
    import subprocess
    r = subprocess.run(["bash", "-c", f'ROUND={value}; {_round_case()}'], capture_output=True, text=True)
    return r.returncode, r.stdout


def test_launcher_round_case_accepts_d4_rejects_others():
    for ok in ("d1", "d2", "d3", "d4"):
        assert _check_round(ok)[0] == 0
    code, out = _check_round("d5")
    assert code == 1 and "ROUND must be d1, d2, d3 or d4" in out


def test_launcher_syntax_and_d4_c1_wiring():
    import subprocess
    assert subprocess.run(["bash", "-n", str(LAUNCHER)]).returncode == 0
    text = LAUNCHER.read_text()
    assert 'OUT="${OUT:-outputs/instr_labels_v3}"' in text
    assert 'names_${split}_C1_n2.jsonl' in text or 'names_${s}_C1_n2.jsonl' in text
    assert 'c1) SFX="_c1"' in text and 'desc_${tag}${SFX}_${ROUND}.jsonl' in text   # -> desc_gate_c1_d4.jsonl
