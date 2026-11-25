"""prepare_habitat_d4.py: the rows stage lists the two-way routes and skips a root that does not exist yet; v0-names;
the compose launcher's d4 round; finalize assembles the d4 train and eval files."""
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


def test_launcher_gate_echo_prints_the_full_resubmit_line():
    # run as printed, the old line (no ROUND / DATA / OUT) composed d1 routes into outputs/instr_labels_v3
    import subprocess
    line = next(l.strip() for l in LAUNCHER.read_text().splitlines() if "gate labelled" in l)
    def echo(env):
        return subprocess.run(["bash", "-c", f"{env}; {line}"], capture_output=True, text=True).stdout.strip()
    out = echo("ROUND=d4 D=data/prepared_habitat_d4 OUT=outputs/instr_labels_d4 NAMER=c1")
    assert out.endswith("ROUND=d4 DATA=data/prepared_habitat_d4 OUT=outputs/instr_labels_d4 NAMER=c1 "
                        "STAGE=full sbatch slurm/label_descriptions.sbatch"), out
    out = echo("ROUND=d1 D=data/prepared_habitat_instr_v2 OUT=outputs/instr_labels_v3 NAMER=cosmos")
    assert out.endswith("ROUND=d1 DATA=data/prepared_habitat_instr_v2 OUT=outputs/instr_labels_v3 "
                        "STAGE=full sbatch slurm/label_descriptions.sbatch"), out


def test_launcher_syntax_and_d4_c1_wiring():
    import subprocess
    assert subprocess.run(["bash", "-n", str(LAUNCHER)]).returncode == 0
    text = LAUNCHER.read_text()
    assert 'OUT="${OUT:-outputs/instr_labels_v3}"' in text
    assert 'names_${split}_C1_n2.jsonl' in text or 'names_${s}_C1_n2.jsonl' in text
    assert 'c1) SFX="_c1"' in text and 'desc_${tag}${SFX}_${ROUND}.jsonl' in text   # -> desc_gate_c1_d4.jsonl


# --- finalize: d3 records in d4 form + two-way records -> train_d4.json, four eval files, meta_d4.json ---

from rover_vlm import d4  # noqa: E402

D3_PATH = [[0.5, 1.0, 1], [0.5, 0.8, 1], [0.5, 0.6, 1]]
D3_TEXT = "Go right of the white door, then stop by the wall."
EVAL_FILES = ("eval_d4_pairs", "eval_d4_notext_twoway", "eval_d4_d3_text", "eval_d4_d3_notext")
LEFT_TEXT, RIGHT_TEXT = "Go left of the sofa, then stop just past the lamp.", "Go right of the sofa, then proceed behind the table."


def _frame(sd, scene, lengths, aug=None):
    """A two-way frame in `scene` (write_sample + length_m per route + optional meta["aug"])."""
    write_sample(sd, **UV)
    meta = json.loads((sd / "meta.json").read_text())
    meta["scene_id"] = scene
    for c, n in zip(meta["candidates"], lengths):
        c["length_m"] = n
    if aug:
        meta["aug"] = aug
    (sd / "meta.json").write_text(json.dumps(meta))
    return sd


def _event(row):
    """Route 0 ends at an in-view stop (its stop clause is cut), route 1 behind object o1 (its text is kept)."""
    ci = row["habitat_meta"]["candidate_index"]
    stop = {"type": "distance", "object": None} if ci == 0 else {"type": "behind", "object": "o1"}
    return {"id": row["id"], "reason": None, "events": [], "stop": stop, "candidate_index": ci,
            "pair_id": row["habitat_meta"]["pair_id"], "pose_xz": [0.0, 0.0], "heading_xz": [0.0, 1.0],
            "goal_xz": [0.0, 5.0]}


def _d3(rid, scene, kind="instructed", parent=None):
    sid = rid.rsplit("_", 1)[0]
    return {"id": rid, "image": [f"/d3/{sid}/fpv_enhanced.png"],
            "conversations": [{"from": "human", "value": "d3 prompt"},
                              {"from": "gpt", "value": json.dumps({"path": D3_PATH}, separators=(",", ":"))}],
            "habitat_meta": {"kind": kind, "pair_id": f"{sid}_pair", "sample_id": sid, "parent_sample_id": parent,
                             "scene_id": scene, "source": "augmented" if parent else "original",
                             "instruction": D3_TEXT, "instruction_source": "cosmos",
                             "desc_check": {"events": [], "ending": {"type": "stop"}}}}


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _finalize_inputs(tmp_path, monkeypatch, compose=True, aug_in_labelset=True):
    """2 train frames (scene_a: an original + its yaw copy, whose route 1 the compose job rejected) and 2 eval frames
    (scene_b: an original + a yaw copy that slipped into the labelset); a v5 dir with 1 d3 train record (scene_c)
    and 3 d3 eval records (scene_d: a labelled route, its opposite, a yaw copy). TWOWAY_ROOTS -> the two tmp roots;
    labelset_meta.json and events_meta.json as complete rows and events runs write them. aug_in_labelset=False: the
    train labelset as `rows` lists it before twoway_r030_aug exists (originals only), the yaw copy still on disk."""
    root, aug_root = tmp_path / "twoway_r030", tmp_path / "twoway_r030_aug"
    monkeypatch.setattr(prep, "TWOWAY_ROOTS", (root, aug_root))
    aug = lambda parent: {"parent_sample_id": parent, "yaw_deg": 12.0}         # noqa: E731
    dirs = {"train": [_frame(root / "train/scene_a/samples/scene_a_t000", "scene_a", (6.4, 6.0)),
                      _frame(aug_root / "train/scene_a/samples/scene_a_t000_y1", "scene_a", (6.4, 6.0),
                             aug("scene_a_t000"))],
            "eval": [_frame(root / "val/scene_b/samples/scene_b_t000", "scene_b", (6.0, 6.5)),
                     _frame(aug_root / "val/scene_b/samples/scene_b_t000_y1", "scene_b", (6.0, 6.5),
                            aug("scene_b_t000"))]}
    frames = {"twoway_r030/train": 1, "twoway_r030/val": 1, "twoway_r030_aug/train": 1}
    if not aug_in_labelset:
        dirs["train"] = dirs["train"][:1]
        del frames["twoway_r030_aug/train"]
    out, labels, v5 = tmp_path / "out", tmp_path / "labels", tmp_path / "v5"
    out.mkdir()
    n_rows = {}
    for split, sds in dirs.items():
        rows = d4.twoway_label_rows(sds)
        n_rows[split] = len(rows)
        (out / f"labelset_{split}.json").write_text(json.dumps(rows))
        _write_jsonl(out / f"events_{split}.jsonl", [_event(r) for r in rows])
        _write_jsonl(out / f"objects_{split}.jsonl",
                     [{"object_id": "o1", "polygon": [[0, 0], [9, 0], [9, 9]], "cells_xz": [[0.0, 2.0]]}])
        if compose:
            _write_jsonl(labels / f"desc_{split}_c1_d4.jsonl", [
                {"id": r["id"], "pair_id": r["habitat_meta"]["pair_id"], "kind": "twoway",
                 "passed": r["id"] != "scene_a_t000_y1_r1", "instruction_source": "cosmos", "rejects": [],
                 "description": LEFT_TEXT if r["habitat_meta"]["candidate_index"] == 0 else RIGHT_TEXT}
                for r in rows])
    (out / "labelset_meta.json").write_text(json.dumps(
        {"originals_only": not aug_in_labelset, "frames": frames, "rows": n_rows, "missing_roots": []}))
    (out / "events_meta.json").write_text(json.dumps(
        {"schema": "d2-endings", "limit": None, **{s: {"labelset_rows": n} for s, n in n_rows.items()}}))
    v5.mkdir()
    (v5 / "train_desc.json").write_text(json.dumps([_d3("scene_c_c000_R", "scene_c")]))
    (v5 / "eval_desc_entry.json").write_text(json.dumps([
        _d3("scene_d_c000_R", "scene_d"), _d3("scene_d_c000_L", "scene_d", kind="opposite"),
        _d3("scene_d_c000_y1_R", "scene_d", parent="scene_d_c000")]))
    return Namespace(out_dir=out, labels_dir=labels, d3_dir=v5, allow_missing=False, allow_partial_events=False,
                     originals_only=False)


def _load(args, stem):
    return json.loads((args.out_dir / f"{stem}.json").read_text())


def test_finalize_writes_all_files_and_eval_has_no_yaw(tmp_path, monkeypatch):
    args = _finalize_inputs(tmp_path, monkeypatch)
    prep.stage_finalize(args)
    written = {p.name for p in args.out_dir.glob("*d4*.json")}
    assert written == {"train_d4.json", "meta_d4.json", *(f"{f}.json" for f in EVAL_FILES)}
    train, evals, meta = _load(args, "train_d4"), {f: _load(args, f) for f in EVAL_FILES}, _load(args, "meta_d4")

    # eval files: originals only, and none shares a scene with train
    eval_recs = [r for rs in evals.values() for r in rs]
    assert eval_recs and not [r["id"] for r in eval_recs if "_y" in r["id"] or d4.is_yaw_copy(r)]
    assert {r["habitat_meta"]["scene_id"] for r in train} == {"scene_a", "scene_c"}
    assert {r["habitat_meta"]["scene_id"] for r in eval_recs} == {"scene_b", "scene_d"}

    # train: both two-way frames (yaw copies are trained on; its rejected route 1 loses only its own record) + d3
    assert sorted(r["id"] for r in train) == sorted([
        "scene_a_t000_r0", "scene_a_t000_r1", "scene_a_t000_n", "scene_a_t000_y1_r0", "scene_a_t000_y1_n",
        "scene_c_c000_R"])
    assert {r["habitat_meta"]["source"] for r in train if r["id"].startswith("scene_a_t000_y1")} == {"twoway_aug"}

    # eval pairs: the cut text (in-view stop) and the kept behind text, same prompt but the text
    pairs = evals["eval_d4_pairs"]
    assert [r["id"] for r in pairs] == ["scene_b_t000_r0", "scene_b_t000_r1"]
    assert [r["habitat_meta"]["instruction"] for r in pairs] == ["Go left of the sofa.", RIGHT_TEXT]
    assert {r["habitat_meta"]["instruction_source"] for r in pairs} == {"cosmos"}
    assert all(r["habitat_meta"]["desc_check"]["ending"] == {"type": "none"} for r in pairs)
    d4.assert_pairs(pairs)
    (z,) = evals["eval_d4_notext_twoway"]
    assert z["id"] == "scene_b_t000_n" and z["conversations"][1] == pairs[0]["conversations"][1]   # left is shorter

    # d3 eval: the labelled route only, in both forms; no pair_id survives
    assert [r["id"] for r in evals["eval_d4_d3_text"]] == ["scene_d_c000_R"]
    assert [r["id"] for r in evals["eval_d4_d3_notext"]] == ["scene_d_c000_R"]
    assert evals["eval_d4_d3_text"][0]["habitat_meta"]["instruction"] == "Go right of the white door."
    assert not [r for r in train + eval_recs if r["habitat_meta"]["kind"] in ("instructed", "opposite")
                and r["habitat_meta"]["pair_id"]]

    assert meta["files"] == {"train_d4": 6, "eval_d4_pairs": 2, "eval_d4_notext_twoway": 1,
                             "eval_d4_d3_text": 1, "eval_d4_d3_notext": 1}
    tw = meta["twoway"]
    assert tw["eval"]["records"] == {"eval_yaw_copy": 1, "described": 2, "notext": 1}
    assert tw["train"]["routes"] == {"cut": 2, "kept": 1, "rejected": 1}
    assert tw["train"]["records"] == {"described": 3, "notext": 2} and tw["eval"]["pairs"] == 1
    assert meta["d3"]["eval"] == {"yaw_copy": 1, "opposite": 1, "text": 1, "notext": 1}
    assert sum(meta["d3"]["train"]["reasons"].values()) == 1
    assert meta["checks"] == {"no_conflicts": True, "pairs_differ_only_in_text": True, "scene_disjoint": True,
                              "eval_originals_only": True}
    # per-root frame counts: the labelset holds every root's frames (twoway_r030_aug/val is never compared, R5)
    assert meta["labelset"]["frames"] == {"twoway_r030/train": {"labelset": 1, "on_disk": 1},
                                          "twoway_r030/val": {"labelset": 1, "on_disk": 1},
                                          "twoway_r030_aug/train": {"labelset": 1, "on_disk": 1}}
    assert meta["labelset"]["originals_only"] is False and meta["labelset"]["mismatch"] == []
    assert meta["events"] == {"limit": None, "labelset_rows": {"train": 4, "eval": 4}, "problems": []}


def test_finalize_missing_compose_rows_need_allow_missing(tmp_path, monkeypatch):
    args = _finalize_inputs(tmp_path, monkeypatch, compose=False)
    with pytest.raises(SystemExit) as exc:
        prep.stage_finalize(args)
    assert "--allow-missing" in str(exc.value) and not (args.out_dir / "train_d4.json").exists()
    args.allow_missing = True
    prep.stage_finalize(args)
    assert _load(args, "eval_d4_pairs") == [] and len(_load(args, "eval_d4_notext_twoway")) == 1
    assert _load(args, "meta_d4")["twoway"]["train"]["routes"] == {"unlabelled": 4}


# --- finalize guards: partial / smoke events (finding 1) and a labelset without the yaw copies (finding 2) ---

class _SerialPool:
    """multiprocessing.Pool stand-in: map in this process (the fake event_row is a lambda)."""
    def __init__(self, n):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, it, chunksize=1):
        return list(map(fn, it))


def test_events_stage_records_limit_and_labelset_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "Pool", _SerialPool)
    monkeypatch.setattr(prep, "event_row", lambda rec, stops: {
        "id": rec["id"], "reason": None, "events": [], "stop": {"type": "distance"}, "pair_id": "p", "objects": {}})
    d = tmp_path / "d4"
    d.mkdir()
    for name, n in (("train", 5), ("eval", 3)):
        (d / f"labelset_{name}.json").write_text(json.dumps([{"id": f"{name}{i}"} for i in range(n)]))
    prep.stage_events(Namespace(out_dir=d, limit=2))
    meta = json.loads((d / "events_meta.json").read_text())
    assert meta["limit"] == 2 and meta["train"]["labelset_rows"] == 5 and meta["eval"]["labelset_rows"] == 3
    assert meta["train"]["records"] == 2
    prep.stage_events(Namespace(out_dir=d, limit=0))
    meta = json.loads((d / "events_meta.json").read_text())
    assert meta["limit"] is None and meta["train"]["records"] == meta["train"]["labelset_rows"] == 5


def _refused(args, *words):
    with pytest.raises(SystemExit) as exc:
        prep.stage_finalize(args)
    msg = str(exc.value)
    assert all(w in msg for w in words), msg
    assert not (args.out_dir / "train_d4.json").exists() and not (args.out_dir / "meta_d4.json").exists()
    return msg


def _events_meta(args, **kw):
    p = args.out_dir / "events_meta.json"
    m = json.loads(p.read_text())
    m.update(kw)
    p.write_text(json.dumps(m))


def test_finalize_refuses_smoke_or_stale_events(tmp_path, monkeypatch):
    args = _finalize_inputs(tmp_path, monkeypatch)
    _events_meta(args, limit=200)                                          # events --limit 200 (the smoke run)
    _refused(args, "--limit 200", "--allow-partial-events")
    _events_meta(args, limit=None, train={"records": 4})                   # a meta written before the guard existed
    _refused(args, "train", "labelset_rows", "--allow-partial-events")
    _events_meta(args, train={"labelset_rows": 3})                         # labelset rebuilt after the events run
    _refused(args, "train", "3", "4", "--allow-partial-events")
    (args.out_dir / "events_meta.json").unlink()
    _refused(args, "events_meta.json", "--allow-partial-events")


def test_finalize_allow_partial_events_records_the_problems(tmp_path, monkeypatch):
    args = _finalize_inputs(tmp_path, monkeypatch)
    _events_meta(args, limit=200)
    args.allow_partial_events = True
    prep.stage_finalize(args)
    assert _load(args, "meta_d4")["events"]["limit"] == 200
    assert any("--limit 200" in p for p in _load(args, "meta_d4")["events"]["problems"])


def test_finalize_refuses_labelset_rows_without_an_events_row(tmp_path, monkeypatch):
    args = _finalize_inputs(tmp_path, monkeypatch)
    ev = (args.out_dir / "events_train.jsonl").read_text().splitlines()
    (args.out_dir / "events_train.jsonl").write_text("\n".join(ev[:2]) + "\n")     # 2 of the 4 routes
    args.allow_missing = True                                                       # not the flag for this
    _refused(args, "train", "2 of 4", "no events row", "--allow-partial-events")
    args.allow_partial_events = True
    prep.stage_finalize(args)
    routes = _load(args, "meta_d4")["twoway"]["train"]["routes"]
    assert routes["no_events_row"] == 2 and "not_described" not in routes


def test_rows_records_frames_per_root_and_split(tmp_path, monkeypatch):
    aug = tmp_path / "twoway_r030_aug"
    write_sample(aug / "train" / "scene_a" / "samples" / "scene_a_t000_y1", **UV)
    write_sample(aug / "train" / "scene_a" / "samples" / "scene_a_t000_y2", **UV)
    write_sample(aug / "val" / "scene_b" / "samples" / "scene_b_t000_y1", **UV)
    out, _ = _run(tmp_path, monkeypatch, (_root(tmp_path), aug, tmp_path / "absent"))
    m = json.loads((out / "labelset_meta.json").read_text())
    assert m["frames"] == {"twoway_r030/train": 1, "twoway_r030/val": 1, "twoway_r030_aug/train": 2}
    assert m["rows"] == {"train": 6, "eval": 2} and m["originals_only"] is False
    assert m["missing_roots"] == [str(tmp_path / "absent")]


def test_labelset_from_rows_passes_the_root_check_and_originals_only_needs_the_flag(tmp_path, monkeypatch):
    aug = tmp_path / "twoway_r030_aug"
    write_sample(aug / "train" / "scene_a" / "samples" / "scene_a_t000_y1", **UV)
    roots = (_root(tmp_path), aug)
    out, labels = _run(tmp_path, monkeypatch, roots)
    args = Namespace(out_dir=out, labels_dir=labels, originals_only=False)
    labelsets = {n: json.loads((out / f"labelset_{n}.json").read_text()) for n in ("train", "eval")}
    got = prep.check_labelset_roots(args, labelsets)
    assert got["mismatch"] == [] and got["frames"]["twoway_r030_aug/train"] == {"labelset": 1, "on_disk": 1}
    out, labels = _run(tmp_path, monkeypatch, roots, originals_only=True)       # rows --originals-only
    labelsets = {n: json.loads((out / f"labelset_{n}.json").read_text()) for n in ("train", "eval")}
    with pytest.raises(SystemExit, match="twoway_r030_aug/train.*--originals-only"):
        prep.check_labelset_roots(args, labelsets)
    args.originals_only = True
    assert prep.check_labelset_roots(args, labelsets)["mismatch"] == ["twoway_r030_aug/train"]


def test_finalize_refuses_a_labelset_without_the_yaw_copies(tmp_path, monkeypatch):
    args = _finalize_inputs(tmp_path, monkeypatch, aug_in_labelset=False)
    msg = _refused(args, "twoway_r030_aug/train", "--originals-only")
    assert "0" in msg and "1" in msg                                                # labelset 0, on disk 1
    args.originals_only = True
    prep.stage_finalize(args)
    meta = _load(args, "meta_d4")
    assert meta["labelset"]["frames"]["twoway_r030_aug/train"] == {"labelset": 0, "on_disk": 1}
    assert meta["labelset"]["originals_only"] is True and meta["labelset"]["mismatch"] == ["twoway_r030_aug/train"]
    assert not [r for r in _load(args, "train_d4") if r["habitat_meta"].get("source") == "twoway_aug"]


def test_finalize_refuses_when_no_yaw_copies_exist_yet(tmp_path, monkeypatch):
    # today: twoway_r030_aug does not exist, so `rows` gives originals only -- training without them needs the flag
    args = _finalize_inputs(tmp_path, monkeypatch, aug_in_labelset=False)
    monkeypatch.setattr(prep, "TWOWAY_ROOTS", (tmp_path / "twoway_r030", tmp_path / "not_there_yet"))
    _refused(args, "not_there_yet/train", "--originals-only")
    args.originals_only = True
    prep.stage_finalize(args)


def test_finalize_refuses_missing_original_frames_even_with_originals_only(tmp_path, monkeypatch):
    args = _finalize_inputs(tmp_path, monkeypatch)
    _frame(tmp_path / "twoway_r030/train/scene_a/samples/scene_a_t001", "scene_a", (6.4, 6.0))   # rendered after rows
    args.originals_only = True
    _refused(args, "twoway_r030/train", "rerun")


def test_finalize_refuses_without_or_with_a_stale_labelset_meta(tmp_path, monkeypatch):
    args = _finalize_inputs(tmp_path, monkeypatch)
    p = args.out_dir / "labelset_meta.json"
    m = json.loads(p.read_text())
    p.write_text(json.dumps({**m, "rows": {"train": 2, "eval": 4}}))               # labelset rewritten after rows
    _refused(args, "labelset_train.json", "rerun")
    p.rename(args.out_dir / "labelset_meta.old")
    _refused(args, "labelset_meta.json", "rerun")


# --- the d4 label-audit page (scripts/audit_instruction_labels.py --mode d4) ---------------------------------------

def _audit():
    spec = importlib.util.spec_from_file_location(
        "audit_instruction_labels", Path(__file__).resolve().parent.parent / "scripts" / "audit_instruction_labels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gate_rows(frames, passed=lambda fi, ri: True):
    """Gate-file rows (and matching events rows) for `frames` two-way frames of two routes."""
    desc, ev = [], []
    for fi in range(frames):
        for ri in (1, 2):
            rid = f"f{fi:03d}_r{ri}"
            desc.append({"id": rid, "pair_id": f"f{fi:03d}", "kind": "twoway", "passed": passed(fi, ri),
                         "description": LEFT_TEXT, "instruction_source": "cosmos", "rejects": []})
            ev.append({"id": rid, "pair_id": f"f{fi:03d}", "reason": None, "stop": {"type": "distance", "object": None}})
    return desc, ev


def test_audit_sample_only_frames_with_both_routes_passed():
    audit = _audit()
    desc, ev = _gate_rows(60, passed=lambda fi, ri: not (fi % 3 == 0 and ri == 2))   # every third frame loses a route
    pairs = audit.d4_audit_sample(desc, ev, n_frames=40, seed=0)
    assert len(pairs) == 40
    for a, b in pairs:
        assert a["pair_id"] == b["pair_id"] and a["id"] != b["id"] and a["passed"] and b["passed"]
        assert int(a["pair_id"][1:]) % 3 != 0
    assert len({a["pair_id"] for a, _ in pairs}) == 40


def test_audit_sample_is_capped_and_deterministic_per_seed():
    audit = _audit()
    desc, ev = _gate_rows(25)
    assert len(audit.d4_audit_sample(desc, ev, n_frames=40, seed=0)) == 25      # fewer frames than asked: all of them
    desc, ev = _gate_rows(100)
    one = audit.d4_audit_sample(desc, ev, seed=3)
    assert len(one) == 40 and one == audit.d4_audit_sample(desc[::-1], ev, seed=3)
    assert one != audit.d4_audit_sample(desc, ev, seed=4)


def test_audit_sample_skips_routes_without_a_described_events_row():
    audit = _audit()
    desc, ev = _gate_rows(5)
    ev[0]["reason"] = "no_events_bent"      # frame 0's first route has no events row to draw
    assert {a["pair_id"] for a, _ in audit.d4_audit_sample(desc, ev)} == {f"f{i:03d}" for i in range(1, 5)}


def test_d4_mode_builds_the_page_end_to_end(tmp_path, monkeypatch):
    audit = _audit()
    ev, desc = [], []
    for fi in range(3):
        sd = tmp_path / "samples" / f"f{fi:03d}"
        write_sample(sd, **UV)
        for ri in (0, 1):
            rid = f"f{fi:03d}_r{ri}"
            stop = {"type": "distance", "object": None} if ri == 0 else {"type": "behind", "object": None}
            ev.append({"id": rid, "sample_dir": str(sd), "image": str(sd / "fpv_enhanced.png"), "candidate_index": ri,
                       "reason": None, "events": [], "stop": stop, "pair_id": f"f{fi:03d}", "kind": "twoway"})
            desc.append({"id": rid, "pair_id": f"f{fi:03d}", "kind": "twoway", "passed": True, "instruction_source": "cosmos",
                         "description": "Go left of the sofa, then stop just past the lamp."})
    # a text with nothing before its stop clause: the cut empties it
    desc[0]["description"] = "Stop just past the lamp."
    _write_jsonl(tmp_path / "ev" / "events_eval.jsonl", ev)
    (tmp_path / "ev" / "events_meta.json").write_text(json.dumps({"schema": "d2-endings"}))
    _write_jsonl(tmp_path / "ev" / "objects_eval.jsonl", [])
    _write_jsonl(tmp_path / "desc.jsonl", desc)
    d3 = [{"id": f"t{i}", "habitat_meta": {"instruction": "Go left of the sofa, then stop just past the lamp." if i else "Stop at the door.",
                                           "desc_check": {"ending": {"type": "stop" if i < 4 else "behind"}}}} for i in range(6)]
    (tmp_path / "d3.json").write_text(json.dumps(d3))
    out = tmp_path / "page" / "d4_label_audit.html"
    monkeypatch.setattr(sys, "argv", ["audit", "--mode", "d4", "--events", str(tmp_path / "ev" / "events_eval.jsonl"),
                                      "--objects", str(tmp_path / "ev" / "objects_eval.jsonl"), "--desc", str(tmp_path / "desc.jsonl"),
                                      "--d3-texts", str(tmp_path / "d3.json"), "--out", str(out)])
    audit.main()
    html = out.read_text()
    payload = json.loads(html.split("const DATA = ", 1)[1].split(";\nconst items", 1)[0])
    routes = [i for i in payload["items"] if i["group"] == "route"]
    texts = [i for i in payload["items"] if i["group"] == "text"]
    assert len(routes) == 6 and len(texts) == 4 and "<title>d4 Label Audit</title>" in html
    by_id = {i["id"]: i for i in routes}
    assert by_id["f000_r0"]["instruction"] == audit.D4_NO_TEXT           # emptied by the cut: still shown, still markable
    assert by_id["f001_r0"]["instruction"] == "Go left of the sofa."     # the stop clause is cut
    # a behind ending keeps its text, and finalize's re-check (R2: ending_rejects) drops one that says "stop":
    # the page shows it as dropped, not as a text the model will see
    assert by_id["f001_r1"]["instruction"] == audit.D4_DROPPED and by_id["f001_r1"]["dropped"] == "recheck_failed"
    assert "Go left of the sofa, then stop just past the lamp." in by_id["f001_r1"]["caption"]
    assert by_id["f001_r0"]["dropped"] is None and by_id["f000_r0"]["dropped"] == "emptied"
    assert payload["population"]["routes_dropped"] == {"emptied": 1, "recheck_failed": 3}
    assert by_id["f001_r0"]["partner"] == "f001_r1" and by_id["f001_r0"]["img"].startswith("data:image/jpeg")
    assert [v["v"] for v in by_id["f001_r0"]["verdicts"]] == ["ok", "side", "name", "unsure"]
    assert [v["v"] for v in texts[0]["verdicts"]] == ["fine", "broken"] and all(t["before"] for t in texts)
    assert "90%" in payload["sub"] and "95%" in payload["sub"]
