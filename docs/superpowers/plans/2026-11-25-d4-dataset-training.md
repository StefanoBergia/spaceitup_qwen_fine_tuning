# d4 Dataset, Training and Eval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the d4 training set (d3 records + two-way frames, goal always in the prompt, description optional), train one LoRA on it and evaluate it against d3 and round 4.

**Architecture:** Pure record logic lives in a new `src/rover_vlm/d4.py`; a new `scripts/prepare_habitat_d4.py` runs it as stages (`rows`, `events`, `v0-names`, `finalize`). The two-way texts come from the existing events code, the existing naming launcher (C1 chooser) and the existing compose launcher (extended with a `d4` round). Eval reuses `evaluate.py` plus a new two-way block; a small report script compares d4, d3 and round 4.

**Tech Stack:** Python 3.12, uv, numpy, pytest; vLLM labelling and `transformers`+`peft` training on SLURM (`A100` partition, thor).

**Spec:** `docs/superpowers/specs/2026-11-25-d4-dataset-training-design.md` (approved 2026-11-25). Part 1: `docs/superpowers/specs/2026-11-20-twoway-frames-design.md`.

## Global Constraints

- Prompts: with a text `habitat_data.instruction_endpoints_prompt(start, goal, text)`; without `habitat_data.endpoints_prompt(start, goal)`. Both unchanged.
- No-description target on a two-way frame = the shorter route; tie = lengths within **5%** (`abs(a - b) / min(a, b) < 0.05`): train gets no no-description record, eval keeps it flagged `tie`.
- d3 single-route frames: stable **50/50** draw per viewpoint (`parent_sample_id`, falling back to `sample_id`) between cut text and no text.
- d3 records with `habitat_meta.kind == "opposite"` are dropped (the generator's fake second route); no d3 record keeps a `pair_id`.
- Stop-clause cut only when the record's ending is an in-view stop; "behind" and "turn" endings keep their text.
- Rover radius in `habitat_meta.rover_radius`: 0.3 for two-way records, 0.5 for d3 records.
- Eval sets: val split, originals only (no yaw copies).
- Names: the C1 chooser (`naming_variants.sbatch`, Qwen3.6 choosing among V1 Gemma n2, V2 Qwen3.6 n2, V3 Cosmos-R2-32B; V0 fallback = V1's names).
- Training: fresh LoRA on `Qwen/Qwen3.5-2B`, 2 epochs, lr 2e-4, r 16 / alpha 32, **batch 2 × grad-accum 8 on a 3g.40gb slice**.
- Paths: output `data/prepared_habitat_d4/`, label files `outputs/instr_labels_d4/`, eval `outputs/eval_d4/`, adapter `outputs/runs_d4/d4/`. Nothing written under `/nfs/projects/spaceitup/rover_navigation/data/`; nothing deleted.
- CPU stages: 4 workers, `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`; `uv run` only.
- Every sbatch is asked for first (max 3 running jobs); the label-audit page is published and approved before the full compose run.
- Commit only the files a task names; never `NOTES.md`; never push.

## Review Focus

1. **A pair whose two prompts differ** (a yaw copy where the two routes clip to different entry points after rounding) → both described records dropped and counted (`prompt_mismatch`), the no-description record kept. Test in Task 4.
2. **A d3 text whose ending is an in-view stop but has no stop word** → no text survives; the record joins the no-description pool, counted `emptied`. Never trained with its stop clause. Test in Task 1.
3. **A two-way frame with only one described route** → that record and the no-description record kept, no eval pair formed. Test in Task 4.
4. **Unparseable predictions in the two-way no-description eval** → count as not taking the shorter route; excluded from the through-the-obstacle rate, with `n_unparsed` reported. Test in Task 5.
5. **The yaw-copy root not existing yet** (`twoway_r030_aug`, jobs 99903/99904) → `rows` runs on the originals and says the root is missing; it never fails. Test in Task 2.

---

### Task 1: d3 records in d4 form

**Files:**
- Create: `src/rover_vlm/d4.py`
- Test: `tests/test_d4.py`

**Interfaces:**
- Consumes: `rover_vlm.descriptions._STOP`, `_CONNECTOR`, `_answer_path(rec)`; `rover_vlm.instructions._stable_index(key, n)`; `rover_vlm.habitat_data.endpoints_prompt`, `instruction_endpoints_prompt`.
- Produces (in `rover_vlm.d4`):
  - `TIE_FRAC = 0.05`, `D3_TEXT_SHARE = 50`, `RADIUS_TWOWAY = 0.3`, `RADIUS_D3 = 0.5`
  - `cut_stop_clause(text: str) -> tuple[str | None, str | None]` — `(new_text, None)` or `(None, "no_stop_word" | "only_stop_clause")`
  - `d4_text(text: str, ending_type: str) -> tuple[str | None, str]` — outcome `"cut"`, `"kept"` or `"emptied"`
  - `d4_check(check: dict) -> dict` — a copy with `ending = {"type": "none"}` (spec: the goal pins the end, so no ending is checked; event checks, incl. a turn event, stay)
  - `keeps_text(view_id: str) -> bool` — `_stable_index("d4text:" + view_id, 100) < D3_TEXT_SHARE`
  - `with_text(rec: dict, text: str, check: dict) -> dict` / `without_text(rec: dict) -> dict` — a deep copy with the d4 prompt; `habitat_meta` updated: `instruction` (text or None), `prompt_form` (`"d4_text"` / `"d4_notext"`), `goal_in_prompt: True`, `desc_check` (the check / removed), `pair_id: None`
  - `d3_record_d4(rec: dict) -> tuple[dict | None, str]` — reason `"opposite"` (None), `"text"`, `"notext_draw"`, `"notext_emptied"`; adds `rover_radius: RADIUS_D3`, `source_round: "d3"`

- [ ] **Step 1: Write the failing tests**

```python
from rover_vlm import d4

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

def test_d4_text_stop_ending_without_stop_word_is_emptied():      # Review Focus 2
    assert d4.d4_text("Go left of the sofa, then wait by the wall.", "stop") == (None, "emptied")

def test_d4_check_drops_the_ending_check_without_touching_the_input():
    chk = {"events": [{"type": "turn"}], "ending": {"type": "behind", "outline": [[0, 0]]}}
    new = d4.d4_check(chk)
    assert new["ending"] == {"type": "none"} and new["events"] == chk["events"] and chk["ending"]["type"] == "behind"

def test_keeps_text_is_stable_and_about_half():
    ids = [f"00{i:03d}-x_c{i:03d}" for i in range(2000)]
    share = sum(map(d4.keeps_text, ids)) / len(ids)
    assert 0.45 < share < 0.55 and d4.keeps_text(ids[0]) == d4.keeps_text(ids[0])

def test_d3_record_opposite_dropped_and_no_pair_id(d3_rec):
    assert d4.d3_record_d4({**d3_rec, "habitat_meta": {**d3_rec["habitat_meta"], "kind": "opposite"}}) == (None, "opposite")
    new, why = d4.d3_record_d4(d3_rec)
    assert new["habitat_meta"]["pair_id"] is None and new["habitat_meta"]["rover_radius"] == 0.5

def test_d3_record_yaw_copy_follows_parent_draw(d3_rec):
    # same parent -> same text/no-text outcome; an original falls back to its own sample_id
    ...  # two copies with parent_sample_id P, assert equal reasons; one with parent None uses sample_id

def test_d3_record_prompts(d3_rec):
    # text: instruction_endpoints_prompt(path[0], path[-1], cut text); no text: endpoints_prompt(path[0], path[-1])
    # answer (conversations[1]) unchanged in both
    ...
```

`d3_rec` is a fixture in `tests/test_d4.py`: one v5-shaped record (copy the shape of `data/prepared_habitat_instr_v5/train_desc.json[0]`: `id`, `image`, entry-form prompt, answer path ending at `goal_uv_norm`, `habitat_meta` with `kind "instructed"`, `pair_id "p1"`, `sample_id`, `parent_sample_id`, `instruction` ending in a stop clause, `desc_check.ending {"type": "stop"}`). Write the two `...` tests out in full.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_d4.py -v`
Expected: FAIL (`ModuleNotFoundError: rover_vlm.d4`)

- [ ] **Step 3: Implement the `rover_vlm.d4` functions listed under Interfaces**

`cut_stop_clause` finds the last `_STOP` match and the `_CONNECTOR` before it (the same span as `descriptions._replace_final_clause`), returns the head stripped of `" ,;"` plus `"."`. `d3_record_d4`: drop `kind == "opposite"`; view id = `parent_sample_id or sample_id`; `keeps_text` false → `without_text` (`"notext_draw"`); else `d4_text(instruction, desc_check.ending.type or "stop")` → `"emptied"` → `without_text` (`"notext_emptied"`), otherwise `with_text(rec, text, d4_check(rec's desc_check))` (`"text"`). Start and goal come from `_answer_path(rec)[0]` and `[-1]` (the v5 answers end exactly at the goal: checked on all 21,830 records).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_d4.py -v`
Expected: PASS

- [ ] **Step 5: Run the real d3 files through it (CPU, no writes)**

Run: `uv run python -c "import json,collections; from rover_vlm import d4; r=json.load(open('data/prepared_habitat_instr_v5/train_desc.json')); print(collections.Counter(d4.d3_record_d4(x)[1] for x in r))"`
Expected: `opposite` 216; `text` + `notext_draw` + `notext_emptied` = 19,553; `notext_emptied` ≤ ~1% of the in-view stop texts drawn to keep text.

- [ ] **Step 6: Commit**

```bash
git add src/rover_vlm/d4.py tests/test_d4.py
git commit -m "feat(d4): d3 records in d4 form — goal prompt, stop clause cut, 50/50 text"
```

---

### Task 2: Two-way routes to describe, and their events

**Files:**
- Modify: `src/rover_vlm/habitat_data.py` (add `TWOWAY_ROOTS` after `DATASET_ROOTS`)
- Modify: `src/rover_vlm/route_events.py` (receive `event_row`), `scripts/prepare_habitat_instr.py:365-378` (import `event_row` from there; delete the local copy)
- Modify: `src/rover_vlm/d4.py`
- Create: `scripts/prepare_habitat_d4.py` (stages `rows`, `events`)
- Test: `tests/test_d4.py`, `tests/test_prepare_habitat_d4.py`

**Interfaces:**
- Consumes: `route_events.describe_route`, `collect_objects`, `EVENTS_SCHEMA`; `habitat_data.sample_dirs_by_id`, `IMAGE_NAME`.
- Produces:
  - `habitat_data.TWOWAY_ROOTS = (Path("/nfs/home/bergia/Projects/SPACEITUP/spaceitup-habitat/output/twoway_r030"), Path(".../twoway_r030_aug"))` — NOT added to `DATASET_ROOTS`
  - `route_events.event_row(rec: dict, stops: str = "d2") -> dict` (moved verbatim)
  - `d4.twoway_view(sample_dir: Path) -> dict` — `{"sample_id", "scene_id", "view_id", "routes": [{"index", "side", "length_m"}, ...]}` from `meta.accepted` (view_id = `meta.aug.parent_sample_id` or `sample_id`; `side` = the candidate's own `label`, which is `direct` in 5 train / 1 val frames)
  - `d4.twoway_label_rows(sample_dirs: list[Path]) -> list[dict]` — per accepted route `{"id": f"{sid}_r{index}", "image": [str(sd / IMAGE_NAME)], "habitat_meta": {"candidate_index", "pair_id": sid, "sample_id": sid, "kind": "twoway", "side", "scene_id"}}`
  - `scripts/prepare_habitat_d4.py rows [--originals-only]` → `data/prepared_habitat_d4/labelset_{train,eval}.json` (root split `val` → `eval`), prints per root and split the frame count, or `missing root <path> — skipped`; creates `outputs/instr_labels_d4/`
  - `scripts/prepare_habitat_d4.py events [--limit N]` → `events_{train,eval}.jsonl`, `objects_{train,eval}.jsonl`, `events_meta.json` (`schema = EVENTS_SCHEMA`, d2 stops; same per-split stats as `prepare_habitat_instr.stage_events` minus the d3 block)

- [ ] **Step 1: Write the failing tests**

```python
def test_twoway_label_rows_one_per_accepted_route(tmp_path):
    sd = twoway_sample(tmp_path, len_left=6.4, len_right=6.1)      # helper: conftest.write_sample + length_m in meta
    rows = d4.twoway_label_rows([sd])
    assert [r["habitat_meta"]["candidate_index"] for r in rows] == [0, 1]
    assert {r["habitat_meta"]["pair_id"] for r in rows} == {sd.name}
    assert [r["habitat_meta"]["side"] for r in rows] == ["left", "right"]

def test_twoway_view_uses_parent_for_yaw_copies(tmp_path):
    sd = twoway_sample(tmp_path, 6.4, 6.1, aug={"parent_sample_id": "scene_a_t000", "yaw_deg": 12.0})
    assert d4.twoway_view(sd)["view_id"] == "scene_a_t000"

def test_rows_stage_skips_a_missing_root(tmp_path, capsys):        # Review Focus 5
    # TWOWAY_ROOTS patched to (tmp root with train/ and val/, tmp_path / "absent"); rows writes both labelsets
    ...
    assert "missing root" in capsys.readouterr().out
```

`twoway_sample(tmp_path, len_left, len_right, aug=None, name="scene_a_t000")` lives in `tests/test_d4.py`: `conftest.write_sample(...)` then rewrites `meta.json` with `candidates[i]["length_m"]` and `aug`. Write the third test out in full (`tests/test_prepare_habitat_d4.py`, the script loaded with `importlib` as `tests/test_inspect_twoway.py` does).

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_d4.py tests/test_prepare_habitat_d4.py -v`
Expected: FAIL (`AttributeError: twoway_label_rows`, script missing)

- [ ] **Step 3: Implement the Interfaces above**

Move `event_row` into `route_events.py` unchanged and import it back in `prepare_habitat_instr.py` (its other users keep working). The `events` stage mirrors `prepare_habitat_instr.stage_events` (Pool of 4, `partial(event_row, stops="d2")`, `collect_objects`), writing into `data/prepared_habitat_d4/`.

- [ ] **Step 4: Run the tests, then the whole suite**

Run: `uv run pytest tests/test_d4.py tests/test_prepare_habitat_d4.py -v && uv run pytest -q`
Expected: PASS; full suite as before plus the new tests.

- [ ] **Step 5: Run `rows` and an `events` smoke on the originals (CPU)**

Run:
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run scripts/prepare_habitat_d4.py rows
uv run scripts/prepare_habitat_d4.py events --limit 200
```
Expected: `rows` prints 1,765 train / 188 val frames for `twoway_r030` and `missing root .../twoway_r030_aug — skipped` (until 99903/99904 finish); labelset 3,530 train / 376 eval rows. The `events` smoke prints `described` ≈ 85–90% of rows (the inspector's per-route ok rate was 88.6% train, 89.4% val).

- [ ] **Step 6: Commit**

```bash
git add src/rover_vlm/habitat_data.py src/rover_vlm/route_events.py src/rover_vlm/d4.py \
    scripts/prepare_habitat_instr.py scripts/prepare_habitat_d4.py tests/test_d4.py tests/test_prepare_habitat_d4.py
git commit -m "feat(d4): two-way routes to describe + events stage (prepare_habitat_d4.py rows/events)"
```

---

### Task 3: Naming (C1) and compose launchers for d4

**Files:**
- Modify: `scripts/prepare_habitat_d4.py` (stage `v0-names`)
- Modify: `slurm/label_descriptions.sbatch`
- Test: `tests/test_prepare_habitat_d4.py`, `tests/test_slurm_thread_caps.py` (already scans every sbatch; must still pass)

**Interfaces:**
- Consumes: `outputs/instr_labels_d4/names_{set}_V1_n2.jsonl` (written by `naming_variants.sbatch`, unchanged — it already takes `DATA`, `OUT`, `SETS`).
- Produces:
  - `prepare_habitat_d4.py v0-names` → `outputs/instr_labels_d4/names_{train,eval}_V0.jsonl` = the V1 rows of that set (the chooser's per-object fallback), refusing to overwrite an existing V0 file without `--force`
  - `label_descriptions.sbatch`: `OUT="${OUT:-outputs/instr_labels_v3}"` (overridable); `ROUND` accepts `d4` (gate split `eval`, no `*_changed` files); `NAMER=c1` → no name stage, compose reads `--names "$OUT/names_${split}_C1_n2.jsonl"` and writes `"$OUT/desc_${tag}_c1_${ROUND}.jsonl"`; gate = compose `eval` as tag `gate` with `--limit 300 --gate`; `STAGE=full` = compose `eval` then `train`
  - Run lines in the launcher header:
    ```
    # d4 (spec 2026-11-25): names from the C1 chooser (naming_variants.sbatch, DATA/OUT below), compose only
    #     ROUND=d4 NAMER=c1 DATA=data/prepared_habitat_d4 OUT=outputs/instr_labels_d4 sbatch slurm/label_descriptions.sbatch
    #     ROUND=d4 NAMER=c1 DATA=data/prepared_habitat_d4 OUT=outputs/instr_labels_d4 STAGE=full sbatch slurm/label_descriptions.sbatch
    ```

- [ ] **Step 1: Write the failing tests**

```python
def test_v0_names_copies_v1_rows_and_refuses_overwrite(tmp_path):
    # names_train_V1_n2.jsonl with 2 rows -> names_train_V0.jsonl identical rows; second run without --force exits non-zero
    ...

def test_choose_rows_serve_as_compose_names():
    # a C1 choose row (descriptions.choose_object output shape: id, name, passed, name_source) is read by
    # descriptions.name_rows_split exactly like a name-stage row
    named, rejected = name_rows_split([{"id": "f:b1", "name": "sofa", "passed": True, "name_source": ["V2"]},
                                       {"id": "f:b2", "name": None, "passed": False, "name_source": ["V0_fallback"]}])
    assert named == {"f:b1": "sofa"} and "f:b2" in rejected
```

Adjust the second test's expected shapes to what `name_rows_split` returns today (read it first); if a choose row is NOT read like a name row, add the conversion to `v0-names`' sibling stage and test that instead.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_prepare_habitat_d4.py -v`
Expected: FAIL on `v0-names` (stage missing)

- [ ] **Step 3: Implement `v0-names` and the launcher changes**

- [ ] **Step 4: Run the tests and check the launcher parses**

Run: `uv run pytest tests/test_prepare_habitat_d4.py tests/test_slurm_thread_caps.py -v && bash -n slurm/label_descriptions.sbatch && ROUND=d5 bash slurm/label_descriptions.sbatch; echo "exit $?"`
Expected: PASS; `bash -n` silent; the `ROUND=d5` run exits 1 with `ROUND must be d1, d2, d3 or d4` before touching any server (run it with `SLURM_SUBMIT_DIR=$PWD`).

- [ ] **Step 5: Commit**

```bash
git add scripts/prepare_habitat_d4.py slurm/label_descriptions.sbatch tests/test_prepare_habitat_d4.py
git commit -m "feat(d4): C1 names fallback (v0-names) + compose-only d4 round in label_descriptions.sbatch"
```

---

### Task 4: Two-way records and the `finalize` stage

**Files:**
- Modify: `src/rover_vlm/d4.py`, `scripts/prepare_habitat_d4.py` (stage `finalize`)
- Test: `tests/test_d4.py`, `tests/test_prepare_habitat_d4.py`

**Interfaces:**
- Consumes: Task 1 (`d4_text`, `d4_check(check)`, `d3_record_d4`), Task 2 (`twoway_view`); `habitat_data.build_record(sample_dir, framing="endpoints", candidate=i, instruction=text, meta_extra=...)`; `descriptions.desc_check(ev, objects)`, `d2_rejects(text, ev)`; `instructions.assert_scene_disjoint`.
- Produces:
  - `d4.twoway_records(sample_dir: Path, texts: dict[int, tuple[str, dict]], *, split: str) -> tuple[list[dict], Counter]` — `texts` maps candidate index → (final text, desc_check). Records: described `id f"{sid}_r{index}"` (`kind "twoway"`, `pair_id sid`, `side`, `alt_path` = the other route's answer path, `desc_check`), no-description `id f"{sid}_n"` (`kind "twoway_notext"`, shorter route, `alt_path` = longer, `tie: bool`, `pair_id None`, no `desc_check`); all with `rover_radius 0.3`, `source "twoway"` / `"twoway_aug"`. Counter keys: `described`, `notext`, `tie_no_notext` (train only), `prompt_mismatch`, `same_text`, `build_failed`.
  - `d4.assert_no_conflicts(records: list[dict]) -> None` — `ValueError` naming two ids when one (image, prompt) has two answers
  - `prepare_habitat_d4.py finalize [--allow-missing]` → in `data/prepared_habitat_d4/`: `train_d4.json` (shuffled, seed `V2_SEED`), `eval_d4_pairs.json` (frames with both routes described), `eval_d4_notext_twoway.json` (one per eval frame, ties included), `eval_d4_d3_text.json`, `eval_d4_d3_notext.json` (both from `data/prepared_habitat_instr_v5/eval_desc_entry.json`: every non-opposite record once with text where `d4_text` leaves one, once without), `meta_d4.json` (every count and reason). Eval files contain originals only. A two-way text is: the compose row's `description` if `passed`, not rejected by `d2_rejects(text, events_row)`, then `d4_text(text, stop type)`; its `desc_check(events_row, objects)` goes through `d4_check`. The re-check ignores reasons that begin with `stop:` or `ending:` (spec: the side/name rejects, minus the stop checks; read `d2_rejects`' reason strings first).

- [ ] **Step 1: Write the failing tests**

```python
def test_twoway_records_pair_plus_shorter_notext(tmp_path):
    sd = twoway_sample(tmp_path, len_left=6.4, len_right=6.0)
    recs, n = d4.twoway_records(sd, {0: ("Go left of the sofa.", CHK), 1: ("Go right of the sofa.", CHK)}, split="train")
    by = {r["id"]: r for r in recs}
    a, b, z = by[f"{sd.name}_r0"], by[f"{sd.name}_r1"], by[f"{sd.name}_n"]
    assert a["habitat_meta"]["alt_path"] == json.loads(b["conversations"][1]["value"])["path"]
    assert z["conversations"][1]["value"] == b["conversations"][1]["value"]          # 6.0 < 6.4 -> right is shorter
    assert z["conversations"][0]["value"] == endpoints_prompt(*first_last(z))        # no text
    assert a["habitat_meta"]["rover_radius"] == 0.3

def test_tie_frame_no_notext_in_train_flagged_in_eval(tmp_path):
    sd = twoway_sample(tmp_path, 6.20, 6.00)                                          # 3.3% apart
    assert "_n" not in {r["id"][-2:] for r in d4.twoway_records(sd, TEXTS, split="train")[0]}
    z = [r for r in d4.twoway_records(sd, TEXTS, split="eval")[0] if r["id"].endswith("_n")][0]
    assert z["habitat_meta"]["tie"] is True

def test_one_described_route_keeps_it_and_notext(tmp_path):                         # Review Focus 3
    recs, n = d4.twoway_records(twoway_sample(tmp_path, 6.4, 6.0), {0: ("Go left of the sofa.", CHK)}, split="eval")
    assert sorted(r["habitat_meta"]["kind"] for r in recs) == ["twoway", "twoway_notext"]

def test_prompt_mismatch_drops_described_keeps_notext(tmp_path):                   # Review Focus 1
    sd = twoway_sample(tmp_path, 6.4, 6.0, right_entry=(300, 512))                  # routes enter at different points
    recs, n = d4.twoway_records(sd, TEXTS, split="train")
    assert n["prompt_mismatch"] == 1 and [r["habitat_meta"]["kind"] for r in recs] == ["twoway_notext"]

def test_same_text_drops_both_described(tmp_path):
    recs, n = d4.twoway_records(twoway_sample(tmp_path, 6.4, 6.0),
                                {0: ("Go straight ahead.", CHK), 1: ("Go straight ahead.", CHK)}, split="train")
    assert n["same_text"] == 1 and len(recs) == 1

def test_assert_no_conflicts():
    r = {"image": ["x.png"], "conversations": [{"value": "p"}, {"value": "a"}], "id": "1"}
    d4.assert_no_conflicts([r, {**r, "id": "2"}])                                    # same answer: fine
    with pytest.raises(ValueError, match="1.*2"):
        d4.assert_no_conflicts([r, {**r, "id": "2", "conversations": [{"value": "p"}, {"value": "b"}]}])

def test_finalize_writes_all_files_and_eval_has_no_yaw(tmp_path):
    # tiny DATA dir: labelset/events/objects for 2 train + 2 eval frames (one eval frame a yaw copy), compose rows,
    # a 3-record v5 dir (one opposite); assert file names, eval files without "_y" ids, scene-disjoint, meta counts
    ...
```

`twoway_sample` gains a `right_entry` option (replaces the right route's first uv point). `CHK` is a minimal `desc_check` dict and `TEXTS` the two-text dict; define them at the top of the test file. Write `test_finalize_...` out in full in `tests/test_prepare_habitat_d4.py`.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_d4.py tests/test_prepare_habitat_d4.py -v`
Expected: FAIL (`twoway_records` missing)

- [ ] **Step 3: Implement the Interfaces above**

The pair check builds both routes' no-text prompts with `build_record(..., candidate=i)` and requires them equal; the no-description record is built from the shorter route only when that check is not needed (it always is: one prompt). `finalize` runs `assert_no_conflicts` on the train set and on each eval file, and `assert_scene_disjoint(train, every eval file)`.

- [ ] **Step 4: Run the tests, then the whole suite**

Run: `uv run pytest tests/test_d4.py tests/test_prepare_habitat_d4.py -v && uv run pytest -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/rover_vlm/d4.py scripts/prepare_habitat_d4.py tests/test_d4.py tests/test_prepare_habitat_d4.py
git commit -m "feat(d4): two-way records (pair + shorter-route no-text) and the finalize stage"
```

---

### Task 5: Two-way eval metrics

**Files:**
- Modify: `src/rover_vlm/eval.py` (`description_follow`: ending `"none"`; new `through_obstacle`, `aggregate_twoway_metrics`)
- Modify: `scripts/evaluate.py:218-226` (add `summary["twoway"]`)
- Modify: `slurm/eval_descriptions.sbatch` (`SETS=d4`)
- Test: `tests/test_description_eval.py`, `tests/test_d4_eval.py` (new)

**Interfaces:**
- Consumes: `eval.instruction_follow(pred, gt, alt)`; records from Task 4 (`kind`, `tie`, `alt_path`).
- Produces:
  - `description_follow`: `ending.type == "none"` → `stop = 1` (like `"turn"`); `_ending_result` returns `("none", 1)`
  - `through_obstacle(pred_path, route_a, route_b, lo: float = 0.25, hi: float = 0.75) -> bool` — True when more than half of the prediction's points between `lo` and `hi` of its arclength (resampled to 21 points) lie inside the polygon `route_a + reversed(route_b)` (x, y only; `matplotlib.path.Path.contains_points`)
  - `aggregate_twoway_metrics(records) -> dict | None` — `{"notext": {"n", "n_ties", "n_unparsed", "shorter_rate" (non-tie; unparsed count as 0), "shorter_rate_ties", "through_rate" (parsed only)}, "described": {"n", "through_rate"}}`; each part None when no such records; None when neither
  - `eval_descriptions.sbatch`: `SETS=d4` → `LIST="eval_d4_pairs eval_d4_notext_twoway eval_d4_d3_text eval_d4_d3_notext"`; header line `#     DATA=data/prepared_habitat_d4 OUT_DIR=outputs/eval_d4 ADAPTER=outputs/runs_d4/d4/adapter TAG=d4 SETS=d4 sbatch slurm/eval_descriptions.sbatch`

- [ ] **Step 1: Write the failing tests**

```python
A = [[0.5, 1.0, 1], [0.5, 0.8, 1], [0.3, 0.6, 1], [0.3, 0.4, 1], [0.5, 0.2, 1]]    # round the left
B = [[0.5, 1.0, 1], [0.5, 0.8, 1], [0.7, 0.6, 1], [0.7, 0.4, 1], [0.5, 0.2, 1]]    # round the right
LINE = [[0.5, 1.0, 1], [0.5, 0.2, 1]]

def test_through_obstacle_gt_routes_false_straight_line_true():
    assert not through_obstacle(A, A, B) and not through_obstacle(B, A, B)
    assert through_obstacle(LINE, A, B)

def test_notext_rates_with_tie_and_unparsed():                                      # Review Focus 4
    recs = [notext(pred=B, gt=B, alt=A, tie=False), notext(pred=A, gt=B, alt=A, tie=False),
            notext(pred=None, gt=B, alt=A, tie=False), notext(pred=LINE, gt=B, alt=A, tie=True)]
    m = aggregate_twoway_metrics(recs)["notext"]
    assert m["shorter_rate"] == pytest.approx(1 / 3) and m["n_unparsed"] == 1
    assert m["through_rate"] == pytest.approx(1 / 3) and m["n_ties"] == 1

def test_description_follow_ending_none_needs_no_stop():
    chk = {"pose_xz": [0, 0], "heading_xz": [0, 1], "goal_xz": [0, 9], "events": [], "ending": {"type": "none"}}
    assert description_follow(A, chk)["stop"] == 1
```

`notext(pred, gt, alt, tie)` builds an evaluate-style result row (`parsed`, `gt.path`, `habitat_meta.kind "twoway_notext"`, `alt_path`, `tie`). Note `description_follow` projects to the floor; if `A` does not project with that check, take `chk` from an existing test in `tests/test_description_eval.py` and set its ending to `none`.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_d4_eval.py tests/test_description_eval.py -v`
Expected: FAIL (`through_obstacle` missing)

- [ ] **Step 3: Implement the Interfaces above**

- [ ] **Step 4: Run the tests, the suite and the launcher check**

Run: `uv run pytest -q && bash -n slurm/eval_descriptions.sbatch`
Expected: PASS; silent.

- [ ] **Step 5: Commit**

```bash
git add src/rover_vlm/eval.py scripts/evaluate.py slurm/eval_descriptions.sbatch tests/test_d4_eval.py tests/test_description_eval.py
git commit -m "feat(d4): two-way eval block — shorter-route and through-the-obstacle rates"
```

---

### Task 6: Label-audit page for the d4 gate

**Files:**
- Modify: `scripts/audit_instruction_labels.py` (`--mode d4`)
- Test: `tests/test_prepare_habitat_d4.py` (sampling function only)

**Interfaces:**
- Consumes: gate output `outputs/instr_labels_d4/desc_gate_c1_d4.jsonl`, `data/prepared_habitat_d4/events_eval.jsonl`, `objects_eval.jsonl`, `data/prepared_habitat_instr_v5/eval_desc_entry.json`; `d4.d4_text`.
- Produces: `--mode d4` → `outputs/d4_label_audit.html`: (a) 40 two-way frames whose two routes both passed, each as two tiles side by side (route drawn, numbered objects as `--mode d1` draws them) with the **cut** text under each; per route the marks OK / wrong side / wrong name / unsure; (b) 30 d3 texts with an in-view stop, shown before → after the cut, marks reads fine / broken. Same marks collection and doc ids as `--mode d1`. Gate: ≥ 90% OK on (a), ≥ 95% "reads fine" on (b). Sampling function `d4_audit_sample(desc_rows, events_rows, n_frames=40, seed=0) -> list[tuple[dict, dict]]` (pairs of rows of one frame).

- [ ] **Step 1: Write the failing test** — `d4_audit_sample` returns only frames with both routes passed, 40 at most, the same frames for the same seed.
- [ ] **Step 2: Run it to verify it fails** — `uv run pytest tests/test_prepare_habitat_d4.py -k audit -v` → FAIL
- [ ] **Step 3: Implement `--mode d4`**, reusing `--mode d1`'s tile rendering and marks code.
- [ ] **Step 4: Run the tests and a dry build on the Task 2 smoke files** — the page builds once compose output exists (Task 8); until then `uv run pytest -q` → PASS.
- [ ] **Step 5: Commit**

```bash
git add scripts/audit_instruction_labels.py tests/test_prepare_habitat_d4.py
git commit -m "feat(d4): label-audit page for the d4 compose gate (pairs side by side, cut texts)"
```

---

### Task 7: d4 report

**Files:**
- Create: `scripts/visualize_d4.py`
- Test: `tests/test_d4_eval.py`

**Interfaces:**
- Consumes: `outputs/eval_d4/<set>/<tag>/predictions.json` for tags `d4`, `d3`, `r4`; `eval.clustered_bootstrap_ci(values, groups)`; Task 5's metrics.
- Produces: `scripts/visualize_d4.py [--eval-dir outputs/eval_d4] [--out outputs/d4_report.html]` — one page: per set and tag the headline rates (pair success, follow rate, identical-output rate; shorter-route, through, ties apart; d3-set path error, win rate vs line, description follow) each with a scene-clustered 95% CI; the paired difference d4 − d3 and d4 − r4 per rate with its scene-clustered CI (`paired_diff_ci(a: dict[str, float], b: dict[str, float], groups: dict[str, str]) -> tuple[float, float, float]`); a note that d4 vs d3 also differs in batch layout (spec decision 7); 12 sample predictions per two-way set (both texts of a pair side by side). Page contract as earlier reports (title of 2–4 words, light/dark tokens).

- [ ] **Step 1: Write the failing test** — `paired_diff_ci` on 3 scenes with a known difference returns the mean difference and an interval containing it; identical inputs give `(0, 0, 0)`.
- [ ] **Step 2: Run it to verify it fails** — `uv run pytest tests/test_d4_eval.py -k paired -v` → FAIL
- [ ] **Step 3: Implement `scripts/visualize_d4.py`**
- [ ] **Step 4: Run** `uv run pytest -q` → PASS
- [ ] **Step 5: Commit**

```bash
git add scripts/visualize_d4.py tests/test_d4_eval.py
git commit -m "feat(d4): report page — rates with scene-clustered CIs, d4 vs d3 / round 4"
```

---

### Task 8: Runs (GPU jobs need the user's go-ahead one by one)

**Files:**
- Modify: `README.md` (a "d4" section: the stages and launch lines below, where outputs land)

- [ ] **Step 1: Wait for the yaw copies** (99903 / 99904). Then `uv run scripts/prepare_habitat_d4.py rows` (now with `twoway_r030_aug`) and the full `events` (CPU, ~1 h, 4 workers). Check `events_meta.json`: described ≈ 85–90% per split.
- [ ] **Step 2: Ask, then submit the name runs** (full A100, ~1–1.5 days; one job, re-submit the same line after a TIMEOUT):
  `DATA=data/prepared_habitat_d4 OUT=outputs/instr_labels_d4 VARIANTS="V1 V2 V3" SETS="eval train" sbatch --time=3-00:00:00 slurm/naming_variants.sbatch`
  Judge by the files: every object row present in `names_{eval,train}_V{1,2,3}_n2.jsonl`; a variant that did not start (as V3 once hung) is re-run alone.
- [ ] **Step 3: `uv run scripts/prepare_habitat_d4.py v0-names`, then ask and submit the chooser:**
  `DATA=data/prepared_habitat_d4 OUT=outputs/instr_labels_d4 MODE=choose CHOOSERS=C1 SETS="eval train" sbatch slurm/naming_variants.sbatch`
- [ ] **Step 4: Ask, then submit the compose gate** (3g MIG):
  `ROUND=d4 NAMER=c1 DATA=data/prepared_habitat_d4 OUT=outputs/instr_labels_d4 sbatch slurm/label_descriptions.sbatch`
- [ ] **Step 5: Build and publish the audit page** (`uv run scripts/audit_instruction_labels.py --mode d4 ...`), **wait for the user's marks and go-ahead.** Below the gate (Task 6) → stop and report, do not run the full compose.
- [ ] **Step 6: Ask, then submit the full compose** (`... STAGE=full sbatch --time=1-00:00:00 slurm/label_descriptions.sbatch`).
- [ ] **Step 7: `uv run scripts/prepare_habitat_d4.py finalize`** and report `meta_d4.json` to the user: train ≈ 33k records (~40% two-way), `eval_d4_pairs` ≈ 160 pairs, every drop reason.
- [ ] **Step 8: Ask, then submit training:**
  `sbatch --time=1-00:00:00 slurm/train_habitat.sbatch data/prepared_habitat_d4/train_d4.json outputs/runs_d4/d4 --save-steps 500 --resume`
  Expected: `train_config.json` shows `batch_size 2`, `grad_accum 8`; final loss in the range of d2/d3 (~0.30).
- [ ] **Step 9: Ask, then submit the three eval jobs** (`SETS=d4`, `DATA=data/prepared_habitat_d4`, `OUT_DIR=outputs/eval_d4`): `TAG=d4 ADAPTER=outputs/runs_d4/d4/adapter`, `TAG=d3 ADAPTER=outputs/runs_desc/d3/adapter`, `TAG=r4 ADAPTER=outputs/runs_v4/habitat_train_full/adapter`.
- [ ] **Step 10: Videos and report:** `uv run scripts/render_desc_videos.py --set <set> --tag <tag> --eval-dir outputs/eval_d4 --data-dir data/prepared_habitat_d4` for every set × tag; `uv run scripts/visualize_d4.py`; publish the page; give the user the numbers against the spec's success proposal.
- [ ] **Step 11: Update README.md and commit it**

```bash
git add README.md
git commit -m "docs: README — d4 dataset, training and eval"
```
