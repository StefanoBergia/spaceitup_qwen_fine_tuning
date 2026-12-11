# Two-way frames Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A config-switched "two-way" mode in the Habitat generator that renders photos 2.5 m before a
free-standing obstacle, with two real routes (shared straight start, then one side each), plus a pilot check in
this repo.

**Architecture:** New pure-numpy module `roverbench/dataset/twoway.py` plans the two routes on the GT grid
(stem → split point → forced-side A* per side, reusing `scenario.chords`' forced-side masking, refactored to return
the path). `gt_candidates` uses it when given `TwoWayParams`; `mine_chords` and `make_dataset.py` gain two-way
filters, `_t` sample ids and reject counts in `report.json`. Defaults are unchanged. A CPU script in this repo
measures shared entry and describability and renders a review page.

**Tech Stack:** Python 3.9 + habitat-sim 0.3.3 + hydra 1.3.7 (`habitat` conda env) in the generator; Python
3.12 + uv in this repo; pytest in both; SLURM.

**Spec:** `docs/superpowers/specs/2026-11-20-twoway-frames-design.md` (this repo, commit f86271f).

## Global Constraints

- Generator code: `/nfs/home/bergia/Projects/SPACEITUP/spaceitup-habitat`, new branch `feat/twoway-frames` from
  `main` (6f3a26e). Never push. Never stage `scripts/enhance_dataset.py` (someone else's uncommitted fix).
- This repo: branch `feat/goal-desc-d4`. Commit only the files a task names; `NOTES.md` stays untracked.
- Generator tests: `cd /nfs/home/bergia/Projects/SPACEITUP/spaceitup-habitat && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 && ~/miniforge3/envs/habitat/bin/python -m pytest -q <tests>`
  (45 tests in `test_gt_candidates/test_dataset/test_writer/test_augment_yaw` pass on `main`).
- This repo's tests: `uv run pytest -q <tests>`; never bare `python3`.
- With no overrides, `configs/make_dataset.yaml` must behave exactly as today.
- Two-way values: `motion.trigger_m` 2.5; split point 1.0 m before the first blocked cell of the pose→goal line
  and never less than 1.2 m ahead of the pose; forced-side box margin 2.0 m; enclosed obstacle between the two
  routes ≥ 0.25 m²; doubling back = chord heading turning ≥ 150° within 0.6 m; both accepted routes
  `frac_in_fov` ≥ 0.6; `mining.min_block_m: [-1]`; `mining.quota_doorway: 0`; `seed: 1`.
- Sample ids `<scene>_t<NNN>` (two-way) vs `<scene>_c<NNN>` (default).
- Output only under the clone: `output/twoway/{train,val}/<scene>/`, yaw copies `output/twoway_aug/{train,val}/`.
  Nothing is written under `/nfs/projects/spaceitup/rover_navigation/data/`.
- Train scenes = `data/hm3d/train/*`, val scenes = `data/hm3d/val/*` (the published split).
- Size targets: ≥ 3,000 train and ≥ 300 val two-way frames before yaw copies.
- Every `sbatch` is asked for first; at most 3 jobs at a time; rendering only on `gpu:a100:1` (array `%1`) or
  baldur 2080 Ti; every launcher exports `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`.

## Review Focus

1. **One-sided obstacle** (joined to a wall): the planner must return no pair with reason `one_sided`, not two
   routes on the same side → test in Task 2.
2. **Fake second route** (same side plus an out-and-back): rejected as `same_side` by the 0.25 m² check → test in
   Task 2.
3. **Obstacle close to the pose** (first blocked cell at 2.0 m): split clamped to 1.2 m ahead; at 1.1 m: reason
   `no_room_for_split` → tests in Task 2.
4. **Default mode untouched**: the existing 45 tests pass and `--cfg job` on the default config shows
   `two_way.enabled: false` → Tasks 1, 3, 4.
5. **Id collision** when two-way and published roots are merged by `sample_dirs_by_id`: ids carry `_t` → test in
   Task 4.

---

### Task 1: Forced-side planning returns the path (generator, `chords.py`)

**Files:**
- Modify: `src/roverbench/scenario/chords.py` (`_forced_side_len` ~107-153, `side_gap` ~156-188, `mine_chords` ~191-363)
- Test: `tests/test_dataset.py`

**Interfaces:**
- Produces:
  - `side_box(grid: TopdownGrid, s_xz, g_xz, blocked_cells: list[tuple[int,int]], margin_m: float = 2.0) -> tuple[np.ndarray, tuple[int,int,int,int], np.ndarray]`
    — (signed chord-side field over the box, box `(r0, r1, c0, c1)`, crossing world xz); the body is today's
    `side_gap` lines that build these.
  - `forced_side_path(grid, s_xz, g_xz, side_field, box, force_sign: float, crossing_xz) -> list[tuple[int,int]] | None`
    — today's `_forced_side_len` up to the side check, returning the A* cell path (None when unroutable or it
    snuck round the box). `_forced_side_len` becomes `_cells_length_m` of it; `side_gap` uses `side_box`.
  - `two_way_chord_reject(*, first_block_raw_m: float, spawn_gap_m: float, side_gap_m: float, tol_m: float = 0.05) -> str | None`
    — `"start_too_close"` if `first_block_raw_m < spawn_gap_m - tol_m`, else `"one_sided"` if `side_gap_m` is not
    finite, else None.
  - `mine_chords(..., two_way: bool = False, reject_counts: collections.Counter | None = None)` — when
    `two_way`, a spawn-pass chord is dropped when `two_way_chord_reject` gives a reason (using the first-block
    distance from before the slide), and the reason is counted.

- [ ] **Step 1: Branch.** `git -C /nfs/home/bergia/Projects/SPACEITUP/spaceitup-habitat checkout -b feat/twoway-frames`; `git status --short` shows only ` M scripts/enhance_dataset.py`.
- [ ] **Step 2: Write the failing tests** in `tests/test_dataset.py` (reuse the file's synthetic grids; add a 10×10 m grid with a free-standing 1×1 m square at (5, 5) if none exists):

```python
def test_forced_side_path_goes_round_the_requested_side():
    grid = _square_grid()                       # 1x1 m block at (5,5)
    s, g = (1.0, 5.0), (9.0, 5.0)
    rows, cols = grid.segment_cells(*s, *g)
    blocked = [(int(r), int(c)) for r, c in zip(rows, cols) if not grid.grid[r, c]]
    side, box, crossing = side_box(grid, s, g, blocked)
    for sign in (+1.0, -1.0):
        cells = forced_side_path(grid, s, g, side, box, sign, crossing)
        pts = np.array([grid.px_to_world(r, c) for r, c in cells])
        assert np.sign(_lateral_devs(pts, s, g)[np.argmin(np.linalg.norm(pts - crossing, axis=1))]) == sign

def test_forced_side_path_none_when_one_sided():
    # wall from the top border with a gap on one side only (copy of test_gt_candidates._walled_grid)
    ...  # exactly one of the two signs returns None

def test_two_way_chord_reject():
    assert two_way_chord_reject(first_block_raw_m=1.0, spawn_gap_m=2.5, side_gap_m=0.3) == "start_too_close"
    assert two_way_chord_reject(first_block_raw_m=4.0, spawn_gap_m=2.5, side_gap_m=float("inf")) == "one_sided"
    assert two_way_chord_reject(first_block_raw_m=4.0, spawn_gap_m=2.5, side_gap_m=0.3) is None
```

- [ ] **Step 3: Run** `... -m pytest -q tests/test_dataset.py` → the 3 new tests FAIL (ImportError).
- [ ] **Step 4: Implement** the four interfaces above in `chords.py`. `side_gap` keeps its signature and return values.
- [ ] **Step 5: Run** `... -m pytest -q tests/test_dataset.py tests/test_gt_candidates.py` → all pass, including the existing `test_side_gap_*`.
- [ ] **Step 6: Commit** `git add src/roverbench/scenario/chords.py tests/test_dataset.py && git commit -m "refactor(chords): forced-side A* returns its path; two-way chord filter"`

### Task 2: Two-way route planner (generator, new `dataset/twoway.py`)

**Files:**
- Create: `src/roverbench/dataset/twoway.py`
- Test: `tests/test_twoway.py`

**Interfaces:**
- Consumes: `side_box`, `forced_side_path` (Task 1); `planning.astar.shortcut(cells, mask)`;
  `planning.candidates.enclosed_obstacle_cells`; `gt_candidates._densify`, `_path_cells`.
- Produces:
  - `@dataclass(frozen=True) class TwoWayParams: split_before_m: float = 1.0; min_split_ahead_m: float = 1.2; margin_m: float = 2.0; min_sep_m2: float = 0.25; min_fov_frac: float = 0.6`
  - `doubles_back(xz: np.ndarray, reversal_deg: float = 150.0, window_m: float = 0.6) -> bool`
  - `twoway_routes(grid: TopdownGrid, pose_xz, goal_xz, p: TwoWayParams) -> tuple[list[np.ndarray], str | None]`
    — `([route_plus, route_minus], None)` or `([], reason)`; each route is a world-xz `(N, 2)` polyline starting
    exactly at `pose_xz` and ending exactly at `goal_xz`. Reasons: `line_clear`, `no_room_for_split`,
    `stem_blocked`, `one_sided`, `doubles_back`, `same_side`.
  - `sample_reject(accepted: list[int], visible_frac: list[float] | None, min_fov: float) -> str | None`
    — `fewer_than_two_correct` / `route_out_of_view` / None.

- [ ] **Step 1: Write the failing tests** in `tests/test_twoway.py` (synthetic 10×10 m grids at 0.05 m/px as in `test_gt_candidates.py`; square block x,z ∈ [4.5, 5.5]):
  - `test_two_routes_share_the_stem_then_split`: pose (2.0, 5.0), goal (9.0, 5.0) → two routes, reason None; both
    contain the split point (3.5, 5.0) within 0.05 m as their 2nd vertex; `route[0] == pose`, `route[-1] == goal`;
    signs of `labeling.chord_side` are +1 and −1; `candidate_feasible(route, grid)` for both.
  - `test_split_clamped_to_min_ahead`: pose (2.5, 5.0) (first blocked at 2.0 m) → 2nd vertex at (3.7, 5.0) ±0.05.
  - `test_no_room_for_split`: pose (3.4, 5.0) (first blocked at 1.1 m) → `([], "no_room_for_split")`.
  - `test_one_sided_obstacle`: wall grid (gap on one side only) → `([], "one_sided")`.
  - `test_line_clear`: goal reachable in a straight line → `([], "line_clear")`.
  - `test_doubles_back_detects_out_and_back`: `[(0,0),(2,0),(2,1.5),(2,0.05),(4,0)]` → True; a gentle detour
    `[(0,0),(2,1),(4,0)]` → False.
  - `test_fake_second_route_is_same_side`: build the second route by hand as the plus route plus an out-and-back
    spike to a point 2 m off the chord on the plus side; `enclosed_obstacle_cells(...) * mpp**2 < 0.25`, and the
    real pair from `twoway_routes` encloses ≥ 0.25 m² (here ~1 m²).
  - `test_sample_reject`: `([3], [0.9]*5, 0.6) -> "fewer_than_two_correct"`; `([1, 3], [0.9, 0.5, 0.9, 0.9], 0.6) -> "route_out_of_view"`; `([1, 3], [0.9, 0.7, 0.9, 0.65], 0.6) -> None`.
- [ ] **Step 2: Run** `... -m pytest -q tests/test_twoway.py` → FAIL (module missing).
- [ ] **Step 3: Implement `twoway.py`.** `twoway_routes`, in order:
  1. blocked cells of `grid.segment_cells(pose → goal)`; none → `line_clear`.
  2. `d_first` = distance pose→first blocked cell; `split_d = max(d_first - p.split_before_m, p.min_split_ahead_m)`;
     `split_d >= d_first` → `no_room_for_split`; split = pose + unit(goal − pose)·split_d.
  3. every cell of `segment_cells(pose → split)` navigable, else `stem_blocked`.
  4. `side, box, crossing = side_box(grid, pose, goal, blocked, p.margin_m)`; per sign (+1 then −1):
     `forced_side_path(grid, split, goal, side, box, sign, crossing)`; None → `one_sided`; then
     `shortcut(cells, grid.grid)`, to world, first point := split, last := goal, prepend pose.
  5. either route `doubles_back` → `doubles_back`.
  6. enclosed obstacle between the two (dense cells, `~grid.grid`) × mpp² `< p.min_sep_m2` → `same_side`.
  `doubles_back` mirrors this repo's `rover_vlm.route_events.has_spur` (densify at 0.05 m, chord heading over a
  `window_m` arclength look-ahead, any absolute heading change ≥ `reversal_deg`).
- [ ] **Step 4: Run** `... -m pytest -q tests/test_twoway.py` → PASS.
- [ ] **Step 5: Commit** `git add src/roverbench/dataset/twoway.py tests/test_twoway.py && git commit -m "feat(dataset): two-way route planner — shared stem, forced side each way"`

### Task 3: Use the planner in the GT menu (generator, `gt_candidates.py`)

**Files:**
- Modify: `src/roverbench/dataset/gt_candidates.py` (`gt_candidates` ~267-327, `make_gt_candidate_fn` ~330-337)
- Test: `tests/test_gt_candidates.py`

**Interfaces:**
- Consumes: `TwoWayParams`, `twoway_routes` (Task 2).
- Produces: `gt_candidates(..., two_way: TwoWayParams | None = None, reasons: collections.Counter | None = None)`
  and the same two keywords on `make_gt_candidate_fn`. With `two_way` set, the correct routes are
  `twoway_routes(...)[0]` instead of `_correct_paths(...)`; on a reason, `reasons[reason] += 1` and the menu has
  no correct route (the labeler then skips the decision). Wrong distractors and `_in_cone` are unchanged.

- [ ] **Step 1: Write the failing tests** in `tests/test_gt_candidates.py`:
  - `test_two_way_menu_has_two_feasible_routes_sharing_the_stem`: square grid, pose (2.0, 5.0), goal (9.0, 5.0),
    `two_way=TwoWayParams()` → exactly 2 feasible candidates (`candidate_feasible`), opposite `np.sign(c.side)`,
    and `c.waypoints_xz[:2]` equal (±0.01) for both; a `direct` distractor is still present.
  - `test_two_way_counts_reason_when_one_sided`: wall grid, `reasons=Counter()` → `reasons["one_sided"] == 1` and
    no feasible candidate.
- [ ] **Step 2: Run** `... -m pytest -q tests/test_gt_candidates.py` → the 2 new tests FAIL.
- [ ] **Step 3: Implement** the keywords as specified.
- [ ] **Step 4: Run** `... -m pytest -q tests/` → all pass (existing menu tests prove the default path is unchanged).
- [ ] **Step 5: Commit** `git add src/roverbench/dataset/gt_candidates.py tests/test_gt_candidates.py && git commit -m "feat(gt_candidates): two-way menu behind TwoWayParams"`

### Task 4: Wire the mode into `make_dataset.py` + configs

**Files:**
- Modify: `scripts/make_dataset.py`, `configs/make_dataset.yaml`, `src/roverbench/dataset/writer.py`
- Create: `configs/make_dataset_twoway.yaml`
- Test: `tests/test_writer.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `writer.sample_id(scene_id: str, chord_idx: int, dec_index: int, prefix: str = "c") -> str` →
    `f"{scene_id}_{prefix}{chord_idx:03d}"` + `f"_d{dec_index}"` when `dec_index` (today's rule, line ~161).
  - `configs/make_dataset.yaml` gains `two_way: {enabled: false, split_before_m: 1.0, min_split_ahead_m: 1.2, margin_m: 2.0, min_sep_m2: 0.25, min_fov_frac: 0.6}`.
  - `configs/make_dataset_twoway.yaml`: `defaults: [make_dataset, _self_]`, then `seed: 1`, `two_way.enabled: true`,
    `motion.trigger_m: 2.5`, `mining.min_block_m: [-1]`, `mining.quota_doorway: 0`, `mining.quota_detour: 60`
    (the pilot resizes it).
  - With `two_way.enabled`: `mine_chords(..., two_way=True, reject_counts=...)`; `make_gt_candidate_fn(..., two_way=TwoWayParams(...), reasons=...)`;
    a decision is also skipped when `sample_reject(lab.accepted, dec.fpv_visible_frac, p.min_fov_frac)` gives a
    reason; ids use prefix `"t"`; `report.json` gains
    `"two_way": {"mining_rejects": {...}, "planner_rejects": {...}, "sample_rejects": {...}}`.

- [ ] **Step 1: Write the failing test** in `tests/test_writer.py`:

```python
def test_sample_id_prefix():
    assert sample_id("00800-TEEsavR23oF", 7, 0) == "00800-TEEsavR23oF_c007"
    assert sample_id("00800-TEEsavR23oF", 7, 0, prefix="t") == "00800-TEEsavR23oF_t007"
    assert sample_id("00800-TEEsavR23oF", 7, 2, prefix="t") == "00800-TEEsavR23oF_t007_d2"
```

- [ ] **Step 2: Run** `... -m pytest -q tests/test_writer.py` → FAIL.
- [ ] **Step 3: Implement** `sample_id`, the config blocks and the `make_dataset.py` wiring above.
- [ ] **Step 4: Verify** `... -m pytest -q tests/` → all pass; `~/miniforge3/envs/habitat/bin/python scripts/make_dataset.py --cfg job | grep -A1 "two_way:"` shows `enabled: false`; `... scripts/make_dataset.py --config-name make_dataset_twoway --cfg job` shows `trigger_m: 2.5`, `min_block_m: [-1]` (or the list form), `quota_doorway: 0`, `seed: 1`, `enabled: true`. (`--cfg job` prints the config and exits before any rendering.)
- [ ] **Step 5: Commit** `git add scripts/make_dataset.py configs/make_dataset.yaml configs/make_dataset_twoway.yaml src/roverbench/dataset/writer.py tests/test_writer.py && git commit -m "feat(make_dataset): two-way mode config, _t ids, reject counts in report.json"`

### Task 5: Launchers and scene lists (generator)

**Files:**
- Create: `launch/run_twoway_dataset.sbatch`, `launch/run_twoway_augment.sbatch`
- Modify: `launch/README.md` (new section "Two-way frames")

**Interfaces:**
- `run_twoway_dataset.sbatch`: copy of `run_make_dataset_hm3d_a100.sbatch` with `REPO` (default the clone path),
  `CONDA_SH` (default `~/miniforge3/etc/profile.d/conda.sh`), `SPLIT` (`train`|`val`), `SCENE_LIST` default
  `output/twoway_scenes_${SPLIT}.txt`, `OUT_ROOT` default `output/twoway/${SPLIT}`, runs
  `python scripts/make_dataset.py --config-name make_dataset_twoway scene_dir=... out=... "$@"`, then (unless
  `ENHANCE=0`) `scripts/enhance_dataset.py --dataset "$out"` in the `enhance` env with `HF_HOME` unset (weights
  are in `~/.cache/huggingface`). Array `%1` on `gpu:a100:1`; thread caps exported.
- `run_twoway_augment.sbatch`: `scripts/augment_yaw.py --dataset output/twoway/${SPLIT} --out output/twoway_aug/${SPLIT} --min-fov 0.6 --num-tasks ... --task-id ...`
  then `enhance_dataset.py` over the new root; same env/caps conventions.
- Scene lists: `find -L data/hm3d/train -name '*.basis.glb' -printf '%h\n' | sort > output/twoway_scenes_train.txt` (and `val`).

- [ ] **Step 1: Write both launchers and the README section** (submit commands for pilot and full run, `SCENE_LIST` override for the pilot, how to read `report.json` `two_way` counts).
- [ ] **Step 2: Verify** `bash -n launch/run_twoway_dataset.sbatch launch/run_twoway_augment.sbatch` (no output); build both scene lists; `wc -l output/twoway_scenes_{train,val}.txt` prints the counts (expected ~800 and 100; report what it shows).
- [ ] **Step 3: Commit** `git add launch/run_twoway_dataset.sbatch launch/run_twoway_augment.sbatch launch/README.md && git commit -m "feat(launch): two-way dataset + yaw launchers for the bergia clone"` (scene lists stay in gitignored `output/`).

### Task 6: Pilot inspector (this repo)

**Files:**
- Modify: `src/rover_vlm/landmarks.py` (next to `Camera`)
- Create: `scripts/inspect_twoway.py`
- Test: `tests/test_landmarks.py`

**Interfaces:**
- Produces:
  - `route_entry_uv(cam: Camera, route_xz, step_m: float = 0.05) -> np.ndarray | None` — first point of the
    densified route inside the image (`Camera.in_frame`), normalized [u, v]; None if never in frame.
  - `scripts/inspect_twoway.py --root DIR [--root DIR ...] --out-json PATH --out-html PATH [--n-gallery 30] [--seed 0]`
    — per sample: the two accepted routes from `meta.json`, entry gap (`route_entry_uv` on both), `frac_in_fov`
    from `fpv_paths.json`, `route_events.describe_xz(meta, frame, route, turn=detect_turn(route), hidden_tail=hidden_tail_m(fpv_hidden_flags(sd, i), FPV_STEP_M), stops="d2")`
    reason per route. JSON: per-sample rows + summary (`n`, `shared_entry_rate` at gap ≤ 0.05, `both_describable_rate`,
    `min_fov` quantiles, reason counts, and `report.json` `two_way` counts summed over scenes). HTML: a gallery of
    `--n-gallery` random samples with both routes drawn on `fpv_enhanced.png` (fallback `fpv_raw.png`) via
    `rover_vlm.overlay.draw_path`, the goal via `draw_goal`, entry gap and reasons as captions; page follows the
    existing audit pages (`embed_jpeg`, light/dark tokens).

- [ ] **Step 1: Write the failing test** in `tests/test_landmarks.py`:

```python
def test_route_entry_uv_straight_ahead_enters_bottom_centre():
    cam = Camera((0.0, 0.0), (1.0, 0.0))
    uv = route_entry_uv(cam, [(0.0, 0.0), (5.0, 0.0)])
    assert abs(uv[0] - 0.5) < 1e-6 and abs(uv[1] - 1.0) < 0.02

def test_route_entry_uv_none_when_behind_camera():
    cam = Camera((0.0, 0.0), (1.0, 0.0))
    assert route_entry_uv(cam, [(0.0, 0.0), (-3.0, 0.0)]) is None
```

- [ ] **Step 2: Run** `uv run pytest -q tests/test_landmarks.py` → FAIL.
- [ ] **Step 3: Implement** `route_entry_uv` and the script (module docstring with the run command).
- [ ] **Step 4: Verify** `uv run pytest -q tests/test_landmarks.py` → PASS; `uv run python scripts/inspect_twoway.py --help` prints usage.
- [ ] **Step 5: Commit** `git add src/rover_vlm/landmarks.py scripts/inspect_twoway.py tests/test_landmarks.py && git commit -m "feat: inspect_twoway — shared entry, describability, review page for two-way frames"`

### Task 7: Pilot run (GPU — ask the user first)

**Files:** none committed (outputs gitignored). Pilot lists: `output/twoway_pilot_train.txt` = first 5 lines of the
train list, `output/twoway_pilot_val.txt` = first 3 of val.

- [ ] **Step 1: Ask the user** to approve two jobs on `gpu:a100:1` (one per split; `NTASKS=1 --array=0-0%1`), with the exact commands:
  `cd /nfs/home/bergia/Projects/SPACEITUP/spaceitup-habitat && sbatch --export=ALL,NTASKS=1,SPLIT=train,SCENE_LIST=output/twoway_pilot_train.txt --array=0-0%1 launch/run_twoway_dataset.sbatch` (and `SPLIT=val`, `SCENE_LIST=output/twoway_pilot_val.txt`).
- [ ] **Step 2: When the user reports the jobs finished**, read `logs/` and each scene's `report.json`; confirm samples were written and `fpv_enhanced.png` exists for each.
- [ ] **Step 3: Run** `uv run python scripts/inspect_twoway.py --root .../spaceitup-habitat/output/twoway/train --root .../output/twoway/val --out-json outputs/twoway_pilot.json --out-html outputs/twoway_pilot.html` (this repo).
  Expected: `shared_entry_rate` ≥ 0.95 (shared by construction); if lower, stop and diagnose before anything else.
- [ ] **Step 4: Publish** the review page as an artifact and report to the user: frames per scene, seconds per frame (render, SDXL) from the logs, reject counts by reason, shared-entry and describability rates, and the projected `quota_detour` / scene count to reach ≥ 3,000 train and ≥ 300 val frames. **Wait for the user** before Task 8.

### Task 8: Full run, yaw copies, hand-over (GPU — ask the user first)

- [ ] **Step 1: Ask the user** to approve the full run with the `quota_detour` and `NTASKS` chosen from the pilot:
  `sbatch --export=ALL,NTASKS=<n>,SPLIT=train --array=0-<n-1>%1 launch/run_twoway_dataset.sbatch mining.quota_detour=<q>` and the `val` twin (≤ 3 jobs total; pilot scenes are skipped by the `report.json` guard only if the same `OUT_ROOT` is used — keep it).
- [ ] **Step 2: When finished**, count frames per split (`find output/twoway/<split> -name meta.json | wc -l`) against the targets; list failed scenes from the logs.
- [ ] **Step 3: Ask the user**, then submit `launch/run_twoway_augment.sbatch` for `train` and `val`.
- [ ] **Step 4: Rerun** `inspect_twoway.py` on all four roots; report the final numbers.
- [ ] **Step 5: Hand-over:** update this repo's memory file `goal-plus-description-d4.md` and `NOTES.md` (untracked) with roots, counts, and the part-2 starting point (add `output/twoway{,_aug}` roots to `DATASET_ROOTS`). Commit nothing else.
