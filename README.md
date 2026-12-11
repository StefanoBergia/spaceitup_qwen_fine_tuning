# SPACEITUP — Rover Path VLM (Qwen3.5-2B fine-tuning)

Fine-tune Qwen3.5-2B (vision-language) to output a traversable path as waypoints from a
single forward-facing RGB image. **Current phase:** feasibility check on the open
[BAAI/ShareRobot](https://huggingface.co/datasets/BAAI/ShareRobot) `trajectory` subset
(6,870 samples: image + instruction → normalized `[[x,y],...]` waypoints) before building
the Habitat + Cosmos Reason 3 pipeline. See `CLAUDE.md` for full project context.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Everything lives on NFS, shared between the
login node and the GPU node (`thor`, SLURM `A100` partition).

```bash
uv sync            # creates .venv with Python 3.12 + all deps
```

## Repo layout

```
configs/          # YAML run configs (dataset size, LoRA rank, lr, per-GPU batch settings)
src/rover_vlm/    # importable package — shared data/model logic
scripts/          # thin CLI entrypoints (each has a docstring with usage)
slurm/            # sbatch files for GPU jobs on thor
data/             # (gitignored) downloaded dataset + prepared splits
outputs/          # (gitignored) checkpoints, logs, eval results, inspection reports
```

## Workflow

All CPU-only steps run on the login node; GPU steps are launched manually via
`sbatch slurm/<job>.sbatch`.

### 1. Download dataset + model (login node)

```bash
uv run scripts/download.py               # both dataset and model
uv run scripts/download.py --dataset-only
uv run scripts/download.py --model-only
```

Dataset lands in `data/sharerobot/trajectory/`; model weights go to the default
Hugging Face cache (`~/.cache/huggingface`, on NFS → visible from thor).

### 2. Inspect the dataset

```bash
uv run scripts/inspect_dataset.py        # report + overlay images → outputs/inspection/
```

### 3. Prepare splits

```bash
uv run scripts/prepare_data.py           # normalized conversations + nested subsets → data/prepared/
```

Held-out eval split is fixed across all runs; training subsets (500/1K/2K/5K/full) are
nested so scaling comparisons aren't confounded by subset composition.

### 4. Train (GPU)

Always validate the pipeline before submitting long jobs:

```bash
uv run scripts/train.py --smoke        # CPU, ~10 min: full pipeline on 4 samples
sbatch slurm/train_smoke.sbatch        # GPU, ~5 min: 20 steps on a 1g.20gb slice
```

**One-command option** — the entire experiment (all trainings + all evals + comparison)
as a single resumable job on one 3g.40gb slice (~4-6 h; resubmit to continue after a
failure or time limit — finished stages are skipped):

```bash
sbatch slurm/run_all.sbatch
```

Or run the stages individually — scaling runs (3g.40gb slice each; output dir derived
from the file name):

```bash
sbatch slurm/train.sbatch                                  # train_500 (default)
for f in train_1000 train_2000 train_5000 train_full; do
  sbatch slurm/train.sbatch data/prepared/$f.json
done
```

Adapters land in `outputs/runs/lora_<name>/adapter`. Logs: `outputs/slurm/`.

### 5. Evaluate (GPU) and compare (CPU)

```bash
sbatch slurm/eval.sbatch               # base model zero-shot only
sbatch slurm/eval.sbatch all           # base + every adapter under outputs/runs/
uv run scripts/compare_evals.py        # login node: table + scaling plot -> outputs/eval/
uv run scripts/visualize_predictions.py  # login node: interactive prediction explorer (HTML)
```

Every eval uses the same fixed split (`data/prepared/eval.json`). Per-model results go
to `outputs/eval/<tag>/{predictions,metrics}.json`; the comparison lands in
`outputs/eval/comparison.md` and `outputs/eval/scaling_curve.png`.

Metrics: parse rate, in-range rate, and — over parseable predictions — mean/median
resampled point error, endpoint error, and discrete Fréchet distance (all in
normalized [0,1] image coordinates).

`scripts/visualize_predictions.py` is the *qualitative* companion to the scaling plot:
it reads the same `predictions.json` files and writes a single self-contained
`outputs/eval/prediction_explorer.html` that overlays each model's predicted path (and
ground truth) on the source image, side by side, for a set of eval samples spread across
difficulty (ranked by base-model error). Open it in a browser or publish it as an
artifact. Tune with `--per-bucket` / `--max-image-px`.

## Habitat phase

A second, closer-to-target open dataset: Facebook Habitat–generated rover frames with
an A*-computed traversable path and per-waypoint visibility (`v` = 1 visible / 0
obstructed by the frame edge or an obstacle). Same conversation format and training/eval
code as the ShareRobot phase — only the data source and task prompt differ; the goal is
to sanity-check the pipeline on data that's structurally closer to the real rover task.

```bash
uv run scripts/prepare_habitat.py        # scans the mounted dataset -> data/prepared_habitat/
uv run scripts/inspect_habitat.py --num 16  # overlay path + visibility -> outputs/inspection_habitat/
```

`prepare_habitat.py` reads every sample dir under the mounted dataset, keeps
correct-path-in-FOV samples, and writes fixed-seed nested splits (`eval`, `train_500`,
`train_1000`, `train_2000`, `train_full`) plus `meta.json` to `data/prepared_habitat/`.
Images are referenced by their absolute NFS path (never copied).

**One-command option** — the entire habitat experiment (all trainings + all evals +
comparison) as a single resumable job on one 3g.40gb slice (~2-3 h; resubmit to continue
after a failure or time limit — finished stages are skipped):

```bash
sbatch slurm/run_all_habitat.sbatch
```

Or run the stages individually. Train (GPU) — same `scripts/train.py`, just pointed at the habitat splits:

```bash
sbatch slurm/train_habitat.sbatch                                   # train_full (default)
for f in train_500 train_1000 train_2000; do
  sbatch slurm/train_habitat.sbatch data/prepared_habitat/$f.json
done
```

Adapters land in `outputs/runs/habitat_<name>/adapter`.

Evaluate (GPU) and compare (CPU):

```bash
sbatch slurm/eval_habitat.sbatch habitat_base                                            # zero-shot baseline
sbatch slurm/eval_habitat.sbatch habitat_train_full outputs/runs/habitat_train_full/adapter  # per adapter, tag habitat_train_<size>
uv run scripts/compare_evals.py --eval-dir outputs/eval_habitat --meta data/prepared_habitat/meta.json
```

Results go to `outputs/eval_habitat/<tag>/{predictions,metrics}.json`, separate from the
ShareRobot `outputs/eval/` tree so the two phases' comparisons don't collide.

## Habitat classification phase

A second task on the *same* Habitat frames: each sample offers several candidate paths
(3 or 5), of which one is canonical and — in 46% of samples — more than one is
acceptable. The candidates are drawn on the frame with numbered badges and the model
answers `{"choice": N}`. This tests discrimination (does the model understand
traversability?) rather than generation.

```bash
uv run scripts/prepare_habitat_choice.py          # renders composites -> data/prepared_habitat_choice/
uv run scripts/inspect_habitat_choice.py --num 12 # overlays -> outputs/inspection_habitat_choice/
```

`prepare_habitat_choice.py` **requires `prepare_habitat.py` to have run first**: split
membership is copied from `data/prepared_habitat/` so both tasks use exactly the same
frames and can be compared sample by sample. Rendered composites go to
`data/prepared_habitat_choice/images/` (gitignored — the source dataset is never
written to); re-running skips images that already exist.

Run the whole experiment as one resumable job, then compare:

```bash
sbatch slurm/run_all_habitat_choice.sbatch
uv run scripts/compare_evals.py --task choice \
    --eval-dir outputs/eval_habitat_choice --meta data/prepared_habitat_choice/meta.json
```

Adapters land in `outputs/runs/habitat_choice_<name>/adapter`; results in
`outputs/eval_habitat_choice/<tag>/`.

Metrics: parse rate, valid-index rate, **strict accuracy** (vs. the canonical `label`)
and **accepted accuracy** (vs. the full `accepted` set — the headline number, since many
samples have several valid answers). Accuracies count an unparseable answer as wrong, so
they can't be inflated by dropping failures.

Build the results report (login node, after the evals):

```bash
uv run scripts/visualize_choice_results.py           # -> outputs/eval_habitat_choice/choice_results.html
uv run scripts/visualize_choice_results.py --per-bucket 6
```

Emits a single self-contained page (inline CSS/JS, base64 images — no external requests,
so it can be published as an artifact directly): headline tiles, accuracy vs. training-set
size against both chance baselines, the chosen-index distribution for base vs. LoRA vs.
ground truth, the metrics table, an error breakdown by decision margin, and a gallery of
real eval frames grouped by how ambiguous the decision was (mistakes included). The page
template lives in `scripts/_choice_report.html`.

> **Dashes are a reading aid, not training input.** `inspect_habitat_choice.py` and the
> report gallery re-render frames with occluded stretches **dashed** so you can see what
> passes behind an obstacle. The composites in `data/prepared_habitat_choice/images/` draw
> every path **solid** — the model gets no occlusion cue and must infer depth from the
> image. Pass `--solid` to either script to see exactly what the model receives.
> `render_choice_image()` defaults to solid for this reason; keep the defaults when
> generating data, or the training images change and the existing adapters no longer match.

> **Read accuracy against the right baseline.** Every sample contains a straight-line
> `direct` candidate that is correct in only 11 of 4,398 samples. A model that learns
> nothing but "never pick the straight line" scores ~0.49 accepted accuracy, versus ~0.36
> for uniform guessing. `meta.json` and the comparison table both report
> `chance_accepted_excluding_direct` — that ~0.49 line, not raw chance, is the bar to beat.

> **Note:** the interactive `scripts/visualize_predictions.py` explorer is ShareRobot-only
> — it expects 2-element `[x,y]` predictions and does not yet understand the habitat
> `{"path","goal"}` format. For qualitative habitat inspection use
> `scripts/inspect_habitat.py`; a habitat explorer is a deferred follow-up.

## Comparing base model sizes

Both habitat sweeps are parameterized by base model, so the same experiment can be
re-run on a smaller Qwen3.5 and the scaling curves overlaid. The model argument
suffixes the **output trees**; eval tags are deliberately left identical across
models, which is what makes the overlay possible.

```bash
sbatch slurm/run_all_habitat.sbatch 0.8b          # -> outputs/runs_0.8b/, outputs/eval_habitat_0.8b/
sbatch slurm/run_all_habitat_choice.sbatch 0.8b   # -> outputs/eval_habitat_choice_0.8b/
```

No argument (or `2b`) reproduces the original Qwen3.5-2B paths exactly. An unrecognized
model name exits non-zero rather than falling back to the default — a typo must never
quietly write into a completed tree.

Overlay the two models once both sweeps finish (output goes to `--eval-dir`; the
`--compare-dir` tree is read-only):

```bash
uv run scripts/compare_evals.py \
    --eval-dir outputs/eval_habitat_0.8b --label 0.8B \
    --compare-dir outputs/eval_habitat --compare-label 2B \
    --meta data/prepared_habitat/meta.json
```

In the overlaid plot, **colour is the metric and line style is the model** (solid =
`--eval-dir`, dashed = `--compare-dir`).

`scripts/train.py` and `scripts/evaluate.py` both take `--model-id` directly if you
want a size the sbatch wrappers don't list. `evaluate.py` records the resolved id in
`metrics.json` and `train.py` writes a `train_config.json` next to each adapter, so a
result tree says which model produced it instead of relying on directory naming.

> **A LoRA target that matches nothing is fatal, not a warning.** PEFT silently ignores
> unmatched `target_modules`, which would train fewer parameters than intended and only
> surface as a flat loss curve hours into a job. `train.py` checks every target against
> the loaded module tree and exits with the unmatched names. Qwen3.5-2B and Qwen3.5-0.8B
> both match `LORA_TARGETS_TEXT` in full (6 full-attention layers, 18 linear-attention,
> 24 MLPs), so no change is needed between those two.

## Re-running everything on a grown dataset (`VERSION`)

The Habitat generator keeps producing samples, so the dataset grows between rounds
(4,398 sample dirs at the first prep → 9,688 on 2026-07-21). Re-preparing reshuffles the
fixed-seed splits over a different record list, so **a new prep is a new experiment**:
its eval set is not the old eval set, and its numbers belong in their own tables.

`VERSION` keeps the rounds apart. It suffixes the data dir *and* both output trees
together, so a re-prep can never land in a completed run's results; `SIZES` picks which
training subsets to run. Empty `VERSION` (the default) reproduces the original paths
exactly.

Round 2 (`_v2`, ~9.1K samples, eval grown to 1,000, `train_full` only) — prep on the
login node:

```bash
uv run scripts/prepare_habitat.py \
    --out-dir data/prepared_habitat_v2 --eval-size 1000 --train-sizes ""

mkdir -p data/prepared_habitat_choice_v2
ln -s ../prepared_habitat_choice/images data/prepared_habitat_choice_v2/images

uv run scripts/prepare_habitat_choice.py \
    --src-splits data/prepared_habitat_v2 --out-dir data/prepared_habitat_choice_v2
```

The symlink reuses the composites already rendered for round 1 — rendering is keyed by
sample id and skips files that exist, so only the new frames cost anything. It only ever
*adds* to the shared images dir, leaving round 1 valid.

Then all four experiments (2B / 0.8B × regression / classification) in **one job**:

```bash
sbatch slurm/run_all_experiments.sbatch      # ~6-9 h serial on a 3g.40gb slice
```

It runs the two per-task scripts four times with `VERSION=_v2 SIZES=train_full`, then
builds both 2B-vs-0.8B overlays. Every stage is skipped when its adapter or
`metrics.json` already exists, so a job that dies or times out is resumed by simply
resubmitting. Results land in `outputs/runs_v2{,_0.8b}/` and
`outputs/eval_habitat{,_choice}_v2{,_0.8b}/`.

> With a single training size, `scaling_curve.png` is one marker per model — the real
> deliverable this round is `comparison.md` (base vs. `train_full`, per model).

> **Splits from different rounds are not interchangeable.** Each round is internally
> clean (`prepare_habitat.py` asserts eval ∩ train = ∅), but rounds overlap each other:
> 39% of the v2 eval set was in round 1's training data, and 89% of round 1's eval set is
> in v2's training data. So a round-1 adapter must never be scored on the v2 eval split,
> and vice versa. This rules out the obvious "score the old adapter on the new eval set
> to isolate the effect of more data" experiment — cross-round numbers are *different
> test sets, each valid on its own*, not a controlled comparison.

> **Rounds 1 and 2 were also scene-leaked**, which was only noticed when round 3 arrived
> with a scene-disjoint split: **392 of v2's 397 eval scenes are also in its train split**.
> `make_splits` shuffles *samples*, and a scene contributes many samples, so the same room
> lands on both sides. Every pre-v3 Habitat accuracy is therefore optimistic by an unknown
> margin, and v3's numbers are the first honest ones — not comparable to either earlier
> round, in either direction.

## Round 3 — the yaw-augmented dataset and the goal-conditioned prompt

Round 3 exists to fix the endpoint collapse written up in `docs/endpoint_collapse.md`: the
generator used to yaw the camera onto the goal, so `goal.uv[0] == 256.0` on every 512-wide
render and all 9,140 v2 samples had `path[-1][0] == 0.5`, sd 0.00000. LoRA learned that
pin perfectly (base `pred_end_x_sd` 0.2951 → fine-tuned 0.0000) and no real route ending
off-axis was reachable. Two things changed:

**1. The generator re-rendered with camera-yaw jitter** and now ships its own manifests at
`/nfs/projects/spaceitup/rover_navigation/data/manifest_{train,val}.jsonl`. Each original
sample gets 1–2 children yawed by up to ±37°, solved to land the goal at a sampled
`meta.aug.goal_x_target`; the renders live in a second tree, `habitat_generated_aug/`.

| | train | val |
|---|---|---|
| manifest rows | 24,303 | 2,654 |
| prepared (after the `correct_path_in_fov` filter) | 23,770 | 2,591 |
| scenes | 651 | 79, **disjoint from train** |
| original (yaw 0) / augmented | 8,958 / 14,812 | 998 / 1,593 |
| path terminus x sd | 0.141 overall, **0.179 augmented**, 0.000 original | 0.140 |

0.179 is wider than the real-TUM ground-truth sd of 0.129, so the training distribution
now covers the real one. The `direct` shortcut also drops to 0.2% of samples, which
removes the ~0.50 chance floor the classification task used to have.

**2. The goal is handed to the model instead of asserted to be straight ahead.**
`HABITAT_PROMPT` claimed *"the goal is located straight ahead"* — true of the old renders,
false for 61% of the new ones. `HABITAT_PROMPT_GOAL` names the goal as `[x, y, v]` and
asks only for the route to it; the answer drops the `"goal"` key and its **final waypoint
is that goal**. This is lossless: the correct candidate's polyline already terminates
exactly at `goal.uv` (verified on the whole dataset), and the prep asserts it.

`HABITAT_PROMPT` is kept verbatim rather than edited, because `src/rover_vlm/real_data.py`
imports it and every record in `data/prepared_real/` and every prediction under
`outputs/eval_real*` was built with it — editing in place would silently reinterpret those
artifacts. `parse_path_answer` accepts both shapes (no `"goal"` key ⇒ `goal = path[-1]`),
so old prediction files re-aggregate identically.

Prep is manifest-driven — **no split is invented here**, and three properties are asserted
before anything is written: eval/train share no sample id, no *scene*, and no augmented
sample is separated from the parent it was yawed from.

```bash
uv run scripts/prepare_habitat.py --out-dir data/prepared_habitat_v3 --goal-in-prompt
uv run scripts/inspect_habitat.py --num 12 --split data/prepared_habitat_v3/eval.json \
    --out-dir outputs/inspection_habitat_v3

VERSION=_v3 SIZES=train_full sbatch slurm/run_all_habitat.sbatch 2b
```

Results land in `outputs/runs_v3/` and `outputs/eval_habitat_v3/`.

> **`to_goal` is the number that matters.** Once the goal is in the prompt, a blind
> predictor gets the endpoint for free, so `straight` (centre line) and `constant` (the
> set's mean path) stop being honest floors — the bar is a straight line from the rover to
> the *given* goal. `trivial_baselines` computes it as `to_goal`, and `comparison.md`
> prints all three. A model that does not beat `to_goal` has not used the image at all,
> whatever its absolute error looks like. `goal_point_error`, `goal_visibility_accuracy`
> and the new `goal_copy_rate` no longer measure inference either — they are a
> copy-fidelity check on the endpoint the model was handed.

`comparison.md` also slices error by `habitat_meta["source"]`. 38% of the round-3 training
mix is still yaw-0 originals whose goal sits at x=0.5 exactly; if that pinned mode costs
the model anything, the augmented slice scores worse than the original one, and the
follow-up is an augmented-only rerun.

## Results — round 3 (job 91272, 2026-09-10, 8h01m)

| | base | LoRA (23,770) |
|---|---|---|
| parse rate | 0.955 | **1.000** |
| mean point err | 0.359 | 0.072 |
| median point err | 0.338 | **0.025** |
| visibility acc | 0.726 | **0.923** |
| `shape_correlation` | +0.124 | **+0.730** |
| `endpoint_spread` pred sd | 0.231 | **0.1396** (gt 0.1396) |
| beats `to_goal` | 0.3% | **53.0%** |

**The collapse is fixed.** Predicted endpoint spread now matches the ground truth's
(was sd 0.0000, 100% at x=0.5), and `shape_correlation` +0.730 is the first real evidence
a model here reads the image — the pinned models scored −0.017 overall and −0.114 on the
curve clips, i.e. bending *against* the true route.

> **Read the win rate, not the mean.** The set mean (0.072) is above the `to_goal` floor
> (0.044), which reads as "the model lost". It didn't: it beats the straight line on 53.0%
> of samples and its median error (0.025) is well under the floor's (0.042). The mean is
> carried by a small number of catastrophic misses — the worst 10% of samples hold **59.4%**
> of all error. `win_vs_to_goal` in `comparison.md` is the honest summary.

Sliced by `consistency.start_edge`, the whole story is the route's *start*:

| gt entry edge | n | model mean | model median | `to_goal` | model wins | wrong edge |
|---|---|---|---|---|---|---|
| bottom | 2,013 (77.7%) | 0.0507 | 0.0240 | 0.0529 | **63.4%** | 7.1% |
| left | 294 (11.3%) | 0.1211 | 0.0302 | 0.0146 | 20.1% | 27.9% |
| right | 284 (11.0%) | 0.1684 | 0.0407 | 0.0130 | 13.4% | **48.6%** |

On the 77.7% of routes that start where the rover actually is, **the model beats the
image-blind baseline** on mean *and* win rate. All of the apparent loss comes from the
22.3% of routes clipped to enter from a side edge, where a straight line is nearly exact
(0.013) and the model picks the wrong edge up to half the time, at ~0.5–0.6 per miss.

## Round 4 — hand over the route's start as well

The side-entry failure is an ambiguity, not a training failure. Train and eval entry-edge
distributions match (75.3% / 75.9% bottom) and left ≈ right in training (12.0% / 12.8%),
so nothing in the labels teaches a side preference — but for a side-entry route the
rover's own position is off-frame, and the prompt never said where it was. Same class of
under-specification as "the goal is located straight ahead".

`HABITAT_PROMPT_ENDPOINTS` names both ends; the model supplies only the route between them.
Framings are now explicit (`FRAMINGS = legacy | goal | endpoints`), with `--goal-in-prompt`
kept as an alias so round 3 still reproduces.

```bash
uv run scripts/prepare_habitat.py --out-dir data/prepared_habitat_v4 --framing endpoints
uv run scripts/inspect_habitat.py --num 12 --split data/prepared_habitat_v4/eval.json \
    --out-dir outputs/inspection_habitat_v4
VERSION=_v4 SIZES=train_full sbatch slurm/run_all_habitat.sbatch 2b
```

> **Headroom is thin, so pick the metric first.** With both ends given, `to_goal` *is* the
> connect-the-dots answer. Round 4 passes if `win_vs_to_goal` rises above round 3's 53.0%
> and the entry-edge slice flattens (side-entry mean down from 0.144, wrong-edge rate down
> from 27.9% / 48.6%). If instead the win rate sits near 50% with mean ≈ `to_goal`, handing
> over both endpoints has saturated the task, and the next move is a *coarser* goal cue — a
> bearing or a quadrant — rather than exact coordinates.

Round 3 peaked at 30 GB RSS against a 64 GB request, so `run_all_habitat.sbatch` now asks
for 40 GB: on a shared box where a single 900 GB job can block the partition, over-reserving
delays your own job behind other users.

## Results — round 1 vs. round 2

Round 1: 3,660 train / 500 eval (jobs 87428, 87657, 87773, 87794).
Round 2 (`_v2`): 8,140 train / 1,000 eval (job 87995, all four experiments, 6h40m).

> **Read the round-to-round deltas with care.** The two rounds use *different eval sets*,
> so a delta mixes "more training data" with "different test frames". For the part of
> the difference that is actually attributable to data volume, see the doubly-held-out
> analysis below.

**Path + visibility regression**

| Model | Round | Train | parse | mean pt err | Fréchet | vis. acc | goal err | goal vis. acc |
|---|---|---|---|---|---|---|---|---|
| 2B base | 1 | — | 0.954 | 0.438 | 0.714 | 0.689 | 0.402 | 0.243 |
| 2B base | v2 | — | 0.965 | 0.432 | 0.698 | 0.695 | 0.372 | 0.225 |
| 2B + LoRA | 1 | 3,660 | 1.000 | 0.123 | 0.228 | 0.831 | 0.033 | 0.750 |
| **2B + LoRA** | **v2** | **8,140** | 1.000 | **0.102** | **0.187** | **0.877** | **0.025** | **0.867** |
| 0.8B base | 1 | — | 0.026 | 0.794 | 1.009 | 0.454 | 0.729 | 0.615 |
| 0.8B base | v2 | — | 0.021 | 0.862 | 1.176 | 0.567 | 0.934 | 0.762 |
| 0.8B + LoRA | 1 | 3,660 | 1.000 | 0.131 | 0.245 | 0.784 | 0.029 | 0.688 |
| **0.8B + LoRA** | **v2** | **8,140** | 1.000 | **0.108** | **0.198** | **0.869** | **0.026** | **0.860** |

**Path classification** (chance 0.275 strict / 0.363 accepted / **0.499 excluding the `direct` shortcut**)

| Model | Round | Train | strict | accepted | picked direct |
|---|---|---|---|---|---|
| 2B base | 1 | — | 0.256 | 0.322 | 0.364 |
| 2B base | v2 | — | 0.221 | 0.282 | 0.366 |
| 2B + LoRA | 1 | 3,660 | 0.872 | 0.898 | 0.000 |
| **2B + LoRA** | **v2** | **8,140** | **0.887** | **0.917** | 0.002 |
| 0.8B base | 1 | — | 0.240 | 0.302 | 0.330 |
| 0.8B base | v2 | — | 0.277 | 0.336 | 0.299 |
| 0.8B + LoRA | 1 | 3,660 | 0.832 | 0.876 | 0.000 |
| **0.8B + LoRA** | **v2** | **8,140** | **0.861** | **0.892** | 0.002 |

The base-model rows are the sanity check on the two eval sets: with no training involved,
a round's numbers should only move by sampling noise, and they mostly do (2B regression
parse 0.954 → 0.965, mean error 0.438 → 0.432). The 0.8B base rows swing more, but they
are computed from ~2% of frames and mean nothing — see the survivorship note below.

### What did the extra data actually buy?

Settled by three comparisons with different biases (report:
`uv run scripts/visualize_crossround.py`, and `scripts/compare_crossround.py` for the
numbers alone). **Path regression improved; classification did not measurably.**

Regression, paired on 553 frames absent from round 1's pool — **10 of 10 comparisons
favour v2 significantly**, both model sizes. Waypoint error 0.1189 → 0.1031 (2B),
visibility 0.8432 → 0.8743, goal visibility p=2.9e-07. The exposure asymmetry does *not*
confound this: the round-1 model does not degrade in unfamiliar rooms at all (it scores
slightly better on the 553 than on its own eval), so path geometry transfers across
scenes and the gain is attributable to data.

Classification is the opposite, and the raw test is misleading:

| | raw paired gap | − exposure artifact | = attributable to data | independent estimate |
|---|---|---|---|---|
| 2B strict | +5.61 pts | 4.56 | **+1.05** | +1.5 (ns) |
| 2B accepted | +4.70 pts | 2.82 | **+1.88** | +1.9 (ns) |
| 0.8B strict | +3.07 pts | 0.20 | **+2.88** | +2.9 (ns) |
| 0.8B accepted | +2.35 pts | 0.80 | **+1.55** | +1.6 (ns) |

The round-1 **2B** model loses 4.56 points of strict accuracy purely from being tested in
rooms it never trained in, which accounts for ~80% of its apparent deficit. Discounting
that leaves +1.05, essentially identical to the independent estimate from each model's own
eval split. Two methods with unrelated biases landing on the same value is the strongest
evidence available here.

> A finding worth carrying forward: the **2B is far more scene-dependent than the 0.8B**
> for classification (−4.56 vs −0.20 points on unfamiliar rooms). The larger model leans
> on room-specific memorization the smaller one cannot afford. Every rover deployment room
> is unseen, so this is worth measuring directly — a **scene-disjoint** split (group by
> scene before shuffling in `make_splits`) would make it visible instead of latent.

#### The three methods

No single comparison settles it, so all three are on the report. They agree everywhere
except where the exposure asymmetry bites — which is itself the evidence that the
asymmetry, not the data, drives the classification result.

| | frames | pairing | exposure bias | needs GPU |
|---|---|---|---|---|
| **paired-553** | v2 eval absent from round 1's pool | paired | v2 favoured (0% vs 99% scene exposure) | yes — `slurm/eval_crossround.sbatch` |
| **matched-55** | held out by *both* rounds | paired | none (100%/100%) | no — existing predictions |
| **unpaired** | each model on its own round's split | unpaired | none | no |

The **matched-55** set is unbiased but only powered for large effects: it confirms the
regression gains (2B mean error 0.0961 vs 0.1200, CI excludes zero) and returns ns on
classification with discordant counts of 4-vs-2 — too few to resolve a 2-point difference.
That is a power limit, not evidence of no effect.

The **unpaired** comparison is licensed by the difficulty control above (the untrained base
model scores identically on both eval splits, every CI crossing zero), and it is what the
exposure-discounted paired-553 numbers are checked against.

Splitting a round's own data (`SIZES="train_2000 train_full"`) remains the only way to get
a scaling curve free of all of this — which is what the round-1 sweep did.

### Reading the numbers

Both models saturate the output format after LoRA (parse 1.000), from a 2B base at 0.965
and a 0.8B base at 0.021 — the small model cannot produce the format zero-shot at all.

**2B vs 0.8B, paired tests on the same 1,000 frames** (`src/rover_vlm/compare.py`):

| Metric | 2B | 0.8B | test | verdict |
|---|---|---|---|---|
| mean point error | 0.1020 | 0.1076 | bootstrap CI [-0.0126, +0.0012] | not significant |
| Fréchet | 0.1875 | 0.1975 | CI [-0.0227, +0.0023] | not significant |
| waypoint visibility acc | 0.8774 | 0.8692 | CI [-0.0015, +0.0175] | not significant |
| goal point error | 0.0252 | 0.0264 | CI [-0.0022, -0.0001] | significant, but ~1 px at 768 |
| goal visibility | — | — | McNemar p=0.573 | not significant |
| strict accuracy | 0.887 | 0.861 | McNemar p=0.0148 | **significant** |
| accepted accuracy | 0.917 | 0.892 | McNemar p=0.0088 | **significant** |

Read: **geometry converges, occlusion reasoning does not.** With enough data the 0.8B
matches the 2B on where the path goes; it stays behind on choosing which drawn path is
actually traversable. This reproduces round 1 on a doubled eval set — and without round
1's survivorship caveat, since both fine-tunes now parse 1.000 of the eval set, so the
error means cover all 1,000 frames rather than a self-selected subset. The caveat still
applies to **0.8B base**, which parses 2.1% — its error columns describe 21 frames and
the comparison page flags them rather than plotting them as a peer.

Two other things worth knowing: **2B base scores *below* chance on classification**
(0.221 vs 0.275 strict, picking the straight-line `direct` candidate 36.6% of the time) —
it is actively drawn to the shortcut, not guessing. And both fine-tunes drop
`picked_direct` to 0.002 while clearing the 0.499 no-direct floor by ~0.39, so the
accuracy is real discrimination rather than shortcut avoidance.

## Reasoning-trace phase (Cosmos3-Nano)

Both Habitat tasks predict *what* to do but not *why*. This phase labels each sample with
a natural-language reasoning trace, generated by `nvidia/Cosmos3-Nano`, which will later be
trained into Qwen3.5 inside its native `<think></think>` block.

**Strategy: justify the ground truth.** Cosmos is shown the frame *and* the known-correct
answer and asked to explain why it holds. It never has to solve the task, so a trace can
never contradict its label.

That creates one hazard worth naming, because it silently destroys the dataset if missed.
At inference Qwen will **not** know the answer, so a trace like *"since candidate 1 is
given as correct…"* teaches exactly the wrong reflex — such a trace is worse than none.
`rover_vlm.traces.leakage_spans()` detects that phrasing, and **leakage rate is the gate
for the whole phase**: it must be 0 before labelling at scale.

### Setup (login node — needs network)

```bash
uv run scripts/download.py --cosmos     # ~35 GB into the shared HF cache
bash slurm/cosmos3_env.sh               # builds .venv-cosmos3 (vLLM, cu128)
```

A second venv is unavoidable: vLLM pins its own torch, which cannot coexist with this
repo's `torch==2.10.0+cu128`. Only the server lives there — the client is plain HTTP and
runs from the main `.venv`.

**The CUDA build is the fiddly part.** `uv`'s `--torch-backend=cu128` only picks *torch*'s
wheel index; it does nothing to vLLM's own precompiled extension. The vllm wheel on PyPI is
a CUDA 13 build, so a plain `uv pip install vllm==0.21.0` dies at import with
`ImportError: libcudart.so.13` even though torch resolved to cu128 correctly — thor's
driver is 570.158.01 and CUDA 13 needs ≥ 580. vLLM publishes per-CUDA builds as **GitHub
release assets**, and `cosmos3_env.sh` installs the `+cu129` one, which links
`libcudart.so.12` (already provided by the cu128 torch stack) and runs fine on a 12.8
driver under CUDA minor-version compatibility. There is no `+cu128` asset — cu129 is the
CUDA-12 variant.

### Serve, then iterate (server on thor, client on odin)

```bash
sbatch slurm/serve_cosmos3.sbatch        # writes outputs/cosmos3_endpoint.txt when READY
```

The job serves only the *reasoner* tower of the Mixture-of-Transformers checkpoint (via an
`--hf-overrides` architecture swap) and holds it for 8 h. Because odin reaches thor over
TCP, you iterate prompts from the login node against that one long-lived server instead of
paying a 35 GB model load per attempt:

```bash
# smoke test — 3 samples, full prompt and raw reply printed
uv run scripts/label_traces.py --task choice \
    --split data/prepared_habitat_choice_v2/eval.json --limit 3 --show

# an iteration round, after editing the prompts in src/rover_vlm/traces.py
uv run scripts/label_traces.py --task path \
    --split data/prepared_habitat_v2/eval.json --limit 30 --prompt-version v2
```

Each run writes `outputs/traces/<task>_<prompt-version>.jsonl` (flushed per line, so a
killed run keeps its partial output) and prints the gate:

```
  parsed a trace   30/30
  answer matches   30/30      # drift check: did it echo the sample it was shown?
  LEAKAGE           0/30      # must be 0
  median words     94         # target 60-150, trainable length
```

Bump `--prompt-version` each round so revisions stay comparable on the same sample ids.
`scancel` the serve job when done.

### What the prompt iteration actually found

Five rounds, each fixing a distinct failure. Worth reading before editing the prompts,
because most of these are invisible in the summary numbers:

1. **Harvest the answer, not `<think>`.** v1 scraped Cosmos's think block and every trace
   opened *"Okay, let's see. The user wants me to explain why candidate 1 is…"*. That block
   is its private deliberation about *our request*, so it will always talk about the user
   and the answer. The trace is now a `reasoning` field inside the answer JSON, and
   `<think>` is discarded.
2. **Never put concrete nouns in the prompt.** The rules once illustrated specificity with
   *"the floor between the sofa and the kitchen counter"* — and 2 of 12 traces then
   described a kitchen counter that was not in the frame. A labelling prompt must not
   supply vocabulary for the scene; `tests/test_traces.py` now asserts it doesn't.
3. **Don't make the model echo large ground truth.** Re-emitting the full waypoint list
   cost ~200 tokens, halved throughput, and tipped Cosmos into pretty-printed fenced JSON
   that dropped the `<answer>` tags entirely. It echoes just the goal now — same drift
   check, 1% of the cost.
4. **Bound the scratch block.** Told to "think as long as you need", Cosmos occasionally
   spent 3,000+ words and hit the token cap before ever closing `</think>`, losing the
   sample. Healthy runs use ~200-400 scratch words.
5. **Demand one JSON object explicitly.** Otherwise it writes the reasoning as bare prose
   and the echoed answer — the only check that it looked at the right sample — is gone.

The parser is deliberately forgiving of all of this: missing `<answer>` tags, fenced JSON,
and bare prose are all salvaged, because at full-dataset scale a formatting slip must not
silently delete a good label. `answer_payload()` keeps *unverifiable* separate from
*wrong*, so a formatting slip is never scored as the model drifting off-sample.

### Where things live

| Piece | File |
|---|---|
| Prompts, `<think>` parsing, leakage detection | `src/rover_vlm/traces.py` |
| Labelling client (`--limit N --show` is the smoke test) | `scripts/label_traces.py` |
| vLLM venv builder (login node) | `slurm/cosmos3_env.sh` |
| Serving job | `slurm/serve_cosmos3.sbatch` |
| CPU tests | `tests/test_traces.py` |

### Full-dataset labelling (path regression, v6)

v6 cleared the gate, so the whole path-regression dataset gets labelled with it — 8,140
`train_full` + 1,000 `eval` = **9,140 samples**:

```bash
DATA=data/prepared_habitat_v2 VERSION=v6 sbatch slurm/label_full_path.sbatch
```

(The sbatch now defaults to the round-4 relabel, `DATA=data/prepared_habitat_v4 VERSION=v7`
— see below; the two variables reproduce this run.)

One job serves the model *and* runs the client against localhost, so there is no second
terminal to keep alive — the 2026-07-22 server was started under `srun` and died with its
terminal. It asks for `gpu:3g.40gb:1`, not the full A100: the reasoner only loads 16.65 GiB.

Output lands in `outputs/traces_full/path_v6_{train_full,eval}.jsonl`, deliberately *not* in
`outputs/traces/`, so the prompt-iteration runs the report is built from stay untouched.

**The job is safe to re-submit.** Every client call passes `--resume`, which skips finished
samples and retries failed ones, so a timeout or `scancel` costs only what was in flight.
`label_traces.py` also refuses to truncate a non-empty output file unless you pass
`--resume` or `--overwrite`.

Runtime: sequential labelling measured 5–10 s/sample, i.e. 13–25 h. `--concurrency 8`
(the default in the sbatch) overlaps requests — verified at 7.9× client-side against a mock
endpoint, though the real ceiling is vLLM's batching on one MIG slice, so budget 2–4 h plus
~10 min of model load. `--time` is 12 h, well past that.

The choice task is **not** included: this run is path regression only.

#### The run, and the leak it exposed

Job 88327 **completed** — 9,140 samples in 3h37m at ~43/min, 0 request errors, 17 no-trace,
17 truncated, median 94 words. But it surfaced a failure the 20–50-sample prompt-iteration
gate could not resolve: **~5% of path traces leak the answer** by referring to a route the
rover was handed — *"I continue along the planned path"*, *"trust the pre-planned
trajectory"*, *"hiding the ground truth for several waypoints"*.

This is prompt-caused and specific to the path task. Its prompt states *"The route it should
take … is: {json}"* and asks the model to justify *"this route"*, so the model adopts the
framing of a pre-existing plan. The choice task, which hands no route, has **0%** — that
asymmetry is the diagnosis. At inference Qwen has no planned route, so a trace that defers to
one teaches the wrong reflex, which is exactly what the leakage gate exists to prevent.

The gate missed it because `leakage_spans()` targeted meta-framing (*"the correct answer"*,
*"as stated"*), not handed-route vocabulary — so *"path v6: 0/20 leakage"* was a **detector
blind spot, not a clean result** (re-scanning the smoke runs with the fixed detector finds
1/20 on path v5 and v6). The lesson: a ~5% rate cannot be resolved at n=20–50, and the gate
must include handed-route patterns for any task that hands the answer shape over.

#### Filtering (`scripts/filter_traces.py`)

`leakage_spans()` was extended with the handed-route family (clear-only boundary: *"the
planned/pre-planned/designated/known path"*, *"ground truth"* — but **not** bare *"intended
path"*, which reads as the rover's own intent). Then:

```bash
uv run scripts/filter_traces.py        # both path_v6 splits
```

reads the raw `outputs/traces_full/*.jsonl`, re-scores leakage with the current detector, and
writes a sibling `*.filtered.jsonl` **non-destructively** — every row preserved, annotated
with `keep` / `drop_reason` / re-scored `leakage`. Drop priority: error → no-trace →
truncated → leak → drift (verifiable JSON whose goal ≠ ground truth). Salvaged prose lacking
a JSON envelope is *kept*. Measured result:

| split | n | kept | dropped (leak / no-trace / drift) |
|---|---|---|---|
| train_full | 8,140 | **7,768** (95.4%) | 348 / 16 / 8 |
| eval | 1,000 | **953** (95.3%) | 46 / 1 / 0 |

The kept set is leak-free by the detector that defines the gate (the script asserts it), and
7,768 clean training traces is well past phase-1's ~2K sweet spot. The dropped ~400 leave
gaps; recovering them with a v7 prompt that forbids pre-existing-route language, re-labelling
just the dropped ids (`label_traces.py --ids … --resume`), is a documented future option, not
done here.

> ℹ️ **The path source images moved — and the prepared splits were repointed.** On
> 2026-07-27 the FPV renders the splits reference at
> `/nfs/projects/spaceitup/rover_navigation/data/habitat_generated/dataset/<scene>/samples/…`
> were reorganised (by another user) into a `train/`+`val/` layout — the `dataset/` tree is
> gone. The labelling run read them before the change, so the traces are unaffected.
> `scripts/repoint_habitat_paths.py` rewrote every prepared JSON's image paths
> `…/dataset/` → `…/train/` (all resolve there; "both" cases are byte-identical copies),
> backing originals up to `data/_prepared_backup_pre_move_<stamp>/` and asserting 0 missing
> after — so training resolves images again. It is dry-run by default; `--apply` to write.
> Not touched: `habitat_data.py`'s `DATASET_ROOT` (the scan root for a *fresh* prepare run) —
> with the source now split across `train/`+`val/`, how a new prepare should treat that split
> is a design decision, not a mechanical repoint.

`uv run scripts/visualize_traces.py` renders every revision side by side: gate metrics per
version (each column carrying a definition of what it does and does not mean), then one card
per frame showing **the prompt that was sent beside the trace it produced**, for every
version that covered that frame, and finally the literal diff between consecutive prompts.

Prompts are re-rendered per frame through each version's own recovered code rather than
reusing the stored string — a recovered prompt belongs to the one sample it was rendered
for, and pasting it onto another card would show the wrong ground truth.

Classification frames are re-rendered from the source dataset with `dashed=True`, so a
candidate's occluded stretches break into dashes and you can see whether a route the trace
calls blocked really does pass behind something. As in `visualize_choice_results.py` this
is a **reading aid for the report only** — the training composites stay solid, because
dashing hands the model an occlusion cue it is supposed to infer. `--solid` shows the
composites verbatim; `--dataset-root` points at the Habitat samples.

The prompt text itself is not in git: `src/rover_vlm/traces.py` was first committed already
at v6, and the run records store the version tag but not the prompt body. It is instead
recovered from the session transcript by `scripts/recover_trace_prompts.py`, which replays
every Write, Edit and Bash patch in order and snapshots the file at the moment each
labelling run was launched:

```bash
uv run scripts/recover_trace_prompts.py \
    --transcript ~/.claude/projects/<project>/<session-id>.jsonl
```

It writes `scripts/trace_prompt_history.json` — the durable artifact, since the script only
works while the transcript survives. Two guards keep the output honest: the replay must
reproduce the current `traces.py` byte for byte or nothing is written, and
`visualize_traces.py` refuses to build if the recovered latest prompt no longer matches
what the code renders today. Snapshots are keyed on **when a run happened**, not on
`PROMPT_VERSION` — the constant lagged behind the runs (it jumped `v3` → `v5`, and the v4
runs were tagged with the CLI flag while the module still said v3).

The recovered prompts corrected the record: the comment block in `traces.py` credits v3
with removing the illustrative furniture example, but the diffs show that landed at **v4**,
one run later — so the v2 *and* v3 labels were both produced with `"the sofa and the
kitchen counter"` still in the prompt.

#### Round-4 relabel (prompt v7, `data/prepared_habitat_v4`)

Round 4 moved Qwen to the *endpoints* framing (entry point and goal named in the prompt,
path-only answer) and 62% of its 23,770 training records are yaw-augmented frames the v6
run never saw — only 7,613 v4 train ids carry a v6 trace. So the whole v4 dataset is
relabelled with **v7** (`PROMPT_VERSION` in `src/rover_vlm/traces.py`), which:

- hands Cosmos the same two facts Qwen will see at inference — where the route enters the
  frame and where the goal is, each with its visibility — so the trace may reason from them;
- names the real entry edge (bottom / left / right) instead of v6's "starts at the bottom of
  the frame", which was false for side entries;
- derives the goal from the last waypoint when the answer has no `"goal"` field (v4 answers
  are path-only; legacy v2 records still work);
- bans the handed-route vocabulary up front ("planned / designated / given route", "follows
  / trusts / sticks to") — the family the v6 run leaked on and only the filter caught.

The v6 files (`path_v6_*`) stay untouched. **One job does the gate and the full run**:

```bash
sbatch slurm/label_full_path.sbatch
```

Stage 0 labels `GATE_N` (default 200) eval samples into `outputs/traces/path_v7_gate.jsonl`
and scores them with `scripts/filter_traces.py --max-leak-rate 0.01 --min-keep-rate 0.95`
under the current detector. The n=20 gate missed a 5% leak last time, which is why this one
is 200 and why it runs unattended in front of the full run: a failing gate exits the job
before any full-run sample is spent (`GATE_N=0` skips it for a prompt that already passed).
Then 23,770 `train_full` + 2,591 `eval` = **26,361 samples**, ~10–11 h at the measured 43/min,
`--time` 16 h, resumable, into `outputs/traces_full/path_v7_{train_full,eval}.jsonl`. After it:

```bash
uv run scripts/filter_traces.py                   # both path_v7 splits -> *.filtered.jsonl
uv run scripts/prepare_habitat_traces.py          # -> data/prepared_habitat_v4/train_full_traced.json
```

#### Training on the traces (`<think>` block)

The kept traces are wired into training as Qwen3.5's native reasoning. Two steps:

```bash
# 1. Merge kept traces into the prepared split (CPU, no GPU). Defaults are now v4 + v7;
#    the round-2 set was built with --prepared/--traces/--out pointed at v2 + v6.
uv run scripts/prepare_habitat_traces.py
#    -> data/prepared_habitat_v4/train_full_traced.json

# 2. Fine-tune BOTH sizes (2B + 0.8B) and eval each, in one GPU job (recommended).
#    Sequential on one 3g.40gb slice, idempotent/resumable; evals pass --enable-thinking.
sbatch slurm/train_traced_both.sbatch
#    -> outputs/runs_v2_traced{,_0.8b}/ and outputs/eval_habitat_v2_traced{,_0.8b}/

#    Or a single size directly. train.py is task-agnostic — it trains on whatever the
#    train-file contains; the collator picks up the "reasoning" field automatically:
sbatch slurm/train_habitat.sbatch \
    data/prepared_habitat_v2/train_full_traced.json outputs/runs/habitat_traced
# 3. and eval WITH --enable-thinking so the model reasons before answering:
uv run scripts/evaluate.py --task habitat --enable-thinking \
    --adapter outputs/runs/habitat_traced/adapter --tag habitat_train_full_traced \
    --eval-file data/prepared_habitat_v2/eval.json --max-new-tokens 384
```

`prepare_habitat_traces.py` joins each prepared record to its kept trace **by id** and
attaches the reasoning as a top-level `"reasoning"` field. The training label stays the
**authoritative** ground-truth `{"path":…,"goal":…}` — the trace row's own echoed answer is
never used, only its reasoning prose. Records with no kept trace (leaked/no-trace/drift) are
**dropped by default** (a reasoning fine-tune wants every sample to reason); `--keep-untraced`
instead trains them answer-only.

`TrajectoryCollator` renders the reasoning through the processor's official
`reasoning_content` channel — it lands inside `<think>…</think>` before the answer — and
moves the label mask boundary to the `enable_thinking=True` generation prompt (which ends at
an open `<think>\n`). The trained region is therefore **exactly** what the model must produce
at inference: the reasoning, then `</think>`, then the JSON answer. A record without
`"reasoning"` renders an empty `<think></think>` and trains answer-only, identical to the
pre-trace pipeline — so plain and traced runs share one code path. The collator asserts the
generation prompt is a true token prefix of the full sequence, failing loud if a future
chat-template change ever slips the mask boundary (a silent mistrain otherwise).

Because the base template defaults thinking **off** (an empty closed `<think></think>` in the
generation prompt), eval of a trace-trained adapter **must** pass `--enable-thinking`, or the
model is handed a pre-closed think block and never reasons. `parse_path_answer` already skips
reasoning prose and scans for the `{"path",…,"goal"}` object, so no parser change is needed;
give generation enough room (`--max-new-tokens 384`) for ~100 words of trace plus the answer.

#### Traced results report (`scripts/visualize_traced_comparison.py`)

```bash
uv run scripts/visualize_traced_comparison.py   # -> outputs/eval_habitat_v2_traced/traced_comparison.html
```

One self-contained HTML page covering both the **2B-vs-0.8B** comparison and **per-sample
reasoning inspection**, built from the traced eval trees, the **plain (no-reasoning) LoRA**
trees (`outputs/eval_habitat_v2{,_0.8b}`), and `eval.json` (for the `id → image` lookup). It
shows: headline tiles (traced vs plain per size), a metrics table with six rows —
**base / plain SFT / traced** for each size — and a hover-definition on every column, paired-
bootstrap **tests** (plain-vs-traced per size, then 2B-vs-0.8B among the traced), and a gallery
— each frame with both sizes' predicted paths over the ground-truth corridor, next to **the
`<think>` reasoning each size generated**, its waypoints, its per-sample metrics, and the plain
model's error on that same frame. Frames are grouped into easy/medium/hard terciles by the 2B
traced error. A new script because the `habitat_train_full_traced` tag is off the size-scaling
curve (`compare_evals.py` skips it) and no existing report surfaces the generated reasoning; it
reuses `rover_vlm.overlay` (path/goal drawing) and `rover_vlm.compare.paired_bootstrap`.

**Key result (job 88716): the reasoning trace *hurt* accuracy.** The honest baseline is plain
SFT, not zero-shot base. Traced beats base hugely (2B median waypoint error 0.069 vs 0.465), but
loses to plain SFT on the same eval split — median waypoint error plain **0.044** vs traced
0.069 (2B), plain **0.046** vs 0.082 (0.8B); goal-visibility accuracy plain 0.867 vs traced
0.768 (2B). Paired bootstrap on mean waypoint error confirms it: plain significantly better for
both sizes (2B diff −0.024, CI [−0.032, −0.016]; 0.8B diff −0.027, CI [−0.036, −0.019]), and on
Fréchet and per-waypoint visibility too. Not a data-size artifact (7,768 traced vs 8,140 plain,
4.6% fewer, can't explain a ~25% error rise) — the likely cause is the inference-time reasoning
adding autoregressive drift on a pure-geometry output. Among the traced adapters, 2B still edges
0.8B (diff −0.009, CI excludes 0) — the sizes converge, echoing the plain-regression rounds.

##### Is the reasoning itself any good? (`src/rover_vlm/trace_eval.py` + `scripts/judge_traces.py`)

The metrics above score the *answer*. To score the *reasoning*, two tiers — because "reasoning
accuracy" is not one thing and lexical overlap is a weak proxy for it:

- **Cheap (CPU, in the report already).** `trace_eval.py`: **ROUGE-L** of each student trace vs
  the Cosmos3 teacher trace for the same eval frame (we labelled the eval split too —
  `outputs/traces_full/path_v6_eval.filtered.jsonl`, 953 refs) = distillation fidelity; and an
  **occlusion-grounding** heuristic — does the trace's hidden/visible language match the GT
  goal-visibility flag (balanced accuracy). Both caveated in the report: the teacher saw the
  answer while the student didn't, so ROUGE means "reasons like the teacher", not "is correct".
  Result: ROUGE-L ≈ **0.34**, occlusion grounding ≈ **0.51** (chance), and ROUGE↔waypoint-error
  correlation ≈ **−0.10** — i.e. the trace is largely **decorative** on this task.
- **Trustworthy (GPU, ready to launch).** `sbatch slurm/judge_traces.sbatch` runs an LLM-as-judge
  (`nvidia/Cosmos-Reason2-8B` — a different model from both teacher and student, cached,
  transformers, no vLLM) that grades each trace **against the ground truth**: it is given the
  true path direction and goal occlusion (derived from the eval label) plus the model's `<think>`
  reasoning, and scores `direction_correct` / `occlusion_correct` / `contradicts_gt` (bools) and
  an overall 1–5 agreement — text-only, no image. Grading against known truth (rather than
  reference-free "does this sound right about the image") forces discrimination and removes the
  leniency an unanchored judge shows. The job also judges the zero-shot **base** reasoning as a
  discrimination check (agreement should drop when zero-shot). Writes
  `<eval-dir>/<tag>/judge_<judge-slug>/judge_metrics.json` (the slug namespaces each judge so
  several coexist without clobbering); resumable; re-running `visualize_traced_comparison.py`
  after the job folds the scores (traced + base, both sizes) into the report — **one table per
  judge model**.
- **Ruling out self-preference — a second judge.** The default judge is Qwen-derived like the
  student, so it may flatter its own family's traces. Run an **independent-lineage** judge with
  `JUDGE=<hf-id> sbatch slurm/judge_traces.sbatch`; the finding is trustworthy only if the two
  judges agree. We use `google/gemma-3-12b-it` (multimodal Gemma 3, `Gemma3ForConditionalGeneration`;
  the text-only judge loads it through the existing `AutoModelForImageTextToText` path; ~24 GB
  bf16, fits a 3g.40gb slice). It is **gated**: accept the license at
  <https://huggingface.co/google/gemma-3-12b-it>, then pre-download on the **login node** (the
  job runs with `HF_HUB_OFFLINE=1`):

  ```bash
  HF_TOKEN=<token> ~/.local/bin/uv run hf download google/gemma-3-12b-it
  JUDGE=google/gemma-3-12b-it sbatch slurm/judge_traces.sbatch
  ```

### Sampling consistency — how much does the answer move for the same image?

Every eval above decodes **greedily**, which yields one answer per image and says nothing
about how *sure* the model is. `scripts/evaluate.py --seed <k>` instead draws ONE sampled
answer per image (`--temperature 0.7 --top-p 0.8 --top-k 20` by default — Qwen's recommended
non-thinking settings, applied identically to plain and traced adapters so the comparison is
fair) and writes it to `<eval-dir>/<tag>/seeds/seed<k>/` so the greedy result stays the
canonical one. Several seeds of the same run are then compared per image by
`src/rover_vlm/consistency.py`:

- **path spread** — mean pairwise distance between the draws' paths, on the same 10-point
  resampling as the waypoint error, so spread and error share a scale (lower = more stable);
- **goal spread** and **goal-visibility agreement** (fraction of draws siding with the majority);
- **route-flip rate** — fraction of images whose draws do not all enter from the same image
  border (bottom / left / right). The dominant way draws disagree is a switch between two
  routes (left-edge entry vs right-edge entry), which plain spread blurs with jitter;
- **error std across draws**, **parse rate over all draws**;
- **spread ↔ greedy error** — Spearman correlation between an image's spread and the greedy
  run's error on it. Positive = the model is least consistent exactly where it is wrong, i.e.
  spread works as a confidence signal.

Run the four configurations (plain / traced × 2B / 0.8B; the base model is skipped — it parses
only ~63% of the time, so its spread would measure garbage), 5 seeds each (~2.5 h per config).
One job does all four in sequence; the job skips seeds that already have a `metrics.json`, so
resubmit after a failure or time limit. The job runs a snapshot of the *committed* `scripts/`
and `src/`, so commit first — switching branches on the login node mid-job is then safe:

```bash
sbatch slurm/eval_seeds.sbatch                                          # all four, one job (~10 h)
for c in plain2b plain0.8b traced2b traced0.8b; do sbatch slurm/eval_seeds.sbatch $c; done  # or parallel
SEEDS="1 2 3" TEMPERATURE=0.5 sbatch slurm/eval_seeds.sbatch traced2b   # override
uv run scripts/visualize_traced_comparison.py                           # login node
```

The traced report gains a **Sampling consistency** section (per size: plain vs traced table
plus a paired bootstrap on path spread), and each gallery card draws the sampled paths as
faint thin lines under the greedy one and quotes that frame's spread. Both stay hidden until
seed dirs exist.

## Real-image eval (does the Habitat training overfit the renderer?)

Scores every Habitat-path model on **real** forward-facing robot frames whose labels come
from the robot's own future trajectory: for a frame at time *t* the positions the robot
went on to occupy (until the path is L m long) are dropped onto the floor plane,
projected into the frame, occlusion-tested against depth where available, and pushed
through the same clip/resample/format code as the Habitat labels
(`src/rover_vlm/real_data.py`, geometry in `src/rover_vlm/projection.py`). The eval
script runs unchanged (`--task habitat --eval-file data/prepared_real/<set>/eval.json`).
Asset survey and why these two datasets: `docs/real_eval_assets.md`.

| Set | Source | Frames | Camera | Visibility labels |
|---|---|---|---|---|
| `tum_pioneer` | TUM RGB-D fr2 `pioneer_{360,slam,slam2,slam3}` (Pioneer robot, Kinect, mocap camera poses) | 91 | 0.60 m (fitted from depth), 63° HFOV, 640×480 | depth occlusion test |
| `gnd_campus` | GND `GMU_1_2_jcScEn_chunk01` + `GTown2_chunk01` (Jackal, ZED2 rectified, EKF odometry) | 502 | **0.45 m assumed** (not in the bags), 101° HFOV, 640×360 | none (all visible) |

Habitat renders are 0.8 m / 90° / 512×512, so both sets shift geometry as well as
appearance; the report puts each model's real numbers under its own Habitat numbers.

```bash
# 1. download (login node): TUM tgz (~5.5 GB) and GND bag chunks (~3 GB each, CC0)
uv run scripts/download_real_eval.py --tum
uv run scripts/download_real_eval.py --gnd-list
uv run scripts/download_real_eval.py --gnd GMU_1_2_jcScEn_chunk01.bag GTown2_chunk01.bag

# 2. label (CPU). TUM drives are short and loopy -> 2-6 m horizons; GND takes the Habitat 3-12 m.
uv run scripts/prepare_real_eval.py --dataset tum --name tum_pioneer \
    --source data/real/tum/rgbd_dataset_freiburg2_pioneer_{slam,slam2,slam3,360} \
    --min-len 2 --max-len 6 --max-window-s 90 --stride-s 0.5
uv run scripts/prepare_real_eval.py --dataset gnd --name gnd_campus --cam-height 0.45 --stride-s 1.5 \
    --source data/real/gnd/GMU_1_2_jcScEn_chunk01.bag data/real/gnd/GTown2_chunk01.bag

# 3. look before spending GPU time: outputs/inspection_real/<set>/sheet.png
uv run scripts/inspect_real_eval.py --set tum_pioneer --num 16

# 3b. watch the labels move: one mp4 per source in outputs/videos/ (CPU, ~30 min in parallel)
uv run scripts/render_real_video.py --dataset tum --horizon-m 5 --max-window-s 90 \
    --source data/real/tum/rgbd_dataset_freiburg2_pioneer_{slam,slam2,slam3,360}
uv run scripts/render_real_video.py --dataset gnd --horizon-m 5 --max-window-s 40 --cam-height 0.45 \
    --source data/real/gnd/GMU_1_2_jcScEn_chunk01.bag data/real/gnd/GTown2_chunk01.bag

# 4. GPU: base 2B + plain 2B/0.8B + traced 2B/0.8B on one set (idempotent, ~1 h)
sbatch slurm/run_all_real.sbatch tum_pioneer
sbatch slurm/run_all_real.sbatch gnd_campus
#    or a single model: [THINK=1] [MODEL_ID=...] sbatch slurm/eval_real.sbatch <set> <tag> [adapter]

# 5. report (CPU): outputs/eval_real/{comparison.md,real_eval.html}
uv run scripts/visualize_real_eval.py
```

### More GND: 172 chunk bags, not 2

The Dataverse holds **172 chunk bags across 25 campus sites (860 GB)** — `AU`, `CUA`,
`GMU_1_1..2_3`, `GTown`, `GTown2`, `GWU`, `Marymount`, `NOVA`, `UDC`, 12 `UMD_map*`.
Each chunk is ~420 s / ~6,300 frames of the same Jackal + ZED2 rig, so a new site needs
**no code** — just `--source data/real/gnd/<site>_chunk01.bag --cam-height 0.45`.

Only chunk01 of a recording carries `/tf_static`, but the ZED does not move on its mount
mid-recording, so **chunk02..NN can borrow chunk01's tree**: pass
`--tf-static-from data/real/gnd/<same recording>_chunk01.bag`
(`GndBag.read_tf_static`). Verified on `GMU_1_2_jcScEn_chunk02`, which was previously
unusable and yields 3,834 labels. `real_meta.plane_source` records the borrow.

Measured yield at a fixed 5 m horizon (every frame, `render_real_video.py`):

| Bag | Frames | Labelled | Dominant rejects |
|---|---:|---:|---|
| `GMU_1_2_jcScEn_chunk01` | 6,282 | 98.4 % | track_too_short 56 |
| `NOVA_chunk01` | 6,276 | 96.7 % | endpoint_off_axis 105 |
| `GMU_1_1_jcMuInEn_chunk01` | 6,299 | 96.3 % | endpoint_off_axis 69 |
| `GWU_chunk01` | 6,264 | 92.5 % | endpoint_off_axis 278 |
| `GTown2_chunk01` | 6,258 | 88.9 % | endpoint_off_axis 471 |
| `Marymount_chunk01` | 6,264 | 88.9 % | endpoint_off_axis 366 |
| `GMU_1_2_jcScEn_chunk02` | 6,367 | 60.2 % | **too_slow 1,935** (robot idles) |

**Read this table backwards before using it.** A high label yield means the robot drove
straight, which is the degeneracy that let an image-blind constant path beat every
fine-tuned model on `gnd_campus` (0.024 vs 0.179 median point error). The bags near the
bottom — more `endpoint_off_axis`, more turning — carry more usable geometry per frame
than the ones near the top, even though they label less of the video.

### Benchmark clips: the manoeuvres, not the straight bits

Seven minutes of mostly-straight driving is not a benchmark. `scripts/find_clips.py`
scores every labelled frame, groups qualifying frames into contiguous runs (merged across
a momentary straightening, padded for approach context, minimum length enforced), and
writes both short .mp4s to watch and the eval set to score.

```bash
# 1. index each sequence once -- one JSONL line per frame, carrying its full label
uv run scripts/render_real_video.py --dataset gnd --source data/real/gnd/NOVA_chunk01.bag \
    --cam-height 0.45 --horizon-m 5 --max-window-s 40 --min-horizon-m 3 \
    --goal-from-path --max-goal-angle 15 --min-goal-dist-m 3.0 --goal-tail-m 1.0 --index
# 2. cut clips + build the eval set (never re-reads a bag)
uv run scripts/find_clips.py --per-criterion 8 --per-sequence 3 --min-seconds 1.5 \
    --merge-gap-s 1.5 --eval-stride-s 0 --name real_clips
```

The goal flags are not optional decoration -- without them the label contradicts the prompt
(see *The goal must be a point on the route* above) and the `goal_*` metrics are noise.
`--allow-offscreen` is their opposite and must **not** be combined with them: it switches off
the goal-angle and initial-heading filters that the rule depends on.

Criteria (`src/rover_vlm/clips.py`):

| Criterion | Picks | Available on |
|---|---|---|
| `curve` | path bends hard in image space (`eval._signed_lateral`), goal still on screen, rover driving not spinning | all |
| `occluded` | goal hidden behind geometry, from the depth test | **TUM only** |
| `out_of_view` | goal *just* past the frame edge, route still visibly leading to it | **retired** |

Three things that are easy to get wrong here:

- **`occluded` is TUM-only and thin.** GND has no depth and no usable LiDAR extrinsic
  (`velodyne` appears in neither `/tf_static` nor `/tf`, and the GND repo publishes
  calibration *method* but no matrices), so every GND goal is labelled visible **by
  construction**. On TUM only 289 frames have a hidden goal *and* forward motion, and the
  episodes are brief — the goal ducks behind a pillar for under a second — so 3 clips is
  the realistic ceiling, not a tuning failure.
- **`out_of_view` is retired.** It was built before the goal-selection bug was found. A
  goal past the frame edge is exactly what `--goal-from-path` excludes, and no checkpoint
  trained on the current prompt (which asserts the goal is straight ahead) can express one
  -- both 2B adapters emit `goal_x = 0.5` on ~100 % of frames. The eight clips it produced
  measured an impossible task. Kept in `clips.py` for the record; it selects nothing once
  the goal is chosen from the route. Its historical ranking note: rank off-screen goals by
  overshoot, not bearing.
- **(historical) Rank off-screen goals by overshoot, not bearing.** Bearing picks the 95th percentile:
  goal 85° off axis, projecting ten frame-widths out, with no route left in view.
  `clips.goal_overshoot` favours a goal barely past the edge and rejects anything beyond
  `MAX_OVERSHOOT` frame-widths.
- **The index and the video must be built in one pass.** `--allow-offscreen` changes which
  frames get labels; indexing with it while the video was rendered without it cuts clips
  out of dimmed `REJECTED` footage. Pass `--index` to the same run that encodes.

`--allow-offscreen` also relaxes the initial-heading filter, so spin-in-place frames reach
the index; every criterion gates on forward motion to keep them out. It raises TUM's
labelled share from ~7 % to ~51 % and GND's to 94–99 %.

Outputs: `outputs/clips/<criterion>/<sequence>_<start>-<end>.mp4`,
`outputs/clips/manifest.json`, and `data/prepared_real/<name>/eval.json` — standard
records, so `scripts/evaluate.py --task habitat --eval-file ...` runs on it unchanged.
Eval records are thinned to `--eval-stride-s` (default 0.5 s) because consecutive 15 Hz
frames are near-duplicates that inflate n without adding information; the clip video stays
full rate.

### Scoring the clips and watching the models drive them

```bash
sbatch slurm/eval_clips.sbatch real_clips        # GPU: plain_2b + traced_2b, ~70 min
uv run scripts/render_clip_predictions.py --set real_clips   # CPU, ~8 min
```

The job runs only the two 2B adapters (the traced one with `--enable-thinking`, so its
`<think>` text is kept in `predictions.json`'s `generated` field) and is idempotent per
stage. The renderer then joins each clip's frames with both models' predictions and writes
`outputs/clips/predictions/<criterion>/<clip>.mp4`:

```
[ ground truth + plain_2b ] [ ground truth + traced_2b ] [ traced_2b's reasoning ]
 <frame id>   plain_2b err=0.094   traced_2b err=0.155
```

Ground truth is the thick grey line in **both** panels so the models are compared against
the same reference; each model has its own colour. The reasoning column is sized once per
clip to the longest trace in it (ffmpeg needs a fixed frame size), and every frame's trace
is also written verbatim to `<clip>.traces.jsonl` next to the video -- grep beats reading
off a video frame.

Eval records carry **absolute** image paths (`find_clips.resolve_image`). This is not
cosmetic: `scripts/evaluate.py` opens `IMAGE_ROOT / rec["image"][0]` following the
ShareRobot convention, so a relative path silently resolves under
`data/sharerobot/trajectory` and the job dies on its first sample. `find_clips.py` now
refuses to write an eval set whose images do not exist, so that failure costs seconds of
CPU instead of a GPU queue slot.

GND bags outside the `data/prepared_real/gnd_campus/images/` cache decode to
`outputs/videos/_frames/` (1.5 GB, gitignored). 494 of the 1,452 `real_clips` images live
there — **do not clear it while that eval set is in use.**

`find_clips.py` keeps **one record per frame but every clip membership**
(`real_meta.clips` / `real_meta.criteria`): a frame near a corner is often both `curve`
and `occluded`, and deduplicating it to the first criterion silently emptied one of the
three `occluded` clips. 116 of the 1,452 frames sit in two clips.

### Label recovery: which rejects are real

Prepare drops most TUM frames (625 labelled of 8,803 at every frame). Grouping the
rejects shows what is actually missing:

| Share of rejects | Group | Recoverable? |
|---:|---|---|
| 16 % | `no_depth`, `no_gt` | **yes** — association tolerances, not missing data |
| 18 % | `track_too_short` | **yes** — an artefact of asking a fixed horizon of a finite drive |
| 5 % | `gt_gap` | partly — mocap really lost the robot |
| **62 %** | `endpoint_off_axis`, `endpoint_behind`, `initial_off_axis`, `endpoint_out_of_frame` | **no** — the robot is turning or reversing; the trajectory is fully known, there is just no path-to-a-goal-ahead to project |

Three flags recover the first two groups. **All default to off**, so the commands above
rebuild `tum_pioneer` / `gnd_campus` byte-identically and the eval results attached to
them stay valid; recovered labels go in a separate `_v2` set.

- `--depth-tol-s 0.08` — a frame with no depth image inside the 20 ms association window
  uses the nearest one instead. Every TUM colour frame has depth within **0.07 s**, so
  nothing is genuinely missing and this recovers all 1,174 `no_depth` frames. If none is
  within tolerance the last fitted floor plane is carried forward and the frame is
  labelled all-visible (`real_meta.depth_source` records which happened).
- `--interp-pose` — interpolates the trajectory at the frame timestamp (lerp position,
  slerp rotation, `projection.interpolate_pose`) instead of requiring a sample inside the
  tolerance. TUM mocap runs at 300 Hz, so the true pose is bracketed on both sides.
  Refused across a gap wider than `--max-gap-s`, so real dropouts still reject.
- `--min-horizon-m 1.5` — keeps a window that ends before `--horizon-m` provided it runs
  at least this far, instead of discarding the last metres of every drive.
  `real_meta.horizon_actual_m` records what was achieved.

```bash
uv run scripts/prepare_real_eval.py --dataset tum --name tum_pioneer_v2 \
    --source data/real/tum/rgbd_dataset_freiburg2_pioneer_{slam,slam2,slam3,360} \
    --min-len 2 --max-len 6 --stride-s 0.5 --max-window-s 90 \
    --depth-tol-s 0.08 --interp-pose --min-horizon-m 1.5
```

`gt_gap` is deliberately left alone: TUM ships `accelerometer.txt` with **3-axis
accelerometer only, no gyroscope**, so dead reckoning cannot bridge a mocap dropout, and
depth/visual odometry would put an unvalidated error source into labels whose whole value
is that they come from mocap. The 62 % group is a task-design question, not an
engineering one — labelling it means accepting off-screen goals, which is exactly what
`--max-goal-angle` exists to prevent.

### The goal must be a point on the route (`--goal-from-path`)

The training prompt is a constant string ending "The goal is located straight ahead", and
the Habitat generator makes that literally true: it yaws the camera onto the goal before
rendering, so `goal[0] == 0.500` in **100 % of all 8,140 training samples and all 1,000 eval
samples**. Both 2B adapters learned it exactly -- on real frames they emit `goal_x = 0.5`
in 100 % / 99.9 % of predictions, predicted std 0.000, against a real spread of 0.391.

That is not a hallucination, it is the correct answer to the question as asked. The bug is
on the label side: taking a fixed `--horizon-m` of driving and calling wherever the robot
ended up "the goal" puts it a **median 37 deg off axis** (85.7 % of frames beyond 15 deg,
41 % clamped to the frame edge), so the label contradicts the prompt and the goal metric
scores that contradiction rather than the model. It also explains the sub-chance path-bend
sign on curved clips: the true path bends toward the goal (corr **+0.78** with goal
bearing) while the prediction cannot (corr +0.10 / +0.02), because nothing in the input
says where the goal is.

`--goal-from-path` selects the goal *from the recorded route* instead. A route point
qualifies when it is ahead of the camera, within `--max-goal-angle` of the optical axis,
projects **inside the frame**, and lies at least `--min-goal-dist-m` along the track. The
path is truncated at the chosen point.

Occlusion is deliberately **not** part of the test. Habitat's goals are on screen in 100 %
of samples but unoccluded in only 23 %, so a goal hidden behind an obstacle is the normal
case, not a reject -- the goal must be *in frame*, not *in sight*.

Selection is by position along the route, never by euclidean distance: the last qualifying
point is the one furthest along the drive, which is not necessarily the one furthest away.
Taking the last qualifying point rather than stopping at the first violation is what lets a
route swerve around an obstacle and return to the axis with its bend intact -- precisely
the Habitat case (A* detours, the goal stays centred), and the only kind of curved label
both correct under the prompt and out of reach of an image-blind baseline. Frames whose
route never comes back on axis are rejected as `no_on_axis_goal`.

`--goal-tail-m` draws the goal uniformly from the qualifying points within that many metres
of the last one, seeded by `--seed`, so the set gets a spread of goal ranges instead of
every label ending in the same place. The tail is measured in **metres, not samples**,
because the sources differ by an order of magnitude in rate (TUM mocap ~300 Hz, GND
odometry far slower) and "the last few samples" would mean centimetres on one and metres
on the other.

The flag is off by default, so existing sets rebuild unchanged. Note it is incompatible in
spirit with the `out_of_view` benchmark criterion: a goal past the frame edge is exactly
what this rule excludes, and no checkpoint trained on the current prompt can express one.

**Step 3b is the temporal check on the geometry.** The stills say whether a path looks
plausible; only the video says whether it is *attached to the floor* — driven at the
sequence's own frame rate, a correct path stays welded to the same floor features as the
robot rolls over them, while a wrong camera height or floor tilt makes it slide or float.
It walks every frame rather than one every `--stride-s`, at a fixed `--horizon-m` (a random
per-frame length flickers), and keeps the frames the filters reject — dimmed, with the
reason in the status strip — so the video also shows what the eval set is discarding. Both
scripts share one frame walk (`rover_vlm.real_data.iter_{tum,gnd}_frames`), so what the
video shows is what `prepare_real_eval.py` would have written for that frame.

Prepare prints a skip histogram; the filters that matter are `endpoint_off_axis` /
`initial_off_axis` (the goal must be within 45° of the optical axis and the first metre
of travel within 30°, so the label distribution matches Habitat's "goal ahead, path from
the rover"), and for TUM `track_too_short` / `too_slow` (mocap coverage ends, or the
robot idles). `meta.json` records the fitted camera height per set — TUM's 0.60 ± 0.01 m
agrees with the mocap z, which is the check that the depth-fitted floor plane is right.

Known limits: GND has no depth, so its visibility columns are not meaningful and its
camera height is an estimate (±0.1 m scales the path rows by ~±10 %); only the first
chunk of a GND recording carries `tf_static`. OpenLORIS-Scene (indoor service robot at
~1 m with depth, form-gated) is the planned next indoor set.

## Instruction-conditioned paths (2026-09-24)

The route instruction becomes an *input*: the round-4 prompt (entry point + goal) plus one
sentence such as "pass left of the grey sofa", and the answer is the path that obeys it.
Only frames with a feasible left AND right route entering the frame at the same point are
used, so the instruction alone decides the side — with the entry point and goal handed over,
any other frame's path is already pinned and the instruction would be ignorable. Spec:
`docs/superpowers/specs/2026-09-24-instruction-conditioned-paths-design.md`.

Two arms on identical frames: `template` ("Go around to the left.") and `cosmos`
(Cosmos3-Nano is told the side — known exactly from the metadata — and names the landmark the
route passes; kept only if the text states the correct side, not the opposite one, names
something, and never mentions the drawing). Prompt i1 also had Cosmos verify each instruction;
its gate showed Cosmos cannot judge left vs right on drawn routes (63% even for the template
instruction), so i2 dropped that call. Headline metric: **pair success** — both instructions of a
frame followed; an instruction-blind model scores 0 by construction.

1. Pairs + overlays (CPU, ~10 min): `uv run scripts/prepare_habitat_instr.py pairs` →
   `data/prepared_habitat_instr_v1/pairs_{train,eval}.json`, `overlays/`, `pairs_meta.json`
2. Cosmos endpoint: `sbatch slurm/serve_cosmos3.sbatch`, wait for READY
3. Gate (100 eval pairs; exits 2 on failure — drawing references must be 0, pair survival ≥ 0.8):
   `uv run scripts/label_instructions.py --split data/prepared_habitat_instr_v1/pairs_eval.json --limit-pairs 100 --out outputs/instr_labels/gate_i2.jsonl --concurrency 8 --gate`
   (`--rescore` re-judges a finished file with the current rules, no requests)
4. Full labels (`--resume` safe): the same script on `pairs_train.json` → `outputs/instr_labels/train_i2.jsonl`
   and on `pairs_eval.json` → `outputs/instr_labels/eval_i2.jsonl`
5. Finalize: `uv run scripts/prepare_habitat_instr.py finalize --instructions outputs/instr_labels/train_i2.jsonl outputs/instr_labels/eval_i2.jsonl`
   → `{train,eval}_{template,cosmos}.json` (same ids in both arms)
6. Train both arms (~1.3 h each):
   `sbatch slurm/train_habitat.sbatch data/prepared_habitat_instr_v1/train_template.json outputs/runs_instr_v1/template --epochs 3`
   and the same with `train_cosmos.json` → `outputs/runs_instr_v1/cosmos`
7. Eval every cell: `sbatch slurm/eval_instruction.sbatch` → `outputs/eval_instr_v1/<set>/<tag>/metrics.json`
   (`instruction.pair_success`, `follow_rate`, `follow_rate_by_side`, `identical_output_rate`)
8. Report: `uv run scripts/visualize_instruction_results.py` → `outputs/instruction_results.html`

## General instruction model (v2, 2026-09-25)

One adapter trained on **every** round-4 frame (original and yaw-augmented) twice: once with
round 4's plain prompt, once with a Cosmos instruction for its correct route, plus the opposite
instruction on frames with a feasible route on each side. Goal: plan like round 4 when told
nothing, follow the instruction when told something. Spec:
`docs/superpowers/specs/2026-09-25-instruction-general-model-design.md`.

1. Build (CPU, ~15 min): `uv run scripts/prepare_habitat_instr.py general` →
   `data/prepared_habitat_instr_v2/{plain,labelset}_{train,eval}.json`, `probe_wrong_side.json`,
   `handwritten_pairs.json`, `general_meta.json` (25,985 train + 2,866 eval records to label)
2. Label (GPU, unattended, ~4–6 h): `sbatch slurm/label_instructions.sbatch` — Cosmos server and
   client in one job; 200-record gate (accept ≥ 0.9, no drawing references), full run, one retry
   of rejected rows (prompt i3: a grey alternative is drawn only when a real opposite-side
   route exists; finalize-general refuses > 1% unlabelled records unless `--allow-missing`) → `outputs/instr_labels_v2/{gate,eval,train}_i3.jsonl`
3. Assemble: `uv run scripts/prepare_habitat_instr.py finalize-general --instructions outputs/instr_labels_v2/train_i3.jsonl outputs/instr_labels_v2/eval_i3.jsonl`
   → `train_general.json` (~49.8k), `eval_plain.json`, `eval_instructed.json`, `eval_pairs.json`,
   `probe_handwritten.json` (from `configs/instructions_handwritten_v2.json`)
4. Train (~7–10 h, 1 epoch, resumable):
   `sbatch --time=14:00:00 slurm/train_habitat.sbatch data/prepared_habitat_instr_v2/train_general.json outputs/runs_instr_v2/general --epochs 1 --save-steps 500 --resume`
   (after a timeout, re-submit the same command)
5. Eval: `sbatch slurm/eval_instruction_v2.sbatch` → `outputs/eval_instr_v2/<set>/<tag>/metrics.json`
6. Report: `uv run scripts/visualize_instruction_general.py` → `outputs/instruction_general.html`

Pass criteria: plain prompt median error ≤ 0.013 and beats to_goal ≥ 69% (round 4: 0.011 / 71.6%);
instructed prompt not worse; pair success ≥ 75% and not significantly below the v1 Cosmos model.
The blocked-side probe (`probe_wrong_side`) tells single-route frames to take the side where
Habitat has no route and reports which way the prediction bends (`metrics.json` → `wrong_side`).

### Grounded landmarks (i4, 2026-09-28)

A 100-label human audit of the i3 labels found ~20% wrong (75% on pairs' second route): Cosmos
names real objects well but not the one the route goes around. i4 lets **geometry pick the
target** — the visible obstacle the route passes closest to on the side its label says
(objects only; a first version that also used doorways failed its audit) — on the rover's
own occupancy map, and Cosmos only **names** it. Records with no such obstacle in view get
no instruction (reason-coded; their plain copy stays). Spec: `docs/superpowers/specs/2026-09-28-grounded-landmarks-design.md`.

1. Targets (CPU, ~45 min, 4 workers):
   `OMP_NUM_THREADS=1 uv run scripts/prepare_habitat_instr.py landmarks` →
   `data/prepared_habitat_instr_v2/landmarks_{train,eval}.jsonl`, `landmarks_meta.json` (reason counts)
2. Geometry audit (human, gate ≥ 95% right):
   `uv run scripts/audit_instruction_labels.py --mode geometry --landmarks data/prepared_habitat_instr_v2/landmarks_train.jsonl`
   → `outputs/instr_geometry_audit.html` (publish as an artifact with the `db` capability; marks in collection `marks`)
3. HM3D semantic frames (full A100, habitat conda env, resumable): `sbatch slurm/render_semantic_frames.sbatch`
   → `outputs/landmark_semantics/<sample>.npz`
4. i4 gate (100 eval pairs + 100 single-route records, then the job stops): `sbatch slurm/label_instructions.sbatch`
   → `outputs/instr_labels_v2/gate_i4.jsonl`
5. Checks on the gate — HM3D name agreement:
   `uv run scripts/audit_instruction_labels.py --mode semantic --labels outputs/instr_labels_v2/gate_i4.jsonl --landmarks data/prepared_habitat_instr_v2/landmarks_eval.jsonl`
   → `outputs/landmark_name_check.json`, `outputs/landmark_name_mismatches.jsonl`;
   human audit (gate < 5% wrong overall and on pairs):
   `uv run scripts/audit_instruction_labels.py --labels outputs/instr_labels_v2/gate_i4.jsonl --landmarks data/prepared_habitat_instr_v2/landmarks_eval.jsonl`
   → `outputs/instr_i4_audit.html`
6. Full run (~8 h): `STAGE=full sbatch slurm/label_instructions.sbatch` → `outputs/instr_labels_v2/{eval,train}_i4.jsonl`,
   then `finalize-general --instructions outputs/instr_labels_v2/train_i4.jsonl outputs/instr_labels_v2/eval_i4.jsonl`
   (kept records carry `habitat_meta.instruction_source` = `cosmos` paraphrase or `template`)

### Route descriptions (d1, 2026-09-30)

A 100-label spot check of the i4 labels (84 correct) put the failures in four groups: the
crossing rule picked the wrong obstacle among several (A), the outline also covered what stands
behind so Cosmos named that (B), occupied cells beside the rover hid everything (C), nothing
clear to name (D, kept). The end goal is a VLM that **generates a path from a text description**,
and one landmark per route under-specifies a path while the goal point pins it (the text barely
matters). d1 therefore describes the **whole route**: up to 3 events along it plus a stop
phrase, for the ground-truth route and the second feasible route of the same frame. Geometry
decides what is true; Cosmos only names objects (one call per object, on its own crop) and then
phrases the sentence (a text-only call). Training mixes 70% "image + entry + description" with
30% "image + entry + goal + description". Spec: `docs/superpowers/specs/2026-09-30-route-descriptions-design.md`.

Geometry rules (`src/rover_vlm/route_events.py`; Addendum A of the spec, after the Gate 1 audit
found 72% true):
- Occupied cells within `NEAR_CAMERA_M = 0.5` m (the rover radius) of the camera are neither
  occluders nor candidates (group C).
- Outlines are tight: the object's depth band (own depth range +- 0.3 m) with floor pixels
  removed, keeping only the connected pieces that hold the object's projected cells (poor depth
  fit falls back to the column outline). A wall's outline covers only the stretch within 0.8 m
  of the route. `MIN_AREA = 0.005` of the image.
- Events (the 3 highest-scoring, sqrt outline area x route offset from the entry-goal line, are
  kept, in route order):
  - `pass`: 1 or 2 same-side objects within 0.7 m of the route, side = the side the route passes
    on ("go right of the table", "go left of the A and the B").
  - `wall`: a long blob the route runs alongside; the side is the **rover's own** ("keep the white
    wall on your left"), the opposite of a pass. A wall event's blob is never also a `pass` object;
    a long blob the route only comes near (not alongside for 1 m) stays a `pass` object. "Wall"
    means anything long the rover runs alongside, so it includes long furniture (sofas, counters,
    beds), and the naming prompt says so. Only the "on/to your left|right" form may say a side for
    a wall; for objects "your left/right" is rejected.
  - `between`: consecutive opposite-side passes or walls with nothing in between and at most 3 m
    of route apart merge ("go between the A and the B").
  - `through`: two wall-like blobs with a gap of at least 0.5 m that the route crosses (doorways).
    A through event ends at the crossing, even when the wall beyond the door is the same blob.
- Stop phrase, first rule that fits: `near` (salient visible object within 1 m of the goal:
  "in front of" | "just past"; there is no "next to" any more, and a wall only takes "in front of"),
  `after_last` ("just after it", goal within 1.5 m of route after the last event; for a wall
  measured from where the route leaves the wall), `distance` (coarse amounts instead of metres:
  "stop just / a little / well past (or before) X"; just < 1.5 m, a little 1.5-3 m, well > 3 m;
  "past the end of the wall" when the anchor is a wall; a wall ahead on the line of approach can
  be "stop just / a little before the wall"). The distance past the last obstacle has no upper
  limit, so long routes are described and no longer dropped (94–98% described in smoke probes);
  only a route with no anchor at all is dropped (`no_stop_anchor`).
- An outline with no seeded piece (a low object whose top is not visible) is the hull of its
  floor-free depth band; only when nothing but floor is at its depth does it fall back to the
  column outline (`depth_fallback`).

1. Events (CPU, 4 workers; smoke run first):
   `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`
   `uv run scripts/prepare_habitat_instr.py events --limit 200`, then without `--limit` →
   `data/prepared_habitat_instr_v2/{events,objects}_{train,eval}.jsonl`, `events_meta.json`
   (drop reasons: `no_state`, `bad_candidate`, `no_stop_anchor`, `no_events_bent`). `events_meta.json` carries
   `"schema": "d1-addendumA2"`; `label_descriptions.py` and the events/d1 audit refuse events files
   without it (rerun this step). A2 rule: a blob the route runs through (closest distance < 0.2 m,
   `TOUCH_M`) can only be part of a `through` (doorway jamb), never a pass / wall / between. A route with no events must be straight (max offset from its
   entry->goal line <= 0.3 m, `STRAIGHT_MAX_M`) or it is dropped as `no_events_bent`.
2. Geometry audit (human, gate >= 90% true; thresholds are frozen after it):
   `uv run scripts/audit_instruction_labels.py --mode events --events data/prepared_habitat_instr_v2/events_train.jsonl --objects data/prepared_habitat_instr_v2/objects_train.jsonl`
   → `outputs/instr_events_audit.html` (publish with the `db` capability)
3. Label gate (GPU, unattended: Cosmos server + name stage + compose stage in one job, 300
   eval routes, then the job stops): `sbatch slurm/label_descriptions.sbatch` →
   `outputs/instr_labels_v3/{names,desc}_*_d1.jsonl`. Per split the job runs name pass 1 and 2
   (report-only: read their summary in the log, a weak name pass never blocks compose), then
   compose pass 1 and 2; only **compose pass 2** carries `--gate`, so one transient HTTP error
   cannot fail the job. After a prompt fix restart the gate from scratch with
   `OVERWRITE=1 sbatch slurm/label_descriptions.sbatch` (applies to the first pass of each stage;
   the retry passes always resume). The same stages by hand:
   `uv run scripts/label_descriptions.py --stage name ...` (run once per split), then
   `--stage compose ...` (see the script's docstring; `--gate` exits 2 below accept 0.9 or above
   0.1 template fallback). Gate r1 fixes (2026-10-02): compose prompt d2 (direction words copied
   as written), `--max-tokens` default 4096, name rules N1 (doors/windows in a wall) and N2 ("shelving unit").
   **`NAMER=gemma`** (A/B vs the default `NAMER=cosmos`): the job serves `google/gemma-3-12b-it`
   for the two name passes, stops it, then serves Cosmos3-Nano for the compose passes
   (`NAMER=gemma sbatch slurm/label_descriptions.sbatch`; combinable with `STAGE=full`;
   `OVERWRITE=1` is for gate re-runs only, never on a full run). Outputs carry a `_gemma` suffix (`names_gate_gemma_d1.jsonl`,
   `desc_gate_gemma_d1.jsonl`), so the Cosmos files are never touched; audit them by passing
   `--desc outputs/instr_labels_v3/desc_gate_gemma_d1.jsonl`.
   **`NAMER=mix`** (Addendum A5, the full-run setup): Gemma names every split
   (`names_<tag>_gemma_d1.jsonl`), the job switches to Cosmos once, Cosmos names
   (`names_<tag>_d1.jsonl`; only the objects of routes the Gemma names cannot serve, eval split first), then composes with the Gemma names and falls back to the Cosmos names
   for routes where Gemma named two different objects the same (`name:clash`) →
   `desc_<tag>_mix_d1.jsonl`. Full run:
   `NAMER=mix STAGE=full sbatch slurm/label_descriptions.sbatch` (re-submit the same line after a
   TIMEOUT; never `OVERWRITE=1` on a full run). Finalize it with `--desc-suffix _mix` (step 6).
4. Label audit (human, gate >= 90% correct, i4 baseline 84%):
   `uv run scripts/audit_instruction_labels.py --mode d1 --events data/prepared_habitat_instr_v2/events_eval.jsonl --objects data/prepared_habitat_instr_v2/objects_eval.jsonl --desc outputs/instr_labels_v3/desc_gate_d1.jsonl`
   → `outputs/instr_d1_audit.html` (Gemma run: `--desc outputs/instr_labels_v3/desc_gate_gemma_d1.jsonl --out outputs/instr_d1_audit_gemma.html`; the page title carries the desc file stem)
   (`--ids FILE`, one route id per line, audits exactly those passed routes instead of a random sample — re-audit the same routes for an A/B)
5. Full run (train + eval, resumable; re-submit after a TIMEOUT): `STAGE=full sbatch slurm/label_descriptions.sbatch`
6. Finalize (CPU): `uv run scripts/prepare_habitat_instr.py finalize-descriptions` (NAMER=mix: add `--desc-suffix _mix`) →
   `data/prepared_habitat_instr_v3/{train_desc,eval_desc_entry,eval_desc_goal,eval_desc_pairs,eval_desc_shuffled}.json`
   (70/30 entry/goal forms, both routes of a pair share a form, scene-disjoint re-asserted)
7. Train: `sbatch slurm/train_habitat.sbatch data/prepared_habitat_instr_v3/train_desc.json outputs/runs_desc/d1 ...`
   as for v2 (the eval sbatch looks for the adapter at `outputs/runs_desc/d1/adapter`)
8. Eval: `sbatch slurm/eval_descriptions.sbatch` (`ADAPTER=<dir> TAG=<tag>` to override; finished
   cells are skipped) → `outputs/eval_desc/<set>/<tag>/metrics.json`
9. Videos (CPU, login node): `uv run scripts/render_desc_videos.py --set eval_desc_pairs --tag d1`
   → `outputs/eval_desc/<set>/<tag>/paths.mp4` (ground truth grey, prediction orange, description
   under each tile; `--n` frames)

Reading the metrics: `metrics.json` gets a `description` block (`eval.aggregate_habitat_metrics`).
`follow_rate` = the back-projected predicted path satisfies every event and the stop (`pass`:
every object on the stated side; `wall`: the wall stays on the rover's stated side;
`between`: both sides; `through`: crosses the gap; stop: judged in image space, the path's last
waypoint within `STOP_TOL_UV = 0.03` of the GT end; a route that only grazes an obstacle, closer
than `PASS_TIE_M = 0.15` m, counts either way); `event_rate_by_type` and `stop_rate` split it.
`gt_follow_rate` is the same check run on the ground-truth path itself: the ceiling any model
can reach, so read `follow_rate` against it; `pair_success` =
both routes of a frame followed (a text-blind model is near 0%). `endpoint_error_median` has no
goal in the entry form, so read it against `constant_goal_endpoint_error_median` (every
prediction ending at the set's mean goal; goals cluster near x = 0.5, so that baseline is close).
`eval_desc_shuffled` gives each frame another frame's description: its follow rate should fall
well below `eval_desc_entry`, otherwise the model is not reading the text.

### Steering eval (2026-10-07)

Does d1 *steer* — does changing only the text change the route the way the text says? The d1
pairs cannot tell (both routes end at the same goal and differ only behind obstacles). This
eval-only set keeps each eval frame's ground-truth route and cuts it at two points whose stop phrases
differ: same image, same entry, same route, two texts, two different ends; each route fails the other's
text. Every visible object is named first. Side pairs (one object passed on either side) proved not viable
on these frames — see the spec's Addenda A1/A2: `docs/superpowers/specs/2026-10-07-steering-eval-design.md`.

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    uv run scripts/prepare_habitat_instr.py steer-objects               # objects to name (CPU)
    STAGE=steer_names sbatch slurm/label_descriptions.sbatch            # Gemma names them (GPU)
    uv run scripts/prepare_habitat_instr.py steer                       # candidate stop pairs (CPU)
    uv run scripts/prepare_habitat_instr.py steer-select                # one pair per viewpoint; Gate 0 (>= 150)
    uv run scripts/audit_instruction_labels.py --mode steer --n 50      # Gate 1 audit page (>= 90% true)
    STAGE=steer sbatch slurm/label_descriptions.sbatch                  # composed text (GPU, < 1 h)
    uv run scripts/prepare_habitat_instr.py finalize-steer              # 4 files; Gate 2 (>= 85% composed)
    SETS=steer sbatch slurm/eval_descriptions.sbatch                    # d1 on the 4 sets
    SETS=steer_goal ADAPTER=outputs/runs_v4/habitat_train_full/adapter TAG=r4 sbatch slurm/eval_descriptions.sbatch
    uv run scripts/visualize_steering.py                                # outputs/steering_report.html
    uv run scripts/render_desc_videos.py --set eval_steer_stop_template_entry --tag d1 --n 20

Outputs: `data/prepared_habitat_instr_v3/steer/` (objects, candidates, rows, meta),
`data/prepared_habitat_instr_v3/eval_steer_stop_{template,composed}_{entry,goal}.json`,
`outputs/eval_desc/eval_steer_*/<tag>/`. Headline: stop-pair success, entry form (text-blind = 0%; goal-form rows give each text its own stop, so they measure goal-following, a ceiling, not steering).

## Turn events and d2 (2026-10-13)

d1's descriptions only said how to pass objects. d2 adds **turn events** ("turn left round the post")
and drops **spur** routes (a reversal of >= 150 deg within 0.6 m, ~1.8k train / 212 eval). The label
set is `data/prepared_habitat_instr_v4/` (events schema `d2-endings` since Addendum T2, prompt version `d5`); d1 files
(`v2`, `v3`, `outputs/runs_desc/d1/`) are read-only. Steering pairs gain a `turn` slice
(cuts at `start_arc - 0.3 m` and `end_arc + 1.0 m`); the report adds one row per slice.
Every sbatch below is a GPU job: ask before submitting; at most 3 SLURM jobs at once.

**Endings (Addendum T2, 2026-10-14).** A route whose end is out of sight (the dataset's own flags) is described up to
where it disappears and ends "…, then proceed behind X" (X = what hides it) or with its hidden turn; the answer keeps
the full route. Visible "well past" stops re-anchor to an object within 1.5 m. Reused d1 texts get their ending
rewritten on CPU (`d2-seed`; verbs proceed / continue / carry on / go on); Cosmos composes the rest. Eval checks a behind
ending in image space (the prediction goes out of sight inside X's outline) and reports `by_ending`.
This block replaces the older block's backup / `events` / `d2-seed` / G1 (turns audit) lines, which ran the earlier
d2-turns round; after G1e the run continues with the older block's G2 gate line onward (G3 as in this block).

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    D=data/prepared_habitat_instr_v4; L=outputs/instr_labels_v3
    mkdir -p $D/events_d2turns_backup && cp -a $D/{events_*.jsonl,objects_*.jsonl,events_meta.json,seed_meta.json} $D/events_d2turns_backup/
    uv run scripts/prepare_habitat_instr.py events --labelset-dir data/prepared_habitat_instr_v2 --out-dir $D --force   # ~40 min; fpv_missing must be 0
    uv run scripts/prepare_habitat_instr.py endings-check        # CEILING: behind >= 0.95 (else see BEHIND_POINT in eval.py)
    uv run scripts/prepare_habitat_instr.py d2-seed --force      # reused / rewritten / to_compose / est_compose_hours
    uv run scripts/audit_instruction_labels.py --mode endings --events $D/events_train.jsonl --objects $D/objects_train.jsonl \
        --desc $L/desc_train_mix_d2.jsonl --out outputs/endings_audit.html   # G1e (human, marks db): >= 90% true
    # then the gate as below; G3 reads the gate file AND the seeded eval desc file (rewritten texts):
    uv run scripts/audit_instruction_labels.py --mode d1 --round d2 --events $D/events_eval.jsonl --objects $D/objects_eval.jsonl \
        --desc $L/desc_gate_mix_d2.jsonl $L/desc_eval_mix_d2.jsonl --out outputs/instr_d2_audit.html
    # publish it with marks and wait for the user's review BEFORE asking for STAGE=full

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    D=data/prepared_habitat_instr_v4; L=outputs/instr_labels_v3
    mkdir -p data/prepared_habitat_instr_v2/events_d1A2_backup && cp -a data/prepared_habitat_instr_v2/{events_*.jsonl,objects_*.jsonl,events_meta.json} data/prepared_habitat_instr_v2/events_d1A2_backup/   # keep d1's events (events refuses to overwrite them)
    uv run scripts/prepare_habitat_instr.py events --labelset-dir data/prepared_habitat_instr_v2 --out-dir $D   # ~40 min; check events_meta.json
    uv run scripts/prepare_habitat_instr.py d2-seed                     # seed_meta.json: to_compose, est_compose_hours
    uv run scripts/audit_instruction_labels.py --mode turns --events $D/events_train.jsonl --objects $D/objects_train.jsonl \
        --d1-events data/prepared_habitat_instr_v2/events_train.jsonl --n 100 --out outputs/turn_events_audit.html
    # G1 (human): publish the page as an artifact with the db capability for marks; stop until the marks are in (>= 90% true)
    ROUND=d2 DATA=$D NAMER=mix sbatch slurm/label_descriptions.sbatch   # GPU, ask first; G2: accept >= 0.90, template <= 0.10 (the gate sees the eval routes d2-seed left to compose, `events_eval_changed.jsonl`)
    uv run scripts/audit_instruction_labels.py --mode d1 --round d2 --events $D/events_eval.jsonl \
        --objects $D/objects_eval.jsonl --desc $L/desc_gate_mix_d2.jsonl $L/desc_eval_mix_d2.jsonl \
        --out outputs/instr_d2_audit.html     # G3: >= 90% correct (human)
    ROUND=d2 DATA=$D NAMER=mix STAGE=full sbatch --time=12:00:00 slurm/label_descriptions.sbatch   # GPU, ask first
    uv run scripts/prepare_habitat_instr.py finalize-descriptions --round d2 --desc-suffix _mix   # meta_d2.json: recheck_failed ~ 0
    sbatch slurm/train_habitat.sbatch $D/train_desc.json outputs/runs_desc/d2 --epochs 2 --save-steps 500 --resume   # GPU, ask first (d1's settings, ~6 h)
    DATA=$D OUT_DIR=outputs/eval_desc_d2 ADAPTER=outputs/runs_desc/d2/adapter TAG=d2 sbatch slurm/eval_descriptions.sbatch   # GPU, ask first
    DATA=$D OUT_DIR=outputs/eval_desc_d2 ADAPTER=outputs/runs_desc/d1/adapter TAG=d1 sbatch slurm/eval_descriptions.sbatch   # GPU, ask first
    uv run scripts/render_desc_videos.py --set <set> --tag d2 --eval-dir outputs/eval_desc_d2 --data-dir $D   # path mp4s, per eval set and tag (also d1)

Steering rebuild on v4 (the defaults of `steer`, `steer-select`, `steer-objects` and `finalize-steer` are the d2 paths:
frames `$D/eval_desc_entry.json`, names `$L/names_*_d2.jsonl`, steer dir `$D/steer`; the ROUND=d2 sbatch stages need no `DATA`):
Turn set (2026-10-14, after the endings): a hidden turn's first cut ends 0.3 m before the route goes out of sight, so it
stops in view ("turn right behind X" vs "…stop just after it"); `steer` pass 1 collects the objects (often wall-like
"behind" anchors, which `steer-objects` skips) that left pairs unnamed, `steer_names` names them, pass 2 builds the pairs.
Before the full labelling job the v4 eval files do not exist yet: add `--frames data/prepared_habitat_instr_v3/eval_desc_entry.json`
(the same eval frames) to `steer-objects`, `steer` and `finalize-steer`.

    uv run scripts/prepare_habitat_instr.py steer-objects
    uv run scripts/prepare_habitat_instr.py steer             # pass 1: also adds the objects that left pairs unnamed to $D/steer/objects_eval.jsonl
    ROUND=d2 STEER_DIR=$D/steer STAGE=steer_names sbatch slurm/label_descriptions.sbatch   # GPU, ask first
    uv run scripts/prepare_habitat_instr.py steer             # pass 2, with the new names
    uv run scripts/prepare_habitat_instr.py steer-select      # Gate 0: >= 150 pairs, >= 35 turn pairs
    uv run scripts/audit_instruction_labels.py --mode steer --n 50 --n-turn 20 --events $D/steer/events_steer_eval.jsonl \
        --out outputs/steer_audit_d2.html   # Gate 1: >= 90%
    ROUND=d2 STEER_DIR=$D/steer STAGE=steer sbatch slurm/label_descriptions.sbatch   # GPU, ask first
    uv run scripts/prepare_habitat_instr.py finalize-steer                    # Gate 2: >= 85% composed
    SETS=steer DATA=$D OUT_DIR=outputs/eval_desc_d2 ADAPTER=outputs/runs_desc/d2/adapter TAG=d2 sbatch slurm/eval_descriptions.sbatch   # GPU, ask first
    SETS=steer DATA=$D OUT_DIR=outputs/eval_desc_d2 ADAPTER=outputs/runs_desc/d1/adapter TAG=d1 sbatch slurm/eval_descriptions.sbatch   # GPU, ask first
    uv run scripts/visualize_steering.py --tags d2 d1 --eval-dir outputs/eval_desc_d2 --data-dir $D --out outputs/steering_report_d2.html

Outputs: `$D/` (events, objects, `meta_d2.json`, `steer/`), `outputs/eval_desc_d2/`,
`outputs/steering_report_d2.html` (rows `all` / `stop` / `turn`; slice rows show pair success + CI only).
A turn counts as followed when the prediction ends >= `min(0.5 m, half the GT end's lateral offset)` to the stated side.

**Naming fix (2026-10-15, spec `docs/superpowers/specs/2026-10-15-object-naming-design.md`).** Object names cost
points in every label check (G3 12/100, steering Gate 1 5/50). Four naming variants are compared on 100 random objects
(+ the objects the user flagged) in a blind audit; the best (>= 95%) renames every d2 object, and the names are
substituted into the existing texts (failures are composed by the full job). Never re-run `d2-seed` after `rename-texts`.

    uv run scripts/prepare_habitat_instr.py naming-sample --flagged $D/naming_ab/flagged_ids.txt
    sbatch slurm/naming_variants.sbatch                                # GPU (full A100), ask first: V1 Gemma, V2 Qwen3.6-35B-A3B, V3 Cosmos-Reason2-32B
    uv run scripts/audit_instruction_labels.py --mode names --out outputs/names_audit.html   # publish with marks; gate: best >= 95%
    uv run scripts/audit_instruction_labels.py --score-marks <marks dir>                     # per-variant accuracy
    VARIANTS=<winner> SETS="train eval steer" sbatch slurm/naming_variants.sbatch            # GPU, ask first
    uv run scripts/prepare_habitat_instr.py rename-texts --variant <winner>
    uv run scripts/prepare_habitat_instr.py steer --frames data/prepared_habitat_instr_v3/eval_desc_entry.json && \
        uv run scripts/prepare_habitat_instr.py steer-select
    # then G3' (label audit, as above) and steering Gate 1' (>= 90% each) before STAGE=steer and STAGE=full

**Naming chooser (Addendum C, 2026-10-19).** The names audit's best namer (Qwen3.6, prompt n2) was right on 63% of
the random objects, but a right name is among the four candidates (today's, Gemma, Qwen3.6, Cosmos-Reason2) for 90% of
them. So a chooser model picks one candidate per object, or "none" — then that object keeps today's name. Three
choosers are compared automatically against the audit's marks; the winner is checked by the user on 50 fresh objects.

    uv run scripts/prepare_habitat_instr.py today-names                                    # names_{train,eval,steer}_V0.jsonl
    MODE=choose sbatch slurm/naming_variants.sbatch                                        # GPU, ask first: C1 C2 C3 on the sample
    uv run scripts/audit_instruction_labels.py --score-marks <marks dir> --names-glob "choose_C*.jsonl"
    VARIANTS="V1 V2 V3" SETS="train eval steer" sbatch --time=3-00:00:00 slurm/naming_variants.sbatch   # GPU, ask first
    uv run scripts/prepare_habitat_instr.py naming-sample --proportional --n 50 --seed 1 \
        --exclude $D/naming_ab/objects_sample.jsonl --out-dir $D/naming_check
    MODE=choose CHOOSERS=<winner> SETS=check sbatch slurm/naming_variants.sbatch            # GPU, ask first
    uv run scripts/audit_instruction_labels.py --mode names --sample-dir $D/naming_check \
        --names-glob "choose_*.jsonl" --out outputs/names_check.html                        # publish with marks; user decides
    MODE=choose CHOOSERS=<winner> SETS="train eval steer" sbatch --time=3-00:00:00 slurm/naming_variants.sbatch
    uv run scripts/prepare_habitat_instr.py rename-texts --variant <winner>                  # then steer, G3', Gate 1'

## Stop phrases and d3 (2026-11-10)

Spec `docs/superpowers/specs/2026-11-10-stop-phrases-d3-design.md`, plan `docs/superpowers/plans/2026-11-10-stop-phrases-d3.md`.
d2 fixed the "behind" endings but routes that end **in view** still said how far ("stop a little / well past X"):
a quarter of the eval routes, met about one time in five by d1 and d2 alike. d3 says where the rover ends up instead:
"stop **behind / in front of / next to** X" for a non-wall object within 1.5 m of the end
(`route_events.object_relation`), otherwise a **place** read from the occupancy grid (`stop_places.place_at`):
in a doorway, in a corner, at the end of the hallway, in the hallway, by the wall, in the middle of the room
(Addendum A1), and when no place fits, "in front of" a visible wall ahead. The grid is the
rover's explored map, so unknown cells are no evidence either way; an end no place fits is dropped
(`no_stop_place`). Hidden "behind" endings, turn endings, route events and names stay as in d2. Distance words are
rejected in every d3 stop (`descriptions._DISTANCE`, prompt d6); `desc_check` carries the stop kind and the eval
reports `by_stop` (each relation and place, with the fixed-guess baseline).

Run order (`$V5` = `data/prepared_habitat_instr_v5`, `$L` = `outputs/instr_labels_v3`; every sbatch: ask first, max 3 jobs):

    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    V5=data/prepared_habitat_instr_v5; L=outputs/instr_labels_v3
    uv run scripts/prepare_habitat_instr.py events --stops d3 --labelset-dir data/prepared_habitat_instr_v2 --out-dir $V5   # ~45 min
    #   events_meta.json: stop_kinds + visible_drop_share per split; > 0.15 (or a place < 2% / > 60%) -> stop, recalibrate
    uv run scripts/audit_instruction_labels.py --mode stops --events $V5/events_train.jsonl --objects $V5/objects_train.jsonl \
        --out outputs/stops_audit.html                      # G1: publish with marks; >= 90% true, each stop kind reported
    uv run scripts/audit_instruction_labels.py --mode stops --events $V5/events_train.jsonl --objects $V5/objects_train.jsonl \
        --score-marks <marks dir>                           # per-kind score + GATE line ("next to" failing -> user decides)
    uv run scripts/prepare_habitat_instr.py d3-seed         # rewrites d2 stop clauses on CPU; seed_meta.json: to_compose
    ROUND=d3 DATA=$V5 NAMER=mix sbatch slurm/label_descriptions.sbatch                       # G2: accept >= 0.90, template <= 0.10
    uv run scripts/audit_instruction_labels.py --mode d1 --round d3 --events $V5/events_eval.jsonl --objects $V5/objects_eval.jsonl \
        --desc $L/desc_gate_mix_d3.jsonl $L/desc_eval_mix_d3.jsonl --out outputs/instr_d3_audit.html   # G3: >= 90% (human)
    ROUND=d3 DATA=$V5 NAMER=mix STAGE=full sbatch --time=12:00:00 slurm/label_descriptions.sbatch
    uv run scripts/prepare_habitat_instr.py finalize-descriptions --round d3 --desc-suffix _mix   # meta_d3.json
    sbatch slurm/train_habitat.sbatch $V5/train_desc.json outputs/runs_desc/d3 --epochs 2 --save-steps 500 --resume

Steering on v5 (stop pairs whose cuts use the d3 stops; the turn slice is unchanged):

    uv run scripts/prepare_habitat_instr.py steer-objects --frames $V5/eval_desc_entry.json --out-dir $V5/steer
    uv run scripts/prepare_habitat_instr.py steer --stops d3 --frames $V5/eval_desc_entry.json --out-dir $V5/steer \
        --names $L/names_eval_gemma_d3.jsonl --fallback-names $L/names_eval_d3.jsonl \
        --steer-names $L/names_steer_gemma_d3.jsonl          # seeded from the d2 steer names by d3-seed
    #   (+ ROUND=d3 STEER_DIR=$V5/steer STAGE=steer_names sbatch slurm/label_descriptions.sbatch if objects are unnamed, then steer again)
    uv run scripts/prepare_habitat_instr.py steer-select --out-dir $V5/steer               # Gate 0
    uv run scripts/audit_instruction_labels.py --mode steer --n 50 --n-turn 20 --events $V5/steer/events_steer_eval.jsonl \
        --out outputs/steer_audit_d3.html                                                  # Gate 1: >= 90%
    ROUND=d3 STEER_DIR=$V5/steer STAGE=steer sbatch slurm/label_descriptions.sbatch
    uv run scripts/prepare_habitat_instr.py finalize-steer --frames $V5/eval_desc_entry.json --steer-dir $V5/steer \
        --desc $L/desc_steer_eval_d3.jsonl --out-dir $V5                                   # Gate 2: >= 85% composed

Eval d3 **and d2** on the same v5 sets (`outputs/eval_desc_d3/<set>/<tag>/metrics.json`, `description.by_stop`):

    DATA=$V5 OUT_DIR=outputs/eval_desc_d3 ADAPTER=outputs/runs_desc/d3/adapter TAG=d3 sbatch slurm/eval_descriptions.sbatch
    DATA=$V5 OUT_DIR=outputs/eval_desc_d3 ADAPTER=outputs/runs_desc/d2/adapter TAG=d2 sbatch slurm/eval_descriptions.sbatch
    # the same two with SETS=steer; then path videos and the report:
    uv run scripts/render_desc_videos.py --set <set> --tag d3 --eval-dir outputs/eval_desc_d3 --data-dir $V5
    uv run scripts/visualize_steering.py --tags d3 d2 --eval-dir outputs/eval_desc_d3 --data-dir $V5 --out outputs/steering_report_d3.html

## Goal always given, description optional: d4 (2026-11-25)

Spec `docs/superpowers/specs/2026-11-25-d4-dataset-training-design.md`, plan
`docs/superpowers/plans/2026-11-25-d4-dataset-training.md`. Once the prompt gives start and goal, a d3 description
adds almost nothing: there is one route to the goal. d4 trains on **two-way frames** (two real routes round an
obstacle from a shared entry to one goal; rendered in the generator repo, branch `feat/twoway-frames`, rover radius
0.3 m) so the text has to pick the route. Every prompt carries the goal; the description is optional:

- **described**: one record per described route, with its own text (both routes of a frame when both passed);
- **no description**: the target is the **shorter** route; when the two are within 5% in length the frame gets no
  no-description record (train) or is flagged a tie (eval);
- the d3 records are mixed in, in d4 form (goal + cut text, or goal only);
- **the stop-clause cut**: a final in-view stop clause is dropped from every text (the goal already pins the end);
  behind and turn endings stay. The label audit found 22 of 30 cut texts lost their stop object; kept as
  designed by the user's choice (2026-12-09).

Names come from the C1 chooser (Qwen3.6 choosing among Gemma, Qwen3.6 and Cosmos-Reason2-32B names, V0 = Gemma).
A route where two objects share a head noun is dropped (`name:clash`, no fallback namer): ~9–11% of routes.

Run order (CPU steps on the login node; every sbatch: max 3 jobs):

    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    D=data/prepared_habitat_d4; L=outputs/instr_labels_d4
    uv run scripts/prepare_habitat_d4.py rows        # after the yaw-copy jobs: labelset_{train,eval}.json
    uv run scripts/prepare_habitat_d4.py events      # ~1 h; events_meta.json: ~88% of routes described
    DATA=$D OUT=$L VARIANTS="V1 V2 V3" SETS="eval train" sbatch --time=3-00:00:00 slurm/naming_variants.sbatch  # full A100, ~13 h
    uv run scripts/prepare_habitat_d4.py v0-names
    DATA=$D OUT=$L MODE=choose CHOOSERS=C1 SETS="eval train" sbatch slurm/naming_variants.sbatch               # full A100, ~2.5 h
    ROUND=d4 NAMER=c1 DATA=$D OUT=$L sbatch slurm/label_descriptions.sbatch     # gate, 300 routes; exit 2 = accept < 0.90
    uv run scripts/audit_instruction_labels.py --mode d4 --events $D/events_eval.jsonl --objects $D/objects_eval.jsonl \
        --desc $L/desc_gate_c1_d4.jsonl --out outputs/d4_label_audit.html  # publish, mark: routes >= 90% OK, cut texts >= 95%
    ROUND=d4 NAMER=c1 DATA=$D OUT=$L STAGE=full sbatch --time=1-00:00:00 slurm/label_descriptions.sbatch     # 3g, ~11 h
    uv run scripts/prepare_habitat_d4.py finalize    # meta_d4.json; refuses smoke/partial events and missing yaw copies
    sbatch --time=1-00:00:00 slurm/train_habitat.sbatch $D/train_d4.json outputs/runs_d4/d4 --save-steps 500 --resume  # 3g, ~8.5 h

Eval (`SETS=d4`: `eval_d4_pairs`, `eval_d4_notext_twoway`, `eval_d4_d3_text`, `eval_d4_d3_notext`) for d4, d3 and
round 4, then the path videos (`outputs/eval_d4/<set>/<tag>/paths.mp4`) and the report (`outputs/d4_report.html`):

    for t in "d4 outputs/runs_d4/d4/adapter" "d3 outputs/runs_desc/d3/adapter" "r4 outputs/runs_v4/habitat_train_full/adapter"; do
        set -- $t; SETS=d4 DATA=$D OUT_DIR=outputs/eval_d4 TAG=$1 ADAPTER=$2 sbatch slurm/eval_descriptions.sbatch; done   # ~40 min each
    uv run scripts/render_desc_videos.py --set <set> --tag <tag> --eval-dir outputs/eval_d4 --data-dir $D
    uv run scripts/visualize_d4.py

Data (run of 2026-12-09/10): train_d4 30,901 records (11,348 two-way: 4,172 from 1,765 frames + 7,176 from their
yaw copies; 19,553 d3). Eval: 135 two-way frames with both routes described, 188 two-way frames without text
(41 ties), 772 d3 records in each form. Training loss 0.300 (d3 0.325).

Results (`outputs/eval_d4/`; 95% scene-clustered intervals; report https://claude.ai/artifact/QTB2wvM4vKkNZ9JFoqY8iu):

| | d4 | d3 | round 4 |
|---|---|---|---|
| pair success (both texts of a frame followed) | **93.3%** [88.7, 97.0] | 3.7% | 3.7% |
| follow rate, described routes | 96.7% | 49.6% | 51.5% |
| through the obstacle, described | 1.5% | 95.9% | 95.6% |
| no text: shorter route (non-ties, n=147) | 82.3% | 84.4% | 85.0% |
| no text: through the obstacle | 8.5% | 94.1% | 90.4% |
| d3 eval, cut text: path error / beats the straight line | 0.0143 / 71.4% | 0.0188 / 64.5% | 0.0162 / 67.6% |
| d3 eval, goal only: path error / beats the straight line | 0.0147 / 69.9% | 0.0198 / 63.6% | 0.0157 / 69.3% |

d4 follows the text on two-way frames where d3 and round 4 answer the same path for both texts, and it stops
cutting through the obstacle. Without text the shorter-route rate is level with both (differences n.s.), but
90–94% of the older models' paths go through the obstacle, between the two routes; d4 commits to a real route.
On the d3 sets d4 has the lowest path error and the highest win rate in both forms (paired differences exclude
zero, except goal-only win rate vs round 4: level); description follow is level at 96%. d4 and d3 also differ
in batch layout (2 × 8 on 3g vs 1 × 16), so the d3 gap is not purely the data. Training loss is the run average.

## Visualizations — where each one lives

Every report is a **single self-contained HTML file** (inline CSS/JS, base64 images,
zero network requests — required by the artifact CSP), regenerated from the eval
outputs on the login node. All are CPU-only; none need a GPU.

| Report | Regenerate with | Writes to |
|---|---|---|
| ShareRobot prediction explorer | `uv run scripts/visualize_predictions.py` | `outputs/eval/prediction_explorer.html` |
| Habitat path + visibility results | `uv run scripts/visualize_habitat_results.py` | `outputs/eval_habitat/habitat_results.html` |
| Habitat classification results | `uv run scripts/visualize_choice_results.py` | `outputs/eval_habitat_choice/choice_results.html` |
| 2B vs 0.8B comparison (both tasks) | `uv run scripts/visualize_model_comparison.py` | `outputs/model_comparison.html` |
| Cross-round: what more data bought | `uv run scripts/visualize_crossround.py` | `outputs/crossround_report.html` |
| Trace prompt: how v6 was arrived at | `uv run scripts/visualize_traces.py` | `outputs/traces_report.html` |
| Traced fine-tune: 2B vs 0.8B + reasoning | `uv run scripts/visualize_traced_comparison.py` | `outputs/eval_habitat_v2_traced/traced_comparison.html` |
| Real-image eval: Habitat vs real per model | `uv run scripts/visualize_real_eval.py` | `outputs/eval_real/real_eval.html` |
| Instruction-conditioned paths | `uv run scripts/visualize_instruction_results.py` | `outputs/instruction_results.html` |
| General instruction model (v2) | `uv run scripts/visualize_instruction_general.py` | `outputs/instruction_general.html` |
| Prompt framings: no goal / goal / start+goal | `uv run scripts/visualize_framing_comparison.py` | `outputs/framing_comparison.html` |
| d4: goal always given, description optional | `uv run scripts/visualize_d4.py` | `outputs/d4_report.html` |

Published artifacts (private to the owner; republish the same file path to update in
place, or pass the URL as `url=` from another session):

Round 1 (3,660 train / 500 eval):

- ShareRobot explorer — https://claude.ai/code/artifact/71daf6f4-76c8-47bf-8825-540d32347f9b
- Habitat path + visibility — https://claude.ai/code/artifact/4fdd1859-b6d9-4e14-b20d-5b41b24a9574
- Habitat classification — https://claude.ai/code/artifact/a5c5b899-1148-4f41-8c7a-4325558d39cf
- 2B vs 0.8B comparison — https://claude.ai/code/artifact/1195c008-dc27-482c-953f-4b017965f89e

Round 2 (8,140 train / 1,000 eval) — separate URLs, since neither round supersedes the
other (different eval sets):

- 2B vs 0.8B comparison — https://claude.ai/code/artifact/10164bb8-b09e-4e19-a847-134020f6c716
- Path + visibility, 2B — https://claude.ai/code/artifact/2e3046cb-d244-487c-8900-ae61fde31aca
- Path + visibility, 0.8B — https://claude.ai/code/artifact/d7f0d069-d064-47d8-bdd3-00fb14ba7933
- Classification, 2B — https://claude.ai/code/artifact/830c3d90-3453-4c19-98f4-3f7d0acba12c
- Classification, 0.8B — https://claude.ai/code/artifact/9e3fbf7f-9d9c-4825-a2df-81635ccb4538
- **Cross-round — what 2.2× the data bought** — https://claude.ai/code/artifact/ebba6298-4f40-4e7b-a65c-88efa8533b78

Traced fine-tune (reasoning distilled into the path, job 88716):

- **Traced 2B vs 0.8B + per-sample reasoning** — https://claude.ai/code/artifact/97d7146c-1a7d-46e7-8427-7acb9fd7c4ec

Reasoning-trace phase (labelling runs, not model evals — no round applies):

- **How the trace prompt converged, v1 → v6** — https://claude.ai/code/artifact/c1c8c625-5140-453f-b398-48565db9de25

d4 (two-way frames, goal always given):

- **d4 vs d3 vs round 4** — https://claude.ai/artifact/QTB2wvM4vKkNZ9JFoqY8iu
- d4 label audit (gate marks) — https://claude.ai/artifact/Kt24u3HCe1L3DL8m5EJF6U

The generators build each page's `<title>` from the eval tree's own `model_id` and split
sizes, so an artifact names the model and round it actually came from rather than
inheriting a title from whichever run was published first.

Useful flags:

```bash
uv run scripts/visualize_choice_results.py --per-bucket 6      # more gallery samples
uv run scripts/visualize_choice_results.py --solid             # training composites verbatim
uv run scripts/visualize_model_comparison.py --per-side 5      # more disagreement frames
uv run scripts/visualize_model_comparison.py --a-label 2B --b-label 0.8B
```

`visualize_model_comparison.py` is the only report that tests its own claims: both
models are scored on identical frames, so it runs McNemar's exact test (classification)
and a paired bootstrap (regression) via `src/rover_vlm/compare.py` and labels each gap
significant or not, rather than leaving significance to be guessed from bar heights.

Every report is regenerable from the repo. The two Habitat generators take `--eval-dir`
/ `--label`, so the same page can be rebuilt for either base model:

```bash
uv run scripts/visualize_habitat_results.py \
    --eval-dir outputs/eval_habitat_0.8b --label Qwen3.5-0.8B
```

Shared drawing code lives in `src/rover_vlm/overlay.py` (white-underlaid strokes;
waypoint fill encodes visibility, so colour stays free to mean "which model"), and the
goal-visibility class-imbalance maths in `rover_vlm.eval.goal_visibility_confusion`.
