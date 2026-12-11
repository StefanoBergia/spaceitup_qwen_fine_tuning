# d4: goal always given, description optional — dataset, training and eval (part 2) — design

Part 2 of the d4 effort. Part 1 (`docs/superpowers/specs/2026-11-20-twoway-frames-design.md` + its 2026-11-23
addendum) produced the two-way frames: Habitat photos where two real routes to the same goal go round an obstacle
on opposite sides and share a straight stem from the camera, so the entry point and the goal are the same for
both and only a description can say which one to drive. This part turns them, together with the d3 data, into a
training set, trains one model and evaluates it.

Status: written 2026-11-25 after the user's decisions below; builder check done (its two open questions answered by
the user: decisions 6 and 7); approved by the user 2026-11-25.

## Why

1. **At deployment the goal is always known** (set by the operator or computed from the overall path) and a route
   description may or may not be given (user, 2026-11-20).
2. **With start and goal in the prompt, a description adds nothing on single-route frames.** Round 4 (never sees
   text) follows the d3 eval descriptions' steps on 96.7% of 2,011 routes, the same as d2/d3 (GT ceiling 97.5%).
   Text can only decide the route where two routes join the same start and goal. d3's 207 train / 18 eval "pairs"
   do not count: their second route is the generator's fake one (part 1, Why 3).
3. **Part 1 made ~1,950 such frames** (full run 2026-11-25, accepted by the user):

   | | train | val |
   |---|---|---|
   | frames | 1,765 (328 of 800 scenes) | 188 (36 of 100 scenes; top 10 scenes = 63%) |
   | both routes enter the image at the same point | 100% | 100% |
   | both routes describable (`route_events.describe_xz`, d2 stops) | 82.8% (1,461) | 86.7% (163) |
   | worst route's share in view, p10 / median | 0.67 / 0.86 | 0.64 / 0.86 |

   Roots: `/nfs/home/bergia/Projects/SPACEITUP/spaceitup-habitat/output/twoway_r030/{train,val}`; yaw copies
   (jobs 99903 train / 99904 val, pending on the A100 on 2026-11-25) go to `.../output/twoway_r030_aug/{train,val}`.
   Inspector output: `outputs/twoway_r030_{train,val}.json`; review page
   https://claude.ai/artifact/HAzYRn9NPgD7aqMeFjPahg.

## Decisions (user)

1. (2026-11-20) The goal is always in the prompt; the description is optional.
2. (2026-11-25) **No description on a two-way frame → the shorter of the two routes.** A frame whose two routes
   are within 5% of each other in length (`meta.candidates[i].length_m`) gets no no-description record.
3. (2026-11-25) **Mix the d3 data with the two-way frames.** The two clearances (d3 routes keep 0.5 m from
   obstacles, two-way routes 0.3 m) are accepted: the user corrects the predicted path in post-processing with the
   depth map so the rover does not drive into obstacles.
4. (2026-11-25) **The code goes in a new script, `scripts/prepare_habitat_d4.py`** (not new stages in
   `prepare_habitat_instr.py`).
5. (2026-11-25) The records and success measures as played back (sections "Records" and "Eval" below); the user
   had nothing to add.
6. (2026-11-25, after the builder check; user: "i trust your picks") **Two-way objects are named by the C1
   chooser, as d3's were** (Qwen3.6 picking among Gemma n2, Qwen3.6 n2 and Cosmos-R2-32B names; 70% right on the
   naming audit, 92% on the user's 50-object check), not by `NAMER=mix` (on all-new objects that is Gemma n1, 46%).
   Accepted cost: three name runs plus the choose run on the full A100 after the yaw copies, roughly 1–1.5 days of
   A100 time (about 40% of d2's object count; a guess).
7. (same) **Train at batch 2 × grad-accum 8 on a 3g.40gb slice**, as round 4 and d2 did, not d3's 1 × 16 on 1g
   (batch 2 runs out of memory there). NOTES.md names that layout as the only setup difference behind d3's
   goal-copy drop (83% vs d2's 94%), and d4 has the goal in every prompt. Accepted cost: d4 vs d3 mixes the data
   change with the batch change; the report says so.

## Goals, non-goals, anti-goals

**Goals.**
- One training set mixing the d3 records and the two-way frames, every prompt carrying the entry point and the
  goal, with and without a description.
- One model, a fresh LoRA on Qwen3.5-2B, that follows the description's side on two-way frames, takes the shorter
  route on them when there is no description, and is no worse than d3 / round 4 on the d3 eval.
- Eval sets and a report that show those three things, with path videos.

**Non-goals.** Changing the generator or the part-1 frames; new descriptions for the d3 frames (their texts are
reused, minus the stop clause); the user's depth-map post-processing; real-image eval; Cosmos reasoning traces;
fixing the generator's fake second route in the published dataset.

**Anti-goals** (failure even if everything runs):
- **Two records with the same prompt and different answers** (e.g. both routes of a pair frame as no-description
  records). The model cannot learn that; it averages.
- **A pair whose two prompts differ in anything but the description** (entry or goal rounded differently, a
  different image), which would let the model pick the side without reading the text.
- **The two texts of a pair being the same** (both "go straight ahead"), or the two-way texts looking different in
  style from the d3 texts, so that the model learns "this kind of text = two-way frame".
- **A model that ignores the text on two-way frames** while its averages look fine — pair success near the
  text-blind level (0% by construction, see Eval).
- Writing into the shared `/nfs/projects/spaceitup/rover_navigation/data/`, or deleting anything on disk.

## Constraints

- One full A100 (rendering, shared by many users); vLLM labelling on MIG slices (`slurm/cosmos3_serve_lib.sh`
  already guards the MIG-UUID crash); at most 3 running jobs per user. Every sbatch is asked for first.
- The label-audit page is published on the naming gate's output (including the cut texts) and the user approves
  it before `STAGE=full`.
- Images stay where the generator wrote them; records carry absolute image paths. Nothing is copied into or
  written under the shared data dir.
- CPU stages: 4 workers of single-threaded numpy (`OMP_NUM_THREADS=1` etc.), `uv run`.
- The split stays scene-disjoint: the two-way runs used HM3D's own train/val scene lists, the same split as round
  4 / d3. `assert_scene_disjoint` runs over the mixed train set against every eval set.

## Approaches

- **A. New stages in `scripts/prepare_habitat_instr.py`.** Reuses the d3 code in place; that file is already
  1,121 lines with ~20 stages.
- **B. A new `scripts/prepare_habitat_d4.py` (picked by the user).** Same steps, in their own script. The helpers
  it needs that live in `prepare_habitat_instr.py` today (e.g. `event_row`, the events-stage body,
  `collect_objects` use) move into `src/rover_vlm/` and both scripts import them from there — no copies.
- **C. Skip the naming job** and give two-way frames plain "go left of the obstacle ahead" texts. Saves a GPU job
  and an audit, but the two-way texts would differ in style from d3's named texts (an anti-goal) and real
  operators name objects. Rejected.

## Design

### Prompts

Two existing templates, unchanged, so the baselines see their own formats:
- **with a description:** `habitat_data.instruction_endpoints_prompt(start, goal, text)` — round 4's endpoints
  prompt plus `Drive it as this instruction says: "<text>".` (d3's "goal" form already used it);
- **without:** `habitat_data.endpoints_prompt(start, goal)` — exactly round 4's prompt.

The answer is the route's waypoints as in round 4 / d3 (`{"path": [[x, y, v], ...]}`, first = entry, last = goal).

### Records from a two-way frame (originals and yaw copies alike)

The two routes are `meta.accepted` (two candidate indices, labels `left` / `right`; in 5 train / 1 val frames one
of them is labelled `direct` — kept, `side` is the candidate's own label). Per frame:
- **Up to two described records**, one per route: that route's text and that route as the answer. `habitat_meta`
  carries `pair_id` (the frame's sample id), `side` (the candidate's label), `alt_path` (the other route's answer
  path), `candidate_index`, `desc_check` (events only, see Eval), `source` (`twoway` / `twoway_aug`) and the rover
  radius (0.3).
- **One no-description record**: the shorter route as the answer, `alt_path` = the longer one, `tie` = whether
  the lengths are within 5%. Train: tie frames get no such record (decision 2). Eval: every frame gets one, and
  ties are reported apart.
- A route that cannot be described loses only its own described record; the frame keeps the other described
  record and its no-description record.
- Checks in the final stage: the two described records of a frame have byte-identical prompts except the text;
  their texts differ; no two records anywhere share a prompt with different answers.

### Descriptions for two-way frames

The d3 pipeline, pointed at the two-way frames:
1. **Rows to describe:** one labelset-style row per accepted route per frame (orig + yaw), in the format the
   events code reads (`image`, `habitat_meta.candidate_index`, `pair_id`, `sample_id`, `kind`).
2. **Events + objects** (CPU): the existing events code (`describe_route` → events, objects to name). The stop
   phrase is cut later, so an in-view end that has no stop place must not cost the route: use the d2 stop rule
   (what the inspector measured: 82.8% / 86.7% of frames with both routes described) or a stop-free mode — the
   builder's call.
3. **Naming** (GPU, full A100; decision 6): the C1 chooser as d3 had it — `slurm/naming_variants.sbatch` name runs
   V1 V2 V3 on the two-way objects, then `MODE=choose CHOOSERS=C1`, with the "today's names" fallback (V0) the
   chooser expects built for the two-way sets. Then **compose** (MIG): `slurm/label_descriptions.sbatch` with the
   C1 names, first the gate (300 routes) → label-audit page with the cut texts → user → `STAGE=full`. Both launchers
   accept only the d1/d2/d3 sets and write into `outputs/instr_labels_v3`; they get a `d4` set/round with its own
   output files so no d3 file is touched (my call).
4. **Cut the stop clause** with the same rule as the d3 texts (below), then re-check each text against its events
   (the existing side/name rejects, minus the stop checks).

Yaw copies are described in their own frame, as d3 did, so every text is checked against what that photo shows.
The naming runs need the full A100, which the yaw copies (99903/99904) hold first, so naming runs once, on the
originals and the yaw copies together. The events stage and everything CPU-side can be built and run on the
originals before that.

### The stop-clause cut (d3 texts and two-way texts)

With the goal in the prompt the stop clause says nothing new. Rule: drop the final in-view stop clause — the last
stop word to the end of the text plus the connector before it (the span `descriptions._replace_final_clause`
already finds), with nothing put in its place, keeping the end punctuation. Texts with no stop word keep their
ending as is: a hidden end ("…, then go behind the white door") or a turn describes the route's shape, not where
to stop. A text that is nothing but a stop clause leaves no description; its record goes to the no-description
pool. On 2026-11-20 a simple version of this rule cut 3,662 of 3,664 d3 texts (the 2 misses said "stops"); the
final stage reports cut / kept / emptied counts per split.

### Records from the d3 data

Source: `data/prepared_habitat_instr_v5/train_desc.json` (19,769) and `eval_desc_entry.json` (2,061; same records
as `eval_desc_goal.json`).
- **Single-route frames:** a stable 50/50 draw per frame (hash of the parent sample id — `parent_sample_id`,
  falling back to `sample_id` on originals where it is None — so yaw copies of one viewpoint follow their parent)
  decides whether its records keep the cut text (goal + text prompt) or drop it (goal-only prompt). The training
  set stays ~19.8k d3 records.
- **d3 pair frames** (207 train / 18 eval) are **not** two-way frames (builder check, 2026-11-25; my call): their
  second route is the generator's fake one (part 1, Why 3: same way round plus an out-and-back, 50/50 in the spike),
  and their two v5 texts often name the same side. Each becomes a single-route frame: only the record whose
  `candidate_index` is the frame's labelled (generator-shortest) route is kept, and the 50/50 draw applies as for
  any single-route frame. So d4 has no d3 pairs, and every pair in its eval is a two-way frame.

### Dataset files and sizes

Output dir `data/prepared_habitat_d4/` (this repo, gitignored like the other `data/prepared_*`). Expected:

| | records |
|---|---|
| d3 (train) | ~19.8k, about half with text |
| two-way originals (train) | ~3,100 described + ≤1,765 no-description ≈ 4.6k |
| two-way yaw copies (train) | ≤3,530 frames → up to ~9k |
| **train total** | **~33k**, ~40% two-way |

Eval files (val split only, originals only — no yaw copies):
- `eval_d4_pairs.json` — two-way frames with both routes described: 2 records each (~160 pairs);
- `eval_d4_notext_twoway.json` — one no-description record per two-way frame (188; ties flagged);
- `eval_d4_d3_text.json` — d3 eval records with the goal and the cut text;
- `eval_d4_d3_notext.json` — d3 eval records, goal only (pair frames: their labelled route only).

A `meta_d4.json` holds every count, drop reason and check result. The two-way roots get their own constant next
to `DATASET_ROOTS` in `src/rover_vlm/habitat_data.py` rather than joining it, so the round-4 tools that glob
`DATASET_ROOTS` do not start picking up two-way frames (this replaces part 1's hand-over note).

### Training

Fresh LoRA on Qwen3.5-2B, 2 epochs, lr 2e-4, r 16 / alpha 32 (the settings every round used), batch 2 ×
grad-accum 8 on a 3g.40gb slice (decision 7), `slurm/train_habitat.sbatch` with the d4 train file. For scale: a d3
retrain at that layout was estimated at ~5.5 h for 19.8k records, so ~33k records needs ~9–10 h; the launcher's
12 h default is tight, so submit with a longer `--time`.

### Eval

Models: **d4**; **d3** (`outputs/runs_desc/d3/adapter`) on all four sets; **round 4**
(`outputs/runs_v4/habitat_train_full/adapter`) on all four (on the text sets it is the text-blind reference).
All scored on the raw model output, before the user's post-processing.

- **Pair success** (`rover_vlm.eval.aggregate_instruction_metrics`, already there): a pair counts when the
  prediction is closer (Fréchet) to the instructed route than to the other one for both texts. A model that
  ignores the text answers the same path twice and gets 0% by construction. Also follow rate, by side, and the
  identical-output rate.
- **No description on two-way frames:** shorter-route rate (follow rate with `alt_path` = the longer route), ties
  apart; and a new **through-the-obstacle rate** (ruling R9, 2026-11-25): a point of the prediction's middle
  (25–75% of its length, resampled) counts when it is inside the polygon the two routes enclose AND in the central
  half of the local corridor (min(dA, dB) > 0.25·(dA + dB), dA and dB its distances to the two routes); the
  prediction goes through when more than half of its middle points count, and a path with fewer than 2 distinct
  points never does. Validated on 60 real val frames: GT routes 0%, the straight entry→goal line 95%, routes nudged
  2–3 cm inward 0%.
- **d3 eval:** path error and win rate vs the straight line on both forms; `description_follow` on the text form
  with events only (the `desc_check` ending is left out: the goal pins the end).
- **Intervals:** scene-clustered bootstrap (`clustered_bootstrap_ci`, groups = scene) on every rate — the two-way
  val set is small and clustered; paired comparisons d4 vs d3 / round 4 (`compare.paired_bootstrap`).
- **Path videos** for every eval run, as for earlier evals.
- **Report:** one published page with the numbers and sample predictions per set.

**Success (proposal, no hard bar):** d4's pair success clearly above d3's and round 4's (paired, p < 0.05); on
the d3 eval, d4 within the CI of d3 (text form) and of round 4 (no-description form). The user judges the
no-description numbers from the report.

### GPU jobs, in order

1. Yaw copies (99903 / 99904, already queued on the full A100).
2. Naming: V1 V2 V3 name runs, then the C1 choose run (full A100, `naming_variants.sbatch`, chained).
3. Compose gate (MIG, `label_descriptions.sbatch`) → label-audit page → user.
4. Compose full (MIG).
5. Training (3g, ~9–10 h).
6. Evals: d4, d3 and round 4 on the four sets, plus videos (fits in 3 jobs).

## Risks

- **Small, clustered two-way val** (188 frames, 36 scenes, top 10 = 63%): pair success moves by about ±7 points
  or more; hence scene-clustered intervals.
- **The full A100 is the bottleneck**: yaw copies (worst-case start 2026-11-28), then ~1–1.5 days of naming runs,
  all behind other users' jobs. Training without the yaw copies only if the user says so.
- **Naming yield on two-way frames is unknown** until the gate; d3's compose/check rejected ~1–2%.
- **"Straight, then round" habit**: two-way routes are not shortest from the rover; the d3 no-description eval vs
  round 4 shows whether the model starts bending single routes late.
- **The d3 baseline sees slightly unfamiliar prompts** (goal form with no stop clause; it was trained 30% goal
  form with a stop clause). Fine for a baseline; noted in the report.
- **Two clearances in one training set** (0.3 m / 0.5 m): accepted (decision 3).

## Left to the builder

Which helpers move from `prepare_habitat_instr.py` into which `src/rover_vlm/` module (no copies); the stage names
of `prepare_habitat_d4.py`; file names inside `data/prepared_habitat_d4/`; the stop rule used for two-way events
(d2 rule or stop-free); the exact through-the-obstacle test; eval launcher changes; test structure.
