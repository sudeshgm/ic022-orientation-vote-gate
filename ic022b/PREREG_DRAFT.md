# IC022b. Orientation-hypothesis voting with a vote-margin-gated VLM query on the 3DSRBench multi-object orientation questions: pre-registration (DRAFT, 2026-12-01)

Status: draft, not frozen. No IC022b perception has been run and no IC022b number exists. The freeze is a commit of this file as `ic022b/PREREG.md` with its SHA-256 recorded in `ic022b/PREREG.sha256.txt` and the commit hash in `ic022b/PREREG.githash`, before the smoke run. Section 14 lists the choices that must be settled before the freeze.

IC022 (repository root, frozen `PREREG.md`, addenda A1-A4, `RESULTS.md`) is not changed by this study. Its 525 items are not reused. Everything below is carried over from IC022 unless a change is stated in section 13 with its reason.

## 1. Question and claim under test
Same claim as IC022: the decision layer UGA (vote over the outcomes of one geometric rule applied to K joint hypotheses of facing direction and position, plus one crop-level yes/no VLM query when the vote margin is at or below a threshold tuned on dev) improves accuracy over the best binding arm built on the same perception. IC022b tests it on fresh items of four 3DSRBench question types that also depend on objects' facing directions:
- `multi_object_facing`: "Which object is the X facing towards, the A or the B?"
- `multi_object_viewpoint_towards_object`: "Which side of the X is facing the Y?" (front / left / back / right)
- `multi_object_parallel`: "... the orientations of the X and the Y, parallel or perpendicular to each other?"
- `multi_object_same_direction`: "Are the X and the Y facing same or similar directions, or very different directions?"

Extending the rule to these question types is a scope extension of IC022 and is part of what is tested.

## 2. Data and split
- Benchmark: 3DSRBench, Hugging Face `ccvl/3DSRBench`, revision `5c90e422b68d0484d50a3ff06b3096ea7d288026`, file `3dsrbench_v1-00000-of-00001.parquet`, SHA-256 `e304521774dacfa9ed61a07af859f9997cff9265409c9a8d03da5f89bb0a217c` (as IC022). Images from `coco_images.zip` of the same revision, URL fallback.
- Slice: base items (index not ending in `-flip`) of the four categories above whose question names two distinct objects. 15 base items use a group wording with one plural noun and no named pair ("the orientations of the couches", "Are the motorcycles all facing ...") and are excluded: 4 parallel, 11 same_direction. The exclusion uses the question text only.
- Split (built by `ic022b/make_split.py` from ids, categories and question text; the answer column is not read): within each category in sorted order, ids are sorted, shuffled with one Python `random.Random(0)` shared across categories, the first 35 go to dev, the rest to test.

| category | base | excluded | dev | test |
|---|---|---|---|---|
| multi_object_facing | 175 | 0 | 35 | 140 |
| multi_object_parallel | 175 | 4 | 35 | 136 |
| multi_object_same_direction | 175 | 11 | 35 | 129 |
| multi_object_viewpoint_towards_object | 175 | 0 | 35 | 140 |
| total | 700 | 15 | 140 | 545 |

- `ic022b/split.csv`, SHA-256 `eb766713c52b73b4c0e683162e36208f0777780a73f88493a71fdc6e34ce8ff0`. No id is shared with IC022. 21 items (13 of them test) use an MS-COCO image that also appears in an IC022 item, with a different question; they stay in the slice (section 14, choice 6) and test accuracy without them is reported.
- No majority-class rate or other answer statistic of the slice has been computed; B0's classes come from dev at tuning time.

## 3. Shared perception (identical for every arm)
As IC022 section 3 and addenda A1-A2, with the same detector (Grounding DINO Swin-T, thresholds 0.03, top box), Depth Pro, Orient-Anything (with its confidence from the logits, A2), Qwen2.5-VL-3B-Instruct revision `66285546d2b821cf421d4f5eb2576359d3770cd3` in float16 with greedy decoding and `max_new_tokens` 16, released SymPL at commit `384c75d0219dfaaf33280e01ebe5f0d2e19eeed3` with the same environment patches, the same seeds, and the same camera frame (x right, y up, z toward the viewer; P = (X, -Y, -Z) from the median depth of the central box patch; expert front vectors converted with (x, y, z) -> (x, -y, -z), A1). All rules use the x-z plane.
- Objects per question, parsed from the question text (`ic022b/questions.py`): facing: reference X and targets A, B; viewpoint_towards_object: reference X, target Y; parallel and same_direction: X and Y, both oriented.
- Detection score of an item = the minimum over its named objects (0 for an undetected object).
- Depth and positions are computed for facing and viewpoint_towards_object only (the parallel and same_direction rules use no position).
- Expert-ok: every named object detected; four finite orientation outputs for every oriented object (the reference; also Y for parallel and same_direction); for facing and viewpoint_towards_object, intrinsics and finite positions of all named objects. An item that is not expert-ok is answered by B1 in every rule-based arm and counts as a VLM call for UGA.

## 4. Geometric rules
f is a facing direction, P positions, angle(u, v) the angle in the x-z plane (90 degrees if either vector is zero), left(f) = (f_z, 0, -f_x).
- facing: d_A = P_A - P_X, d_B = P_B - P_X. Answer A if angle(f_X, d_A) <= angle(f_X, d_B), else B.
- viewpoint_towards_object: c = P_Y - P_X (direction from X to Y). angle(f_X, c) < 45 degrees gives "front", > 135 degrees "back"; otherwise "left" if c . left(f_X) > 0, else "right". (IC022's viewpoint rule with the camera replaced by Y.)
- parallel: theta = angle(f_X, f_Y). "parallel" if theta < 45 or theta > 135 degrees, else "perpendicular" (orientations as lines).
- same_direction: "same or similar directions" if angle(f_X, f_Y) < 90 degrees, else "very different directions".
- Sign calibration (as IC022): per category, a binary swap of the answers (A/B for facing, left/right for viewpoint_towards_object, parallel/perpendicular, same/different) is chosen on dev by the accuracy of B3, ties to no swap, and shared by B3, B4, B5a, B5b and UGA; B6 chooses its own swap the same way.

## 5. Hypotheses
- Orientation hypotheses per oriented object (4): crops at scale 1.0, 1.2, 0.9 of the box and scale 1.0 mirrored (azimuth (360 - az) mod 360), long side 512 (as IC022).
- facing and viewpoint_towards_object: 4 orientations of X x target depth scaled by 0.92 and 1.08 (for facing both targets are scaled by the same factor; X unscaled): K = 8.
- parallel and same_direction: 4 orientations of X x 4 orientations of Y: K = 16 (no positions are used, so the 4 x 4 pairs replace the depth hypotheses).
- Order: orientation of X major, then the depth scale (or Y's orientation). The single estimate is the scale-1.0 unmirrored crop of every oriented object with unscaled positions.

## 6. Arms
Binding: B1, B2a, B2b, B3, B4, B5a, B5b, B6. Reported only: B0 (majority class per category from dev).
- **B1 VLM MCQ**: as IC022 (prompt format in `ic022b/prompts.json`; unparseable gives option A).
- **B2a released SymPL with the category mapping**: `run_sympl(image, question, reasoning_category=...)` with the reasoning category from `ic022b/sympl_mapping.json` (first matching question pattern; it must agree with the item's benchmark category). This replaces SymPL's VLM category detector, which rejected the 3DSRBench wording in IC022 (addendum A4). Released SymPL defines the categories visibility, left_right, facing, closer, above_below and front_behind; of the four IC022b question types only `multi_object_facing` has one (`facing`, SymPL's own template). The other three have none; on them SymPL is not run and B2a is unparseable. Output parsing: an output starting with "fail" is unparseable; for facing the returned object name is matched to an option by whole-word comparison (equal, or one contained in the other; exactly one match, or exactly one exact match). Unparseable is wrong.
- **B2b**: B2a with B1's answer where B2a is unparseable.
- **B3** single-estimate rule; **B4** argmax-confidence orientation per oriented object (ties to the first crop), unscaled positions.
- **B5a query-type router**: parallel and same_direction (orientation-only comparisons) go to B1; facing and viewpoint_towards_object (orientation plus layout) go to B4.
- **B5b detection-score router**: B4, items with detection score below s* go to B1, s* in {0.0, 0.1, ..., 0.6} chosen on dev, ties to the smaller.
- **B6 prompt-ensemble orientation vote**: IC022's three prompts on the scale-1.0 crop of every oriented object; the majority class gives that object's f in {(0,0,1), (0,0,-1), (-1,0,0), (1,0,0)} (three-way split or unparseable: the class nearest the single-estimate expert direction); the rule is applied once with unscaled positions.

**UGA** (IC022 section 6 with these extensions):
1. Apply the rule to the K hypotheses; margin m = (n1 - n2) / K.
2. m > tau: top answer (ties: single estimate if tied, else option order).
3. m <= tau: one yes/no query on a scale-1.0 crop.
   - viewpoint_towards_object: "Is the {side} side of the {X} facing the {Y}? Answer yes or no." with the top-voted side; yes gives it, no gives the second-voted side.
   - facing: IC022's two attribute queries on X's crop (f_x > 0 "facing image right", f_z > 0 "facing the camera").
   - parallel and same_direction: the same two attributes for X and for Y (four candidates in the order X-right, X-camera, Y-right, Y-camera), each asked on that object's crop.
   - The candidate with the highest separation score (IC022 definition; ties to the earlier candidate) is asked; hypotheses whose attribute matches the answer are kept and re-voted; none kept gives the single estimate. A reply containing "yes" is yes.
4. Not expert-ok: B1's answer, counted as a call.
5. tau in {-1, 0, 0.125, ..., 0.75}, chosen on dev as the highest dev accuracy with dev call rate <= 40%, ties to the smaller tau; tau = -1 if none qualifies.
The GPU stage records every candidate query for every item (4 sides, or 2 or 4 attribute queries), so the gate is replayed on CPU.

## 7. Tuning on dev (nothing else is tuned)
Sign swaps, B6 swaps, s*, tau, B0 classes; committed in `ic022b/results/dev_choices.json` before any test number.

## 8. Metrics and power calculation
- Accuracy (%) on the 545 test items; UGA call rate C (%); M = accuracy(UGA) - accuracy(arm*), arm* the best binding arm on test (ties to the earlier arm in the list of section 6).
- Paired item bootstrap over the 545 test items, 10,000 draws, `numpy.random.default_rng(0)`, percentile 95% interval [lo, hi] of accuracy(UGA) - accuracy(arm*) (as IC022).

**Power calculation** (inputs fixed before any IC022b number; computed by `ic022b/power.py`):
- n = 545 test items; two-sided alpha = 0.05 (z = 1.960); target power 0.80 (z = 0.842).
- Minimum meaningful gain delta = 5.0 points over arm*. This is the meaningful gain fixed before IC022 was run; it is not derived from IC022's measured gain.
- Planning discordance p_d = 0.12: the share of test items on which exactly one of UGA and arm* is correct. It is a stated planning value; the sensitivity of the bar to it is reported below.
- With b and c the shares where only UGA or only arm* is correct, Delta = b - c and Var(M) = (p_d - Delta^2) / n. Planning standard error at Delta = delta: SE = 100 * sqrt((0.12 - 0.05^2) / 545) = 1.468 points.
- GO requires lo > L0. Choosing L0 so that P(GO | true gain = delta) = 0.80 at the planning SE: lo > L0 holds when M > L0 + 1.960 SE, so L0 = delta - (1.960 + 0.842) SE = 5.0 - 2.802 x 1.468 = 0.886, fixed as **L0 = +0.89 points**. The bar is never below 0 (if a different delta or p_d gave L0 < 0, the bar would be 0).
- KILL (apart from C > 40%) requires hi < delta: the interval excludes the meaningful gain.
- Operating characteristics (Monte Carlo, 20,000 simulated test sets of 545 paired outcomes with interval M +/- 1.96 SE-hat; a 300-set check with the 10,000-draw percentile bootstrap agreed within simulation error), P(GO) / P(KILL) / P(INCONCLUSIVE noise), C <= 40% assumed:

| true gain (pts) | p_d 0.06 | p_d 0.09 | p_d 0.12 (plan) | p_d 0.15 | p_d 0.18 |
|---|---|---|---|---|---|
| 0 | 0.003 / 0.995 / 0.002 | 0.003 / 0.973 / 0.024 | 0.005 / 0.919 / 0.076 | 0.005 / 0.854 / 0.141 | 0.007 / 0.785 / 0.208 |
| +2 | 0.178 / 0.777 / 0.046 | 0.129 / 0.653 / 0.217 | 0.112 / 0.524 / 0.364 | 0.097 / 0.434 / 0.468 | 0.089 / 0.383 / 0.528 |
| +3 | 0.535 / 0.421 / 0.044 | 0.371 / 0.361 / 0.267 | 0.301 / 0.273 / 0.426 | 0.248 / 0.224 / 0.527 | 0.211 / 0.202 / 0.586 |
| +4 | 0.882 / 0.108 / 0.010 | 0.692 / 0.133 / 0.176 | 0.569 / 0.102 / 0.329 | 0.474 / 0.090 / 0.436 | 0.402 / 0.082 / 0.516 |
| +5 | 0.993 / 0.007 / 0.000 | 0.914 / 0.030 / 0.056 | 0.810 / 0.029 / 0.161 | 0.707 / 0.026 / 0.267 | 0.623 / 0.026 / 0.351 |
| +6 | 1.000 / 0.000 / 0.000 | 0.989 / 0.004 / 0.007 | 0.945 / 0.005 / 0.049 | 0.882 / 0.005 / 0.112 | 0.814 / 0.006 / 0.180 |

- Reading: a true gain of 0 gives GO with probability <= 0.7% at every p_d shown; a true gain of +5 gives GO with probability 0.81 at the planning p_d (0.62-0.99 across the range); KILL at a true +5 is <= 3%. L0 for other planning values: p_d 0.06 -> 2.12, 0.09 -> 1.45, 0.15 -> 0.39, 0.18 -> -0.06 (bar 0); for delta 4.0 -> -0.13 (bar 0), delta 3.0 -> -1.14 (bar 0).
- Why this form: IC022 required the point estimate M >= delta, which gives about 50% power at a true gain equal to delta whatever n is. Here the bar sits on the interval's lower end and is placed so that the meaningful gain is detected with the stated power, while the interval keeps the false-GO rate at a true gain of 0 below 2.5%.

## 9. Validity checks (a failure means INVALID / INCONCLUSIVE, not KILL)
- G0 SymPL gate (label-free, before the full run): in the smoke run, B2a is parseable on at least 10 of the first 20 dev ids of `multi_object_facing` (split order). The full-run command refuses to start unless the smoke `run_meta.json` records G0 as passed; the merge refuses a smoke output without a passed G0. If G0 fails, no full run is made, and the outcome is INCONCLUSIVE (invalid).
- V1 Data: parquet, split, prompts and mapping SHA-256 as fixed (`ic022b/INPUTS.sha256`); 685 items, 140 dev, 545 test; at most 7 of 685 images missing from zip and URL.
- V2 Blindness: the GPU script reads the parquet with the answer column projected out (unit test runs it with the column removed); the cache SHA-256 is committed before any accuracy.
- V3 Completeness: every arm predicts all 545 test items.
- V4 Expert coverage: at least 60% of test items expert-ok.
- V5 Mechanism present: at least 10% of expert-ok test items have m < 1.
- V6 Determinism: B1 re-queried on the first 10 dev ids at the end of the run, at least 9 of 10 identical.
- V7 SymPL reproduced: B2a parseable on at least 50% of the test items of the mapped category (`multi_object_facing`, 140 items).
- V8 Compute: smoke plus full run within 4 T4-hours of free GPU time, at most 3 sessions over fixed shards; else BLOCKED-ON compute (INCONCLUSIVE), no paid compute.

## 10. Decision rules (applied as written)
- **INCONCLUSIVE (invalid)**: any check of section 9 fails.
- **KILL**: all checks pass and C > 40.0%.
- **GO**: all checks pass, C <= 40.0%, and lo > +0.89 points.
- **KILL**: all checks pass, C <= 40.0%, lo <= +0.89 and hi < +5.0 points.
- **INCONCLUSIVE (noise)**: all checks pass, C <= 40.0%, lo <= +0.89 and hi >= +5.0.
A KILL is final for this method version. Nothing is changed after test is scored.

## 11. Reported, not decisive
As IC022 section 11 (every arm per category with call and VLM-use rates, UGA minus each arm with intervals, tau and s* dev curves, margin histogram, gated items before and after the query, flip-twin consistency where a twin exists (521 of 545 test items), GPU time per stage), plus: test accuracy without the 13 test items whose image also appears in IC022; B2a/B2b restricted to the facing category; the share of items with a correct answer among the hypotheses (oracle headroom).

## 12. Budget, artefacts and order of work
- GPU: one free 16 GB T4 (Kaggle), `ic022b/gpu_perception_b.py` (reuses the IC022 environment and expert wrappers of `scripts/gpu_perception.py` unchanged; commands in `ic022b/RUN.md`). Estimate from IC022's per-stage timings: about 0.2 T4-h smoke (setup, 24 items, 20 SymPL runs) and about 1.4-1.7 T4-h full run (setup 0.12 h, 685 items about 0.95 h, SymPL on 140 test facing items about 0.3-0.6 h, whose per-item time with the category supplied is not yet measured); total about 1.6-1.9 T4-h, target 1.6, cap 4. The smoke run writes the projection; a projection above 4 T4-h stops the study (BLOCKED-ON compute).
- Order: (1) commit `split.csv`, `prompts.json`, `sympl_mapping.json` and `INPUTS.sha256` (done in this draft); (2) settle section 14 and freeze this file; (3) smoke run, check G0 and the projection, commit the smoke run notes; (4) full run, merge, commit `ic022b/cache/` with its SHA-256 before any accuracy; (5) write and test the CPU scoring for the four categories (rules, hypotheses, UGA and the decision rule are already in `ic022b/rules.py`, `ic022b/decision.py`, with tests), tune on dev, commit `dev_choices.json`; (6) score test once, apply section 10, commit results.
- A deviation needed to run the study is recorded as a dated entry in `ic022b/PREREG_ADDENDA.md` before the step it affects.

## 13. Changes from IC022 and why
| item | IC022 | IC022b | reason |
|---|---|---|---|
| items | 3 orientation categories, 525 | 4 multi-object orientation categories, 685 (15 group-wording items excluded) | IC022 items are used; these are the unused facing-dependent items |
| SymPL category | SymPL's VLM detector | supplied from `sympl_mapping.json` | the detector rejected the 3DSRBench wording (IC022 A4) |
| SymPL gate | none before the run | G0 on the smoke run | catches an integration failure before the full run |
| V7 denominator | all test items | test items of the mapped category | released SymPL has no category for 3 of the 4 question types |
| rules | 3 rules | 4 rules (section 4) | new question types |
| K | 8 | 8 (facing, viewpoint_towards_object); 16 (parallel, same_direction) | two oriented objects; no positions to jitter |
| UGA query | side to camera / 2 attributes | side to the other object / 2 or 4 attributes | new question types |
| B5a routing | viewpoint to B1 | parallel and same_direction to B1 | orientation-only comparisons are the visual-evidence queries here |
| GO rule | M >= +5.0 and lo > 0 | lo > +0.89 (from the power calculation) | the point-estimate bar gives about 50% power at the meaningful gain |
| KILL rule | M < +5.0 | hi < +5.0 (or C > 40%) | KILL only when the data exclude the meaningful gain |
| split | 125 / 400 | 140 / 545 (35 per category dev) | more test items for power |
| V1 images | <= 5 of 525 missing | <= 7 of 685 | same share |
| smoke | 12 dev items | 6 dev items per category + 20 SymPL gate items | every category timed; G0 |
Unchanged: perception stack, pins, patches, frame, crops, depth scales, tau grid and its 40% dev cap, s* grid, B1/B6 prompt text, C cap 40%, bootstrap, V2-V6, V8, order of work.

## 14. Open choices to settle before the freeze
1. delta (meaningful gain) = 5.0 points and planning p_d = 0.12 fix L0 = +0.89. A smaller delta (published margins of the strongest pipelines over the strongest prior pipeline on 3DSRBench are about +1 to +4 points) or a larger p_d lowers the bar (section 8 table); the choice must not use IC022's measured gain.
2. SymPL coverage: released SymPL answers only `multi_object_facing` among the four types. Options: (a) as drafted, B2a/B2b binding over all test items with SymPL unsupported elsewhere, G0 and V7 on facing only; (b) make B2a/B2b binding only within the facing category (arm* computed per category); (c) add facing-only reporting and drop B2 from the binding set elsewhere.
3. same_direction threshold: 90 degrees (drafted) versus 45 degrees.
4. K = 16 for parallel and same_direction (all 4 x 4 orientation pairs) versus 8 (a fixed half of the pairs).
5. B5a routing of the new types (drafted: parallel and same_direction to B1).
6. The 21 items sharing an image with IC022 items: keep (drafted, sensitivity reported) or exclude before the freeze.
7. The 15 group-wording items: exclude (drafted) or include with the two highest-scoring boxes of the plural noun as X and Y.
8. G0 size and bar: 20 dev facing items, at least 10 parseable (drafted).
