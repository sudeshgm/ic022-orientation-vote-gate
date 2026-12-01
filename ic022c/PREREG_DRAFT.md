# IC022c. Training-free orientation-hypothesis vote on fresh orientation-relation questions: pre-registration (DRAFT, not frozen)

Status: DRAFT, 2026-12-01 IST. Not frozen; no IC022c perception has been run and no IC022c number exists. Open choices are listed in section 14. At the freeze this file is copied to `ic022c/PREREG.md` with the input SHA-256s pinned, and the freeze commit and file SHA-256 are recorded in `ic022c/PREREG.githash` (as IC022b).

IC022 (repository root) and IC022b (`ic022b/`) and their frozen pre-registrations, addenda and results are not changed by this study. Data choice and candidate comparison: `ic022c/DATA_CHOICE.md`. Power calculation: `ic022c/power_c.py`.

Context: IC022 (3DSRBench orientation, n = 400) ended INCONCLUSIVE (invalid, V7) with M = +3.25 against arm* B4; IC022b (3DSRBench multi-object orientation, n = 545) ended INCONCLUSIVE (noise) with M = +3.12 (95% interval [+1.28, +5.14]) against arm* B3, with dev-chosen tau = -1 (no VLM query issued, C = 0). Both point estimates are near +3 and below the meaningful gain of +5 used there. IC022c asks whether a gain of about +3 from the vote itself holds on fresh data.

## 1. Question and claim under test
Claim: the training-free vote (apply one geometric rule to K joint hypotheses of facing direction and position from the same perception, answer with the majority) is more accurate than the best binding arm built on the same perception, by at least +3 points, on orientation-relation questions that share no item and no image with IC022 or IC022b. The vote-margin-gated VLM query of IC022/IC022b stays in the code; under the default of section 7 it is off (tau = -1, the setting dev chose in IC022b), so the claim tested is the vote. UGA below denotes this decision layer with the fixed choices of section 7.

## 2. Data and split
Two fresh public sources pooled into one test set (choice and alternatives: `ic022c/DATA_CHOICE.md`).
- **S: 3DSRBench synthetic** (`wufeim/3DSRBench_synthetic`, revision `d5f836714c0040dc6ff69b30ae7a9ab6008e632f`; questions and images from `3dsrbench_synthetic_vlmevalkit.tsv`, 331 MB, images embedded). Base items (qid of 8 characters, no circular or `-flip` suffix) of six categories: `multi_object_facing` 76, `multi_object_parallel` 62, `multi_object_same_direction` 76, `orientation_on_the_left` 60, `orientation_in_front_of` 54, `orientation_viewpoint` 50; 378 items, every question parses with the IC022 / IC022b name parsers. Each question is asked on a "common" and an "uncommon" render (189 each); 124 HSSD scenes, at most 8 items per scene. No image is from MS-COCO; no qid is shared with 3DSRBench real.
- **V: ViewSpatial-Bench** (`lidingm/ViewSpatial-Bench`, revision `95d9ea3a94da7190bd19d2539ff661f93dba21dd`, `ViewSpatial-Bench.json`), task "Person perspective - Relative Direction": 842 items on MS-COCO val2017 images, one item per image, 4 options each from {front, front-left, left, back-left, back, back-right, right, front-right}; manual labels (paper supplement). Label-free exclusions from the question text and image path only: 171 "Which hand ..." items (not a direction relation), 22 plural targets ("where are ..."), 8 items whose image is also in 3DSRBench real, and items whose reference X and target Y cannot be parsed by the fixed parser of section 3 (expected about 20). Expected 620 items (the exact count is fixed by `ic022c/make_split.py` before the freeze). Category name: `person_relative_direction`.
- Not used: ViewSpatial "Object View Orientation" tasks (gold angles come from Orient-Anything-Large, the orientation expert of every rule-based arm and of UGA, so gold and expert would share errors); all other candidates (DATA_CHOICE.md).
- **Split (default, section 14 D2): no dev split.** Every eligible item is a test item: expected n = 378 + 620 = about 998. Choices that IC022/IC022b tuned on dev are fixed in section 7 from those studies, so no IC022c answer is read before scoring. The list `ic022c/split.csv` (id, source, category, cluster) and its SHA-256 are committed before the freeze; it is built from question text, category and image path only (answers projected out).
- Clusters for the bootstrap: S items of one HSSD scene (scene id = image file name up to the second underscore) form one cluster (124 clusters); each V item is its own cluster.

## 3. Shared perception (identical for every arm)
As IC022b section 3 (detector, Depth Pro, Orient-Anything with logit confidence, Qwen2.5-VL-3B-Instruct revision `66285546d2b821cf421d4f5eb2576359d3770cd3` float16 greedy, `max_new_tokens` 16, SymPL commit `384c75d0219dfaaf33280e01ebe5f0d2e19eeed3`, camera frame and front-vector conversion of IC022 addendum A1, x-z plane), with:
- Names: S uses `ic022b/questions.py` and the IC022 parser unchanged. V uses a new fixed regular-expression parser for X (the person whose perspective is taken) and Y, written and tested on V question text before the freeze; a question it does not parse is excluded in the split, not at scoring.
- V images: fetched from `images.cocodataset.org/val2017/<file>` with `val2017.zip` of the ViewSpatial repository as fallback; S images decoded from the TSV. Each image's SHA-256 is recorded in the cache.
- Expert-ok as IC022/IC022b; for `person_relative_direction`: X and Y detected, four finite orientations of X, intrinsics and finite positions of X and Y.

## 4. Geometric rules
S categories: the IC022 rules (on_the_left, in_front_of, viewpoint) and the IC022b rules (facing, parallel, same_direction at 45 degrees) unchanged. New:
- `person_relative_direction`: c = P_Y - P_X; theta = signed angle in the x-z plane from f_X to c, positive toward left(f_X) = (f_z, 0, -f_x). Sector centres: front 0, front-left +45, left +90, back-left +135, back 180, back-right -135, right -90, front-right -45 degrees. Answer: the offered option whose centre is nearest theta (circular distance), ties to the earlier option.
- Sign: no swap in any category (section 7).

## 5. Hypotheses
As IC022 / IC022b: 4 crops of every oriented object; K = 8 (orientation x target depth 0.92 / 1.08) for on_the_left, in_front_of, facing and `person_relative_direction`; K = 8 for viewpoint (each orientation counted twice, IC022); K = 16 for parallel and same_direction. Single estimate: scale-1.0 unmirrored crop, unscaled positions.

## 6. Arms
Binding: B1, B2a, B2b, B3, B4, B5a, B5b, B6; reported only: B0 (always option A, there is no dev split).
- B1 VLM MCQ (IC022 prompt format; unparseable gives option A).
- B2a / B2b released SymPL with the IC022b category mapping: mapped on S facing (`facing`), on_the_left (`left_right`), in_front_of (`front_behind`), 190 items; no SymPL category exists for viewpoint, parallel, same_direction or the 8-way V question, where B2a = B2b = B1. B2a: unparseable on a mapped item is wrong; B2b: B1 there.
- B3 single estimate; B4 argmax confidence per oriented object.
- B5a query-type router: viewpoint, parallel and same_direction (orientation-only) go to B1; on_the_left, in_front_of, facing and `person_relative_direction` (orientation plus layout) go to B4.
- B5b detection-score router with s* = 0.0 (section 7); with s* = 0 it gives the same answers as B4 (kept for comparability with IC022b).
- B6 three-prompt orientation vote per oriented object (IC022b addendum A1.5), rule applied once.
- UGA: steps of IC022b section 6; tau fixed (section 7). For `person_relative_direction`, if the gate is enabled (D2), the attribute queries of on_the_left (X-right, X-camera) are used. The GPU stage records every candidate query, as before, so the gate is replayed on CPU.

## 7. Fixed choices (nothing is tuned on IC022c data under the default)
- tau = -1 (pure vote; C counts only expert-failure fallbacks to B1). IC022b dev chose -1.
- No sign swap in any category: IC022 (3 categories) and IC022b (facing, viewpoint_towards_object) dev chose no swap everywhere; parallel and same_direction are sign-invariant; `person_relative_direction` uses the on_the_left convention that IC022 validated.
- s* = 0.0 (IC022 and IC022b dev choice); B6 swaps none (both studies).
- These are committed as `ic022c/fixed_choices.json` before the freeze.

## 8. Metrics and power calculation
- Accuracy (%) over all test items; C (%); M = accuracy(UGA) - accuracy(arm*), one arm* over the whole pooled test set (ties to the earlier arm of section 6).
- Cluster bootstrap over the clusters of section 2, 10,000 draws, `numpy.random.default_rng(0)`: percentile 95% interval [lo, hi] of M and SE_hat = SD of the draws (ddof 0).
- delta = 3.0 points (the gain under test, fixed here; not derived from the IC022c data). GO bar on M: 3.0 - 0.842 x SE_hat (the IC022b SE-adaptive form). Reason: a fixed bar M >= 3.0 has about 50% power at a true gain of +3 whatever n is (0.47-0.50 at n = 700 over p_d 0.06-0.18); the adaptive bar gives about 80% where the lower-end condition does not bind.

**Power** (`ic022c/power_c.py`; Monte Carlo, 10,000 sets per cell; interval M +/- 1.96 SE_hat with SE_hat the cluster-level SE; V as 620 singletons, S as 189 two-item clusters with within-cluster outcome correlation rho; C <= 40% assumed). P(GO | true +3) and P(GO | true 0) by assumed discordance p_d:

| design | n | rho | +3: 0.06 | 0.09 | 0.12 | 0.15 | 0.18 | 0: 0.06 | 0.09 | 0.12 | 0.15 | 0.18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled (default) | 998 | 0.0 | 0.80 | 0.80 | 0.78 | 0.70 | 0.61 | 0.001 | 0.010 | 0.025 | 0.024 | 0.025 |
| pooled (default) | 998 | 0.5 | 0.80 | 0.78 | 0.72 | 0.62 | 0.53 | 0.004 | 0.016 | 0.025 | 0.025 | 0.025 |
| V only | 620 | - | 0.79 | 0.71 | 0.59 | 0.49 | 0.42 | 0.011 | 0.024 | 0.026 | 0.025 | 0.027 |
| S only | 378 | 0.0 | 0.69 | 0.51 | 0.39 | 0.33 | 0.28 | 0.025 | 0.025 | 0.026 | 0.027 | 0.026 |
| S only | 378 | 0.5 | 0.52 | 0.36 | 0.29 | 0.24 | 0.20 | 0.024 | 0.025 | 0.025 | 0.026 | 0.026 |

Pooled design, rho = 0.5, P(GO) / P(KILL) / P(INCONCLUSIVE noise):

| true gain | p_d 0.06 | 0.09 | 0.12 | 0.15 | 0.18 |
|---|---|---|---|---|---|
| 0 | 0.004 / 0.941 / 0.055 | 0.016 / 0.826 / 0.158 | 0.025 / 0.703 / 0.272 | 0.025 / 0.610 / 0.365 | 0.025 / 0.543 / 0.432 |
| +1 | 0.066 / 0.659 / 0.276 | 0.130 / 0.489 / 0.381 | 0.131 / 0.381 / 0.487 | 0.113 / 0.322 / 0.565 | 0.100 / 0.279 / 0.621 |
| +2 | 0.364 / 0.236 / 0.400 | 0.437 / 0.168 / 0.395 | 0.389 / 0.137 / 0.474 | 0.326 / 0.112 / 0.563 | 0.274 / 0.107 / 0.620 |
| +3 | 0.797 / 0.034 / 0.168 | 0.784 / 0.026 / 0.190 | 0.719 / 0.024 / 0.257 | 0.619 / 0.025 / 0.357 | 0.532 / 0.027 / 0.442 |
| +4 | 0.976 / 0.001 / 0.023 | 0.963 / 0.002 / 0.035 | 0.927 / 0.003 / 0.070 | 0.861 / 0.004 / 0.136 | 0.782 / 0.004 / 0.214 |

- Expected SE at n = 998 (no clustering): 0.77, 0.94, 1.09, 1.22, 1.34 points at p_d 0.06-0.18; GO bar on M 2.35, 2.20, 2.08, 1.97, 1.87.
- Reading: about 80% power at a true +3 holds for p_d up to about 0.09-0.12 (IC022b observed p_d = 0.057 between UGA and arm*); above that the lower-end condition binds and power falls to 0.53-0.70. P(GO | 0) <= 0.025 in every cell. The adaptive bar also gives P(GO) 0.27-0.44 at a true +2 and up to 0.13 at +1: a GO is evidence of a gain > 0 near +3, not of a gain >= +3.
- At the freeze the table is recomputed with the actual cluster sizes of `ic022c/split.csv` and 20,000 sets.

## 9. Validity checks (a failure means INCONCLUSIVE (invalid), not KILL)
- G0 gate on a label-free smoke run (first 20 S facing / on_the_left / in_front_of items by split order for SymPL; first 20 V items for perception): SymPL parseable on >= 10 of the 20; V expert-ok on >= 14 of 20; one dated label-free fix and one re-smoke allowed (as IC022b).
- V1 Data: metadata files, TSV and split SHA-256 as pinned; image SHA-256 recorded; at most 1% of images missing.
- V2 Blindness: answers projected out on the GPU side (unit test with the column removed); cache SHA-256 committed before any accuracy.
- V3 Completeness: every arm predicts every test item.
- V4 Expert coverage: >= 60% expert-ok overall and >= 50% in each source.
- V5 Mechanism: >= 10% of expert-ok items have margin m < 1.
- V6 Determinism: B1 re-queried on the first 10 test ids, >= 9 identical (label-free).
- V7 SymPL reproduced: B2a parseable on >= 50% of the 190 mapped items.
- V8 Compute: smoke plus full run within 4 T4-hours, at most 3 sessions; else BLOCKED-ON compute (INCONCLUSIVE).

## 10. Decision rules (applied as written)
- **INCONCLUSIVE (invalid)**: any check of section 9 fails.
- **GO**: all checks pass, C <= 40.0%, lo > 0 and M >= 3.0 - 0.842 x SE_hat.
- **KILL**: all checks pass, GO not met, and (C > 40.0% or hi < +3.0).
- **INCONCLUSIVE (noise)**: all checks pass, C <= 40.0%, GO not met and hi >= +3.0.

## 11. Reported, not decisive
Per source (S, V) and per category: every arm's accuracy, call and VLM-use rates; M, interval, SE_hat and the section 10 outcome recomputed on S alone, on V alone, on the IC022b categories alone and on S common / uncommon renders separately; same_direction at 90 degrees; UGA versus B2a / B2b on the 190 SymPL-mapped items; UGA minus each arm; margin histogram; oracle headroom; observed discordance; GPU time per stage; if D2 option B is chosen, the gated items before and after the query.

## 12. Budget, artefacts and order of work
- GPU: one free T4. Estimate from IC022b timings (about 4.8 s per item without SymPL, 10.5 s per SymPL run): about 1.3 T4-h for 998 items, 0.55 T4-h SymPL on 190 items, 0.1 T4-h setup, 0.2 T4-h smoke: about 2.2 T4-h (renders are 1920 x 1080, so up to about 2.8); cap 4. GPU-side download about 0.33 GB (TSV) + about 0.1 GB (COCO images).
- Order: (1) build and commit `split.csv`, prompts, mapping, `fixed_choices.json`, `INPUTS.sha256`, parser and tests; (2) freeze; (3) smoke and G0; (4) full run, merge, commit the cache with its SHA-256 before any accuracy; (5) score the test set once (no dev step under the default), apply section 10, commit results.

## 13. Pipeline changes needed (not written yet)
1. `ic022c/make_split.py`: label-free loaders for the S TSV / parquet and the V JSON (answers projected out), exclusions of section 2, clusters, `split.csv` with SHA-256; overlap check of every image against IC022 / IC022b images (S: none by construction; V: COCO file names).
2. `ic022c/questions.py`: categories of both sources; V name parser and its tests on all V wordings; option parsing of V's "A. front" choice strings.
3. `ic022c/constants.py`: the new category (options, K = 8, ORIENTED = X, POSITIONED = X and Y, NEEDS_DEPTH), delta = 3.0, PD table, V1 missing-image limit, V4 per-source limit, G0 parts.
4. `ic022c/rules.py`: the 8-way sector rule with nearest offered option; reuse of IC022 rules for the three IC022 categories inside the IC022b rule layer (one `rule()` dispatch).
5. `ic022c/prompts.json`: B1 MCQ for V's 4-option wording; B6 prompts unchanged; UGA attribute queries for V's X.
6. SymPL mapping: IC022b mapping reused for S; V unmapped (no 8-way category).
7. GPU script `ic022c/gpu_perception_c.py`: image sources (TSV base64 decode; COCO URL with zip fallback), smoke with the two G0 parts, image SHA-256 in the record; otherwise the IC022b record schema.
8. Scoring: IC022b `analysis_b.py` structure without the dev step (`fixed_choices.json` replaces `dev_choices.json`, committed before the freeze); cluster bootstrap; delta 3.0 in `decide()`; per-source sensitivities; `analyze_c.py` with merge / validate / commit-cache / score-test / commit-results.
9. `ic022c/power_c.py` (this draft) extended to the real cluster sizes; tests for all of the above with synthetic caches, as IC022b.

## 14. Open choices for the freeze
- D1 GO bar: adaptive (default above) or the fixed bar M >= +3.0 with lo > 0 (about 50% power at a true +3; 80% only at a true gain of about +3.65 / +3.8 / +3.9 for p_d 0.06 / 0.09 / 0.12).
- D2 Dev split: none, choices fixed from IC022/IC022b (default), or a 15% stratified dev split (about 150 items) to tune tau, swaps and s* as in IC022b, which lowers test n to about 850 (V 500 + S 348) and P(GO | +3) at rho 0.5 from 0.80 / 0.79 / 0.72 to 0.79 / 0.75 / 0.65 at p_d 0.06 / 0.09 / 0.12 (5,000 sets).
- D3 Sources: pooled S + V (default), V only (n about 620, 80% power only for p_d up to about 0.06-0.07), or S only (n = 378, at most 0.69).
- D4 Clusters: HSSD scene (default, conservative) or common / uncommon pair.
- D5 Arm* scope: one arm* over the pooled set (default, as IC022b) or per source.
