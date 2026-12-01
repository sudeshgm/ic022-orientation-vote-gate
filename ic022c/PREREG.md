# IC022c. Training-free orientation-hypothesis vote on fresh orientation-relation questions: pre-registration

Status: FROZEN, 2026-12-01 21:35 IST. No IC022c perception has been run and no IC022c accuracy exists. The freeze commit and the SHA-256 of this file are recorded in `ic022c/PREREG.githash`. Changes after the freeze go to a dated addendum file; this file is not edited.

IC022 (repository root) and IC022b (`ic022b/`) and their frozen pre-registrations, addenda and results are not changed by this study. Data choice and candidate comparison: `ic022c/DATA_CHOICE.md`. Power calculation: `ic022c/power_c.py` (output `ic022c/power_c_results.json`).

Context: IC022 (3DSRBench orientation, n = 400) ended INCONCLUSIVE (invalid, V7) with M = +3.25 against arm* B4; IC022b (3DSRBench multi-object orientation, n = 545) ended INCONCLUSIVE (noise) with M = +3.12 (95% interval [+1.28, +5.14]) against arm* B3, with dev-chosen tau = -1 (no VLM query issued, C = 0). Both point estimates are near +3 and below the meaningful gain of +5 used there. IC022c asks whether a gain of about +3 from the vote itself holds on fresh data.

## 1. Question and claim under test
Claim: the training-free vote (apply one geometric rule to K joint hypotheses of facing direction and position from the same perception, answer with the majority) is more accurate than the best binding arm built on the same perception, by about +3 points, on orientation-relation questions that share no item and no image with IC022 or IC022b. The vote-margin-gated VLM query of IC022 / IC022b is off (tau = -1, the setting dev chose in IC022b; section 7), so the claim tested is the vote. UGA below denotes this decision layer with the fixed choices of section 7.

## 2. Data and split
Two fresh public sources pooled into one test set (choice and alternatives: `ic022c/DATA_CHOICE.md`). The item list is built by `ic022c/make_split.py` from question text, options, category and image path only; answers are projected out (S) or never read (V).
- **S: 3DSRBench synthetic** (`wufeim/3DSRBench_synthetic`, revision `d5f836714c0040dc6ff69b30ae7a9ab6008e632f`). Metadata `data/test-00000-of-00001.parquet` (SHA-256 `1a388e6146f631616d8c49d8f6713e51a27c61020e151b53b15d6a71d973e243`); images from `3dsrbench_synthetic_vlmevalkit.tsv` (330,827,074 bytes, SHA-256 `162a1e9a5098d6101594ee4039e7d4bee4998bc8ed9e01a290434cd10f448d5b`), base64 inline. Base items (qid of 8 characters, no circular or `-flip` suffix) of six categories: `multi_object_facing` 76, `multi_object_parallel` 62, `multi_object_same_direction` 76, `orientation_in_front_of` 54, `orientation_on_the_left` 60, `orientation_viewpoint` 50: **378 items**, none excluded (every question parses with the IC022 / IC022b name parsers; every option list equals the category's fixed options; facing options equal the two parsed object names). Each question is asked on a "common" and an "uncommon" render (189 each). HSSD renders, no MS-COCO image, no qid shared with 3DSRBench real.
- **V: ViewSpatial-Bench** (`lidingm/ViewSpatial-Bench`, revision `95d9ea3a94da7190bd19d2539ff661f93dba21dd`; `ViewSpatial-Bench.json`, SHA-256 `c0c5eb689864496bf8ef350969d9ba9e97e0663c5c3c84005d52a06601a01e8c`; images from `val2017.zip`, 563,406,002 bytes, SHA-256 `578154ec8dc298c124b571e30f50608a6b23a4cea67d83d37abdca09c17d158a`, entry `val2017/<file>`). Task "Person perspective - Relative Direction": 842 rows on MS-COCO val2017, one image per row, 4 options from {front, front-left, left, back-left, back, back-right, right, front-right}. Label-free exclusions, in order (`ic022c/questions.py`, reasons in `ic022c/exclusions.csv`): 173 `not_direction` ("Which hand / foot ..."), 24 `plural_target` (where are / those two / these two / are in which direction), 3 `counterfactual` ("should"), 1 `unparsed` (no X and Y from the fixed patterns), 0 with options outside the 8 directions, 7 `image_in_3dsrbench_real` (image file also in 3DSRBench real, the IC022 / IC022b pool): **634 items**, all images present in `val2017.zip` (entry list checked). Item id `VS` + the row's 4-digit position in the JSON list. Category name `person_relative_direction`.
- **Test set: n = 1,012** (S 378 + V 634). There is **no dev split**: every eligible item is a test item, and the choices that IC022 / IC022b tuned on dev are fixed in section 7, so no IC022c answer is read before scoring.
- `ic022c/split.csv` (columns index, source, category, cluster, image, viewpoint; order: S by (category, qid), then V by JSON position), SHA-256 `f53b13a8f9dec045c536b570d42b33f41dcb2c2f19a851a231a66e1d04b2f184`; `ic022c/exclusions.csv` SHA-256 `b98181455505afbc1fa3b4d4be8f7bf8ff51637ee14433e8e3f95bdd3722e7cc`. `ic022c/INPUTS.sha256` lists these two, `ic022c/fixed_choices.json` (`95b5983ae2bff23e9dc2bc7a24e1a89ad1d69799f4bb68cc15af86ea81164d2d`), `ic022b/prompts.json` (`e7e6340929c97f1328f21b8ad214288a8800e5b69b020b16fe68c9b71b383219`) and `ic022b/sympl_mapping.json` (`4acbf2fd39e16bb4c0422b29c8e354e0b903c7e998b5d1d9b80199f431d551f4`); the GPU script and the scoring refuse to run on any mismatch.
- Clusters for the bootstrap (section 8): S items of one HSSD house (the first numeric field of the render file name, `<house>_<scene>_<view>.png`) form one cluster: 124 clusters (62 of 2 items, 60 of 4, 1 of 6, 1 of 8), which keeps the common / uncommon pair and items of the same scene together. Each V item is its own cluster (one item per image). 758 clusters in all.
- Gold at scoring only: S, the answer letter of the parquet mapped to the item's option text; V, the JSON answer mapped to one of the item's options (a leading letter A-D with an optional "." or ")" first, else an exact lower-cased option text match). An item whose gold cannot be mapped to exactly one option is dropped from every arm and counted under V1.

## 3. Shared perception (identical for every arm)
As IC022b section 3 (Grounding DINO through released SymPL, Depth Pro, Orient-Anything with logit confidence, Qwen2.5-VL-3B-Instruct revision `66285546d2b821cf421d4f5eb2576359d3770cd3` float16 greedy, `max_new_tokens` 16, SymPL commit `384c75d0219dfaaf33280e01ebe5f0d2e19eeed3`, camera frame and front-vector conversion (x, -y, -z) of IC022 addendum A1, x-z plane; environment, pins and patches of `scripts/gpu_perception.py` unchanged), with:
- Names: S uses `ic022b/questions.py` (facing, parallel, same_direction) and the IC022 patterns (on_the_left, in_front_of, viewpoint) unchanged. V uses the fixed parser of `ic022c/questions.py`: X = the entity whose perspective is taken, Y = the target; leading determiners and trailing "beside / next to / near him / her / it / them" removed.
- Detection: the highest-scoring box of each name (IC022). For `person_relative_direction` only, Y's box is the highest-scoring box for Y's name whose IoU with X's box is < 0.5 (Y is a different entity; this also covers "the other man"); none such means Y is not detected.
- Images: S decoded from the TSV row whose `image_url` equals the item's render file name (a short image field is a reference to the row with that index and is resolved to that row's image); the answer column of the TSV is never read. V read from `val2017.zip`. Each image's SHA-256 is recorded in the cache.
- Expert-ok as IC022 / IC022b: every needed object detected, four finite orientations of every oriented object, and (where positions are needed) intrinsics and finite positions. `person_relative_direction`: X and Y detected, four finite orientations of X, finite positions of X and Y.
- No UGA query bank is recorded (tau = -1 issues no query); B1 and B6 VLM prompts are those of `ic022b/prompts.json` unchanged (B1: question, lettered options, suffix; B6: the three orientation prompts on X's or the oriented object's scale-1.0 crop).

## 4. Geometric rules
S categories: the IC022 rules (in_front_of d . f > 0; on_the_left d . left(f) > 0 with d = P_tgt - P_ref and left(f) = (f_z, 0, -f_x); viewpoint with c = -P_ref: < 45 degrees front, > 135 back, else left if c . left(f) > 0) and the IC022b rules (facing, parallel 45 / 135 degrees, same_direction 45 degrees) unchanged. New:
- `person_relative_direction`: c = P_Y - P_X and f = f_X, both in the x-z plane; theta = atan2(c . left(f), c . f) in degrees (positive toward left(f); atan2(0, 0) = 0). Sector centres: front 0, front-left +45, left +90, back-left +135, back 180, back-right -135, right -90, front-right -45. Answer: the item's offered option whose centre is nearest theta in circular distance, ties to the earlier option.
- Sign: no swap in any category (section 7).

## 5. Hypotheses
As IC022 / IC022b: 4 crops of every oriented object (scale 1.0, 1.2, 0.9, 1.0 mirrored); K = 8 (orientation x target depth 0.92 / 1.08) for on_the_left, in_front_of, facing (both targets jointly) and `person_relative_direction`; K = 8 for viewpoint (each orientation counted twice, IC022); K = 16 for parallel and same_direction. Single estimate: scale-1.0 unmirrored crop, unscaled positions. Margin m = (n1 - n2) / K; winner ties go to the single estimate's answer, then to option order.

## 6. Arms
Binding: B1, B2a, B2b, B3, B4, B5a, B5b, B6 (tie order for arm*); reported only: B0 (always option A; with no dev split there is no majority class to learn).
- B1 VLM MCQ on the full image (unparseable gives option A).
- B2a / B2b released SymPL with the IC022b category mapping (`ic022b/sympl_mapping.json`): mapped on S facing (`facing`, 76), on_the_left (`left_right`, 60) and in_front_of (`front_behind`, 54), 190 items; viewpoint, parallel, same_direction and `person_relative_direction` have no released SymPL category, and there B2a = B2b = B1. On a mapped item B2a is the parsed SymPL answer, or wrong when unparseable; B2b is the parsed answer, or B1 when unparseable.
- B3 single estimate; B4 argmax confidence per oriented object (unscaled positions). Expert failure gives B1 in B3-B6 and UGA.
- B5a query-type router: viewpoint, parallel and same_direction (orientation only) go to B1; on_the_left, in_front_of, facing and `person_relative_direction` go to B4.
- B5b detection-score router with s* = 0.0 (section 7): identical answers to B4 (kept for comparability with IC022b).
- B6 three-prompt orientation vote per oriented object (IC022b addendum A1.5), rule applied once.
- UGA: the K hypotheses through the rule, majority answer (section 5); with tau = -1 no query is issued, and C counts only expert-failure fallbacks to B1.

## 7. Fixed choices (nothing is tuned on IC022c data)
- tau = -1 (pure vote). IC022b dev chose -1.
- No sign swap in any category: IC022 (3 categories) and IC022b (facing, viewpoint_towards_object) dev chose no swap everywhere; parallel and same_direction are sign-invariant; `person_relative_direction` uses the left(f) convention of on_the_left that IC022 validated.
- s* = 0.0 (IC022 and IC022b dev choice); B6 swaps none (both studies).
- Committed as `ic022c/fixed_choices.json` (SHA-256 in section 2).

## 8. Metrics and power calculation
- Accuracy (%) over the n test items; C (%) = UGA's VLM call rate; M = accuracy(UGA) - accuracy(arm*), with one arm* = the binding arm of highest accuracy over the whole pooled test set (ties to the earlier arm of section 6).
- Cluster bootstrap over the 758 clusters of section 2: 10,000 draws with `numpy.random.default_rng(0)`, clusters drawn with replacement, M recomputed on the items of the drawn clusters; percentile 95% interval [lo, hi] and SE_hat = SD of the draws (ddof 0).
- delta = 3.0 points (fixed here, not derived from IC022c data). GO bar on M: 3.0 - 0.842 x SE_hat (the IC022b SE-adaptive form). A fixed bar M >= 3.0 has about 50% power at a true +3 whatever n is.

**Power** (`ic022c/power_c.py`, 20,000 Monte Carlo sets per cell, the actual cluster sizes of `ic022c/split.csv`; paired outcomes +1 / -1 / 0 with P(+1) = (p_d + gain) / 2 and P(-1) = (p_d - gain) / 2; within an S cluster each later item repeats the first item's outcome with probability rho; interval M +/- 1.96 SE_hat with the cluster-level SE; C <= 40% assumed). P(GO | true +3) and P(GO | true 0) by assumed discordance p_d:

| design | n | clusters | rho | +3: 0.06 | 0.09 | 0.12 | 0.15 | 0.18 | 0: 0.06 | 0.09 | 0.12 | 0.15 | 0.18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled (binding) | 1012 | 758 | 0.0 | 0.792 | 0.796 | 0.782 | 0.697 | 0.610 | 0.001 | 0.010 | 0.022 | 0.026 | 0.028 |
| pooled (binding) | 1012 | 758 | 0.5 | 0.787 | 0.768 | 0.673 | 0.565 | 0.488 | 0.006 | 0.020 | 0.025 | 0.028 | 0.027 |
| V only | 634 | 634 | - | 0.791 | 0.716 | 0.597 | 0.502 | 0.428 | 0.013 | 0.024 | 0.024 | 0.026 | 0.027 |
| S only | 378 | 124 | 0.0 | 0.675 | 0.504 | 0.399 | 0.333 | 0.289 | 0.024 | 0.025 | 0.027 | 0.028 | 0.026 |
| S only | 378 | 124 | 0.5 | 0.425 | 0.296 | 0.234 | 0.197 | 0.173 | 0.024 | 0.024 | 0.026 | 0.026 | 0.027 |

Pooled design, rho = 0.5, P(GO) / P(KILL) / P(INCONCLUSIVE noise):

| true gain | p_d 0.06 | 0.09 | 0.12 | 0.15 | 0.18 |
|---|---|---|---|---|---|
| 0 | 0.006 / 0.912 / 0.082 | 0.020 / 0.782 / 0.199 | 0.025 / 0.663 / 0.312 | 0.028 / 0.570 / 0.403 | 0.026 / 0.499 / 0.474 |
| +1 | 0.083 / 0.621 / 0.296 | 0.130 / 0.457 / 0.413 | 0.121 / 0.351 / 0.528 | 0.111 / 0.301 / 0.588 | 0.098 / 0.259 / 0.643 |
| +2 | 0.381 / 0.225 / 0.394 | 0.421 / 0.158 / 0.421 | 0.358 / 0.126 / 0.515 | 0.296 / 0.109 / 0.595 | 0.255 / 0.099 / 0.645 |
| +3 | 0.787 / 0.035 / 0.177 | 0.768 / 0.029 / 0.203 | 0.673 / 0.026 / 0.301 | 0.565 / 0.026 / 0.409 | 0.488 / 0.025 / 0.487 |
| +4 | 0.972 / 0.002 / 0.026 | 0.954 / 0.002 / 0.044 | 0.893 / 0.003 / 0.103 | 0.813 / 0.004 / 0.183 | 0.737 / 0.004 / 0.259 |

- Reading: at the IC022b observed discordance (p_d = 0.057) power at a true +3 is about 0.79 under either correlation; it stays at about 0.77 or more up to p_d 0.09 and falls to 0.49-0.61 at p_d 0.18, where the lower-end condition binds. P(GO | 0) <= 0.028 in every cell. The adaptive bar gives P(GO) 0.26-0.45 at a true +2 and up to 0.14 at +1: a GO is evidence of a gain > 0 near +3, not of a gain >= +3. The observed discordance is reported.

## 9. Validity checks (a failure means INCONCLUSIVE (invalid), not KILL)
- **G0** gate on a label-free smoke run: G0a released SymPL parseable on >= 10 of the first 20 SymPL-mapped S items in split order (the first 20 `multi_object_facing` items); G0b expert-ok on >= 14 of the first 20 V items in split order. The full run starts only if both pass; one dated label-free fix and one re-smoke are allowed (as IC022b), both sessions counted in V8.
- **V1** Data: metadata, TSV, zip and `INPUTS.sha256` SHA-256 as pinned; each image's SHA-256 recorded; at most 1% of the 1,012 images missing (<= 10) and at most 1% of items with an unmappable gold (<= 10).
- **V2** Blindness: answers projected out on the GPU side (unit tests with the column removed and a static check that the script never accesses an answer field); cache SHA-256 committed before any accuracy.
- **V3** Completeness: every arm predicts every scored item.
- **V4** Expert coverage: >= 60% expert-ok overall and >= 50% in each source.
- **V5** Mechanism: >= 10% of expert-ok items have margin m < 1.
- **V6** Determinism: B1 re-queried at the end of the final session on the first 10 test ids in split order, >= 9 identical letters (label-free).
- **V7** SymPL reproduced: B2a parseable on >= 50% of the 190 mapped items.
- **V8** Compute: smoke plus full run within 4 T4-hours, at most 3 shard sessions; else BLOCKED-ON compute (INCONCLUSIVE).

## 10. Decision rules (applied as written, `ic022b/decision.py` `decide(..., delta=3.0)`)
- **INCONCLUSIVE (invalid)**: any check of section 9 fails.
- **KILL**: all checks pass and C > 40.0%.
- **GO**: all checks pass, C <= 40.0%, lo > 0 and M >= 3.0 - 0.842 x SE_hat.
- **KILL**: all checks pass, C <= 40.0%, GO not met and hi < +3.0.
- **INCONCLUSIVE (noise)**: all checks pass, C <= 40.0%, GO not met and hi >= +3.0.

## 11. Reported, not decisive
Per source (S, V) and per category: every arm's accuracy and VLM-use rate; M, interval, SE_hat and the section 10 outcome recomputed on S alone, on V alone, on S common and S uncommon renders separately, and with an item-level (unclustered) bootstrap; same_direction at 90 degrees; UGA versus B2a / B2b on the 190 SymPL-mapped items; UGA minus each arm with intervals; margin histogram; oracle headroom (gold among the K hypothesis answers); observed discordance; GPU time per stage; image sources and missing images.

## 12. Budget, artefacts and order of work
- GPU: one free 16 GB T4. Estimate from IC022b timings (about 4.8 s per item without SymPL, 10.5 s per SymPL run): about 1.35 T4-h for 1,012 items, 0.55 T4-h SymPL on 190 items, 0.1 T4-h setup, 0.2 T4-h smoke: about 2.2 T4-h (S renders are large, so up to about 2.8); cap 4 (V8). GPU-side data download: TSV 0.33 GB + `val2017.zip` 0.56 GB + metadata under 5 MB, about 0.9 GB (model weights as IC022b).
- Order: (1) commit `split.csv`, `exclusions.csv`, `fixed_choices.json`, `INPUTS.sha256`, the parser and `make_split.py`; (2) freeze this file (`ic022c/PREREG.githash`); (3) commit the GPU and CPU pipeline with tests; (4) smoke and G0; (5) full run, merge, commit the cache with its SHA-256 and the label-free checks before any accuracy; (6) score the test set once, apply section 10, commit the results.

## 13. Pipeline (written after the freeze; behaviour fixed by sections 2-11)
1. `ic022c/make_split.py`, `ic022c/questions.py`, `ic022c/constants.py`: as committed before the freeze.
2. `ic022c/rules_c.py`: section 4 rules for all seven categories, section 5 hypotheses, UGA, B2 mapping.
3. `ic022c/gpu_perception_c.py`: blind loaders (S parquet with the answer column projected out; V JSON fields question_type, image_path, question and choices only; TSV read without its answer column), image sources of section 3, Y-box rule, smoke with G0a / G0b, fixed shards (position mod N), V6 re-query, merge.
4. `ic022c/arms_c.py`, `ic022c/validity_c.py`, `ic022c/analysis_c.py`, `ic022c/analyze_c.py` (merge / validate / commit-cache / score-test / commit-results, order enforced, frozen PREREG SHA-256 checked); `ic022c/RUN.md`.
5. Tests with mocked experts and synthetic caches covering the parser, split rebuild, rules, blindness, the GPU record schema and every branch of section 10 end to end.

## 14. Resolved choices of the draft
- D1 GO bar: SE-adaptive (lo > 0 and M >= 3.0 - 0.842 x SE_hat, C <= 40%).
- D2 Dev split: none; choices fixed from IC022 / IC022b (section 7); no UGA query bank recorded (tau = -1).
- D3 Sources: pooled S + V.
- D4 Clusters: HSSD house for S, singletons for V.
- D5 Arm*: one arm* over the pooled set.
