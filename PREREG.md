# Orientation-hypothesis voting with a vote-margin-gated VLM query: pre-registration (FROZEN)

This file becomes `PREREG.md` when it is frozen. The freeze is a commit of `PREREG.md` on `main`, with the full hash of that commit recorded in `PREREG.githash` and the file's SHA-256 recorded next to it, before any accuracy, call-rate, or margin number from this study is computed. No experimental number from this study appears below. There are no open items.

This is the first, cheap kill test. Heavy perception (detector, depth, orientation expert, VLM) runs once on a free GPU and writes a per-item perception cache. Every decision rule, tuning step, arm, and score is then computed on CPU from that cache. The GPU stage never reads the answer column.

## 1. Question and claim under test
Single-image allocentric orientation questions ("If I stand at the X's position facing where it is facing, is the Y on my left or right?", "... in front of me or behind me?", "Which side of the X is facing the camera?") can be answered by a geometric rule over an estimated layout: the reference object's facing direction and the 3D positions of the objects. Pipelines of this kind commit to one estimate of the facing direction. When that estimate is wrong, the rule answers wrongly with full confidence.

Method under test (UGA): draw K = 8 joint hypotheses of the reference object's facing direction and the object positions (orientation-expert test-time augmentation and depth jitter), apply the same rule to every hypothesis, and vote over the rule outcomes. When the vote margin is at or below a threshold set on a development slice, ask an open-weight VLM one crop-level yes/no perceptual question that separates the competing hypotheses, keep the consistent hypotheses, and re-vote.

The claim is only this decision layer (vote over rule outcomes across joint hypotheses, plus the margin-gated binary query) and its measured gain. It is tested against:
- selecting a single best hypothesis by score and routing queries to geometry or to a VLM by query type (BEV3SR-style, arXiv 2611.09816);
- voting over VLM prompt answers to get one facing-direction estimate that then feeds the geometry (Allocentric Perceiver-style, arXiv 2602.05789);
- the released SymPL pipeline (arXiv 2602.19117) and a single-estimate rule.

## 2. Data and split
- Benchmark: 3DSRBench (Hugging Face `ccvl/3DSRBench`, dataset revision `5c90e422b68d0484d50a3ff06b3096ea7d288026`), file `3dsrbench_v1-00000-of-00001.parquet`, SHA-256 `e304521774dacfa9ed61a07af859f9997cff9265409c9a8d03da5f89bb0a217c`. Images: MS-COCO images from `coco_images.zip` in the same revision, falling back to the item's `image_url` when an image is missing from the zip.
- Slice: the three orientation categories, base items only (rows whose `index` does not end in `-flip`): `orientation_in_front_of`, `orientation_on_the_left`, `orientation_viewpoint`, 175 each, 525 items.
- Split (fixed before any perception was run): within each category (categories in sorted order), item ids are sorted, shuffled with Python `random.Random(0)` (one generator shared across the three categories in that order), and the first 42 / 42 / 41 ids (in_front_of / on_the_left / viewpoint) go to **dev**; the rest go to **test**. Result: dev 125 (42 / 42 / 41), test 400 (133 / 133 / 134). The list is `data/split.csv`, SHA-256 `5bb39c574b93474c614e42161e6f44c2dd3236d28ead627c3dcbbb5394a54ac5`.
- Dev is used only for the tuning listed in section 7. Test is scored once.
- Majority-class rates per category on the whole slice (from the public answer column, for reference only): in_front_of 52.6% (behind), on_the_left 54.3% (on the left), viewpoint 25.7% (back).

## 3. Shared perception (identical for every arm)
- Detector: Grounding DINO Swin-T (`groundingdino_swint_ogc.pth`), prompt = the object name parsed from the question, box and text thresholds 0.03, highest-scoring box kept. Detection score of an item = min(score of reference, score of target) (reference only for viewpoint).
- Depth and intrinsics: Depth Pro (`depth_pro.pt`), as wrapped in the released SymPL code.
- Orientation expert: Orient-Anything, as wrapped in the released SymPL code (`get_3angle`, `orientation_to_front_direction`). Its confidence output is stored for every crop.
- VLM: Qwen2.5-VL-3B-Instruct (Hugging Face revision `66285546d2b821cf421d4f5eb2576359d3770cd3`), float16, greedy decoding (`do_sample=False`), `max_new_tokens` 16 for short answers. The same VLM is used by every arm that uses a VLM, including SymPL. Qwen2.5-VL-7B in float16 does not fit one 16 GB T4 next to the experts; the 3B model is the fixed choice for this test.
- Released SymPL: `github.com/AIRLABkhu/SymPL` at commit `384c75d0219dfaaf33280e01ebe5f0d2e19eeed3`, its 7B config with the VLM path set to the 3B model. Only environment patches that do not change any computation are allowed (an unmatched triple-quote line in `detection.py`, the pure-PyTorch deformable-attention path in Grounding DINO, a pure-torch `look_at_view_transform` with identical math in place of pytorch3d). Each patch is listed in the run metadata.
- Camera frame (SymPL convention): x right, y up, z toward the viewer. Object position P = (X, -Y, -Z), where Z is the median depth over the central patch of the box (half-width w/4, half-height h/4) and X, Y follow from the intrinsics. All rules use the x-z plane (y set to 0).
- Seeds: `torch.manual_seed(0)`, `numpy` and Python `random` seeded 0. Decoding is greedy, so VLM answers are deterministic per prompt.

## 4. Geometric rule
With f the reference object's facing direction (x-z plane), P_ref and P_tgt the positions, d = P_tgt - P_ref, left(f) = (f_z, 0, -f_x):
- `orientation_in_front_of`: "in front of" if d · f > 0, else "behind".
- `orientation_on_the_left`: "on the left" if d · left(f) > 0, else "on the right".
- `orientation_viewpoint`: c = -P_ref (direction to the camera). Angle(f, c) < 45° gives "front", > 135° gives "back"; otherwise "left" if c · left(f) > 0, else "right".

Sign calibration (fixed procedure): for each category, a binary swap of the two answers (left/right for viewpoint) is chosen on dev by the accuracy of the single-estimate rule (B3), ties to no swap. That swap is shared by B3, B4, B5a, B5b, and UGA. B6 chooses its own swap on dev the same way from its own dev predictions.

Expert failure: an item is expert-ok if the reference (and, for the two two-object categories, the target) is detected and depth and orientation are produced. On an item that is not expert-ok, every rule-based arm answers with B1's answer.

## 5. Hypotheses (K = 8)
- Orientation hypotheses (4): Orient-Anything on the reference crop at scale 1.0, 1.2, 0.9 of the box around its centre, and at scale 1.0 mirrored horizontally (azimuth mapped to (360 - az) mod 360). Crops are resized so the long side is 512.
- Position hypotheses (2): target depth scaled by 0.92 and by 1.08; reference unscaled.
- K = 4 × 2 = 8 joint hypotheses. For viewpoint (no target), each orientation hypothesis is counted twice (K stays 8).
- The single estimate is the scale-1.0, unmirrored orientation with unscaled positions.

## 6. Arms
Binding arms (the decision uses the best of these on test):
- **B1 VLM MCQ.** Full image, question plus lettered options, "Answer with the option's letter from the given choices directly." Unparseable output gives option A.
- **B2a Released SymPL.** `run_sympl` per item; answer mapped to an option by keyword (left / right / front / behind or back); a failure or unparseable output is wrong.
- **B2b Released SymPL with VLM fallback.** As B2a, but a failure or unparseable output takes B1's answer.
- **B3 Single-estimate rule.** The rule on the single estimate. No VLM except the expert-failure fallback.
- **B4 Argmax-hypothesis rule (BEV3SR-style selection).** Among the 4 orientation hypotheses, the one with the highest orientation-expert confidence (ties to the first in the order of section 5), unscaled positions, rule applied once.
- **B5a BEV3SR-style query-type router.** Viewpoint questions ("which side faces the camera", a visual-evidence query) go to B1; on_the_left and in_front_of (geometric queries) go to B4.
- **B5b Detection-score router.** B4, except items whose detection score is below s* go to B1; s* in {0.0, 0.1, ..., 0.6}, chosen on dev by accuracy, ties to the smaller s*.
- **B6 Allocentric-style prompt-ensemble orientation vote (single estimate).** Three prompts on the scale-1.0 reference crop ask for its facing direction among {toward the camera, away from the camera, toward image left, toward image right} (prompt text fixed in `prompts.json`, SHA-256 `0934d437f561a85851b4c5c506e075579f7e7b824e214aa0ce3fe5c9179c6fd6`, committed before the freeze). The majority answer gives one direction, mapped to f = (0,0,1), (0,0,-1), (-1,0,0), (1,0,0); a three-way split or unparseable answers take the class nearest to the single-estimate expert direction. The rule is then applied once with unscaled positions.

Reported, not binding: **B0** majority class per category (from dev).

**Method UGA.**
1. Apply the rule to all 8 hypotheses. Vote counts n1 >= n2 >= ... over answers; margin m = (n1 - n2) / 8 (n2 = 0 if unanimous).
2. If m > tau, answer with the top answer. If the top is tied (possible only when tau = -1), the single estimate's answer breaks the tie when it is among the tied answers, otherwise the first tied answer in option order.
3. If m <= tau, issue one yes/no query to the VLM on the scale-1.0 reference crop:
   - viewpoint: "Is the {side} side of the {object} facing the camera? Answer yes or no.", with {side} the top-voted side. Yes gives that side; no gives the second-voted side.
   - on_the_left / in_front_of: choose the attribute j that best separates the hypotheses' answers, j = 0 "facing image right" (f_x > 0) or j = 1 "facing the camera" (f_z > 0). Separation score = sum over answers a of |P(answer a | attribute true) - P(answer a | attribute false)|, 0 if either side is empty; ties to j = 0. Ask "Is the {object} facing toward the right side of the image? Answer yes or no." (j = 0) or "Is the {object} facing toward the camera? Answer yes or no." (j = 1). Keep the hypotheses whose attribute matches the answer and re-vote (ties as in step 2). If none match, answer with the single estimate.
   - A reply containing "yes" (lower-cased) is yes; anything else is no.
4. An item that is not expert-ok takes B1's answer and counts as a VLM call.
5. tau in {-1, 0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75}, chosen on dev as the value with the highest dev accuracy among those with dev call rate <= 40%, ties to the smaller tau. If no value meets 40% on dev, tau = -1.

For offline replay, the GPU stage records the yes/no answer to every candidate question for every item (4 side questions for viewpoint, both attribute questions otherwise). Each query is stateless and greedy, so recording answers that the policy does not use does not change any answer. The call rate counts only the queries the policy issues.

## 7. Tuning on dev (and nothing else is tuned)
Sign swaps (section 4), s* for B5b, tau for UGA, and B0's majority classes. These choices and their dev numbers are committed to `results/dev_choices.json` before any test number is computed.

## 8. Metrics
- Primary: accuracy (%) on the 400 test items, a prediction counted correct when it equals the gold option text.
- UGA VLM call rate C (%): the share of the 400 test items on which UGA issues a VLM query (a gated yes/no query or the expert-failure fallback).
- Primary contrast M = accuracy(UGA) - max over binding arms {B1, B2a, B2b, B3, B4, B5a, B5b, B6} of accuracy, in points. arm* is the binding arm attaining that maximum (ties to the earlier arm in this list).
- Noise: paired item bootstrap over the 400 test items, 10,000 draws, `numpy.random.default_rng(0)`; the percentile 95% interval of accuracy(UGA) - accuracy(arm*), with arm* fixed from the full test set.

## 9. Validity checks (a failure means INVALID / INCONCLUSIVE, not KILL)
- V1 Data: parquet SHA-256 and `data/split.csv` SHA-256 match section 2; 525 items, 125 dev, 400 test; at most 5 of the 525 images missing from both the zip and the URL.
- V2 Blindness: the GPU perception script does not read the `answer` column (checked by a unit test that runs it with the column removed); the perception cache SHA-256 is committed before any accuracy is computed.
- V3 Completeness: every arm has a prediction for all 400 test items.
- V4 Expert coverage: at least 60% of test items are expert-ok.
- V5 Mechanism present: among expert-ok test items, at least 10% have a non-unanimous vote (m < 1).
- V6 Determinism: B1 is re-queried on the first 10 dev ids (in `data/split.csv` order) at the end of the GPU run and gives identical answers on at least 9 of 10.
- V7 Released SymPL reproduced: B2a gives a parseable answer on at least 50% of test items.
- V8 Compute: the GPU stage completes within 4 T4-hours of free GPU time in total (it may be split into at most 3 sessions over fixed item shards). If it cannot, the outcome is BLOCKED-ON compute, recorded as INCONCLUSIVE, and no paid compute is used.

## 10. Decision rules (applied as written; thresholds are not recalibrated)
- **INCONCLUSIVE (invalid):** any check in section 9 fails.
- **GO:** all checks pass, M >= +5.0 points, C <= 40.0%, and the lower end of the 95% bootstrap interval of accuracy(UGA) - accuracy(arm*) is > 0.
- **INCONCLUSIVE (noise):** all checks pass, M >= +5.0, C <= 40.0%, but that lower end is <= 0.
- **KILL:** all checks pass and (M < +5.0 or C > 40.0%).

A KILL is final for this method version. No arm, threshold, hypothesis set, or prompt is changed after the test set is scored.

## 11. Reported, not decisive
Accuracy and call rate of every arm on test, per category; UGA minus each arm with bootstrap intervals; dev curves for tau and s*; vote-margin histogram; accuracy of UGA's gated items before and after the query; accuracy on the flip twins of the test items using the same pipeline outputs where a flip twin exists (consistency only); GPU time per stage.

## 12. Fixed artefacts and order of work
1. `data/split.csv` (section 2) and `prompts.json` (all VLM prompt text for B1, B6 and UGA) are committed before the freeze (SHA-256 `5bb39c574b93474c614e42161e6f44c2dd3236d28ead627c3dcbbb5394a54ac5` and `0934d437f561a85851b4c5c506e075579f7e7b824e214aa0ce3fe5c9179c6fd6`).
2. Freeze this file as `PREREG.md` on `main`; record the commit hash in `PREREG.githash`.
3. Write the perception script and the CPU analysis code with unit tests (rule, vote, margin, gate replay, query choice, routers, bootstrap, decision).
4. Run the GPU perception stage once on all 525 items; commit the cache hash.
5. Tune on dev (section 7); commit `results/dev_choices.json`.
6. Score test once; apply section 10; commit `RESULTS.md` and `results/results.json`.

A deviation needed to run the study (for example a broken download link) is recorded as a dated entry in `PREREG_ADDENDA.md` before the step it affects, never to fit a result.

## 13. Out of scope for this test
A 7B or larger VLM, other benchmarks, multi-view inputs, and any trained component. None is started from this test.
