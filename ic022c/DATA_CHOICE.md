# IC022c data choice (draft, 2026-12-01 IST)

Requirement: orientation / viewpoint relation questions comparable to the 3DSRBench categories of IC022
(orientation_viewpoint, orientation_in_front_of, orientation_on_the_left) and IC022b (multi_object_facing,
viewpoint_towards_object, parallel, same_direction), with no item and no image shared with IC022 or IC022b, a
public license, and under 1 GB of GPU-side download. Only small metadata was read here; no image was downloaded.
Counts below come from the metadata (question text, category, image path; answers not read), except where marked
as taken from the dataset card or paper.

## Candidates

| Candidate | Orientation-relation content | Items usable | Images / overlap with IC022 and IC022b | License | Download |
|---|---|---|---|---|---|
| 3DSRBench real, unused items | none left: every base item of the 7 orientation categories is in IC022 or IC022b (4 parallel and 11 same_direction left over are the excluded group wordings) | 0 | MS-COCO, same pool | CC-BY-4.0 | - |
| **3DSRBench synthetic** (`wufeim/3DSRBench_synthetic`, revision `d5f83671`) | the same templates and 6 of the 7 categories: facing 76, parallel 62, same_direction 76, on_the_left 60, in_front_of 54, viewpoint 50 (no viewpoint_towards_object); each question asked on a "common" and an "uncommon" render of one HSSD scene | 378 (all parse with the IC022 / IC022b name parsers); 124 HSSD scenes, up to 8 items per scene | HSSD renders; no COCO image; no qid shared with the real split (24 generic question texts recur with other objects/images) | dataset card states none; parent 3DSRBench card CC-BY-4.0; HSSD assets CC BY-NC 4.0, research use | `3dsrbench_synthetic_vlmevalkit.tsv` 331 MB with base64 images (header checked); `images.zip` 3.17 GB not needed |
| **ViewSpatial-Bench** (`lidingm/ViewSpatial-Bench`, revision `95d9ea3a`), task "Person perspective - Relative Direction" | "From the perspective of X, where is Y?" with egocentric 8-way answers (front, front-left, left, back-left, back, back-right, right, front-right), 4 options per item; labels manually annotated (paper supplement) | 842 rows; minus 171 "Which hand ..." items (not a direction relation), 22 plural targets, 8 items whose image is in 3DSRBench real: 641 left; a label-free name parser on the free-form wordings is expected to keep about 620 | MS-COCO val2017, one image per item; 8 images shared with 3DSRBench real (excluded); none of the other 834 is in 3DSRBench | Apache-2.0 (card); COCO image terms apply | per-image COCO URLs (about 0.1 GB) or `val2017.zip` 563 MB |
| ViewSpatial-Bench, "Object View Orientation" tasks (camera and person, 996 + 996) | facing direction of a person/animal | - | COCO val2017 | Apache-2.0 | - |
| Spatial457 (`RyanWW/Spatial457`) | L4_pose / L5_6d_spatial: synthetic SuperCLEVR vehicles, open-answer questions (shape/colour of the object parallel to X, etc.) | not comparable (open answers, CLEVR-style programs) | synthetic | not stated on the card as retrieved | 3.54 GB (all subsets) |
| CV-Bench 3D (`nyu-visionx/CV-Bench`) | depth order and relative distance only (600 + 600) | 0 | Omni3D | Apache-2.0 card, source-image terms apply | - |
| SpatialRGPT-Bench (`a8cheng/SpatialRGPT-Bench`) | 1,406 region-prompted QAs; relations left/right, above/below, behind/front and metric direction in clock notation from the camera; no object-orientation relation | 0 | Omni3D | no dataset license on the card; code Apache-2.0 | 2.91 GB |
| Omni3D-Bench (`dmarsili/Omni3D-Bench`) | 500 free-form questions, a few dozen with an egocentric 8-way compass answer | a small subset of 500, too few | Omni3D | CC BY-NC | - |

The two ViewSpatial "Object View Orientation" tasks are excluded on validity grounds: their gold facing angles
were produced by Orient-Anything-Large (with manual checks of extreme angles), the same orientation expert that all
rule-based arms and UGA use, so gold and expert would share errors.

## Choice

**Pool of two fresh sources, one test set:** the 378 orientation items of 3DSRBench synthetic plus the eligible
ViewSpatial-Bench "Person perspective - Relative Direction" items (about 620). Expected pool about 1,000 items.

- No single candidate reaches about 80% power for a true +3 at the discordance observed in IC022b (0.057) and
  above (`ic022c/power_c.py`, draft section 8): synthetic alone 0.69 at p_d 0.06 without clustering and 0.52 with
  within-scene correlation 0.5; ViewSpatial alone 0.79 at 0.06, 0.71 at 0.09, 0.59 at 0.12. The pool gives
  0.80 / 0.78-0.80 / 0.72-0.78 at p_d 0.06 / 0.09 / 0.12.
- 3DSRBench synthetic is the closest match: same templates, same rules, same code path, no category mapping; its
  images are renders, so it is a domain shift as well as fresh data.
- ViewSpatial Person-Relative-Direction is the same question type as orientation_on_the_left / in_front_of
  (position of Y in X's egocentric frame), on fresh COCO val2017 images with manual labels; it needs one new rule
  (8-way sector) and a name parser.
- Both fit the download limit (0.33 GB + about 0.1-0.56 GB, GPU side only).

If exactly one source is required, ViewSpatial Person-Relative-Direction is the better single choice on power
(about 620 items), with 80% power only for p_d up to about 0.06-0.07.

## Metadata read (not committed; they contain answers)

- `3dsrbench_synthetic` `data/test-00000-of-00001.parquet` (96 KB), SHA-256
  `1a388e6146f631616d8c49d8f6713e51a27c61020e151b53b15d6a71d973e243`, read with the answer column projected out.
- `ViewSpatial-Bench.json` (3.0 MB), SHA-256 `c0c5eb689864496bf8ef350969d9ba9e97e0663c5c3c84005d52a06601a01e8c`;
  only `question_type`, `image_path`, `question` and the option count of `choices` were inspected.

## Final counts (label-free build, `ic022c/make_split.py`, before the freeze)

- S: 378 items, none excluded; 124 HSSD house clusters (62 of 2, 60 of 4, 1 of 6, 1 of 8).
- V: 842 rows of the task; excluded 173 not_direction ("Which hand / foot"), 24 plural_target, 3 counterfactual ("should"), 1 unparsed, 7 whose image is also in 3DSRBench real (the eighth shared image belongs to an item already excluded): 634 items, all images present in `val2017.zip`.
- Pooled test set: 1,012 items in 758 clusters. Power at the actual cluster sizes: `ic022c/PREREG.md` section 8.
