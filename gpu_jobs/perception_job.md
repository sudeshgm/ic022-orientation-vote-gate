# GPU perception job (self-contained spec)

Purpose: run the shared perception of `PREREG.md` sections 3, 5 and 6 once on all 525 items and write a per-item cache. No accuracy is computed here, and the `answer` column is never read.

## Compute
- One free 16 GB NVIDIA T4 (Kaggle notebook with internet on; Colab or Modal free tier as fallback). No paid compute.
- Cap: 4 T4-hours in total, at most 3 sessions over fixed shards (shard k takes items at positions i with i mod n_shards = k in `data/split.csv` order). If the 12-item smoke projects more than the cap, stop and report BLOCKED-ON compute.
- Temporary disk about 20 GB (weights about 13 GB, image zip 0.3 GB, environment). Nothing large is copied back.

## Inputs
- `data/split.csv`, `prompts.json` from this repository (check SHA-256 against `PREP_STEPS.md`).
- `ccvl/3DSRBench` revision `5c90e422b68d0484d50a3ff06b3096ea7d288026`: parquet and `coco_images.zip`. Load the parquet, then drop the `answer` column immediately.
- Code and weights as pinned in `PREP_STEPS.md`.

## Environment (isolated)
1. `pip install uv`; `uv venv -p 3.10 $TMP/venv`; activate it; never import from the system site-packages.
2. Install `torch==2.4.1 torchvision==0.19.1` from the CUDA 12.1 wheel index, then `transformers==4.51.3 accelerate==1.6.0 qwen-vl-utils==0.0.10 numpy==1.26.4` and SymPL's requirements except pytorch3d and detectron2.
3. Clone SymPL at `384c75d`, its vision modules as in `setup/setup_vision_modules.sh` (Grounding DINO at `856dde2`, Depth Pro, Orient-Anything at `759282c`), and download the checkpoints listed there.
4. Allowed patches (log each): drop an unmatched triple-quote line in `sympl/vision_modules/detection.py` if present; use Grounding DINO's pure-PyTorch deformable attention if its CUDA extension does not build; provide `pytorch3d.renderer.look_at_view_transform` as a pure-torch function with identical math. Set the VLM path to `Qwen/Qwen2.5-VL-3B-Instruct` at revision `66285546`, float16, greedy.
5. Before any item: print and record Python, torch, CUDA, transformers, accelerate versions, the GPU name, and `pip freeze`; assert `from transformers import BertModel, Qwen2_5_VLForConditionalGeneration` succeeds. On failure, write `run_meta.json` with the error and stop.

## Per-item record (`perception.jsonl`, one JSON object per item, all 525 items)
- `index`, `category`, `split`, parsed `ref` and `tgt` names, image source used (zip or url), image size.
- Detection: boxes and scores for ref and tgt; `expert_ok` and any error string.
- Depth intrinsics `K`; positions `P_ref`, `P_tgt` (unscaled) and `P_tgt` at depth scale 0.92 and 1.08.
- Orientation: for each of the 4 crops (scale 1.0, 1.2, 0.9, 1.0 mirrored), raw azimuth / polar / rotation, the expert confidence, and the front-direction vector after the mirror mapping.
- B1: raw reply to the multiple-choice prompt and the parsed letter.
- B6: raw replies to the three orientation prompts.
- UGA query bank: viewpoint items, raw replies to the four side questions (front, left, back, right); other items, raw replies to both attribute questions.
- B2: released SymPL raw output for test items (string, or the failure message), and its wall time.
- Timing per stage.

## Outputs
`perception.jsonl`, `run_meta.json` (versions, patches, timing, shard, V6 re-query of B1 on the first 10 dev ids, done in the final session), `SHA256SUMS.txt`. Copy these three files back; commit them under `cache/` on branch `cpu-agent` with their SHA-256 before any accuracy is computed.
