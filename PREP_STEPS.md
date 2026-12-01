# Run plan and environment pins

## Fixed inputs (committed before the freeze)
- `data/split.csv`: 525 base orientation items of 3DSRBench, dev 125 / test 400. SHA-256 `5bb39c574b93474c614e42161e6f44c2dd3236d28ead627c3dcbbb5394a54ac5`.
- `prompts.json`: every VLM prompt used by B1, B6 and UGA. SHA-256 `0934d437f561a85851b4c5c506e075579f7e7b824e214aa0ce3fe5c9179c6fd6`.
- `data/SOURCES.md`: dataset revision and file hashes (below).

## Data (downloaded by the GPU stage, never committed)
- `ccvl/3DSRBench` revision `5c90e422b68d0484d50a3ff06b3096ea7d288026`:
  - `3dsrbench_v1-00000-of-00001.parquet`, 134,906 B, SHA-256 `e304521774dacfa9ed61a07af859f9997cff9265409c9a8d03da5f89bb0a217c` (questions, options, answers; no images). The CPU analysis needs only this file.
  - `coco_images.zip`, 303,448,788 B (MS-COCO images used by the benchmark). Needed only by the GPU stage.
- Licences: 3DSRBench card states CC BY 4.0; images are MS-COCO images under their own terms. Nothing from the dataset is redistributed here.

## Models and code (GPU stage only, pulled at run time, never committed)
| Component | Source | Pin | Licence | Approx. size |
|---|---|---|---|---|
| SymPL (released pipeline) | github.com/AIRLABkhu/SymPL | `384c75d0219dfaaf33280e01ebe5f0d2e19eeed3` | Apache-2.0 | code |
| Grounding DINO Swin-T | github.com/IDEA-Research/GroundingDINO | `856dde20aee659246248e20734ef9ba5214f5e44`, `groundingdino_swint_ogc.pth` | Apache-2.0 | ~0.7 GB |
| Depth Pro | github.com/apple/ml-depth-pro, `depth_pro.pt` | latest at run time; record SHA-256 | Apple sample-code licence; weights for research use | ~1.9 GB |
| Orient-Anything | github.com/SpatialVision/Orient-Anything | `759282c26e924988c952d6d33212c48349dc9aff`, checkpoint via SymPL's download script | CC BY 4.0 | ~1-2 GB |
| SAM ViT-H (loaded by SymPL) | facebookresearch/segment-anything | `sam_vit_h_4b8939.pth` | Apache-2.0 | ~2.4 GB |
| Qwen2.5-VL-3B-Instruct | Hugging Face | `66285546d2b821cf421d4f5eb2576359d3770cd3` | Qwen research licence (non-commercial research) | ~7.5 GB |

## Environment
- GPU stage: a free 16 GB T4 (Kaggle first; Colab or Modal free tier as fallback). Isolated Python 3.10 environment created with `uv` (the released SymPL targets Python 3.10, PyTorch 2.4.1), with `torch==2.4.1`, `torchvision==0.19.1` (CUDA 12.1 wheels), `transformers==4.51.3`, `accelerate==1.6.0`, `qwen-vl-utils==0.0.10`, `numpy==1.26.4`, plus SymPL's `setup/requirements.txt` except pytorch3d and detectron2. pytorch3d is replaced by a pure-torch `look_at_view_transform` with identical math. The exact `pip freeze` is written to the run metadata. The system Python and its packages are not used.
- CPU stage: Python 3.10+ with numpy, pandas, pyarrow; pinned in `requirements-lock.txt`. No GPU.

## Order of work (branch `cpu-agent`; `main` is not changed after the freeze commit and its hash record)
1. Check the parquet SHA-256 and `data/split.csv` against the values above; confirm 525 / 125 / 400 and the per-category counts.
2. Write `scripts/gpu_perception.py` (self-contained; downloads, environment checks, perception for all 525 items, writes `perception.jsonl`, `run_meta.json`, `SHA256SUMS.txt`) from `PREREG.md` sections 3, 5 and 6. It must not read the `answer` column; a unit test runs its item loader on a copy of the parquet with that column removed.
3. Write the CPU analysis (`ic022/` package and `scripts/analyze.py`): rule, sign calibration, hypotheses, vote, margin, gate replay, query choice, B0-B6 arms, bootstrap, validity checks, decision. Unit tests on synthetic caches cover every branch of section 6 and the decision rules of section 10.
4. Smoke the GPU script on 12 dev items on the free GPU (environment loads, one record per item, timing per stage). Record the projected total; if it exceeds 4 T4-hours, split into at most 3 fixed shards.
5. Run the GPU stage on all 525 items. Copy the outputs into `cache/` (small JSONL; no images or weights) and commit the cache SHA-256 before any accuracy is computed.
6. Tune on dev only (sign swaps, s*, tau, majority classes). Commit `results/dev_choices.json`.
7. Score test once. Apply `PREREG.md` section 10 exactly. Commit `RESULTS.md` and `results/results.json`. A validity failure is INCONCLUSIVE, not KILL. Stop.

## Rules
- `PREREG.md` is frozen before any result; deviations only as dated entries in `PREREG_ADDENDA.md` before the affected step.
- Kill rules applied as written; a KILL is reported plainly.
- Free compute only. No dataset files, images or model weights are committed.
