# IC022b GPU perception: run commands

Script: `ic022b/gpu_perception_b.py`. It imports `scripts/gpu_perception.py` (unchanged) for the isolated
environment, pins, patches and expert wrappers, and applies `ic022b/sympl_mapping.json` inside the SymPL call.
Start it with the host Python on one free 16 GB T4 with internet. `--work` holds the environment, weights and
images (temporary disk, about 20 GB; the IC022 work directory can be reused); `--out` gets `perception.jsonl`,
`run_meta.json`, `SHA256SUMS.txt` and `log.txt`. The frozen commit is `551f9a79061d776d1d5243c1e0ff704750ec685b` (`ic022b/PREREG.githash`); every session checks it out.

## 0. Code (every session)
```
git clone --branch cpu-agent https://github.com/sudeshgm/ic022-orientation-vote-gate.git /kaggle/temp/ic022_repo
cd /kaggle/temp/ic022_repo && git checkout 551f9a79061d776d1d5243c1e0ff704750ec685b
```

## 1. Smoke run and gate G0 (dev only, never scored)
```
python ic022b/gpu_perception_b.py --smoke --work /kaggle/temp/ic022 --out /kaggle/working/ic022b_smoke
```
Perception on the first 6 dev ids of each category (24 items) and SymPL on the first 20 dev ids of
`multi_object_facing`. `run_meta.json` holds `gate_g0` (parseable count, pass) and `projection` (T4-hours for
1-3 sessions, smoke included). G0 fail or every projection above 4 T4-hours: stop.

## 2. Full run, one session (preferred)
```
python ic022b/gpu_perception_b.py --n-shards 1 --shard 0 --smoke-meta /kaggle/working/ic022b_smoke/run_meta.json \
    --work /kaggle/temp/ic022 --out /kaggle/working/ic022b_shard0
```
## 2'. Fixed shards (at most 3 sessions; shard N-1 last, it also does the V6 re-query)
```
python ic022b/gpu_perception_b.py --n-shards 3 --shard 0 --smoke-meta /kaggle/working/ic022b_smoke/run_meta.json --work /kaggle/temp/ic022 --out /kaggle/working/ic022b_shard0
python ic022b/gpu_perception_b.py --n-shards 3 --shard 1 --smoke-meta /kaggle/working/ic022b_smoke/run_meta.json --work /kaggle/temp/ic022 --out /kaggle/working/ic022b_shard1
python ic022b/gpu_perception_b.py --n-shards 3 --shard 2 --smoke-meta /kaggle/working/ic022b_smoke/run_meta.json --work /kaggle/temp/ic022 --out /kaggle/working/ic022b_shard2
```
Shard k holds positions i with i mod N = k in `ic022b/split.csv` order; `--resume` continues an interrupted
session. The full run refuses to start unless the smoke `run_meta.json` records G0 as passed.
In a new session, first copy the smoke output folder back to `/kaggle/working/ic022b_smoke/` (or pass its
path to `--smoke-meta`).

## 3. Merge (CPU)
```
python ic022b/gpu_perception_b.py merge ic022b/cache ic022b_shard0 [ic022b_shard1 ic022b_shard2] --smoke-dir ic022b_smoke
```
Checks every `SHA256SUMS.txt`, G0, and that each of the 685 items appears once; writes `ic022b/cache/`.
Commit the cache with its SHA-256 before any accuracy is computed.

## Files
- `PREREG_DRAFT.md`: the pre-registration draft.
- `split.csv`, `split.sha256.txt`, `make_split.py`: fixed split (label-free rebuild).
- `prompts.json`: all VLM prompt text. `sympl_mapping.json`: SymPL reasoning-category mapping and output parsing.
- `image_overlap_ids.csv`, `image_overlap_ids.sha256.txt`, `make_overlap.py`: items whose image also appears in IC022 (sensitivity analysis).
- `INPUTS.sha256`: SHA-256 of split, prompts, mapping and overlap list (the GPU script checks split, prompts and mapping).
- `questions.py` (names, mapping), `rules.py` (rules, hypotheses, UGA), `decision.py`, `power.py` (section 8).
- Tests: `tests/test_ic022b.py` with `tests/gpu_mocks_b.py`.
