# GPU perception: run commands

Script: `scripts/gpu_perception.py` (spec: `gpu_jobs/perception_job.md`). One free 16 GB T4 with internet
(Kaggle notebook first). The script builds its own isolated Python 3.10 environment with uv, so it is started
with the host's Python. Weights, images and the environment stay under `--work` (temporary disk, about 20 GB);
`--out` receives three small files (plus `log.txt`).

`COMMIT` below is the `cpu-agent` commit that contains this file.

## 0. Get the code (every session)
```
git clone --branch cpu-agent https://github.com/sudeshgm/ic022-orientation-vote-gate.git /kaggle/temp/ic022_repo
cd /kaggle/temp/ic022_repo && git checkout COMMIT
```

## 1. Smoke run (12 dev items; timing and projection only, never scored)
```
python scripts/gpu_perception.py --smoke --work /kaggle/temp/ic022 --out /kaggle/working/ic022_smoke
```
`run_meta.json` then holds `projection`: projected T4-hours (smoke session included) for 1, 2 or 3 sessions
and whether each stays within the 4 T4-hour cap. If none does, stop: BLOCKED-ON compute.
A session that ends with `status` other than `complete` has its error and traceback in `run_meta.json`.

## 2. Full run, one session (preferred when the projection allows it)
```
python scripts/gpu_perception.py --n-shards 1 --shard 0 --work /kaggle/temp/ic022 --out /kaggle/working/ic022_shard0
```

## 2'. Full run in fixed shards (at most 3 sessions; run shard N-1 last, it also does the V6 re-query)
```
python scripts/gpu_perception.py --n-shards 3 --shard 0 --work /kaggle/temp/ic022 --out /kaggle/working/ic022_shard0
python scripts/gpu_perception.py --n-shards 3 --shard 1 --work /kaggle/temp/ic022 --out /kaggle/working/ic022_shard1
python scripts/gpu_perception.py --n-shards 3 --shard 2 --work /kaggle/temp/ic022 --out /kaggle/working/ic022_shard2
```
Shard k holds the items at positions i with i mod N = k in `data/split.csv` order. A session interrupted
part-way can be continued in the same work and out directories by adding `--resume`.

## 3. Merge (CPU, after copying the output folders back)
```
python scripts/gpu_perception.py merge cache ic022_shard0 [ic022_shard1 ic022_shard2] --smoke-dir ic022_smoke
```
This checks every `SHA256SUMS.txt`, checks that each of the 525 items appears exactly once, and writes
`cache/perception.jsonl` (split order), `cache/run_meta.json` (all sessions, smoke included, for V8) and
`cache/SHA256SUMS.txt`. Commit `cache/` before any accuracy is computed, then:
```
python scripts/analyze.py check-cache --parquet PATH/3dsrbench_v1-00000-of-00001.parquet
python scripts/analyze.py tune  --parquet PATH/3dsrbench_v1-00000-of-00001.parquet   # commit results/dev_choices.json
python scripts/analyze.py score --parquet PATH/3dsrbench_v1-00000-of-00001.parquet   # once
```
