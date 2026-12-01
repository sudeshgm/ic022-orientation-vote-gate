# IC022c GPU perception and CPU scoring: run commands

Script: `ic022c/gpu_perception_c.py`. It imports `scripts/gpu_perception.py` (unchanged) for the isolated
environment, pins, patches and expert wrappers, and `ic022b/sympl_mapping.json` for the SymPL reasoning category.
Start it with the host Python on one free 16 GB T4 with internet. `--work` holds the environment, weights and data
(temporary disk, about 20 GB; an IC022 / IC022b work directory can be reused, its `env_ready.json` is kept);
`--out` gets `perception.jsonl`, `run_meta.json`, `SHA256SUMS.txt` and `log.txt`.
Frozen pre-registration: `ic022c/PREREG.md`, freeze commit in `ic022c/PREREG.githash`.

Data downloaded on the GPU machine (pinned revisions, SHA-256 checked before use; about 0.9 GB):
3DSRBench synthetic `data/test-00000-of-00001.parquet` (metadata, answer column projected out) and
`3dsrbench_synthetic_vlmevalkit.tsv` (330.8 MB, base64 images; only index, image and image_url are accessed);
ViewSpatial-Bench `ViewSpatial-Bench.json` (answer field dropped at parse) and `val2017.zip` (563.4 MB).

## 0. Code (every session)
```
git clone --branch cpu-agent https://github.com/sudeshgm/ic022-orientation-vote-gate.git /kaggle/temp/ic022_repo
cd /kaggle/temp/ic022_repo && git checkout 55c933067042284ed96a7900659b73b332cf1a5d
```
`55c933067042284ed96a7900659b73b332cf1a5d` is the pipeline commit (any later commit that leaves `ic022c/PREREG.md`,
`ic022c/INPUTS.sha256` and the files it lists unchanged also works). The script refuses to start if any file listed in
`ic022c/INPUTS.sha256` differs.

## 1. Smoke run and gate G0 (label-free)
```
python ic022c/gpu_perception_c.py --smoke --work /kaggle/temp/ic022 --out /kaggle/working/ic022c_smoke
```
Perception on the first 4 items of every category and the first 20 ViewSpatial items in split order (44 items), and
SymPL on the first 20 SymPL-mapped items (`multi_object_facing`). `run_meta.json` holds `gate_g0`
(`G0a_sympl`: parseable >= 10 of 20; `G0b_viewspatial`: expert-ok >= 14 of 20; `pass`) and `projection`
(T4-hours for 1-3 sessions, smoke included). G0 fail or every projection above 4 T4-hours: stop (PREREG section 9
allows one dated label-free fix and one re-smoke).

## 2. Full run, one session (preferred)
```
python ic022c/gpu_perception_c.py --n-shards 1 --shard 0 --smoke-meta /kaggle/working/ic022c_smoke/run_meta.json \
    --work /kaggle/temp/ic022 --out /kaggle/working/ic022c_shard0
```
## 2'. Fixed shards (at most 3 sessions; shard N-1 last, it also does the V6 re-query)
```
python ic022c/gpu_perception_c.py --n-shards 3 --shard 0 --smoke-meta /kaggle/working/ic022c_smoke/run_meta.json --work /kaggle/temp/ic022 --out /kaggle/working/ic022c_shard0
python ic022c/gpu_perception_c.py --n-shards 3 --shard 1 --smoke-meta /kaggle/working/ic022c_smoke/run_meta.json --work /kaggle/temp/ic022 --out /kaggle/working/ic022c_shard1
python ic022c/gpu_perception_c.py --n-shards 3 --shard 2 --smoke-meta /kaggle/working/ic022c_smoke/run_meta.json --work /kaggle/temp/ic022 --out /kaggle/working/ic022c_shard2
```
Shard k holds positions i with i mod N = k in `ic022c/split.csv` order; `--resume` continues an interrupted session.
The full run refuses to start unless the smoke `run_meta.json` records G0 as passed. In a new session, first copy
the smoke output folder back to `/kaggle/working/ic022c_smoke/` (or pass its path to `--smoke-meta`).
Return the folders `ic022c_smoke` and `ic022c_shard*` (each with `perception.jsonl`, `run_meta.json`,
`SHA256SUMS.txt`, `log.txt`).

Estimate (IC022b timings: about 4.8 s per item without SymPL, 10.5 s per SymPL run): 1,012 items about 1.35 T4-h,
SymPL on 190 items about 0.55 T4-h, setup about 0.1 T4-h, smoke about 0.2 T4-h: about 2.2 T4-h in all (up to about
2.8 T4-h with the large S renders); V8 cap 4 T4-h.

## 3. CPU scoring (`ic022c/analyze_c.py`; each step refuses to run out of order)
`S_PARQUET` = 3DSRBench synthetic `data/test-00000-of-00001.parquet`, `V_JSON` = `ViewSpatial-Bench.json` (the pinned
revisions; SHA-256 checked).
```
python ic022c/analyze_c.py merge --shard-dirs ic022c_shard0 [ic022c_shard1 ic022c_shard2] --smoke-dir ic022c_smoke [--failed-smoke-dir ic022c_smoke_before_fix]
python ic022c/analyze_c.py validate --s-parquet S_PARQUET --v-json V_JSON
python ic022c/analyze_c.py commit-cache
python ic022c/analyze_c.py score-test --s-parquet S_PARQUET --v-json V_JSON
python ic022c/analyze_c.py commit-results
```
`merge` checks every `SHA256SUMS.txt`, G0 and that each of the 1,012 items appears once, and writes `ic022c/cache/`
(with the smoke copies `smoke_run_meta.json`, `smoke_perception.jsonl`). `validate` reads the metadata without answers
and writes `ic022c/results/label_free_checks.json` (hashes, counts, image sources, G0, V1, V4-V8). `commit-cache`
commits the cache and that file. `score-test` refuses unless they are committed and the SHA-256 of
`ic022c/PREREG.md` matches `ic022c/PREREG.githash`; it reads the answers, scores the 1,012 items once with
`ic022c/fixed_choices.json` and writes `ic022c/results/results.json` and `ic022c/RESULTS.md` (section 10 outcome,
section 11 reports). There is no dev step.

## Files
- `PREREG.md` (frozen), `PREREG.githash`, `PREREG_DRAFT.md` (superseded), `DATA_CHOICE.md`.
- `split.csv`, `exclusions.csv` and their `.sha256.txt`, `make_split.py`: label-free item list.
- `fixed_choices.json`, `INPUTS.sha256`; prompts and SymPL mapping reused from `ic022b/`.
- `constants.py`, `questions.py` (names, V parser), `rules_c.py` (rules, hypotheses, UGA), `arms_c.py`,
  `validity_c.py`, `analysis_c.py`, `analyze_c.py`, `gpu_perception_c.py`, `power_c.py` (+ `power_c_results.json`).
- Tests (CPU only, no torch, weights or images): `tests/test_ic022c.py` with `tests/gpu_mocks_c.py`;
  scoring end to end on synthetic GPU outputs: `tests/test_ic022c_scoring.py` with `tests/synth_c.py`.
  Run: `python -m pytest -q -p no:cacheprovider tests/test_ic022c.py tests/test_ic022c_scoring.py`
  (working folders under `IC022C_TEST_TMP`, default `../ic022_work/test_tmp_ic022c`).
