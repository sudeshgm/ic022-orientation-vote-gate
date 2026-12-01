# Perception run notes

All sessions ran `scripts/gpu_perception.py` at commit `d8a6e1b30da6c643f627d44b2eeabc46a9f385a5` on one Tesla T4 (Kaggle), Python 3.10.22, torch 2.4.1+cu121, transformers 4.51.3, accelerate 1.6.0. Times below are UTC as recorded by the host.

| Session | Start - end (UTC) | Wall (s) | Status | Used as data |
|---|---|---|---|---|
| Smoke, attempt 1 | 2026-12-01 01:58:22 - 01:59:47 | 84.2 | `env_error` during environment setup (`curl: (56) Recv failure: Connection reset by peer` while downloading `depth_pro.pt`); no item processed | No |
| Smoke, attempt 2 (12 dev items) | 2026-12-01 02:03:26 - 02:11:00 | 449.7 | complete | No (timing and projection only; listed in `run_meta.json` for V8) |
| Full run, `--n-shards 1 --shard 0` (525 items) | 2026-12-01 02:15:30 - 03:17:40 | 3726.1 | complete, exit code 0 | Yes (`perception.jsonl`) |

- GPU time from `run_meta.json`: 449.7 s + 3726.1 s = 4175.8 s = 1.160 T4-hours (1.183 T4-hours including the failed first smoke attempt). Cap: 4 T4-hours. One shard session.
- Smoke projection (attempt 2): 1.10 T4-hours for one session, within the cap.
- `perception.jsonl` here is byte-identical to the full-run output (SHA-256 `6c79c42f1df11c3255ead2e0f5703658c965362fcc23ffd4992fc7b82e0a61c4`); `run_meta.json` is the merged metadata (both complete sessions, environment, patches, checkpoint hashes, V6 re-query), written by `scripts/gpu_perception.py merge`.
- Code pins recorded: SymPL `384c75d`, Grounding DINO `856dde2`, Orient-Anything `759282c`, ml-depth-pro `9e65e4d` (latest at run time). Image zip SHA-256 `391673d4a38d915ffe7d86eb964343937cd3f5bef7dd36374da3f36780811f8b`; parquet SHA-256 as pinned.
- Logged environment patches: unmatched triple-quote line 367 dropped in `sympl/vision_modules/detection.py`; pure-PyTorch deformable attention in Grounding DINO; pure-torch `look_at_view_transform` shim; VLM loaded from Qwen2.5-VL-3B-Instruct at `66285546` in float16.

## Label-free checks on the cache (before any accuracy; `label_free_checks.json`)
- Records: 525 / 525; all images from the zip (0 missing).
- V4 expert coverage: 400 / 400 test items expert-ok (100%).
- V5 mechanism present: 146 / 400 expert-ok test items have a non-unanimous vote (36.5%).
- V6 determinism: 10 / 10 identical B1 letters on the first 10 dev ids.
- V7 released SymPL parseable: 0 / 400 test items (0.0%), below the 50% bar.
- V8 compute: 1.160 T4-hours, 1 shard session, all complete.

## Released SymPL (B2) outputs, counted from the cache
B2 runs on test items only (section 6). Test, per category (failure = output starting with "fail"; unparseable = no keyword matching an option, PREREG_ADDENDA A3.2):

| Category | Items | Failures | Non-failure but unparseable | Parseable |
|---|---|---|---|---|
| orientation_in_front_of | 133 | 119 (96 "reasoning category detection fail", 23 "fail") | 14 (12 "Left", 2 object names) | 0 |
| orientation_on_the_left | 133 | 133 (all "reasoning category detection fail") | 0 | 0 |
| orientation_viewpoint | 134 | 133 (131 "reasoning category detection fail", 2 "cannot find reference viewer") | 1 ("Yes, Visible") | 0 |
| Total | 400 | 385 | 15 | 0 |

Dev: B2 is not run on dev items in the full run. The smoke run (12 dev items, all orientation_in_front_of) ran released SymPL for timing: 12 / 12 failures (11 "reasoning category detection fail", 1 "fail"), 0 parseable.
