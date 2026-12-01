# Orientation-hypothesis voting with a vote-margin-gated VLM query

Single-image allocentric orientation questions ("standing at the X facing where it faces, is the Y on my left or right?") can be answered by a geometric rule over an estimated layout. Pipelines of this kind commit to one estimate of the reference object's facing direction, so one wrong estimate gives a confidently wrong answer.

This study tests a decision layer: draw K = 8 joint hypotheses of the facing direction and the object positions (orientation-expert test-time augmentation and depth jitter), apply the rule to each, vote over the rule outcomes, and, only when the vote margin is small, ask an open-weight VLM one crop-level yes/no question that separates the competing hypotheses. The experts and the rule are not claimed. The step under test is the vote over rule outcomes plus the margin-gated binary query, compared with selecting one best hypothesis and routing by query type (BEV3SR-style), voting over VLM prompts to fix one facing estimate (Allocentric Perceiver-style), released SymPL, a single-estimate rule, and a plain VLM.

**Status:** the pre-registration is `PREREG.md` on `main`, frozen before any result; its commit hash is in `PREREG.githash`. `PREREG_DRAFT.md` is the pre-freeze text, identical apart from the title line. After the freeze, `PREREG.md` changes only through dated entries in `PREREG_ADDENDA.md` for a real gap, never to fit a result. Code, perception outputs and results are on branch `cpu-agent`.

## Files
- `PREREG.md`: frozen pre-registration (method, arms, split, metric, validity checks, GO / KILL / INCONCLUSIVE rules).
- `PREREG_DRAFT.md`: the draft it was frozen from.
- `PREP_STEPS.md`: pinned data, models, environment, and the ordered run plan.
- `GATES.md`: prior-work position and feasibility checks.
- `LAUNCH_PACKET.md`: one-page summary.
- `data/split.csv`, `data/SOURCES.md`: fixed dev / test id list and data hashes.
- `prompts.json`: every VLM prompt, fixed before the freeze.
- `gpu_jobs/perception_job.md`: self-contained spec for the one GPU perception pass; `gpu_jobs/RUN.md`: run commands.
- `PREREG_ADDENDA.md`: dated entries for gaps found while implementing (written before any perception run).
- `scripts/gpu_perception.py`: the blind GPU perception script (writes `perception.jsonl`, `run_meta.json`, `SHA256SUMS.txt`).
- `ic022/`, `scripts/analyze.py`: CPU analysis (rule, hypotheses, vote, gate replay, arms, tuning, bootstrap, validity checks, decision).
- `tests/`: unit tests on synthetic caches and mocked perception (`python -m pytest -q tests`); `requirements-lock.txt`: CPU stage pins.

## Data and compute
3DSRBench orientation categories (525 base items; CC BY 4.0 card; MS-COCO images). Dataset files, images and model weights are not in this repository. One free-GPU perception pass (cap 4 T4-hours) writes a small per-item cache; every tuning step and score then runs on CPU.
