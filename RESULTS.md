# Results

**Primary outcome (PREREG.md section 10 as frozen): INCONCLUSIVE (invalid).** Clause: INCONCLUSIVE (invalid): any check in section 9 fails (V7).

**Secondary outcome (declared deviation, PREREG_ADDENDA A4: section 10 unchanged with only V7 waived): KILL.** Clause: KILL: all checks pass and (M < +5.0 or C > 40.0%).

- UGA test accuracy 75.50%; best binding arm B4 72.25%; M = +3.25 points.
- Paired bootstrap 95% interval of UGA - B4: [+0.50, +6.00] points (10,000 draws, seed 0).
- UGA VLM call rate C = 17.75% (71 of 400 test items).
- Dev choices: tau = 0.25, s* = 0.0, swaps {'orientation_in_front_of': False, 'orientation_on_the_left': False, 'orientation_viewpoint': False}, B6 swaps {'orientation_in_front_of': False, 'orientation_on_the_left': False, 'orientation_viewpoint': False}.

## Validity checks

| Check | Pass | Detail |
|---|---|---|
| V1 | yes | {"inputs_ok": true, "missing_images": 0} |
| V2 | yes | {"blind_test_passed": true, "cache_committed_before_accuracy": true, "cache_sha256_ok": true} |
| V3 | yes | {"missing_cache_items": 0, "missing_predictions": {"B0": 0, "B1": 0, "B2a": 0, "B2b": 0, "B3": 0, "B4": 0, "B5a": 0, "B5b": 0, "B6": 0, "UGA": 0}} |
| V4 | yes | {"expert_ok": 400, "fraction": 1.0} |
| V5 | yes | {"expert_ok": 400, "fraction": 0.365, "non_unanimous": 146} |
| V6 | yes | {"compared": 10, "identical": 10} |
| V7 | no | {"fraction": 0.0, "parseable": 0} |
| V8 | yes | {"all_complete": true, "shard_sessions": 1, "t4_hours": 1.1599520953496296} |

## Test accuracy by arm (%)

| Arm | All | orientation_in_front_of | orientation_on_the_left | orientation_viewpoint |
|---|---|---|---|---|
| B0 | 43.75 | 51.88 | 55.64 | 23.88 |
| B1 | 43.75 | 56.39 | 36.09 | 38.81 |
| B2a | 0.00 | 0.00 | 0.00 | 0.00 |
| B2b | 43.75 | 56.39 | 36.09 | 38.81 |
| B3 | 72.00 | 76.69 | 84.21 | 55.22 |
| B4 | 72.25 | 73.68 | 84.21 | 58.96 |
| B5a | 65.50 | 73.68 | 84.21 | 38.81 |
| B5b | 72.25 | 73.68 | 84.21 | 58.96 |
| B6 | 53.50 | 65.41 | 57.14 | 38.06 |
| UGA | 75.50 | 78.95 | 87.22 | 60.45 |

## VLM-use rate by arm on test (%, reported only; C is the UGA row)

| Arm | All | orientation_in_front_of | orientation_on_the_left | orientation_viewpoint |
|---|---|---|---|---|
| B0 | 0.00 | 0.00 | 0.00 | 0.00 |
| B1 | 100.00 | 100.00 | 100.00 | 100.00 |
| B2a | 100.00 | 100.00 | 100.00 | 100.00 |
| B2b | 100.00 | 100.00 | 100.00 | 100.00 |
| B3 | 0.00 | 0.00 | 0.00 | 0.00 |
| B4 | 0.00 | 0.00 | 0.00 | 0.00 |
| B5a | 33.50 | 0.00 | 0.00 | 100.00 |
| B5b | 0.00 | 0.00 | 0.00 | 0.00 |
| B6 | 100.00 | 100.00 | 100.00 | 100.00 |
| UGA | 17.75 | 19.55 | 18.05 | 15.67 |

Reported, not decisive: see `results/results.json` (`reported`).
