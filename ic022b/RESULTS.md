# IC022b results

**Outcome (ic022b/PREREG.md section 10): INCONCLUSIVE (noise).** Clause: INCONCLUSIVE (noise): all checks pass, C <= 40.0%, GO not met (lower end > 0 and M >= +4.15) and the upper end is >= +5.0.

- UGA test accuracy 67.34%; arm* = B3 64.22% (one arm* over all 545 test items); M = +3.12 points.
- Paired bootstrap (10,000 draws, seed 0): 95% interval [+1.28, +5.14] points; SE_hat = 1.009; GO bar on M = 5.0 - 0.842 x SE_hat = +4.15.
- UGA VLM call rate C = 0.00%. Observed discordance with arm* = 0.0569.
- Dev choices: tau = -1.0, s* = 0.0, swaps {'multi_object_facing': False, 'multi_object_parallel': False, 'multi_object_same_direction': False, 'multi_object_viewpoint_towards_object': False}, B6 swaps {'multi_object_facing': False, 'multi_object_parallel': False, 'multi_object_same_direction': False, 'multi_object_viewpoint_towards_object': False}, B0 {'multi_object_facing': 'A', 'multi_object_parallel': 'parallel', 'multi_object_same_direction': 'same or similar directions', 'multi_object_viewpoint_towards_object': 'left'}.

## Validity checks

| Check | Pass | Detail |
|---|---|---|
| G0 | yes | {} |
| V1 | yes | {"inputs_ok": true, "missing_images": 0} |
| V2 | yes | {"blind_test_passed": true, "cache_committed_before_accuracy": true, "cache_sha256_ok": true} |
| V3 | yes | {"missing_cache_items": 0, "missing_predictions": {"B0": 0, "B1": 0, "B2a": 0, "B2b": 0, "B3": 0, "B4": 0, "B5a": 0, "B5b": 0, "B6": 0, "UGA": 0}} |
| V4 | yes | {"expert_ok": 545, "fraction": 1.0} |
| V5 | yes | {"expert_ok": 545, "fraction": 0.43119266055045874, "non_unanimous": 235} |
| V6 | yes | {"compared": 10, "identical": 10} |
| V7 | yes | {"facing_test_items": 140, "fraction": 0.9571428571428572, "parseable": 134} |
| V8 | yes | {"all_complete": true, "shard_sessions": 1, "smoke_sessions": 1, "t4_hours": 1.5692126186026467} |

## Test accuracy by arm (%)

| Arm | All | multi_object_facing | multi_object_parallel | multi_object_same_direction | multi_object_viewpoint_towards_object |
|---|---|---|---|---|---|
| B0 | 46.79 | 69.29 | 47.06 | 48.84 | 22.14 |
| B1 | 45.50 | 60.71 | 51.47 | 48.06 | 22.14 |
| B2a | 44.22 | 55.71 | 51.47 | 48.06 | 22.14 |
| B2b | 44.77 | 57.86 | 51.47 | 48.06 | 22.14 |
| B3 | 64.22 | 70.00 | 63.97 | 60.47 | 62.14 |
| B4 | 62.75 | 66.43 | 61.03 | 64.34 | 59.29 |
| B5a | 56.51 | 66.43 | 51.47 | 48.06 | 59.29 |
| B5b | 62.75 | 66.43 | 61.03 | 64.34 | 59.29 |
| B6 | 45.50 | 52.14 | 47.06 | 47.29 | 35.71 |
| UGA | 67.34 | 72.86 | 66.18 | 65.12 | 65.00 |
| UGA call rate | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## UGA versus released SymPL on multi_object_facing (140 test items)

- UGA 72.86% vs B2a 55.71%: +17.14 points, 95% interval [+7.14, +26.43].
- UGA 72.86% vs B2b 57.86%: +15.00 points, 95% interval [+5.71, +24.29].

## Sensitivity analyses (not decisive)

- Without the 15 image-overlap test items: n = 530, arm* = B3, M = +3.21, C = 0.00%, interval [+1.13, +5.28], SE_hat = 1.040; outcome INCONCLUSIVE (noise).
- same_direction at 90 degrees: n = 545, arm* = B3, M = +2.39, C = 0.00%, interval [+0.55, +4.22], SE_hat = 0.939; outcome KILL.

Operating characteristics of the rule by assumed discordance (P(GO) / P(KILL) / P(noise)):

| true gain | 0.06 | 0.09 | 0.12 | 0.15 | 0.18 |
|---|---|---|---|---|---|
| +0.0 | 0.000 / 0.996 / 0.004 | 0.001 / 0.973 / 0.026 | 0.006 / 0.919 / 0.075 | 0.015 / 0.854 / 0.131 | 0.023 / 0.785 / 0.192 |
| +1.0 | 0.002 / 0.961 / 0.037 | 0.012 / 0.876 / 0.112 | 0.033 / 0.766 / 0.200 | 0.057 / 0.669 / 0.274 | 0.074 / 0.594 / 0.332 |
| +2.0 | 0.026 / 0.808 / 0.166 | 0.067 / 0.653 / 0.279 | 0.120 / 0.524 / 0.357 | 0.167 / 0.434 / 0.398 | 0.186 / 0.383 / 0.431 |
| +3.0 | 0.148 / 0.491 / 0.361 | 0.233 / 0.362 / 0.406 | 0.310 / 0.273 / 0.417 | 0.362 / 0.224 / 0.414 | 0.365 / 0.202 / 0.432 |
| +4.0 | 0.447 / 0.183 / 0.370 | 0.516 / 0.133 / 0.351 | 0.567 / 0.102 / 0.331 | 0.594 / 0.090 / 0.317 | 0.581 / 0.082 / 0.337 |
| +5.0 | 0.796 / 0.037 / 0.167 | 0.798 / 0.030 / 0.172 | 0.801 / 0.029 / 0.170 | 0.797 / 0.026 / 0.177 | 0.779 / 0.026 / 0.195 |
| +6.0 | 0.960 / 0.004 / 0.037 | 0.948 / 0.004 / 0.047 | 0.935 / 0.005 / 0.060 | 0.925 / 0.005 / 0.070 | 0.907 / 0.006 / 0.087 |

Reported, not decisive: `ic022b/results/results.json` (`reported`, per-arm intervals, flip twins, VLM-use rates, oracle headroom, margins, GPU time).
