# IC022c results

**Outcome (ic022c/PREREG.md section 10): KILL.** Clause: KILL: all checks pass, GO not met and the upper end of the 95% interval is < +3.0 (the meaningful gain is excluded).

- Scored items: 1012 of 1012 (gold not mappable: 0).
- UGA accuracy 65.22%; arm* = B3 64.13% (one arm* over the pooled set); M = +1.09 points.
- Cluster bootstrap (10,000 draws, seed 0): 95% interval [-0.30, +2.49] points; SE_hat = 0.708; GO bar on M = 3.0 - 0.842 x SE_hat = +2.40.
- UGA VLM call rate C = 0.00% (expert-failure fallbacks; tau = -1). Observed discordance with arm* = 0.0484.

## Validity checks

| Check | Pass | Detail |
|---|---|---|
| G0 | yes | {} |
| V1 | yes | {"gold_unmapped": 0, "inputs_ok": true, "limit": 10, "missing_images": 0} |
| V2 | yes | {"blind_test_passed": true, "cache_committed_before_accuracy": true, "cache_sha256_ok": true} |
| V3 | yes | {"missing_cache_items": 0, "missing_predictions": {"B0": 0, "B1": 0, "B2a": 0, "B2b": 0, "B3": 0, "B4": 0, "B5a": 0, "B5b": 0, "B6": 0, "UGA": 0}} |
| V4 | yes | {"expert_ok": 1012, "fraction": 1.0, "fraction_per_source": {"S": 1.0, "V": 1.0}} |
| V5 | yes | {"expert_ok": 1012, "fraction": 0.44664031620553357, "non_unanimous": 452} |
| V6 | yes | {"compared": 10, "identical": 10} |
| V7 | yes | {"fraction": 0.6578947368421053, "mapped_items": 190, "parseable": 125} |
| V8 | yes | {"all_complete": true, "shard_sessions": 1, "smoke_sessions": 1, "t4_hours": 3.0244979183541405} |

## Accuracy by arm (%)

| Arm | All | S | V | multi_object_facing | multi_object_parallel | multi_object_same_direction | orientation_in_front_of | orientation_on_the_left | orientation_viewpoint | person_relative_direction |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 38.74 | 58.99 | 26.66 | 78.95 | 51.61 | 47.37 | 77.78 | 63.33 | 30.00 | 26.66 |
| B1 | 36.86 | 51.59 | 28.08 | 76.32 | 51.61 | 43.42 | 62.96 | 40.00 | 28.00 | 28.08 |
| B2a | 31.23 | 36.51 | 28.08 | 27.63 | 51.61 | 43.42 | 0.00 | 63.33 | 28.00 | 28.08 |
| B2b | 35.18 | 47.09 | 28.08 | 35.53 | 51.61 | 43.42 | 62.96 | 63.33 | 28.00 | 28.08 |
| B3 | 64.13 | 51.06 | 71.92 | 50.00 | 54.84 | 55.26 | 50.00 | 48.33 | 46.00 | 71.92 |
| B4 | 63.74 | 51.85 | 70.82 | 47.37 | 53.23 | 57.89 | 53.70 | 51.67 | 46.00 | 70.82 |
| B5a | 61.66 | 46.30 | 70.82 | 47.37 | 51.61 | 43.42 | 53.70 | 51.67 | 28.00 | 70.82 |
| B5b | 63.74 | 51.85 | 70.82 | 47.37 | 53.23 | 57.89 | 53.70 | 51.67 | 46.00 | 70.82 |
| B6 | 52.37 | 48.94 | 54.42 | 57.89 | 54.84 | 46.05 | 55.56 | 56.67 | 16.00 | 54.42 |
| UGA | 65.22 | 52.12 | 73.03 | 53.95 | 54.84 | 56.58 | 48.15 | 50.00 | 46.00 | 73.03 |

## UGA versus released SymPL on the 190 SymPL-mapped items

- UGA 51.05% vs B2a 31.05%: +20.00 points, 95% interval [+9.89, +30.10].
- UGA 51.05% vs B2b 52.11%: -1.05 points, 95% interval [-11.86, +9.68].

## Sensitivity analyses (not decisive)

| Subset | n | arm* | M | interval | SE_hat | outcome |
|---|---|---|---|---|---|---|
| S | 378 | B4 | +0.26 | [-3.47, +3.93] | 1.870 | INCONCLUSIVE (noise) |
| V | 634 | B3 | +1.10 | [-0.47, +2.68] | 0.785 | KILL |
| S_common | 189 | B3 | -1.06 | [-4.35, +2.13] | 1.672 | KILL |
| S_uncommon | 189 | B1 | -1.06 | [-9.68, +7.73] | 4.453 | INCONCLUSIVE (noise) |
| item_level_bootstrap | 1012 | B3 | +1.09 | [-0.30, +2.47] | 0.689 | KILL |
| same_direction_90_degrees | 1012 | B3 | +0.99 | [-0.39, +2.33] | 0.688 | KILL |

Reported, not decisive: `ic022c/results/results.json` (`reported`: UGA minus each arm, margins, oracle headroom, VLM-use rates, GPU time, image sources).
