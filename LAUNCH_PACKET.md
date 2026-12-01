# Launch packet (one page)
**Idea:** answer single-image allocentric orientation questions by applying a geometric rule to K = 8 joint hypotheses of the reference object's facing direction and the object positions, voting over the rule outcomes, and asking an open-weight VLM one crop-level yes/no question only when the vote is close. The claim is only this decision layer and its gain, not the experts or the rule.

**Why it could fail:** the orientation expert's augmentations may agree on the same wrong answer (votes rarely split), or a small VLM's yes/no answers on close votes may be no better than chance, so the gain over a single estimate or a plain VLM stays under 5 points.

**Pre-registered arms (best one is binding):** plain VLM multiple choice; released SymPL (failures wrong, and with VLM fallback); single-estimate rule; BEV3SR-style argmax-hypothesis rule; BEV3SR-style query-type router; detection-score router; Allocentric-style prompt-ensemble orientation vote feeding one estimate. Majority class reported.

**Data and split:** 3DSRBench orientation categories, 525 base items; fixed dev 125 / test 400 (seeded, stratified, committed list). Dev tunes only sign swaps, the router threshold and the gate threshold tau. Test is scored once.

**Metric:** test accuracy; VLM call rate of the method.

**GO:** method >= best binding arm + 5.0 points, call rate <= 40%, and the paired bootstrap 95% interval (10,000 draws, seed 0) of method minus that arm above 0. **KILL:** valid study and (gain < 5.0 points or call rate > 40%). **INCONCLUSIVE:** a validity failure (data hashes, blind perception, completeness, expert coverage >= 60%, votes split on >= 10% of items, determinism, SymPL reproduced on >= 50%, compute cap 4 free T4-hours), or the gain and call-rate bars met but the interval touching 0.

**Compute:** one free-GPU perception pass (estimated 2-4 T4-hours, cap 4), then CPU-only tuning and scoring. No paid compute.

**Status:** pre-registration frozen on `main` before any result; code, perception and scoring happen on branch `cpu-agent`.
