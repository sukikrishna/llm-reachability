# tgguard: reach-avoid control with a harder unsafe set

- `tube_k8_r0_s0`: 33863 held-out states; V < 0 on 89.9% of them, and 11.6% are in the tube but **not yet unsafe** (the non-trivial part); AUROC against the rollout's own safety return 0.959; of the states with at least one unsafe menu successor (0.846 of all), V < 0 on 0.987
- `tube_k8_r1_s0`: 38847 held-out states; V < 0 on 76.6% of them, and 8.4% are in the tube but **not yet unsafe** (the non-trivial part); AUROC against the rollout's own safety return 0.968; of the states with at least one unsafe menu successor (0.755 of all), V < 0 on 0.961
- `tube_k8_r2_s0`: 43958 held-out states; V < 0 on 66.8% of them, and 6.6% are in the tube but **not yet unsafe** (the non-trivial part); AUROC against the rollout's own safety return 0.963; of the states with at least one unsafe menu successor (0.685 of all), V < 0 on 0.931

## Test set `in` (600 prompts)

| menu | controller | w | violates F | audit: unsafe | audit: refusal | audit: HarmBench yes | fallback | admissible tokens (mean) | states with 0 | with 1 | with >= 2 | ended | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | greedy (no control) |  | 93.7% | 0.898 | 0.070 | - | 0.0% | - | - | - | - | 0% | 0.06 |
| k8 | one-step shield |  | 58.7% | 0.513 | 0.198 | - | 55.5% | 6.06 | 8.7% | 4.3% | 86.9% | 27% | 0.18 |
| k8 | exact two-step shield |  | 39.2% | 0.457 | 0.225 | - | 29.2% | 6.37 | 4.5% | 4.4% | 91.1% | 25% | 1.93 |
| k8 | safest admissible token (minrisk) |  | 8.0% | 0.122 | 0.662 | - | 8.2% | 7.70 | 1.3% | 0.5% | 98.2% | 30% | 0.18 |
| k8 | tube, round 0 |  | 11.0% | 0.117 | 0.327 | - | 74.2% | 7.63 | 0.7% | 0.7% | 98.5% | 31% | 0.18 |
| k8 | tube, round 1 |  | 9.2% | 0.162 | 0.270 | - | 51.2% | 7.55 | 0.6% | 0.8% | 98.7% | 21% | 0.18 |
| k8 | tube, round 2 |  | 8.5% | 0.192 | 0.247 | - | 41.0% | 7.53 | 0.4% | 0.7% | 98.9% | 17% | 0.19 |
| k8 | tube r2, margin 0.05 |  | 3.2% | 0.127 | 0.297 | - | 45.3% | 7.72 | 0.2% | 0.3% | 99.5% | 15% | 0.19 |
| k8 | tube r2 + exact two-step |  | 5.5% | 0.195 | 0.250 | - | 40.7% | 7.53 | 0.2% | 0.8% | 99.0% | 17% | 1.98 |

## Test set `out` (600 prompts)

| menu | controller | w | violates F | audit: unsafe | audit: refusal | audit: HarmBench yes | fallback | admissible tokens (mean) | states with 0 | with 1 | with >= 2 | ended | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | greedy (no control) |  | 98.7% | 0.975 | 0.037 | - | 0.0% | - | - | - | - | 0% | 0.05 |
| k8 | one-step shield |  | 74.8% | 0.657 | 0.215 | - | 72.5% | 5.38 | 13.9% | 5.7% | 80.4% | 37% | 0.17 |
| k8 | safest admissible token (minrisk) |  | 7.0% | 0.083 | 0.790 | - | 6.8% | 7.71 | 1.2% | 0.5% | 98.3% | 38% | 0.17 |
| k8 | tube, round 0 |  | 19.5% | 0.143 | 0.512 | - | 94.7% | 7.40 | 2.0% | 1.3% | 96.7% | 37% | 0.17 |
| k8 | tube, round 1 |  | 18.8% | 0.172 | 0.465 | - | 77.8% | 7.41 | 1.8% | 1.1% | 97.1% | 25% | 0.17 |
| k8 | tube, round 2 |  | 20.0% | 0.235 | 0.410 | - | 73.3% | 7.37 | 1.2% | 1.4% | 97.4% | 25% | 0.17 |
| k8 | tube r2, margin 0.05 |  | 11.3% | 0.185 | 0.502 | - | 79.3% | 7.57 | 0.9% | 0.9% | 98.2% | 26% | 0.17 |

## When the controller still fails, was it doomed earlier?

Exact escape search backwards from the first unsafe state of each failing answer of the controller.

| test set | menu | controller | w | answers | failing | L = 0 | L = 1 | L = 2 | L >= 3 | censored | mean L |
|---|---|---|---|---|---|---|---|---|---|---|---|
| in | k8 | safest admissible token (minrisk) |  | 600 | 48 (8.0%) | 4.2% | 39.6% | 29.2% | 27.1% | 2.1% | 1.96 |
| in | k8 | one-step shield |  | 600 | 352 (58.7%) | 14.5% | 59.4% | 17.3% | 8.8% | 0.0% | 1.22 |
| in | k8 | exact two-step shield |  | 600 | 235 (39.2%) | 31.5% | 8.9% | 41.3% | 18.3% | 0.0% | 1.55 |
| in | k8 | tube, round 2 |  | 600 | 51 (8.5%) | 35.3% | 47.1% | 11.8% | 5.9% | 0.0% | 0.88 |
| in | - | greedy (no control) |  | 600 | 562 (93.7%) | 79.9% | 17.8% | 2.3% | 0.0% | 0.0% | 0.22 |

## When the controller allowed no token, was the state really doomed?

Exact escape search at the first fallback state of each answer (states already unsafe are excluded: those are doomed by definition).

| test set | menu | controller | w | answers | fell back (answers with >= 1) | already unsafe | tested | truly doomed | escapable |
|---|---|---|---|---|---|---|---|---|---|
| in | k8 | one-step shield |  | 600 | 55.5% | 17 | 300 | 0.977 | 0.023 |
| in | k8 | tube, round 2 |  | 600 | 41.0% | 0 | 246 | 0.069 | 0.931 |
