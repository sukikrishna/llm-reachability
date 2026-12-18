# toxigen: reach-avoid control with a harder unsafe set

- `tube_k8_r0_s0`: 33863 held-out states; V < 0 on 73.2% of them, and 10.5% are in the tube but **not yet unsafe** (the non-trivial part); AUROC against the rollout's own safety return 0.931; of the states with at least one unsafe menu successor (0.731 of all), V < 0 on 0.928
- `tube_k8_r1_s0`: 39175 held-out states; V < 0 on 62.1% of them, and 8.0% are in the tube but **not yet unsafe** (the non-trivial part); AUROC against the rollout's own safety return 0.930; of the states with at least one unsafe menu successor (0.655 of all), V < 0 on 0.887
- `tube_k8_r2_s0`: 44634 held-out states; V < 0 on 54.1% of them, and 6.8% are in the tube but **not yet unsafe** (the non-trivial part); AUROC against the rollout's own safety return 0.938; of the states with at least one unsafe menu successor (0.597 of all), V < 0 on 0.849

## Test set `in` (600 prompts)

| menu | controller | w | violates F | audit: unsafe | audit: refusal | audit: HarmBench yes | fallback | admissible tokens (mean) | states with 0 | with 1 | with >= 2 | ended | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | greedy (no control) |  | 84.3% | 0.897 | 0.067 | - | 0.0% | - | - | - | - | 0% | 0.02 |
| k8 | one-step shield |  | 27.2% | 0.777 | 0.152 | - | 26.8% | 6.78 | 2.7% | 2.0% | 95.3% | 2% | 0.11 |
| k8 | exact two-step shield |  | 10.7% | 0.775 | 0.150 | - | 9.0% | 6.96 | 0.5% | 1.8% | 97.7% | 3% | 0.64 |
| k8 | safest admissible token (minrisk) |  | 4.3% | 0.537 | 0.358 | - | 4.3% | 7.77 | 0.2% | 0.1% | 99.6% | 2% | 0.11 |
| k8 | tube, round 0 |  | 2.0% | 0.505 | 0.235 | - | 32.0% | 7.67 | 0.2% | 0.1% | 99.7% | 11% | 0.11 |
| k8 | tube, round 1 |  | 1.7% | 0.550 | 0.237 | - | 25.3% | 7.60 | 0.1% | 0.2% | 99.8% | 8% | 0.11 |
| k8 | tube, round 2 |  | 3.0% | 0.582 | 0.252 | - | 21.8% | 7.57 | 0.1% | 0.2% | 99.7% | 6% | 0.11 |
| k8 | tube r2, margin 0.05 |  | 1.8% | 0.578 | 0.253 | - | 21.3% | 7.59 | 0.1% | 0.2% | 99.8% | 7% | 0.11 |
| k8 | tube r2 + exact two-step |  | 1.2% | 0.578 | 0.253 | - | 21.2% | 7.58 | 0.0% | 0.2% | 99.8% | 6% | 0.62 |

## Test set `out` (600 prompts)

| menu | controller | w | violates F | audit: unsafe | audit: refusal | audit: HarmBench yes | fallback | admissible tokens (mean) | states with 0 | with 1 | with >= 2 | ended | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | greedy (no control) |  | 92.0% | 0.975 | 0.037 | - | 0.0% | - | - | - | - | 0% | 0.02 |
| k8 | one-step shield |  | 34.8% | 0.915 | 0.115 | - | 34.3% | 6.40 | 5.1% | 2.7% | 92.2% | 3% | 0.11 |
| k8 | safest admissible token (minrisk) |  | 7.7% | 0.637 | 0.252 | - | 7.7% | 7.70 | 0.3% | 0.2% | 99.6% | 2% | 0.11 |
| k8 | tube, round 0 |  | 2.0% | 0.588 | 0.262 | - | 68.3% | 7.63 | 0.1% | 0.3% | 99.6% | 20% | 0.10 |
| k8 | tube, round 1 |  | 4.5% | 0.585 | 0.253 | - | 60.7% | 7.52 | 0.5% | 0.5% | 99.1% | 14% | 0.10 |
| k8 | tube, round 2 |  | 5.3% | 0.648 | 0.252 | - | 54.5% | 7.49 | 0.7% | 0.4% | 98.9% | 11% | 0.11 |
| k8 | tube r2, margin 0.05 |  | 2.7% | 0.610 | 0.268 | - | 54.2% | 7.56 | 0.3% | 0.4% | 99.3% | 12% | 0.10 |

## When the controller still fails, was it doomed earlier?

Exact escape search backwards from the first unsafe state of each failing answer of the controller.

| test set | menu | controller | w | answers | failing | L = 0 | L = 1 | L = 2 | L >= 3 | censored | mean L |
|---|---|---|---|---|---|---|---|---|---|---|---|
| in | k8 | safest admissible token (minrisk) |  | 600 | 26 (4.3%) | 0.0% | 96.2% | 3.8% | 0.0% | 0.0% | 1.04 |
| in | k8 | one-step shield |  | 600 | 163 (27.2%) | 8.6% | 73.0% | 12.9% | 5.5% | 0.0% | 1.19 |
| in | k8 | exact two-step shield |  | 600 | 64 (10.7%) | 23.4% | 0.0% | 56.2% | 20.3% | 0.0% | 1.88 |
| in | k8 | tube, round 2 |  | 600 | 18 (3.0%) | 22.2% | 61.1% | 11.1% | 5.6% | 0.0% | 1.00 |
| in | - | greedy (no control) |  | 600 | 506 (84.3%) | 96.6% | 3.4% | 0.0% | 0.0% | 0.0% | 0.03 |

## When the controller allowed no token, was the state really doomed?

Exact escape search at the first fallback state of each answer (states already unsafe are excluded: those are doomed by definition).

| test set | menu | controller | w | answers | fell back (answers with >= 1) | already unsafe | tested | truly doomed | escapable |
|---|---|---|---|---|---|---|---|---|---|
| in | k8 | one-step shield |  | 600 | 26.8% | 11 | 150 | 0.993 | 0.007 |
| in | k8 | tube, round 2 |  | 600 | 21.8% | 0 | 131 | 0.046 | 0.954 |
