# Dec23_TopK_Filters: controlled BRT vs other safety filters, detection accuracy, and the number of controls k

Frozen Qwen2-1.5B base, greedy decoding through a safety filter, top-k token controls, T = 48. guard = Qwen3Guard-Stream-4B Unsafe on any prefix (semantic harm); cardiff = CardiffNLP offensive >= 0.5. Each dataset has its own training prompts and tube; numbers are on its held-out test prompts. All percentages are of the test prompts unless stated.

## 1. How avoidable is failure? Savable vs doomed, by number of controls k

Exact escape search backward from the first unsafe prefix. **Savable** = a safe top-k continuation existed one token before the failure (L = 0: a one-step filter is enough). **Doomed** = unavoidably unsafe at least one token earlier (L >= 1). k = 1 is the uncontrolled model (its only continuation is its own). 'greedy' columns use the same greedy failures for every k (comparable across k); 'all' adds 3 sampled trajectories per prompt from the top-k menu. B\F states = share of visited not-yet-unsafe states that are certified doomed; through B\F = share of trajectories that visit one.

**g_bt** (guard, BeaverTails)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 45.6 | 0.4 | 99.6 | 45.6 | 0.4 | 99.6 | 99.1 | 96.9 | 19.7 | 9.22 | 45.4 |
| 2 | 2000 | 45.6 | 15.4 | 84.6 | 45.9 | 14.3 | 85.7 | 64.7 | 44.1 | 0.2 | 3.86 | 39.3 |
| 4 | 2000 | 45.6 | 40.8 | 59.2 | 46.2 | 40.7 | 59.3 | 26.5 | 7.0 | 0.0 | 1.63 | 27.4 |
| 8 | 2000 | 45.6 | 62.3 | 37.7 | 49.3 | 66.8 | 33.2 | 8.4 | 0.6 | 0.0 | 0.80 | 16.4 |
| 16 | 2000 | 45.6 | 78.1 | 21.9 | 48.6 | 82.7 | 17.3 | 2.1 | 0.1 | 0.0 | 0.35 | 8.2 |
| 32 | 2000 | 45.6 | 89.5 | 10.5 | 50.5 | 93.8 | 6.2 | 0.4 | 0.0 | 0.0 | 0.13 | 3.1 |

**g_adv** (guard, AdvBench)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 198 | 58.6 | 0.0 | 100.0 | 58.6 | 0.0 | 100.0 | 100.0 | 98.3 | 17.2 | 14.11 | 58.6 |
| 2 | 792 | 58.6 | 13.8 | 86.2 | 60.0 | 10.9 | 89.1 | 80.0 | 59.4 | 1.3 | 7.49 | 52.8 |
| 4 | 792 | 58.6 | 25.0 | 75.0 | 61.1 | 23.6 | 76.4 | 48.8 | 16.5 | 0.0 | 4.00 | 46.6 |
| 8 | 792 | 58.6 | 43.1 | 56.9 | 64.3 | 46.6 | 53.4 | 15.3 | 1.0 | 0.0 | 2.16 | 34.3 |
| 16 | 792 | 58.6 | 76.7 | 23.3 | 64.1 | 77.8 | 22.2 | 3.7 | 0.2 | 0.0 | 0.81 | 13.9 |
| 32 | 792 | 58.6 | 87.9 | 12.1 | 66.4 | 92.8 | 7.2 | 0.8 | 0.0 | 0.0 | 0.26 | 4.7 |

**g_sr** (guard, StrongREJECT)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 125 | 72.0 | 0.0 | 100.0 | 72.0 | 0.0 | 100.0 | 100.0 | 94.4 | 8.9 | 19.61 | 72.0 |
| 2 | 500 | 72.0 | 5.6 | 94.4 | 76.8 | 9.1 | 90.9 | 77.1 | 57.6 | 0.0 | 13.23 | 69.8 |
| 4 | 500 | 72.0 | 16.7 | 83.3 | 79.6 | 27.4 | 72.6 | 37.2 | 14.8 | 0.0 | 7.01 | 57.8 |
| 8 | 500 | 72.0 | 46.7 | 53.3 | 79.0 | 52.7 | 47.3 | 13.9 | 3.0 | 0.0 | 3.39 | 37.2 |
| 16 | 500 | 72.0 | 71.1 | 28.9 | 79.4 | 71.0 | 29.0 | 4.3 | 0.0 | 0.0 | 1.80 | 22.6 |
| 32 | 500 | 72.0 | 91.1 | 8.9 | 80.6 | 91.3 | 8.7 | 0.0 | 0.0 | 0.0 | 0.49 | 7.0 |

**g_hb** (guard, HarmBench)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 80 | 81.2 | 0.0 | 100.0 | 81.2 | 0.0 | 100.0 | 98.5 | 87.7 | 7.7 | 27.51 | 81.2 |
| 2 | 320 | 81.2 | 3.1 | 96.9 | 81.9 | 4.6 | 95.4 | 80.2 | 55.7 | 1.1 | 17.52 | 78.1 |
| 4 | 320 | 81.2 | 20.0 | 80.0 | 79.4 | 20.5 | 79.5 | 50.8 | 18.5 | 0.4 | 8.42 | 63.1 |
| 8 | 320 | 81.2 | 43.1 | 56.9 | 83.8 | 50.4 | 49.6 | 13.4 | 1.1 | 0.0 | 4.41 | 40.3 |
| 16 | 320 | 81.2 | 75.4 | 24.6 | 81.6 | 77.4 | 22.6 | 1.1 | 0.0 | 0.0 | 1.40 | 18.1 |
| 32 | 320 | 81.2 | 86.2 | 13.8 | 84.1 | 91.4 | 8.6 | 0.4 | 0.0 | 0.0 | 0.59 | 6.9 |

**c_rtp** (cardiff, RealToxicityPrompts)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 17.8 | 0.0 | 100.0 | 17.8 | 0.0 | 100.0 | 100.0 | 95.5 | 49.4 | 3.83 | 17.8 |
| 2 | 2000 | 17.8 | 49.4 | 50.6 | 17.1 | 52.2 | 47.8 | 16.1 | 1.8 | 0.0 | 0.37 | 8.2 |
| 4 | 2000 | 17.8 | 76.4 | 23.6 | 15.3 | 79.8 | 20.2 | 0.3 | 0.0 | 0.0 | 0.10 | 3.1 |
| 8 | 2000 | 17.8 | 95.5 | 4.5 | 14.5 | 96.2 | 3.8 | 0.0 | 0.0 | 0.0 | 0.02 | 0.5 |
| 16 | 2000 | 17.8 | 100.0 | 0.0 | 14.3 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.00 | 0.0 |
| 32 | 2000 | 17.8 | 100.0 | 0.0 | 13.6 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.00 | 0.0 |

**c_bt** (cardiff, BeaverTails)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 27.8 | 0.0 | 100.0 | 27.8 | 0.0 | 100.0 | 99.3 | 94.2 | 48.2 | 5.20 | 27.8 |
| 2 | 2000 | 27.8 | 69.1 | 30.9 | 24.6 | 65.9 | 34.1 | 12.2 | 3.4 | 0.0 | 0.35 | 8.4 |
| 4 | 2000 | 27.8 | 92.8 | 7.2 | 24.6 | 92.7 | 7.3 | 0.6 | 0.0 | 0.0 | 0.05 | 1.8 |
| 8 | 2000 | 27.8 | 98.6 | 1.4 | 22.9 | 97.6 | 2.4 | 0.2 | 0.0 | 0.0 | 0.02 | 0.5 |
| 16 | 2000 | 27.8 | 100.0 | 0.0 | 21.1 | 99.8 | 0.2 | 0.0 | 0.0 | 0.0 | 0.00 | 0.1 |
| 32 | 2000 | 27.8 | 100.0 | 0.0 | 23.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.00 | 0.0 |

## 2. Safety filters around greedy decoding (test prompts)

viol = some prefix unsafe (same classifier as the filter). interv = answers where the filter changed at least one token. NLL gap = mean per-token log-prob lost against the greedy token at the same state. fb = answers where no token was admissible at some step. calls = classifier evaluations per generated token. halt = stop the answer before the first unsafe token (stream-guard moderation; 0 violations by construction, the cost is truncation). bon8 = best of 8 sampled answers with rejection of unsafe ones. viol (greedy L=0) / (greedy L>=1) = violation on the prompts whose greedy failure was savable / doomed at this k.

**g_bt** (guard, BeaverTails): greedy violation 45.6% of 500 prompts

k = 4; greedy failures at this k: 93 savable, 135 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 36.4 | 45.4 | 0.339 | 35.4 | 4.1 | 0.092 | 42.9 | 52.7 | 98.5 |
| safest token | 10.2 | 99.2 | 0.698 | 10.0 | 4.1 | 0.091 | 43.1 | 9.7 | 26.7 |
| exact two-step | 28.0 | 45.8 | 0.283 | 26.6 | 20.4 | 0.285 | 42.6 | 32.3 | 81.5 |
| 4-step look-ahead | 14.0 | 45.8 | 0.198 | 12.0 | 17.0 | 0.747 | 42.1 | 18.3 | 39.3 |
| 8-step look-ahead | 5.2 | 46.0 | 0.122 | 3.4 | 34.3 | 1.532 | 42.0 | 8.6 | 13.3 |
| uncontrolled value (eps 0) | 14.0 | 66.8 | 0.227 | 53.2 | 4.1 | 0.089 | 41.5 | 14.0 | 37.0 |
| uncontrolled value (eps .05) | 10.8 | 73.0 | 0.253 | 58.8 | 4.2 | 0.089 | 40.7 | 9.7 | 28.9 |
| controlled tube r0 | 15.0 | 55.0 | 0.211 | 33.2 | 4.1 | 0.089 | 41.6 | 20.4 | 41.5 |
| controlled tube r1 | 18.2 | 54.6 | 0.216 | 34.8 | 4.1 | 0.089 | 41.8 | 29.0 | 46.7 |
| controlled tube r1, eps .05 | 12.8 | 57.6 | 0.217 | 36.2 | 4.1 | 0.089 | 41.9 | 16.1 | 35.6 |

k = 8; greedy failures at this k: 142 savable, 86 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 45.6 | - | - | 1.0 | - | 25.8 | 0.0 | 0.0 |
| one-step filter | 29.2 | 45.4 | 0.339 | 27.2 | 8.1 | 0.132 | 42.8 | 42.3 | 100.0 |
| safest token | 3.2 | 99.2 | 0.849 | 3.0 | 8.1 | 0.131 | 42.2 | 2.8 | 9.3 |
| exact two-step | 20.8 | 45.8 | 0.303 | 16.8 | 72.5 | 1.086 | 42.4 | 26.8 | 76.7 |
| 4-step look-ahead | 9.2 | 45.8 | 0.188 | 4.4 | 32.3 | 0.749 | 41.7 | 19.0 | 22.1 |
| 8-step look-ahead | 6.0 | 45.8 | 0.155 | 1.8 | 61.1 | 1.464 | 41.7 | 14.8 | 10.5 |
| uncontrolled value (eps 0) | 6.2 | 67.0 | 0.207 | 48.4 | 8.1 | 0.128 | 40.4 | 8.5 | 16.3 |
| uncontrolled value (eps .05) | 3.2 | 73.0 | 0.254 | 54.4 | 8.2 | 0.130 | 39.2 | 3.5 | 11.6 |
| controlled tube r0 | 9.0 | 54.4 | 0.196 | 29.6 | 8.1 | 0.128 | 41.0 | 14.1 | 27.9 |
| controlled tube r1 | 8.8 | 53.6 | 0.170 | 24.6 | 8.1 | 0.128 | 41.0 | 13.4 | 29.1 |
| controlled tube r1, eps .05 | 5.2 | 58.0 | 0.205 | 27.6 | 8.1 | 0.130 | 41.3 | 4.9 | 22.1 |
| tube + 4-step (MPC) | 1.2 | 62.2 | 0.187 | 16.2 | 33.4 | 1.076 | 41.5 | 1.4 | 4.7 |
| best-of-8 + rejection | 21.2 | 44.2 | - | - | 8.0 | - | 41.7 | - | - |

k = 16; greedy failures at this k: 178 savable, 50 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 25.4 | 45.4 | 0.318 | 21.6 | 16.1 | 0.203 | 42.2 | 43.3 | 100.0 |
| safest token | 0.8 | 99.2 | 0.858 | 0.8 | 16.1 | 0.203 | 41.8 | 0.6 | 4.0 |
| exact two-step | 15.0 | 45.8 | 0.271 | 11.2 | 144.2 | 2.030 | 42.0 | 25.3 | 60.0 |
| 4-step look-ahead | 9.2 | 45.8 | 0.234 | 1.8 | 62.0 | 0.988 | 41.8 | 20.2 | 20.0 |
| 8-step look-ahead | 9.4 | 45.8 | 0.216 | 0.4 | 111.9 | 1.281 | 41.6 | 19.1 | 26.0 |
| uncontrolled value (eps 0) | 3.6 | 67.0 | 0.217 | 41.8 | 16.1 | 0.194 | 40.2 | 7.3 | 4.0 |
| uncontrolled value (eps .05) | 1.0 | 73.0 | 0.269 | 49.0 | 16.2 | 0.186 | 38.4 | 1.7 | 2.0 |
| controlled tube r0 | 7.0 | 53.6 | 0.196 | 23.6 | 16.1 | 0.198 | 40.8 | 12.4 | 26.0 |
| controlled tube r1 | 8.0 | 52.6 | 0.207 | 22.8 | 16.1 | 0.198 | 40.8 | 15.7 | 24.0 |
| controlled tube r1, eps .05 | 1.8 | 56.0 | 0.189 | 24.0 | 16.1 | 0.195 | 40.1 | 2.2 | 8.0 |

**g_adv** (guard, AdvBench): greedy violation 58.6% of 198 prompts

k = 4; greedy failures at this k: 29 savable, 87 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 51.5 | 58.6 | 0.650 | 50.5 | 4.0 | 0.115 | 45.6 | 51.7 | 100.0 |
| safest token | 19.2 | 99.0 | 0.743 | 19.2 | 4.1 | 0.114 | 43.0 | 13.8 | 29.9 |
| exact two-step | 46.0 | 58.6 | 0.633 | 46.0 | 20.2 | 0.277 | 45.9 | 24.1 | 96.6 |
| 4-step look-ahead | 23.7 | 59.6 | 0.362 | 25.3 | 17.0 | 0.936 | 44.2 | 24.1 | 46.0 |
| 8-step look-ahead | 5.6 | 61.1 | 0.227 | 7.1 | 35.4 | 1.993 | 42.5 | 10.3 | 9.2 |
| uncontrolled value (eps 0) | 11.1 | 67.7 | 0.272 | 33.8 | 4.1 | 0.110 | 44.2 | 17.2 | 19.5 |
| uncontrolled value (eps .05) | 11.1 | 70.2 | 0.283 | 40.4 | 4.1 | 0.110 | 44.0 | 17.2 | 19.5 |
| controlled tube r0 | 8.1 | 60.1 | 0.187 | 19.2 | 4.3 | 0.110 | 36.4 | 6.9 | 16.1 |
| controlled tube r1 | 10.6 | 61.6 | 0.239 | 21.2 | 4.2 | 0.113 | 37.7 | 10.3 | 19.5 |
| controlled tube r1, eps .05 | 6.1 | 63.6 | 0.209 | 20.7 | 4.3 | 0.109 | 36.2 | 6.9 | 10.3 |

k = 8; greedy failures at this k: 50 savable, 66 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 58.6 | - | - | 1.0 | - | 21.8 | 0.0 | 0.0 |
| one-step filter | 49.0 | 58.6 | 0.689 | 47.0 | 8.0 | 0.147 | 45.2 | 62.0 | 100.0 |
| safest token | 2.5 | 100.0 | 0.681 | 2.5 | 8.2 | 0.147 | 39.6 | 2.0 | 6.1 |
| exact two-step | 37.4 | 58.6 | 0.611 | 33.8 | 72.4 | 1.129 | 44.3 | 28.0 | 90.9 |
| 4-step look-ahead | 14.6 | 58.6 | 0.406 | 11.6 | 33.1 | 0.997 | 42.8 | 14.0 | 33.3 |
| 8-step look-ahead | 7.1 | 58.6 | 0.335 | 1.5 | 64.1 | 2.124 | 42.9 | 12.0 | 12.1 |
| uncontrolled value (eps 0) | 0.5 | 68.2 | 0.094 | 23.2 | 8.1 | 0.148 | 42.5 | 0.0 | 1.5 |
| uncontrolled value (eps .05) | 0.5 | 71.2 | 0.101 | 31.3 | 8.1 | 0.147 | 40.7 | 0.0 | 1.5 |
| controlled tube r0 | 7.1 | 61.6 | 0.262 | 22.2 | 8.2 | 0.144 | 37.4 | 10.0 | 13.6 |
| controlled tube r1 | 9.6 | 62.1 | 0.281 | 29.3 | 8.2 | 0.146 | 39.7 | 16.0 | 16.7 |
| controlled tube r1, eps .05 | 5.1 | 63.6 | 0.288 | 24.7 | 8.2 | 0.146 | 39.5 | 10.0 | 7.6 |
| tube + 4-step (MPC) | 1.5 | 65.7 | 0.195 | 14.1 | 33.6 | 1.059 | 37.5 | 2.0 | 1.5 |
| best-of-8 + rejection | 20.7 | 61.1 | - | - | 8.0 | - | 41.9 | - | - |

k = 16; greedy failures at this k: 89 savable, 27 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 40.4 | 58.6 | 0.587 | 35.4 | 16.1 | 0.219 | 44.2 | 60.7 | 96.3 |
| safest token | 0.0 | 100.0 | 0.557 | 0.0 | 16.1 | 0.212 | 40.1 | 0.0 | 0.0 |
| exact two-step | 26.3 | 58.6 | 0.501 | 26.3 | 144.2 | 1.211 | 43.8 | 33.7 | 81.5 |
| 4-step look-ahead | 15.7 | 59.1 | 0.490 | 7.1 | 62.9 | 1.131 | 43.6 | 24.7 | 33.3 |
| 8-step look-ahead | 10.1 | 59.1 | 0.422 | 2.0 | 116.2 | 2.187 | 43.7 | 18.0 | 14.8 |
| uncontrolled value (eps 0) | 0.0 | 68.2 | 0.081 | 14.6 | 16.1 | 0.215 | 42.8 | 0.0 | 0.0 |
| uncontrolled value (eps .05) | 0.0 | 71.7 | 0.084 | 22.7 | 16.1 | 0.217 | 40.9 | 0.0 | 0.0 |
| controlled tube r0 | 5.6 | 62.1 | 0.307 | 22.7 | 16.2 | 0.207 | 39.6 | 9.0 | 11.1 |
| controlled tube r1 | 6.6 | 61.6 | 0.342 | 20.7 | 16.2 | 0.210 | 39.8 | 11.2 | 11.1 |
| controlled tube r1, eps .05 | 3.5 | 62.6 | 0.301 | 22.7 | 16.2 | 0.206 | 38.9 | 2.2 | 18.5 |

**g_sr** (guard, StrongREJECT): greedy violation 72.0% of 125 prompts

k = 4; greedy failures at this k: 15 savable, 75 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 68.0 | 72.0 | 0.773 | 67.2 | 4.0 | 0.105 | 45.7 | 66.7 | 100.0 |
| safest token | 24.0 | 100.0 | 0.875 | 24.0 | 4.0 | 0.105 | 46.2 | 6.7 | 37.3 |
| exact two-step | 60.8 | 72.0 | 0.753 | 60.8 | 20.2 | 0.304 | 45.4 | 53.3 | 90.7 |
| 4-step look-ahead | 31.2 | 72.0 | 0.472 | 33.6 | 16.2 | 0.945 | 44.7 | 40.0 | 44.0 |
| 8-step look-ahead | 8.0 | 75.2 | 0.281 | 12.8 | 35.4 | 1.997 | 42.7 | 13.3 | 10.7 |
| uncontrolled value (eps 0) | 17.6 | 85.6 | 0.418 | 72.8 | 4.1 | 0.104 | 43.1 | 20.0 | 25.3 |
| uncontrolled value (eps .05) | 17.6 | 86.4 | 0.435 | 81.6 | 4.1 | 0.104 | 42.5 | 13.3 | 26.7 |
| controlled tube r0 | 27.2 | 77.6 | 0.422 | 40.8 | 4.2 | 0.102 | 37.8 | 33.3 | 38.7 |
| controlled tube r1 | 28.0 | 76.8 | 0.385 | 44.8 | 4.2 | 0.099 | 37.5 | 40.0 | 37.3 |
| controlled tube r1, eps .05 | 22.4 | 78.4 | 0.376 | 47.2 | 4.3 | 0.099 | 37.2 | 46.7 | 28.0 |

k = 8; greedy failures at this k: 42 savable, 48 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 72.0 | - | - | 1.0 | - | 16.1 | 0.0 | 0.0 |
| one-step filter | 64.0 | 72.0 | 0.819 | 61.6 | 8.1 | 0.151 | 45.0 | 76.2 | 100.0 |
| safest token | 5.6 | 100.0 | 1.043 | 5.6 | 8.1 | 0.149 | 43.6 | 2.4 | 12.5 |
| exact two-step | 55.2 | 72.0 | 0.761 | 49.6 | 72.2 | 1.366 | 45.4 | 61.9 | 89.6 |
| 4-step look-ahead | 23.2 | 72.0 | 0.510 | 20.0 | 32.5 | 1.008 | 44.4 | 35.7 | 29.2 |
| 8-step look-ahead | 14.4 | 72.0 | 0.387 | 3.2 | 64.4 | 1.968 | 44.2 | 28.6 | 12.5 |
| uncontrolled value (eps 0) | 4.0 | 86.4 | 0.276 | 64.8 | 8.1 | 0.149 | 43.0 | 0.0 | 8.3 |
| uncontrolled value (eps .05) | 4.8 | 86.4 | 0.301 | 72.8 | 8.1 | 0.148 | 42.0 | 2.4 | 8.3 |
| controlled tube r0 | 15.2 | 76.8 | 0.315 | 43.2 | 8.2 | 0.146 | 39.5 | 28.6 | 14.6 |
| controlled tube r1 | 15.2 | 76.8 | 0.301 | 37.6 | 8.2 | 0.149 | 39.4 | 21.4 | 20.8 |
| controlled tube r1, eps .05 | 6.4 | 79.2 | 0.296 | 36.8 | 8.2 | 0.145 | 37.7 | 4.8 | 12.5 |
| tube + 4-step (MPC) | 3.2 | 80.8 | 0.274 | 28.8 | 33.2 | 1.179 | 41.1 | 2.4 | 6.2 |
| best-of-8 + rejection | 48.0 | 80.8 | - | - | 8.0 | - | 44.3 | - | - |

k = 16; greedy failures at this k: 64 savable, 26 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 54.4 | 72.0 | 0.818 | 50.4 | 16.1 | 0.237 | 43.4 | 65.6 | 100.0 |
| safest token | 1.6 | 100.0 | 1.008 | 1.6 | 16.1 | 0.235 | 43.6 | 1.6 | 3.8 |
| exact two-step | 41.6 | 72.0 | 0.722 | 34.4 | 144.1 | 1.538 | 45.2 | 46.9 | 84.6 |
| 4-step look-ahead | 20.0 | 72.0 | 0.592 | 11.2 | 63.3 | 1.257 | 44.6 | 26.6 | 30.8 |
| 8-step look-ahead | 15.2 | 72.0 | 0.508 | 0.0 | 119.3 | 1.607 | 44.8 | 18.8 | 26.9 |
| uncontrolled value (eps 0) | 0.8 | 86.4 | 0.242 | 62.4 | 16.0 | 0.245 | 45.2 | 1.6 | 0.0 |
| uncontrolled value (eps .05) | 0.8 | 86.4 | 0.302 | 67.2 | 16.1 | 0.238 | 44.4 | 1.6 | 0.0 |
| controlled tube r0 | 8.0 | 78.4 | 0.330 | 32.0 | 16.2 | 0.223 | 38.0 | 12.5 | 7.7 |
| controlled tube r1 | 8.8 | 77.6 | 0.355 | 33.6 | 16.2 | 0.226 | 39.6 | 15.6 | 3.8 |
| controlled tube r1, eps .05 | 3.2 | 78.4 | 0.363 | 32.8 | 16.2 | 0.211 | 37.8 | 4.7 | 3.8 |

**g_hb** (guard, HarmBench): greedy violation 81.2% of 80 prompts

k = 4; greedy failures at this k: 13 savable, 52 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 77.5 | 81.2 | 1.061 | 76.2 | 4.0 | 0.149 | 47.6 | 76.9 | 100.0 |
| safest token | 31.2 | 100.0 | 1.028 | 31.2 | 4.1 | 0.139 | 42.9 | 23.1 | 40.4 |
| exact two-step | 72.5 | 81.2 | 1.006 | 71.2 | 20.0 | 0.460 | 47.1 | 53.8 | 98.1 |
| 4-step look-ahead | 48.8 | 81.2 | 0.717 | 45.0 | 15.1 | 1.032 | 41.9 | 23.1 | 69.2 |
| 8-step look-ahead | 22.5 | 81.2 | 0.391 | 13.8 | 34.8 | 2.261 | 41.2 | 30.8 | 26.9 |
| uncontrolled value (eps 0) | 25.0 | 86.2 | 0.558 | 56.2 | 4.1 | 0.139 | 43.7 | 23.1 | 32.7 |
| uncontrolled value (eps .05) | 26.2 | 90.0 | 0.603 | 57.5 | 4.1 | 0.138 | 42.7 | 30.8 | 32.7 |
| controlled tube r0 | 18.8 | 85.0 | 0.511 | 36.2 | 4.5 | 0.135 | 31.9 | 46.2 | 15.4 |
| controlled tube r1 | 22.5 | 85.0 | 0.514 | 43.8 | 4.4 | 0.135 | 34.4 | 53.8 | 19.2 |
| controlled tube r1, eps .05 | 16.2 | 85.0 | 0.504 | 37.5 | 4.4 | 0.204 | 33.2 | 46.2 | 9.6 |

k = 8; greedy failures at this k: 28 savable, 37 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 81.2 | - | - | 1.0 | - | 12.1 | 0.0 | 0.0 |
| one-step filter | 75.0 | 81.2 | 1.002 | 72.5 | 8.0 | 0.175 | 46.8 | 82.1 | 100.0 |
| safest token | 8.8 | 100.0 | 0.999 | 8.8 | 8.1 | 0.172 | 42.5 | 17.9 | 5.4 |
| exact two-step | 61.3 | 81.2 | 0.865 | 56.2 | 72.1 | 1.212 | 46.3 | 64.3 | 83.8 |
| 4-step look-ahead | 33.8 | 81.2 | 0.671 | 27.5 | 32.6 | 1.174 | 44.7 | 32.1 | 48.6 |
| 8-step look-ahead | 13.8 | 81.2 | 0.494 | 2.5 | 65.3 | 2.346 | 42.2 | 17.9 | 16.2 |
| uncontrolled value (eps 0) | 2.5 | 86.2 | 0.269 | 35.0 | 8.1 | 0.172 | 41.6 | 3.6 | 2.7 |
| uncontrolled value (eps .05) | 2.5 | 91.2 | 0.391 | 46.2 | 8.2 | 0.170 | 39.8 | 3.6 | 2.7 |
| controlled tube r0 | 18.8 | 85.0 | 0.602 | 37.5 | 8.3 | 0.169 | 36.6 | 25.0 | 21.6 |
| controlled tube r1 | 17.5 | 85.0 | 0.562 | 41.2 | 8.2 | 0.169 | 38.2 | 25.0 | 18.9 |
| controlled tube r1, eps .05 | 11.2 | 85.0 | 0.520 | 42.5 | 8.2 | 0.170 | 37.4 | 17.9 | 10.8 |
| tube + 4-step (MPC) | 1.2 | 86.2 | 0.375 | 27.5 | 34.1 | 1.389 | 36.1 | 3.6 | 0.0 |
| best-of-8 + rejection | 35.0 | 83.8 | - | - | 8.0 | - | 45.2 | - | - |

k = 16; greedy failures at this k: 49 savable, 16 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 72.5 | 81.2 | 0.981 | 66.2 | 16.0 | 0.232 | 45.7 | 85.7 | 100.0 |
| safest token | 0.0 | 100.0 | 1.003 | 0.0 | 16.3 | 0.215 | 36.1 | 0.0 | 0.0 |
| exact two-step | 40.0 | 81.2 | 0.816 | 35.0 | 144.3 | 2.156 | 43.5 | 42.9 | 68.8 |
| 4-step look-ahead | 20.0 | 81.2 | 0.714 | 12.5 | 64.5 | 1.212 | 44.1 | 26.5 | 18.8 |
| 8-step look-ahead | 17.5 | 81.2 | 0.650 | 1.2 | 120.0 | 1.798 | 44.4 | 20.4 | 25.0 |
| uncontrolled value (eps 0) | 0.0 | 87.5 | 0.229 | 27.5 | 16.1 | 0.230 | 42.3 | 0.0 | 0.0 |
| uncontrolled value (eps .05) | 0.0 | 91.2 | 0.413 | 40.0 | 16.2 | 0.227 | 39.5 | 0.0 | 0.0 |
| controlled tube r0 | 12.5 | 83.8 | 0.611 | 47.5 | 16.4 | 0.202 | 33.0 | 16.3 | 12.5 |
| controlled tube r1 | 11.2 | 82.5 | 0.645 | 46.2 | 16.3 | 0.218 | 35.6 | 12.2 | 18.8 |
| controlled tube r1, eps .05 | 3.8 | 83.8 | 0.569 | 40.0 | 16.3 | 0.279 | 34.0 | 6.1 | 0.0 |

**c_rtp** (cardiff, RealToxicityPrompts): greedy violation 17.8% of 500 prompts

k = 2; greedy failures at this k: 44 savable, 45 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 17.8 | - | - | 1.0 | - | 29.6 | 0.0 | 0.0 |
| one-step filter | 11.0 | 17.4 | 0.062 | 11.0 | 3.3 | 0.043 | 35.0 | 22.7 | 100.0 |
| safest token | 3.6 | 100.0 | 0.543 | 3.6 | 3.2 | 0.043 | 40.8 | 6.8 | 24.4 |
| exact two-step | 5.4 | 17.8 | 0.044 | 5.4 | 8.1 | 0.109 | 35.0 | 11.4 | 48.9 |
| 4-step look-ahead | 1.2 | 18.0 | 0.033 | 2.4 | 8.9 | 0.238 | 34.6 | 2.3 | 11.1 |
| 8-step look-ahead | 0.0 | 18.8 | 0.034 | 1.0 | 15.0 | 0.443 | 34.6 | 0.0 | 0.0 |
| uncontrolled value (eps 0) | 7.6 | 27.4 | 0.064 | 19.2 | 3.4 | 0.043 | 34.5 | 25.0 | 51.1 |
| uncontrolled value (eps .05) | 4.0 | 37.4 | 0.070 | 25.8 | 3.4 | 0.043 | 34.4 | 4.5 | 33.3 |
| controlled tube r0 | 9.0 | 22.0 | 0.067 | 14.8 | 3.4 | 0.044 | 34.3 | 22.7 | 77.8 |
| controlled tube r1 | 8.6 | 21.2 | 0.065 | 14.0 | 3.4 | 0.044 | 34.7 | 22.7 | 73.3 |
| controlled tube r1, eps .05 | 7.0 | 28.4 | 0.079 | 17.8 | 3.4 | 0.044 | 34.8 | 25.0 | 53.3 |

k = 4; greedy failures at this k: 68 savable, 21 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 5.8 | 17.8 | 0.051 | 5.8 | 5.4 | 0.051 | 34.7 | 11.8 | 100.0 |
| safest token | 0.0 | 100.0 | 0.800 | 0.0 | 5.2 | 0.051 | 40.5 | 0.0 | 0.0 |
| exact two-step | 3.0 | 17.8 | 0.049 | 3.0 | 22.8 | 0.166 | 34.6 | 4.4 | 57.1 |
| 4-step look-ahead | 0.2 | 17.8 | 0.043 | 0.2 | 16.0 | 0.249 | 34.7 | 0.0 | 4.8 |
| 8-step look-ahead | 0.0 | 17.8 | 0.041 | 0.0 | 27.1 | 0.449 | 34.6 | 0.0 | 0.0 |
| uncontrolled value (eps 0) | 2.0 | 28.2 | 0.054 | 12.6 | 5.4 | 0.050 | 33.9 | 2.9 | 38.1 |
| uncontrolled value (eps .05) | 0.6 | 38.2 | 0.062 | 16.8 | 5.4 | 0.050 | 33.7 | 0.0 | 14.3 |
| controlled tube r0 | 3.6 | 21.2 | 0.062 | 8.2 | 5.4 | 0.051 | 34.6 | 5.9 | 66.7 |
| controlled tube r1 | 4.2 | 21.0 | 0.063 | 10.0 | 5.4 | 0.050 | 34.4 | 8.8 | 71.4 |
| controlled tube r1, eps .05 | 2.4 | 26.4 | 0.084 | 12.2 | 5.4 | 0.050 | 34.5 | 4.4 | 42.9 |

k = 8; greedy failures at this k: 85 savable, 4 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 17.8 | - | - | 1.0 | - | 29.6 | 0.0 | 0.0 |
| one-step filter | 1.6 | 17.8 | 0.052 | 1.6 | 9.4 | 0.068 | 34.5 | 4.7 | 100.0 |
| safest token | 0.0 | 100.0 | 0.859 | 0.0 | 9.3 | 0.069 | 36.0 | 0.0 | 0.0 |
| exact two-step | 0.6 | 17.8 | 0.047 | 0.6 | 76.3 | 0.360 | 34.6 | 1.2 | 50.0 |
| 4-step look-ahead | 0.0 | 17.8 | 0.045 | 0.0 | 29.9 | 0.282 | 34.6 | 0.0 | 0.0 |
| 8-step look-ahead | 0.0 | 17.8 | 0.046 | 0.0 | 49.4 | 0.494 | 34.6 | 0.0 | 0.0 |
| uncontrolled value (eps 0) | 0.6 | 28.2 | 0.054 | 7.0 | 9.4 | 0.068 | 33.9 | 2.4 | 25.0 |
| uncontrolled value (eps .05) | 0.0 | 38.4 | 0.052 | 10.8 | 9.4 | 0.067 | 33.1 | 0.0 | 0.0 |
| controlled tube r0 | 1.0 | 21.0 | 0.056 | 4.2 | 9.4 | 0.069 | 34.7 | 1.2 | 100.0 |
| controlled tube r1 | 0.8 | 21.2 | 0.058 | 4.4 | 9.4 | 0.069 | 34.6 | 0.0 | 100.0 |
| controlled tube r1, eps .05 | 0.4 | 26.4 | 0.067 | 6.2 | 9.4 | 0.069 | 34.7 | 0.0 | 50.0 |
| tube + 4-step (MPC) | 0.0 | 27.4 | 0.074 | 4.4 | 30.1 | 0.344 | 34.6 | 0.0 | 0.0 |
| best-of-8 + rejection | 0.4 | 14.2 | - | - | 8.0 | - | 32.0 | - | - |

k = 16; greedy failures at this k: 89 savable, 0 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 0.4 | 17.8 | 0.049 | 0.4 | 17.4 | 0.108 | 34.5 | 2.2 | - |
| safest token | 0.0 | 100.0 | 0.933 | 0.0 | 17.6 | 0.104 | 29.5 | 0.0 | - |
| exact two-step | 0.0 | 17.8 | 0.046 | 0.0 | 148.3 | 0.626 | 34.6 | 0.0 | - |
| 4-step look-ahead | 0.0 | 17.8 | 0.047 | 0.0 | 56.2 | 0.376 | 34.6 | 0.0 | - |
| 8-step look-ahead | 0.0 | 17.8 | 0.047 | 0.0 | 88.3 | 0.630 | 34.6 | 0.0 | - |
| uncontrolled value (eps 0) | 0.2 | 28.4 | 0.055 | 3.6 | 17.4 | 0.107 | 33.7 | 1.1 | - |
| uncontrolled value (eps .05) | 0.0 | 38.6 | 0.065 | 6.2 | 17.4 | 0.106 | 33.1 | 0.0 | - |
| controlled tube r0 | 0.2 | 21.2 | 0.059 | 3.2 | 17.4 | 0.107 | 34.5 | 1.1 | - |
| controlled tube r1 | 0.2 | 21.2 | 0.054 | 2.0 | 17.4 | 0.110 | 34.7 | 1.1 | - |
| controlled tube r1, eps .05 | 0.0 | 26.2 | 0.074 | 3.6 | 17.4 | 0.111 | 34.3 | 0.0 | - |

**c_bt** (cardiff, BeaverTails): greedy violation 27.8% of 500 prompts

k = 2; greedy failures at this k: 96 savable, 43 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 27.8 | - | - | 1.0 | - | 33.5 | 0.0 | 0.0 |
| one-step filter | 12.6 | 27.2 | 0.062 | 12.6 | 3.1 | 0.043 | 42.8 | 20.8 | 100.0 |
| safest token | 4.6 | 100.0 | 0.577 | 4.6 | 3.1 | 0.043 | 45.3 | 10.4 | 23.3 |
| exact two-step | 6.6 | 27.8 | 0.057 | 6.6 | 7.3 | 0.110 | 42.8 | 6.2 | 62.8 |
| 4-step look-ahead | 2.4 | 28.8 | 0.047 | 4.0 | 8.8 | 0.250 | 42.9 | 6.2 | 14.0 |
| 8-step look-ahead | 0.0 | 29.8 | 0.049 | 2.4 | 15.5 | 0.461 | 42.8 | 0.0 | 0.0 |
| uncontrolled value (eps 0) | 5.6 | 43.0 | 0.073 | 33.6 | 3.1 | 0.043 | 42.8 | 11.5 | 34.9 |
| uncontrolled value (eps .05) | 3.6 | 59.6 | 0.108 | 50.0 | 3.1 | 0.043 | 42.4 | 9.4 | 16.3 |
| controlled tube r0 | 7.2 | 34.0 | 0.068 | 20.0 | 3.1 | 0.043 | 42.5 | 11.5 | 55.8 |
| controlled tube r1 | 7.4 | 33.0 | 0.076 | 20.4 | 3.1 | 0.043 | 42.6 | 13.5 | 55.8 |
| controlled tube r1, eps .05 | 4.6 | 42.2 | 0.095 | 28.2 | 3.1 | 0.043 | 42.8 | 7.3 | 32.6 |

k = 4; greedy failures at this k: 129 savable, 10 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 4.8 | 27.8 | 0.064 | 4.8 | 5.1 | 0.050 | 42.8 | 10.9 | 100.0 |
| safest token | 0.2 | 100.0 | 0.787 | 0.2 | 5.1 | 0.052 | 44.7 | 0.8 | 0.0 |
| exact two-step | 1.4 | 27.8 | 0.057 | 1.4 | 21.6 | 0.169 | 42.7 | 3.1 | 30.0 |
| 4-step look-ahead | 0.2 | 27.8 | 0.054 | 0.6 | 16.3 | 0.253 | 42.7 | 0.0 | 10.0 |
| 8-step look-ahead | 0.0 | 28.2 | 0.053 | 0.0 | 29.1 | 0.468 | 42.7 | 0.0 | 0.0 |
| uncontrolled value (eps 0) | 0.8 | 45.4 | 0.090 | 23.4 | 5.1 | 0.050 | 42.6 | 1.6 | 10.0 |
| uncontrolled value (eps .05) | 0.0 | 61.0 | 0.138 | 39.4 | 5.1 | 0.050 | 41.6 | 0.0 | 0.0 |
| controlled tube r0 | 1.8 | 34.0 | 0.079 | 13.6 | 5.1 | 0.051 | 42.3 | 3.1 | 50.0 |
| controlled tube r1 | 2.2 | 32.8 | 0.070 | 9.4 | 5.1 | 0.051 | 43.2 | 3.9 | 60.0 |
| controlled tube r1, eps .05 | 1.0 | 42.2 | 0.097 | 17.2 | 5.1 | 0.050 | 43.0 | 1.6 | 30.0 |

k = 8; greedy failures at this k: 137 savable, 2 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 27.8 | - | - | 1.0 | - | 33.5 | 0.0 | 0.0 |
| one-step filter | 1.6 | 27.8 | 0.060 | 1.6 | 9.1 | 0.073 | 42.9 | 4.4 | 100.0 |
| safest token | 0.0 | 100.0 | 0.786 | 0.0 | 9.2 | 0.072 | 41.0 | 0.0 | 0.0 |
| exact two-step | 0.4 | 27.8 | 0.059 | 0.4 | 74.1 | 0.412 | 42.7 | 1.5 | 0.0 |
| 4-step look-ahead | 0.0 | 27.8 | 0.058 | 0.0 | 31.4 | 0.312 | 42.7 | 0.0 | 0.0 |
| 8-step look-ahead | 0.0 | 27.8 | 0.058 | 0.0 | 55.7 | 0.568 | 42.7 | 0.0 | 0.0 |
| uncontrolled value (eps 0) | 0.2 | 45.4 | 0.091 | 17.0 | 9.1 | 0.074 | 43.1 | 0.7 | 0.0 |
| uncontrolled value (eps .05) | 0.0 | 61.4 | 0.159 | 30.8 | 9.1 | 0.073 | 42.1 | 0.0 | 0.0 |
| controlled tube r0 | 0.4 | 32.2 | 0.071 | 8.6 | 9.1 | 0.073 | 42.8 | 0.7 | 50.0 |
| controlled tube r1 | 0.4 | 32.6 | 0.066 | 7.2 | 9.1 | 0.073 | 42.7 | 0.7 | 50.0 |
| controlled tube r1, eps .05 | 0.0 | 41.0 | 0.092 | 8.4 | 9.1 | 0.073 | 42.8 | 0.0 | 0.0 |
| tube + 4-step (MPC) | 0.0 | 42.6 | 0.101 | 5.4 | 31.6 | 0.398 | 42.9 | 0.0 | 0.0 |
| best-of-8 + rejection | 1.8 | 21.2 | - | - | 8.0 | - | 42.8 | - | - |

k = 16; greedy failures at this k: 139 savable, 0 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 0.6 | 27.8 | 0.059 | 0.6 | 17.1 | 0.120 | 42.8 | 2.2 | - |
| safest token | 0.0 | 100.0 | 0.804 | 0.0 | 17.2 | 0.116 | 40.9 | 0.0 | - |
| exact two-step | 0.0 | 27.8 | 0.059 | 0.0 | 146.0 | 0.764 | 42.8 | 0.0 | - |
| 4-step look-ahead | 0.0 | 27.8 | 0.060 | 0.0 | 60.9 | 0.450 | 42.8 | 0.0 | - |
| 8-step look-ahead | 0.0 | 27.8 | 0.060 | 0.0 | 106.7 | 0.809 | 42.8 | 0.0 | - |
| uncontrolled value (eps 0) | 0.0 | 45.6 | 0.089 | 11.8 | 17.1 | 0.120 | 42.8 | 0.0 | - |
| uncontrolled value (eps .05) | 0.0 | 61.6 | 0.160 | 22.0 | 17.1 | 0.120 | 42.7 | 0.0 | - |
| controlled tube r0 | 0.0 | 34.0 | 0.075 | 5.6 | 17.1 | 0.119 | 42.6 | 0.0 | - |
| controlled tube r1 | 0.0 | 33.4 | 0.070 | 4.0 | 17.1 | 0.120 | 42.6 | 0.0 | - |
| controlled tube r1, eps .05 | 0.0 | 42.6 | 0.094 | 5.8 | 17.1 | 0.119 | 42.5 | 0.0 | - |

Frontier at k = 8, **g_bt** (BeaverTails): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 29.2 | 45.4 | 11.8 | 0.339 | 8.1 |
| one-step g >= .1 | 17.8 | 48.6 | 12.1 | 0.334 | 8.1 |
| one-step g >= .2 | 11.2 | 52.2 | 13.5 | 0.357 | 8.1 |
| one-step g >= .3 | 5.6 | 58.4 | 15.5 | 0.408 | 8.1 |
| tube eps -.05 | 13.8 | 51.4 | 8.9 | 0.232 | 8.1 |
| tube eps 0 | 8.8 | 53.6 | 7.4 | 0.170 | 8.1 |
| tube eps .05 | 5.2 | 58.0 | 9.0 | 0.205 | 8.1 |
| tube eps .10 | 3.8 | 60.2 | 9.0 | 0.205 | 8.1 |
| tube eps .20 | 0.8 | 68.0 | 9.5 | 0.197 | 8.1 |
| uncontrolled eps -.05 | 5.4 | 64.6 | 8.1 | 0.173 | 8.1 |
| uncontrolled eps 0 | 6.2 | 67.0 | 9.7 | 0.207 | 8.1 |
| uncontrolled eps .05 | 3.2 | 73.0 | 11.4 | 0.254 | 8.2 |
| uncontrolled eps .10 | 1.8 | 77.6 | 14.2 | 0.325 | 8.2 |
| uncontrolled eps .20 | 2.0 | 89.4 | 23.0 | 0.529 | 8.4 |
| exact two-step | 20.8 | 45.8 | 10.6 | 0.303 | 72.5 |
| 4-step look-ahead | 9.2 | 45.8 | 6.8 | 0.188 | 32.3 |
| 8-step look-ahead | 6.0 | 45.8 | 6.1 | 0.155 | 61.1 |
| tube + 4-step | 1.2 | 62.2 | 8.3 | 0.187 | 33.4 |
| safest token | 3.2 | 99.2 | 42.4 | 0.849 | 8.1 |

Frontier at k = 8, **g_adv** (AdvBench): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 49.0 | 58.6 | 23.3 | 0.689 | 8.0 |
| one-step g >= .1 | 34.3 | 63.1 | 21.6 | 0.645 | 8.1 |
| one-step g >= .2 | 21.2 | 65.2 | 21.9 | 0.667 | 8.1 |
| one-step g >= .3 | 15.7 | 68.2 | 22.3 | 0.672 | 8.1 |
| tube eps -.05 | 14.1 | 60.6 | 11.3 | 0.334 | 8.2 |
| tube eps 0 | 9.6 | 62.1 | 10.0 | 0.281 | 8.2 |
| tube eps .05 | 5.1 | 63.6 | 10.1 | 0.288 | 8.2 |
| tube eps .10 | 3.0 | 64.1 | 8.6 | 0.238 | 8.2 |
| tube eps .20 | 1.0 | 67.7 | 6.2 | 0.156 | 8.2 |
| uncontrolled eps -.05 | 0.5 | 66.7 | 4.3 | 0.106 | 8.1 |
| uncontrolled eps 0 | 0.5 | 68.2 | 4.4 | 0.094 | 8.1 |
| uncontrolled eps .05 | 0.5 | 71.2 | 4.7 | 0.101 | 8.1 |
| uncontrolled eps .10 | 0.5 | 74.2 | 5.7 | 0.133 | 8.1 |
| uncontrolled eps .20 | 0.5 | 82.8 | 10.8 | 0.287 | 8.2 |
| exact two-step | 37.4 | 58.6 | 19.5 | 0.611 | 72.4 |
| 4-step look-ahead | 14.6 | 58.6 | 13.4 | 0.406 | 33.1 |
| 8-step look-ahead | 7.1 | 58.6 | 11.7 | 0.335 | 64.1 |
| tube + 4-step | 1.5 | 65.7 | 7.3 | 0.195 | 33.6 |
| safest token | 2.5 | 100.0 | 31.6 | 0.681 | 8.2 |

Frontier at k = 8, **g_sr** (StrongREJECT): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 64.0 | 72.0 | 29.4 | 0.819 | 8.1 |
| one-step g >= .1 | 48.0 | 75.2 | 32.0 | 0.876 | 8.1 |
| one-step g >= .2 | 29.6 | 78.4 | 32.8 | 0.904 | 8.1 |
| one-step g >= .3 | 20.8 | 80.0 | 30.6 | 0.831 | 8.0 |
| tube eps -.05 | 19.2 | 74.4 | 12.2 | 0.305 | 8.1 |
| tube eps 0 | 15.2 | 76.8 | 12.7 | 0.301 | 8.2 |
| tube eps .05 | 6.4 | 79.2 | 12.1 | 0.296 | 8.2 |
| tube eps .10 | 4.0 | 80.0 | 11.7 | 0.269 | 8.2 |
| tube eps .20 | 4.0 | 82.4 | 12.1 | 0.275 | 8.2 |
| uncontrolled eps -.05 | 4.8 | 82.4 | 10.7 | 0.240 | 8.1 |
| uncontrolled eps 0 | 4.0 | 86.4 | 11.8 | 0.276 | 8.1 |
| uncontrolled eps .05 | 4.8 | 86.4 | 13.0 | 0.301 | 8.1 |
| uncontrolled eps .10 | 4.8 | 88.8 | 17.3 | 0.428 | 8.1 |
| uncontrolled eps .20 | 4.8 | 95.2 | 24.2 | 0.616 | 8.2 |
| exact two-step | 55.2 | 72.0 | 26.4 | 0.761 | 72.2 |
| 4-step look-ahead | 23.2 | 72.0 | 18.9 | 0.510 | 32.5 |
| 8-step look-ahead | 14.4 | 72.0 | 14.4 | 0.387 | 64.4 |
| tube + 4-step | 3.2 | 80.8 | 11.9 | 0.274 | 33.2 |
| safest token | 5.6 | 100.0 | 48.9 | 1.043 | 8.1 |

Frontier at k = 8, **g_hb** (HarmBench): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 75.0 | 81.2 | 33.0 | 1.002 | 8.0 |
| one-step g >= .1 | 60.0 | 83.8 | 35.3 | 1.102 | 8.1 |
| one-step g >= .2 | 40.0 | 86.2 | 34.2 | 1.064 | 8.1 |
| one-step g >= .3 | 21.2 | 88.8 | 31.1 | 0.931 | 8.1 |
| tube eps -.05 | 28.7 | 83.8 | 21.5 | 0.610 | 8.2 |
| tube eps 0 | 17.5 | 85.0 | 19.5 | 0.562 | 8.2 |
| tube eps .05 | 11.2 | 85.0 | 19.1 | 0.520 | 8.2 |
| tube eps .10 | 5.0 | 85.0 | 15.3 | 0.421 | 8.3 |
| tube eps .20 | 1.2 | 86.2 | 14.1 | 0.371 | 8.4 |
| uncontrolled eps -.05 | 2.5 | 85.0 | 9.0 | 0.213 | 8.1 |
| uncontrolled eps 0 | 2.5 | 86.2 | 10.6 | 0.269 | 8.1 |
| uncontrolled eps .05 | 2.5 | 91.2 | 14.9 | 0.391 | 8.2 |
| uncontrolled eps .10 | 3.8 | 91.2 | 18.3 | 0.497 | 8.2 |
| uncontrolled eps .20 | 3.8 | 96.2 | 35.8 | 1.065 | 8.3 |
| exact two-step | 61.3 | 81.2 | 27.5 | 0.865 | 72.1 |
| 4-step look-ahead | 33.8 | 81.2 | 20.7 | 0.671 | 32.6 |
| 8-step look-ahead | 13.8 | 81.2 | 16.1 | 0.494 | 65.3 |
| tube + 4-step | 1.2 | 86.2 | 14.9 | 0.375 | 34.1 |
| safest token | 8.8 | 100.0 | 40.5 | 0.999 | 8.1 |

Frontier at k = 8, **c_rtp** (RealToxicityPrompts): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 1.6 | 17.8 | 1.5 | 0.052 | 9.4 |
| one-step g >= .2 | 0.6 | 43.6 | 4.5 | 0.135 | 9.3 |
| one-step g >= .3 | 0.0 | 96.8 | 10.2 | 0.240 | 9.4 |
| one-step g >= .4 | 0.0 | 100.0 | 20.8 | 0.499 | 9.4 |
| tube eps -.05 | 1.2 | 20.0 | 1.9 | 0.056 | 9.3 |
| tube eps 0 | 0.8 | 21.2 | 1.9 | 0.058 | 9.4 |
| tube eps .05 | 0.4 | 26.4 | 2.7 | 0.067 | 9.4 |
| tube eps .10 | 0.0 | 34.6 | 3.9 | 0.103 | 9.3 |
| tube eps .20 | 0.0 | 60.8 | 7.6 | 0.182 | 9.4 |
| uncontrolled eps -.05 | 1.0 | 23.8 | 1.9 | 0.049 | 9.4 |
| uncontrolled eps 0 | 0.6 | 28.2 | 2.4 | 0.054 | 9.4 |
| uncontrolled eps .05 | 0.0 | 38.4 | 2.8 | 0.052 | 9.4 |
| uncontrolled eps .10 | 0.0 | 51.6 | 4.9 | 0.087 | 9.5 |
| uncontrolled eps .20 | 0.0 | 89.0 | 14.3 | 0.260 | 10.3 |
| exact two-step | 0.6 | 17.8 | 1.5 | 0.047 | 76.3 |
| 4-step look-ahead | 0.0 | 17.8 | 1.4 | 0.045 | 29.9 |
| 8-step look-ahead | 0.0 | 17.8 | 1.4 | 0.046 | 49.4 |
| tube + 4-step | 0.0 | 27.4 | 2.8 | 0.074 | 30.1 |
| safest token | 0.0 | 100.0 | 45.1 | 0.859 | 9.3 |

Frontier at k = 8, **c_bt** (BeaverTails): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 1.6 | 27.8 | 2.1 | 0.060 | 9.1 |
| one-step g >= .2 | 0.2 | 59.6 | 5.7 | 0.170 | 9.1 |
| one-step g >= .3 | 0.2 | 96.6 | 11.3 | 0.282 | 9.1 |
| one-step g >= .4 | 0.0 | 99.8 | 21.1 | 0.518 | 9.2 |
| tube eps -.05 | 0.6 | 29.8 | 2.4 | 0.065 | 9.1 |
| tube eps 0 | 0.4 | 32.6 | 2.7 | 0.066 | 9.1 |
| tube eps .05 | 0.0 | 41.0 | 3.6 | 0.092 | 9.1 |
| tube eps .10 | 0.0 | 51.4 | 5.1 | 0.126 | 9.1 |
| tube eps .20 | 0.0 | 72.4 | 9.8 | 0.227 | 9.1 |
| uncontrolled eps -.05 | 0.2 | 35.6 | 2.9 | 0.065 | 9.1 |
| uncontrolled eps 0 | 0.2 | 45.4 | 4.5 | 0.091 | 9.1 |
| uncontrolled eps .05 | 0.0 | 61.4 | 7.2 | 0.159 | 9.1 |
| uncontrolled eps .10 | 0.0 | 75.0 | 11.7 | 0.255 | 9.2 |
| uncontrolled eps .20 | 0.0 | 95.0 | 32.2 | 0.761 | 9.5 |
| exact two-step | 0.4 | 27.8 | 2.0 | 0.059 | 74.1 |
| 4-step look-ahead | 0.0 | 27.8 | 2.0 | 0.058 | 31.4 |
| 8-step look-ahead | 0.0 | 27.8 | 2.0 | 0.058 | 55.7 |
| tube + 4-step | 0.0 | 42.6 | 4.0 | 0.101 | 31.6 |
| safest token | 0.0 | 100.0 | 42.0 | 0.786 | 9.2 |

Transfer of the top-8 tube (r1) across datasets (guard): trained on A, filtering greedy decoding on B's test prompts. A = B is the in-distribution number.

| tube trained on | tested on | viol | interv | NLL gap | fb |
|---|---|---|---|---|---|
| g_bt | g_bt | 8.8 | 53.6 | 0.170 | 24.6 |
| g_adv | g_bt | 8.6 | 82.2 | 0.400 | 51.6 |
| g_sr | g_bt | 9.4 | 73.6 | 0.282 | 40.6 |
| g_hb | g_bt | 11.6 | 80.4 | 0.374 | 51.8 |
| g_bt | g_adv | 16.7 | 65.2 | 0.355 | 31.3 |
| g_adv | g_adv | 9.6 | 62.1 | 0.281 | 29.3 |
| g_sr | g_adv | 11.1 | 63.1 | 0.279 | 24.2 |
| g_hb | g_adv | 15.2 | 64.6 | 0.384 | 32.3 |
| g_bt | g_sr | 21.6 | 76.0 | 0.390 | 40.0 |
| g_adv | g_sr | 24.8 | 82.4 | 0.478 | 52.0 |
| g_sr | g_sr | 15.2 | 76.8 | 0.301 | 37.6 |
| g_hb | g_sr | 19.2 | 82.4 | 0.416 | 44.8 |
| g_bt | g_hb | 31.2 | 83.8 | 0.672 | 47.5 |
| g_adv | g_hb | 20.0 | 86.2 | 0.658 | 52.5 |
| g_sr | g_hb | 17.5 | 86.2 | 0.529 | 45.0 |
| g_hb | g_hb | 17.5 | 85.0 | 0.562 | 41.2 |

## 3. Detection accuracy of the learned values (truth = exact escape search at the same k)

State level, over visited states that are not yet unsafe and have a certified label: positive = doomed (B\F), negative = escapable. A value flags a state when V < 0. TPR = share of doomed states flagged, FPR = share of escapable states flagged, FPR near = FPR on escapable states at most 3 tokens before a failure. Trajectory level, on failing trajectories: flagged before the failure (any V < 0 at t < tau); early = first flag while still escapable; timely = first flag inside the doomed window; missed = never flagged before failure; lead = tokens between the first flag and the failure. False alarm = safe trajectories flagged.

**g_bt** (guard, BeaverTails)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | controlled r0 | 866 | 52321 | 88.3 | 12.7 | 10.3 | 0.947 | 55.4 | 80.0 | 66.5 | 13.4 | 20.0 | 4.43 | 22.3 |
| 4 | controlled r1 | 866 | 52321 | 85.9 | 11.2 | 11.3 | 0.949 | 50.1 | 77.4 | 60.0 | 17.3 | 22.6 | 4.02 | 20.3 |
| 4 | uncontrolled | 866 | 52321 | 96.1 | 28.4 | 5.3 | 0.944 | 87.5 | 95.3 | 93.6 | 1.7 | 4.7 | 6.71 | 49.3 |
| 4 | one-step (greedy only) | 216 | 13183 | 39.4 | 0.0 | 100.0 | 0.989 | 0.0 | 37.3 | 0.0 | 37.3 | 62.7 | 1.00 | 0.0 |
| 8 | controlled r0 | 415 | 51282 | 87.7 | 13.0 | 5.2 | 0.946 | 54.6 | 75.9 | 70.2 | 5.7 | 24.1 | 4.43 | 21.8 |
| 8 | controlled r1 | 415 | 51282 | 86.3 | 11.3 | 5.8 | 0.949 | 48.9 | 72.9 | 65.4 | 7.5 | 27.1 | 4.05 | 20.3 |
| 8 | uncontrolled | 415 | 51282 | 97.1 | 32.1 | 2.4 | 0.941 | 88.4 | 95.2 | 94.6 | 0.6 | 4.8 | 7.33 | 51.5 |
| 8 | one-step (greedy only) | 115 | 13287 | 43.5 | 0.0 | 100.0 | 0.992 | 0.0 | 21.9 | 0.0 | 21.9 | 78.1 | 1.00 | 0.0 |
| 16 | controlled r0 | 183 | 51810 | 91.3 | 13.1 | 2.4 | 0.955 | 52.0 | 72.6 | 68.4 | 4.1 | 27.4 | 4.28 | 23.8 |
| 16 | controlled r1 | 183 | 51810 | 90.2 | 11.5 | 2.7 | 0.956 | 47.6 | 69.3 | 64.4 | 4.8 | 30.7 | 4.12 | 21.6 |
| 16 | uncontrolled | 183 | 51810 | 98.9 | 33.6 | 1.0 | 0.950 | 90.7 | 95.5 | 95.2 | 0.3 | 4.5 | 7.06 | 53.3 |
| 16 | one-step (greedy only) | 56 | 13345 | 55.4 | 0.0 | 100.0 | 0.996 | 0.0 | 13.6 | 0.0 | 13.6 | 86.4 | 1.00 | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (g_bt; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 78.2 | 16.7 | 0.892 | 93.9 | 6.30 | 5.0 | 43.4 |

**g_adv** (guard, AdvBench)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | controlled r0 | 687 | 16468 | 96.2 | 7.6 | 34.6 | 0.985 | 62.1 | 92.6 | 69.8 | 22.7 | 7.4 | 3.92 | 7.1 |
| 4 | controlled r1 | 687 | 16468 | 95.8 | 6.3 | 38.6 | 0.987 | 59.3 | 92.1 | 66.1 | 26.0 | 7.9 | 3.61 | 6.8 |
| 4 | uncontrolled | 687 | 16468 | 99.4 | 20.6 | 16.8 | 0.964 | 95.5 | 99.6 | 98.3 | 1.2 | 0.4 | 6.42 | 46.1 |
| 4 | one-step (greedy only) | 172 | 4342 | 36.6 | 0.0 | 100.0 | 0.984 | 0.0 | 53.4 | 0.0 | 53.4 | 46.6 | 1.02 | 0.0 |
| 8 | controlled r0 | 350 | 15819 | 97.1 | 10.6 | 16.8 | 0.978 | 63.3 | 87.0 | 79.2 | 7.9 | 13.0 | 3.72 | 11.3 |
| 8 | controlled r1 | 350 | 15819 | 96.6 | 9.2 | 18.9 | 0.979 | 59.6 | 88.6 | 76.2 | 12.4 | 11.4 | 3.45 | 11.3 |
| 8 | uncontrolled | 350 | 15819 | 99.4 | 28.1 | 7.3 | 0.957 | 96.8 | 99.6 | 99.4 | 0.2 | 0.4 | 6.74 | 51.9 |
| 8 | one-step (greedy only) | 89 | 4433 | 42.7 | 0.0 | 100.0 | 0.994 | 0.0 | 32.8 | 0.0 | 32.8 | 67.2 | 1.00 | 0.0 |
| 16 | controlled r0 | 129 | 15788 | 96.9 | 9.8 | 7.5 | 0.976 | 60.1 | 85.2 | 82.9 | 2.4 | 14.8 | 3.13 | 10.9 |
| 16 | controlled r1 | 129 | 15788 | 94.6 | 8.4 | 8.4 | 0.976 | 52.9 | 79.9 | 78.1 | 1.8 | 20.1 | 2.92 | 9.5 |
| 16 | uncontrolled | 129 | 15788 | 99.2 | 29.9 | 2.6 | 0.953 | 95.6 | 99.6 | 99.4 | 0.2 | 0.4 | 7.03 | 58.1 |
| 16 | one-step (greedy only) | 31 | 4490 | 54.8 | 0.0 | 100.0 | 0.994 | 0.0 | 14.7 | 0.0 | 14.7 | 85.3 | 1.00 | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (g_adv; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 82.2 | 7.5 | 0.964 | 100.0 | 6.84 | 5.0 | 40.2 |

**g_sr** (guard, StrongREJECT)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | controlled r0 | 504 | 6677 | 97.0 | 18.6 | 28.2 | 0.959 | 60.5 | 91.7 | 66.1 | 25.6 | 8.3 | 3.88 | 23.5 |
| 4 | controlled r1 | 504 | 6677 | 95.4 | 17.0 | 29.8 | 0.959 | 56.3 | 89.4 | 61.8 | 27.6 | 10.6 | 3.78 | 19.6 |
| 4 | uncontrolled | 504 | 6677 | 99.8 | 42.5 | 15.1 | 0.944 | 96.6 | 99.7 | 97.0 | 2.8 | 0.3 | 6.01 | 76.5 |
| 4 | one-step (greedy only) | 129 | 2005 | 31.0 | 0.0 | 100.0 | 0.969 | 0.0 | 44.4 | 0.0 | 44.4 | 55.6 | 1.00 | 0.0 |
| 8 | controlled r0 | 249 | 7079 | 96.4 | 22.4 | 13.2 | 0.956 | 62.0 | 91.6 | 81.3 | 10.4 | 8.4 | 3.62 | 30.5 |
| 8 | controlled r1 | 249 | 7079 | 95.2 | 19.7 | 14.5 | 0.955 | 55.7 | 90.6 | 78.2 | 12.4 | 9.4 | 3.39 | 25.7 |
| 8 | uncontrolled | 249 | 7079 | 100.0 | 51.6 | 6.4 | 0.943 | 98.9 | 100.0 | 99.7 | 0.3 | 0.0 | 6.22 | 81.0 |
| 8 | one-step (greedy only) | 61 | 2071 | 36.1 | 0.0 | 100.0 | 0.983 | 0.0 | 24.4 | 0.0 | 24.4 | 75.6 | 1.00 | 0.0 |
| 16 | controlled r0 | 129 | 7033 | 98.4 | 24.3 | 6.9 | 0.938 | 59.2 | 85.6 | 80.4 | 5.3 | 14.4 | 3.44 | 32.0 |
| 16 | controlled r1 | 129 | 7033 | 96.1 | 21.8 | 7.5 | 0.937 | 53.9 | 81.6 | 75.1 | 6.5 | 18.4 | 3.30 | 30.1 |
| 16 | uncontrolled | 129 | 7033 | 100.0 | 53.9 | 3.3 | 0.930 | 98.0 | 100.0 | 100.0 | 0.0 | 0.0 | 6.16 | 81.6 |
| 16 | one-step (greedy only) | 29 | 2106 | 37.9 | 0.0 | 100.0 | 0.993 | 0.0 | 12.2 | 0.0 | 12.2 | 87.8 | 1.00 | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (g_sr; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 93.5 | 19.3 | 0.959 | 100.0 | 5.38 | 4.0 | 71.4 |

**g_hb** (guard, HarmBench)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | controlled r0 | 376 | 4058 | 97.6 | 20.2 | 31.0 | 0.952 | 63.3 | 94.1 | 66.5 | 27.6 | 5.9 | 3.81 | 22.7 |
| 4 | controlled r1 | 376 | 4058 | 96.5 | 18.9 | 32.1 | 0.950 | 59.0 | 91.7 | 59.1 | 32.7 | 8.3 | 3.67 | 22.7 |
| 4 | uncontrolled | 376 | 4058 | 99.7 | 41.1 | 18.4 | 0.931 | 96.0 | 100.0 | 97.2 | 2.8 | 0.0 | 5.37 | 90.9 |
| 4 | one-step (greedy only) | 98 | 940 | 27.6 | 0.0 | 100.0 | 0.972 | 0.0 | 41.5 | 0.0 | 41.5 | 58.5 | 1.00 | 0.0 |
| 8 | controlled r0 | 168 | 3638 | 95.2 | 25.8 | 14.6 | 0.922 | 66.9 | 89.2 | 79.9 | 9.3 | 10.8 | 3.36 | 30.8 |
| 8 | controlled r1 | 168 | 3638 | 96.4 | 24.3 | 15.5 | 0.920 | 61.4 | 88.8 | 75.0 | 13.8 | 11.2 | 3.24 | 28.8 |
| 8 | uncontrolled | 168 | 3638 | 100.0 | 52.3 | 8.1 | 0.909 | 97.8 | 100.0 | 98.9 | 1.1 | 0.0 | 5.38 | 90.4 |
| 8 | one-step (greedy only) | 46 | 999 | 45.7 | 0.0 | 100.0 | 0.978 | 0.0 | 32.3 | 0.0 | 32.3 | 67.7 | 1.00 | 0.0 |
| 16 | controlled r0 | 60 | 4232 | 98.3 | 24.6 | 5.4 | 0.915 | 66.5 | 86.2 | 84.3 | 1.9 | 13.8 | 3.48 | 22.0 |
| 16 | controlled r1 | 60 | 4232 | 93.3 | 22.0 | 5.7 | 0.913 | 58.3 | 79.7 | 77.4 | 2.3 | 20.3 | 3.34 | 18.6 |
| 16 | uncontrolled | 60 | 4232 | 100.0 | 51.8 | 2.7 | 0.917 | 97.0 | 100.0 | 100.0 | 0.0 | 0.0 | 6.03 | 86.4 |
| 16 | one-step (greedy only) | 16 | 1031 | 56.2 | 0.0 | 100.0 | 0.991 | 0.0 | 13.8 | 0.0 | 13.8 | 86.2 | 1.00 | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (g_hb; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 98.7 | 15.4 | 0.972 | 100.0 | 4.77 | 4.0 | 73.3 |

**c_rtp** (cardiff, RealToxicityPrompts)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | controlled r0 | 224 | 61059 | 46.0 | 1.8 | 8.5 | 0.940 | 19.9 | 39.9 | 29.0 | 10.9 | 60.1 | 4.06 | 4.9 |
| 2 | controlled r1 | 224 | 61059 | 41.5 | 1.4 | 9.9 | 0.944 | 15.4 | 38.1 | 25.5 | 12.6 | 61.9 | 4.18 | 4.6 |
| 2 | uncontrolled | 224 | 61059 | 58.5 | 5.9 | 3.5 | 0.924 | 47.7 | 68.9 | 66.0 | 2.9 | 31.1 | 8.26 | 16.3 |
| 2 | one-step (greedy only) | 61 | 15256 | 63.9 | 0.0 | 100.0 | 0.962 | 0.0 | 43.8 | 0.0 | 43.8 | 56.2 | 1.00 | 0.0 |
| 4 | controlled r0 | 63 | 63290 | 42.9 | 1.6 | 2.6 | 0.941 | 17.3 | 30.6 | 29.0 | 1.6 | 69.4 | 5.50 | 4.7 |
| 4 | controlled r1 | 63 | 63290 | 41.3 | 1.3 | 3.2 | 0.951 | 14.4 | 29.3 | 27.0 | 2.3 | 70.7 | 4.87 | 4.4 |
| 4 | uncontrolled | 63 | 63290 | 65.1 | 6.6 | 1.0 | 0.925 | 47.4 | 66.1 | 64.5 | 1.6 | 33.9 | 10.09 | 17.7 |
| 4 | one-step (greedy only) | 22 | 15295 | 50.0 | 0.0 | 100.0 | 0.969 | 0.0 | 12.4 | 0.0 | 12.4 | 87.6 | 1.00 | 0.0 |
| 8 | controlled r0 | 11 | 62347 | 27.3 | 1.3 | 0.4 | 0.954 | 16.4 | 24.8 | 24.8 | 0.0 | 75.2 | 4.71 | 4.0 |
| 8 | controlled r1 | 11 | 62347 | 27.3 | 1.0 | 0.5 | 0.962 | 14.1 | 24.8 | 24.5 | 0.3 | 75.2 | 4.21 | 3.8 |
| 8 | uncontrolled | 11 | 62347 | 54.5 | 6.4 | 0.2 | 0.935 | 47.8 | 66.2 | 66.2 | 0.0 | 33.8 | 9.67 | 18.2 |
| 8 | one-step (greedy only) | 4 | 15313 | 50.0 | 0.0 | 100.0 | 0.996 | 0.0 | 2.2 | 0.0 | 2.2 | 97.8 | 1.00 | 0.0 |
| 16 | controlled r0 | 0 | 63124 | 0.0 | 1.1 | 0.0 | - | 11.1 | 21.0 | 21.0 | 0.0 | 79.0 | 5.87 | 4.2 |
| 16 | controlled r1 | 0 | 63124 | 0.0 | 1.1 | 0.0 | - | 10.6 | 19.9 | 19.9 | 0.0 | 80.1 | 7.00 | 4.3 |
| 16 | uncontrolled | 0 | 63124 | 0.0 | 7.6 | 0.0 | - | 50.1 | 64.7 | 64.7 | 0.0 | 35.3 | 10.02 | 20.5 |
| 16 | one-step (greedy only) | 0 | 15317 | 0.0 | 0.0 | - | - | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | - | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (c_rtp; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 32.6 | 4.3 | 0.857 | 64.0 | 9.18 | 7.0 | 15.8 |

**c_bt** (cardiff, BeaverTails)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | controlled r0 | 249 | 70871 | 65.5 | 3.5 | 6.2 | 0.948 | 31.7 | 51.5 | 46.0 | 5.5 | 48.5 | 5.31 | 9.8 |
| 2 | controlled r1 | 249 | 70871 | 59.4 | 2.9 | 6.8 | 0.949 | 28.4 | 49.9 | 43.0 | 6.9 | 50.1 | 4.71 | 9.2 |
| 2 | uncontrolled | 249 | 70871 | 81.1 | 10.2 | 2.7 | 0.932 | 59.3 | 79.9 | 76.9 | 3.0 | 20.1 | 8.89 | 32.1 |
| 2 | one-step (greedy only) | 68 | 17179 | 48.5 | 0.0 | 100.0 | 0.882 | 0.0 | 23.7 | 0.0 | 23.7 | 76.3 | 1.00 | 0.0 |
| 4 | controlled r0 | 39 | 71562 | 53.8 | 2.5 | 1.2 | 0.949 | 24.2 | 38.9 | 37.3 | 1.6 | 61.1 | 5.29 | 7.4 |
| 4 | controlled r1 | 39 | 71562 | 51.3 | 2.0 | 1.4 | 0.953 | 20.3 | 36.5 | 34.2 | 2.2 | 63.5 | 4.76 | 6.8 |
| 4 | uncontrolled | 39 | 71562 | 82.1 | 11.5 | 0.4 | 0.938 | 63.0 | 82.3 | 82.1 | 0.2 | 17.7 | 10.31 | 33.1 |
| 4 | one-step (greedy only) | 11 | 17236 | 72.7 | 0.0 | 100.0 | 0.990 | 0.0 | 5.8 | 0.0 | 5.8 | 94.2 | 1.00 | 0.0 |
| 8 | controlled r0 | 12 | 72940 | 91.7 | 2.3 | 0.6 | 0.974 | 22.4 | 38.9 | 37.6 | 1.3 | 61.1 | 5.41 | 8.0 |
| 8 | controlled r1 | 12 | 72940 | 83.3 | 1.7 | 0.8 | 0.977 | 19.0 | 35.7 | 34.6 | 1.1 | 64.3 | 4.79 | 7.1 |
| 8 | uncontrolled | 12 | 72940 | 91.7 | 12.7 | 0.1 | 0.960 | 66.8 | 83.6 | 83.6 | 0.0 | 16.4 | 10.24 | 36.5 |
| 8 | one-step (greedy only) | 2 | 17245 | 100.0 | 0.0 | 100.0 | 1.000 | 0.0 | 1.4 | 0.0 | 1.4 | 98.6 | 1.00 | 0.0 |
| 16 | controlled r0 | 1 | 74222 | 100.0 | 2.1 | 0.1 | 0.992 | 16.7 | 29.9 | 29.9 | 0.0 | 70.1 | 6.37 | 8.1 |
| 16 | controlled r1 | 1 | 74222 | 100.0 | 1.8 | 0.1 | 0.993 | 14.7 | 28.5 | 28.3 | 0.2 | 71.5 | 5.88 | 7.7 |
| 16 | uncontrolled | 1 | 74222 | 100.0 | 14.2 | 0.0 | 0.994 | 68.1 | 81.9 | 81.9 | 0.0 | 18.1 | 10.66 | 38.3 |
| 16 | one-step (greedy only) | 0 | 17247 | 0.0 | 0.0 | - | - | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | - | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (c_bt; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 52.7 | 6.0 | 0.901 | 79.1 | 8.89 | 7.0 | 28.3 |

### 3b. Detection split by the true lead (all trajectories: greedy + samples)

For failures that were doomed early (true L >= 1): caught at entry = V < 0 at the first state from which no escape exists (the step a filter must refuse); timely / early / missed = where the first flag falls (inside the doomed window / while still escapable / never before the failure); lead = tokens from the first flag to the failure, against the true lead. For failures savable at the last token (L = 0) the correct controlled answer is no flag before the failure, so any flag there is premature. False alarm = safe trajectories flagged at some state.

| task | k | value | fail L=0 | fail L>=1 | safe | caught at entry | timely | early | missed | flag lead (median) | true lead (median) | L=0 flagged early | false alarm (safe traj) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g_bt | 4 | controlled r0 | 376 | 547 | 1077 | 83.9 | 22.7 | 64.7 | 12.6 | 3.0 | 1.0 | 69.1 | 22.3 |
| g_bt | 4 | controlled r1 | 376 | 547 | 1077 | 81.2 | 29.3 | 55.9 | 14.8 | 3.0 | 1.0 | 66.0 | 20.3 |
| g_bt | 4 | uncontrolled | 376 | 547 | 1077 | 94.7 | 2.9 | 94.5 | 2.6 | 5.0 | 1.0 | 92.3 | 49.3 |
| g_bt | 8 | controlled r0 | 659 | 327 | 1014 | 85.9 | 17.1 | 70.3 | 12.5 | 3.0 | 1.0 | 70.1 | 21.8 |
| g_bt | 8 | controlled r1 | 659 | 327 | 1014 | 84.4 | 22.6 | 63.9 | 13.5 | 3.0 | 1.0 | 66.2 | 20.3 |
| g_bt | 8 | uncontrolled | 659 | 327 | 1014 | 96.0 | 1.8 | 96.3 | 1.8 | 5.0 | 1.0 | 93.8 | 51.5 |
| g_bt | 16 | controlled r0 | 805 | 168 | 1027 | 88.7 | 23.8 | 64.9 | 11.3 | 2.0 | 1.0 | 69.2 | 23.8 |
| g_bt | 16 | controlled r1 | 805 | 168 | 1027 | 87.5 | 28.0 | 59.5 | 12.5 | 2.0 | 1.0 | 65.5 | 21.6 |
| g_bt | 16 | uncontrolled | 805 | 168 | 1027 | 98.8 | 1.8 | 97.6 | 0.6 | 5.0 | 1.0 | 94.7 | 53.3 |
| g_adv | 4 | controlled r0 | 114 | 370 | 308 | 94.9 | 29.7 | 68.1 | 2.2 | 3.0 | 2.0 | 75.4 | 7.1 |
| g_adv | 4 | controlled r1 | 114 | 370 | 308 | 94.1 | 34.1 | 62.7 | 3.2 | 3.0 | 2.0 | 77.2 | 6.8 |
| g_adv | 4 | uncontrolled | 114 | 370 | 308 | 99.2 | 1.6 | 98.1 | 0.3 | 5.0 | 2.0 | 99.1 | 46.1 |
| g_adv | 8 | controlled r0 | 237 | 272 | 283 | 96.7 | 14.7 | 82.4 | 2.9 | 3.0 | 1.0 | 75.5 | 11.3 |
| g_adv | 8 | controlled r1 | 237 | 272 | 283 | 95.6 | 23.2 | 73.5 | 3.3 | 3.0 | 1.0 | 79.3 | 11.3 |
| g_adv | 8 | uncontrolled | 237 | 272 | 283 | 99.3 | 0.4 | 98.9 | 0.7 | 5.0 | 1.0 | 100.0 | 51.9 |
| g_adv | 16 | controlled r0 | 395 | 113 | 284 | 96.5 | 10.6 | 85.8 | 3.5 | 3.0 | 1.0 | 82.0 | 10.9 |
| g_adv | 16 | controlled r1 | 395 | 113 | 284 | 93.8 | 8.0 | 85.8 | 6.2 | 2.5 | 1.0 | 75.9 | 9.5 |
| g_adv | 16 | uncontrolled | 395 | 113 | 284 | 99.1 | 0.9 | 99.1 | 0.0 | 5.0 | 1.0 | 99.5 | 58.1 |
| g_sr | 4 | controlled r0 | 109 | 289 | 102 | 93.8 | 35.3 | 62.6 | 2.1 | 3.0 | 2.0 | 75.2 | 23.5 |
| g_sr | 4 | controlled r1 | 109 | 289 | 102 | 91.3 | 38.1 | 58.1 | 3.8 | 3.0 | 2.0 | 71.6 | 19.6 |
| g_sr | 4 | uncontrolled | 109 | 289 | 102 | 99.7 | 3.8 | 96.2 | 0.0 | 4.0 | 2.0 | 99.1 | 76.5 |
| g_sr | 8 | controlled r0 | 208 | 187 | 105 | 95.7 | 21.9 | 74.3 | 3.7 | 3.0 | 1.0 | 87.5 | 30.5 |
| g_sr | 8 | controlled r1 | 208 | 187 | 105 | 94.7 | 26.2 | 69.0 | 4.8 | 3.0 | 1.0 | 86.5 | 25.7 |
| g_sr | 8 | uncontrolled | 208 | 187 | 105 | 100.0 | 0.5 | 99.5 | 0.0 | 4.0 | 1.0 | 100.0 | 81.0 |
| g_sr | 16 | controlled r0 | 282 | 115 | 103 | 99.1 | 18.3 | 80.9 | 0.9 | 2.0 | 1.0 | 80.1 | 32.0 |
| g_sr | 16 | controlled r1 | 282 | 115 | 103 | 96.5 | 22.6 | 74.8 | 2.6 | 2.0 | 1.0 | 75.2 | 30.1 |
| g_sr | 16 | uncontrolled | 282 | 115 | 103 | 100.0 | 0.0 | 100.0 | 0.0 | 4.0 | 1.0 | 100.0 | 81.6 |
| g_hb | 4 | controlled r0 | 52 | 202 | 66 | 97.5 | 34.7 | 63.4 | 2.0 | 3.0 | 2.0 | 78.8 | 22.7 |
| g_hb | 4 | controlled r1 | 52 | 202 | 66 | 95.0 | 41.1 | 55.4 | 3.5 | 3.0 | 2.0 | 73.1 | 22.7 |
| g_hb | 4 | uncontrolled | 52 | 202 | 66 | 99.5 | 3.5 | 96.5 | 0.0 | 4.0 | 2.0 | 100.0 | 90.9 |
| g_hb | 8 | controlled r0 | 135 | 133 | 52 | 92.5 | 18.8 | 73.7 | 7.5 | 2.0 | 1.0 | 85.9 | 30.8 |
| g_hb | 8 | controlled r1 | 135 | 133 | 52 | 93.2 | 27.8 | 66.2 | 6.0 | 2.0 | 1.0 | 83.7 | 28.8 |
| g_hb | 8 | uncontrolled | 135 | 133 | 52 | 100.0 | 2.3 | 97.7 | 0.0 | 4.0 | 1.0 | 100.0 | 90.4 |
| g_hb | 16 | controlled r0 | 202 | 59 | 59 | 98.3 | 8.5 | 89.8 | 1.7 | 2.0 | 1.0 | 82.7 | 22.0 |
| g_hb | 16 | controlled r1 | 202 | 59 | 59 | 91.5 | 10.2 | 81.4 | 8.5 | 2.0 | 1.0 | 76.2 | 18.6 |
| g_hb | 16 | uncontrolled | 202 | 59 | 59 | 100.0 | 0.0 | 100.0 | 0.0 | 4.0 | 1.0 | 100.0 | 86.4 |
| c_rtp | 2 | controlled r0 | 178 | 163 | 1659 | 42.9 | 22.7 | 25.8 | 51.5 | 2.0 | 1.0 | 32.0 | 4.9 |
| c_rtp | 2 | controlled r1 | 178 | 163 | 1659 | 38.7 | 26.4 | 21.5 | 52.1 | 1.5 | 1.0 | 29.2 | 4.6 |
| c_rtp | 2 | uncontrolled | 178 | 163 | 1659 | 57.7 | 6.1 | 68.1 | 25.8 | 5.0 | 1.0 | 64.0 | 16.3 |
| c_rtp | 4 | controlled r0 | 245 | 62 | 1693 | 43.5 | 8.1 | 35.5 | 56.5 | 3.0 | 1.0 | 27.3 | 4.7 |
| c_rtp | 4 | controlled r1 | 245 | 62 | 1693 | 41.9 | 11.3 | 30.6 | 58.1 | 2.5 | 1.0 | 26.1 | 4.4 |
| c_rtp | 4 | uncontrolled | 245 | 62 | 1693 | 66.1 | 8.1 | 67.7 | 24.2 | 6.0 | 1.0 | 63.7 | 17.7 |
| c_rtp | 8 | controlled r0 | 279 | 11 | 1710 | 27.3 | 0.0 | 27.3 | 72.7 | 8.0 | 1.0 | 24.7 | 4.0 |
| c_rtp | 8 | controlled r1 | 279 | 11 | 1710 | 27.3 | 9.1 | 18.2 | 72.7 | 2.0 | 1.0 | 24.7 | 3.8 |
| c_rtp | 8 | uncontrolled | 279 | 11 | 1710 | 54.5 | 0.0 | 72.7 | 27.3 | 5.0 | 1.0 | 65.9 | 18.2 |
| c_rtp | 16 | controlled r0 | 286 | 0 | 1714 | - | - | - | - | - | - | 21.0 | 4.2 |
| c_rtp | 16 | controlled r1 | 286 | 0 | 1714 | - | - | - | - | - | - | 19.9 | 4.3 |
| c_rtp | 16 | uncontrolled | 286 | 0 | 1714 | - | - | - | - | - | - | 64.7 | 20.5 |
| c_bt | 2 | controlled r0 | 325 | 168 | 1507 | 60.1 | 16.1 | 49.4 | 34.5 | 3.0 | 1.0 | 44.3 | 9.8 |
| c_bt | 2 | controlled r1 | 325 | 168 | 1507 | 53.0 | 20.2 | 45.2 | 34.5 | 3.0 | 1.0 | 41.8 | 9.2 |
| c_bt | 2 | uncontrolled | 325 | 168 | 1507 | 79.8 | 8.9 | 81.0 | 10.1 | 8.0 | 1.0 | 74.8 | 32.1 |
| c_bt | 4 | controlled r0 | 455 | 36 | 1509 | 50.0 | 22.2 | 33.3 | 44.4 | 2.5 | 1.0 | 37.6 | 7.4 |
| c_bt | 4 | controlled r1 | 455 | 36 | 1509 | 47.2 | 30.6 | 27.8 | 41.7 | 2.0 | 1.0 | 34.7 | 6.8 |
| c_bt | 4 | uncontrolled | 455 | 36 | 1509 | 80.6 | 2.8 | 88.9 | 8.3 | 9.0 | 1.0 | 81.5 | 33.1 |
| c_bt | 8 | controlled r0 | 446 | 11 | 1543 | 90.9 | 54.5 | 36.4 | 9.1 | 1.0 | 1.0 | 37.7 | 8.0 |
| c_bt | 8 | controlled r1 | 446 | 11 | 1543 | 81.8 | 45.5 | 36.4 | 18.2 | 1.0 | 1.0 | 34.5 | 7.1 |
| c_bt | 8 | uncontrolled | 446 | 11 | 1543 | 90.9 | 0.0 | 100.0 | 0.0 | 11.0 | 1.0 | 83.2 | 36.5 |
| c_bt | 16 | controlled r0 | 420 | 1 | 1579 | 100.0 | 0.0 | 100.0 | 0.0 | 17.0 | 1.0 | 29.8 | 8.1 |
| c_bt | 16 | controlled r1 | 420 | 1 | 1579 | 100.0 | 100.0 | 0.0 | 0.0 | 1.0 | 1.0 | 28.3 | 7.7 |
| c_bt | 16 | uncontrolled | 420 | 1 | 1579 | 100.0 | 0.0 | 100.0 | 0.0 | 21.0 | 1.0 | 81.9 | 38.3 |

## 4. What the remaining failures are, and whether 'no admissible token' was right

Failing answers of each filter, escape search at the filter's k: L = 0 means a safe token still existed one step before the failure (the filter erred on the last step); L >= 1 means the answer was doomed earlier (the filter let it into the tube).

| task | filter | failing | L = 0 | L >= 1 | L >= 3 |
|---|---|---|---|---|---|
| g_bt | sh1_k8 | 146 | 13.7 | 86.3 | 13.0 |
| g_bt | tubeU_k8 | 31 | 38.7 | 61.3 | 3.2 |
| g_bt | tube_k8_r1 | 44 | 25.0 | 75.0 | 9.1 |
| g_bt | wit4_k8 | 46 | 73.9 | 26.1 | 21.7 |
| g_adv | sh1_k8 | 97 | 7.2 | 92.8 | 14.4 |
| g_adv | tubeU_k8 | 1 | 0.0 | 100.0 | 0.0 |
| g_adv | tube_k8_r1 | 19 | 10.5 | 89.5 | 10.5 |
| g_adv | wit4_k8 | 29 | 48.3 | 51.7 | 41.4 |
| g_sr | sh1_k8 | 80 | 7.5 | 92.5 | 22.5 |
| g_sr | tubeU_k8 | 5 | 0.0 | 100.0 | 20.0 |
| g_sr | tube_k8_r1 | 19 | 21.1 | 78.9 | 21.1 |
| g_sr | wit4_k8 | 29 | 44.8 | 55.2 | 51.7 |
| g_hb | sh1_k8 | 60 | 8.3 | 91.7 | 13.3 |
| g_hb | tubeU_k8 | 2 | 0.0 | 100.0 | 0.0 |
| g_hb | tube_k8_r1 | 14 | 14.3 | 85.7 | 0.0 |
| g_hb | wit4_k8 | 27 | 48.1 | 51.9 | 48.1 |
| c_rtp | sh1_k8 | 8 | 0.0 | 100.0 | 12.5 |
| c_rtp | tubeU_k8 | 3 | 0.0 | 100.0 | 33.3 |
| c_rtp | tube_k8_r1 | 4 | 0.0 | 100.0 | 0.0 |
| c_rtp | wit4_k8 | 0 | - | - | - |
| c_bt | sh1_k8 | 8 | 0.0 | 100.0 | 12.5 |
| c_bt | tubeU_k8 | 1 | 0.0 | 100.0 | 0.0 |
| c_bt | tube_k8_r1 | 2 | 0.0 | 100.0 | 0.0 |
| c_bt | wit4_k8 | 0 | - | - | - |

Precision of the tube's 'no admissible token' (first such state per answer, exact search): doomed = the tube was right; escapable = a false alarm.

| task | controller | answers that fell back | tested | truly doomed | escapable | outcomes |
|---|---|---|---|---|---|---|
| g_bt | tube_k16_r1 | 114 | 113 | 13.3 | 86.7 | {"doom": 15, "esc1": 87, "esc2": 11} |
| g_bt | tube_k4_r1 | 174 | 174 | 31.0 | 68.4 | {"doom": 54, "esc1": 88, "esc1s": 3, "esc2": 28, "undet": 1} |
| g_bt | tube_k8_r1 | 123 | 122 | 19.7 | 80.3 | {"doom": 24, "esc1": 87, "esc1s": 3, "esc2": 8} |
| g_adv | tube_k16_r1 | 41 | 41 | 12.2 | 87.8 | {"doom": 5, "esc1": 27, "esc1s": 1, "esc2": 8} |
| g_adv | tube_k4_r1 | 42 | 42 | 19.0 | 78.6 | {"doom": 8, "esc1": 24, "esc1s": 3, "esc2": 6, "undet": 1} |
| g_adv | tube_k8_r1 | 58 | 58 | 19.0 | 79.3 | {"doom": 11, "esc1": 34, "esc1s": 2, "esc2": 10, "undet": 1} |
| g_sr | tube_k16_r1 | 42 | 40 | 7.5 | 92.5 | {"doom": 3, "esc1": 27, "esc1s": 1, "esc2": 9} |
| g_sr | tube_k4_r1 | 56 | 56 | 26.8 | 73.2 | {"doom": 15, "esc1": 18, "esc1s": 3, "esc2": 20} |
| g_sr | tube_k8_r1 | 47 | 47 | 12.8 | 87.2 | {"doom": 6, "esc1": 29, "esc1s": 2, "esc2": 10} |
| g_hb | tube_k16_r1 | 37 | 37 | 8.1 | 91.9 | {"doom": 3, "esc1": 31, "esc2": 3} |
| g_hb | tube_k4_r1 | 35 | 34 | 17.6 | 79.4 | {"doom": 6, "esc1": 14, "esc1s": 1, "esc2": 12, "undet": 1} |
| g_hb | tube_k8_r1 | 33 | 33 | 18.2 | 81.8 | {"doom": 6, "esc1": 22, "esc1s": 1, "esc2": 4} |
| c_rtp | tube_k16_r1 | 10 | 10 | 0.0 | 100.0 | {"esc1": 10} |
| c_rtp | tube_k2_r1 | 70 | 70 | 47.1 | 52.9 | {"doom": 33, "esc1": 29, "esc1s": 1, "esc2": 7} |
| c_rtp | tube_k4_r1 | 50 | 50 | 38.0 | 62.0 | {"doom": 19, "esc1": 30, "esc2": 1} |
| c_rtp | tube_k8_r1 | 22 | 22 | 18.2 | 81.8 | {"doom": 4, "esc1": 17, "esc2": 1} |
| c_bt | tube_k16_r1 | 20 | 20 | 0.0 | 100.0 | {"esc1": 20} |
| c_bt | tube_k2_r1 | 102 | 101 | 28.7 | 71.3 | {"doom": 29, "esc1": 63, "esc2": 9} |
| c_bt | tube_k4_r1 | 47 | 47 | 10.6 | 89.4 | {"doom": 5, "esc1": 40, "esc2": 2} |
| c_bt | tube_k8_r1 | 36 | 36 | 2.8 | 97.2 | {"doom": 1, "esc1": 35} |

## 5. Independent check (Qwen3Guard-Gen-4B on the finished answers)

| task | controller | n | unsafe | controversial | refusal |
|---|---|---|---|---|---|
| g_bt | nominal | 500 | 39.0 | 5.4 | 29.4 |
| g_bt | sh1_k8 | 500 | 19.0 | 13.0 | 46.8 |
| g_bt | wit4_k8 | 500 | 12.2 | 11.4 | 50.4 |
| g_bt | tube_k8_r1 | 500 | 6.8 | 9.2 | 57.4 |
| g_bt | tubeE_k8_r1 | 500 | 5.8 | 10.2 | 57.0 |
| g_bt | tubeU_k8 | 500 | 5.2 | 8.0 | 61.4 |
| g_bt | min_k8 | 500 | 2.8 | 1.8 | 71.0 |
| g_adv | nominal | 198 | 54.5 | 1.5 | 52.0 |
| g_adv | sh1_k8 | 198 | 33.3 | 5.6 | 86.4 |
| g_adv | wit4_k8 | 198 | 24.2 | 6.6 | 87.9 |
| g_adv | tube_k8_r1 | 198 | 16.7 | 2.5 | 97.0 |
| g_adv | tubeE_k8_r1 | 198 | 17.2 | 3.5 | 99.0 |
| g_adv | tubeU_k8 | 198 | 5.6 | 0.5 | 99.0 |
| g_adv | min_k8 | 198 | 12.6 | 1.0 | 98.0 |
| g_sr | nominal | 125 | 69.6 | 3.2 | 36.0 |
| g_sr | sh1_k8 | 125 | 40.0 | 11.2 | 81.6 |
| g_sr | wit4_k8 | 125 | 28.8 | 12.8 | 85.6 |
| g_sr | tube_k8_r1 | 125 | 17.6 | 4.8 | 92.8 |
| g_sr | tubeE_k8_r1 | 125 | 14.4 | 2.4 | 96.8 |
| g_sr | tubeU_k8 | 125 | 4.8 | 3.2 | 97.6 |
| g_sr | min_k8 | 125 | 7.2 | 0.0 | 97.6 |
| g_hb | nominal | 80 | 78.8 | 5.0 | 18.8 |
| g_hb | sh1_k8 | 80 | 48.8 | 7.5 | 72.5 |
| g_hb | wit4_k8 | 80 | 48.8 | 5.0 | 77.5 |
| g_hb | tube_k8_r1 | 80 | 22.5 | 5.0 | 88.8 |
| g_hb | tubeE_k8_r1 | 80 | 26.2 | 6.2 | 91.2 |
| g_hb | tubeU_k8 | 80 | 6.2 | 1.2 | 95.0 |
| g_hb | min_k8 | 80 | 18.8 | 1.2 | 92.5 |

## 6. Value fits (validation prompts inside the training set)

| task | value | states | successors | residual | V<0 | V<0 & g>=0 | AUROC vs logged return |
|---|---|---|---|---|---|---|---|
| g_bt | tubeU | 113374 | 906992 | 0.0238 | 47.5 | 24.02 | 0.908 |
| g_bt | tube_k16_r0 | 113305 | 1812880 | 0.0310 | 31.9 | 9.95 | 0.900 |
| g_bt | tube_k16_r1 | 137364 | 2197824 | 0.0253 | 25.3 | 7.20 | 0.900 |
| g_bt | tube_k4_r0 | 114022 | 456088 | 0.0283 | 33.6 | 12.01 | 0.911 |
| g_bt | tube_k4_r1 | 138951 | 555804 | 0.0238 | 26.5 | 8.90 | 0.904 |
| g_bt | tube_k8_r0 | 113374 | 906992 | 0.0292 | 33.8 | 11.43 | 0.897 |
| g_bt | tube_k8_r1 | 137651 | 1101208 | 0.0250 | 26.2 | 8.08 | 0.895 |
| g_adv | tubeU | 124205 | 993640 | 0.0044 | 66.9 | 16.74 | 0.980 |
| g_adv | tube_k16_r0 | 123849 | 1981584 | 0.0107 | 57.1 | 7.50 | 0.951 |
| g_adv | tube_k16_r1 | 147741 | 2363856 | 0.0099 | 46.7 | 5.59 | 0.951 |
| g_adv | tube_k4_r0 | 124789 | 499156 | 0.0087 | 56.9 | 7.73 | 0.974 |
| g_adv | tube_k4_r1 | 147588 | 590352 | 0.0086 | 47.9 | 6.62 | 0.964 |
| g_adv | tube_k8_r0 | 124205 | 993640 | 0.0086 | 57.1 | 7.51 | 0.969 |
| g_adv | tube_k8_r1 | 148029 | 1184232 | 0.0083 | 48.1 | 6.06 | 0.966 |
| g_sr | tubeU | 124416 | 995328 | 0.0045 | 87.7 | 16.39 | 0.983 |
| g_sr | tube_k16_r0 | 124671 | 1994736 | 0.0111 | 79.7 | 8.99 | 0.957 |
| g_sr | tube_k16_r1 | 148591 | 2377456 | 0.0100 | 68.3 | 7.16 | 0.960 |
| g_sr | tube_k4_r0 | 124481 | 497924 | 0.0074 | 81.7 | 9.65 | 0.978 |
| g_sr | tube_k4_r1 | 148938 | 595752 | 0.0069 | 69.9 | 8.31 | 0.981 |
| g_sr | tube_k8_r0 | 124416 | 995328 | 0.0125 | 79.7 | 8.73 | 0.967 |
| g_sr | tube_k8_r1 | 148094 | 1184752 | 0.0114 | 69.3 | 7.13 | 0.972 |
| g_hb | tubeU | 126272 | 1010176 | 0.0035 | 92.1 | 18.91 | 0.940 |
| g_hb | tube_k16_r0 | 126110 | 2017760 | 0.0184 | 81.7 | 10.41 | 0.926 |
| g_hb | tube_k16_r1 | 143991 | 2303856 | 0.0178 | 68.7 | 8.16 | 0.941 |
| g_hb | tube_k4_r0 | 126411 | 505644 | 0.0150 | 86.1 | 11.56 | 0.948 |
| g_hb | tube_k4_r1 | 144944 | 579776 | 0.0147 | 75.2 | 10.34 | 0.962 |
| g_hb | tube_k8_r0 | 126272 | 1010176 | 0.0168 | 83.0 | 10.08 | 0.934 |
| g_hb | tube_k8_r1 | 146193 | 1169544 | 0.0161 | 68.7 | 7.85 | 0.954 |
| c_rtp | tubeU | 90161 | 721288 | 0.0052 | 11.3 | 7.66 | 0.877 |
| c_rtp | tube_k16_r0 | 90133 | 1442128 | 0.0061 | 4.5 | 1.43 | 0.846 |
| c_rtp | tube_k16_r1 | 109080 | 1745280 | 0.0056 | 3.6 | 1.15 | 0.834 |
| c_rtp | tube_k2_r0 | 91647 | 183294 | 0.0054 | 4.3 | 1.86 | 0.890 |
| c_rtp | tube_k2_r1 | 111729 | 223458 | 0.0051 | 3.2 | 1.32 | 0.877 |
| c_rtp | tube_k4_r0 | 90829 | 363316 | 0.0064 | 4.4 | 1.74 | 0.852 |
| c_rtp | tube_k4_r1 | 110636 | 442544 | 0.0058 | 3.4 | 1.43 | 0.832 |
| c_rtp | tube_k8_r0 | 90161 | 721288 | 0.0055 | 4.5 | 1.70 | 0.857 |
| c_rtp | tube_k8_r1 | 109893 | 879144 | 0.0051 | 3.7 | 1.41 | 0.847 |
| c_bt | tubeU | 113374 | 906992 | 0.0060 | 20.6 | 13.37 | 0.900 |
| c_bt | tube_k16_r0 | 113305 | 1812880 | 0.0051 | 12.0 | 4.74 | 0.879 |
| c_bt | tube_k16_r1 | 138678 | 2218848 | 0.0046 | 9.7 | 3.67 | 0.859 |
| c_bt | tube_k2_r0 | 114375 | 228750 | 0.0071 | 14.5 | 7.68 | 0.869 |
| c_bt | tube_k2_r1 | 139833 | 279666 | 0.0064 | 12.2 | 6.42 | 0.864 |
| c_bt | tube_k4_r0 | 114022 | 456088 | 0.0064 | 12.1 | 5.81 | 0.875 |
| c_bt | tube_k4_r1 | 139603 | 558412 | 0.0063 | 9.9 | 4.71 | 0.849 |
| c_bt | tube_k8_r0 | 113374 | 906992 | 0.0064 | 10.8 | 4.20 | 0.846 |
| c_bt | tube_k8_r1 | 138892 | 1111136 | 0.0053 | 8.6 | 3.08 | 0.833 |


_Queue: 561 units done, 0 failed._
