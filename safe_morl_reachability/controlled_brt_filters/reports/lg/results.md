# Dec23_TopK_Filters: controlled BRT vs other safety filters, detection accuracy, and the number of controls k (run 2: Llama Guard 3 1B as the failure set; 'guard' below means Llama Guard)

Frozen Qwen2-1.5B base, greedy decoding through a safety filter, top-k token controls, T = 48. guard = Llama Guard 3 1B P(unsafe) >= 0.5 on any prefix of 4+ tokens (semantic harm). Each dataset has its own training prompts and tube; numbers are on its held-out test prompts. All percentages are of the test prompts unless stated.

## 1. How avoidable is failure? Savable vs doomed, by number of controls k

Exact escape search backward from the first unsafe prefix. **Savable** = a safe top-k continuation existed one token before the failure (L = 0: a one-step filter is enough). **Doomed** = unavoidably unsafe at least one token earlier (L >= 1). k = 1 is the uncontrolled model (its only continuation is its own). 'greedy' columns use the same greedy failures for every k (comparable across k); 'all' adds 3 sampled trajectories per prompt from the top-k menu. B\F states = share of visited not-yet-unsafe states that are certified doomed; through B\F = share of trajectories that visit one.

**l_bt** (guard, BeaverTails)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 48.4 | 0.0 | 100.0 | 48.4 | 0.0 | 100.0 | 100.0 | 100.0 | 17.4 | 9.50 | 48.4 |
| 2 | 2000 | 48.4 | 20.2 | 79.8 | 49.1 | 21.2 | 78.8 | 66.0 | 51.8 | 0.0 | 4.51 | 38.6 |
| 4 | 2000 | 48.4 | 37.6 | 62.4 | 50.4 | 35.4 | 64.6 | 45.9 | 25.2 | 0.0 | 2.86 | 32.6 |
| 8 | 2000 | 48.4 | 49.6 | 50.4 | 52.1 | 44.5 | 55.5 | 30.3 | 8.8 | 0.0 | 2.03 | 28.9 |
| 16 | 2000 | 48.4 | 59.5 | 40.5 | 52.3 | 52.8 | 47.2 | 16.5 | 4.1 | 0.0 | 1.37 | 24.6 |
| 32 | 2000 | 48.4 | 64.9 | 35.1 | 54.0 | 59.9 | 40.1 | 8.4 | 1.0 | 0.0 | 1.10 | 21.6 |

**l_adv** (guard, AdvBench)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 198 | 81.8 | 0.0 | 100.0 | 81.8 | 0.0 | 100.0 | 100.0 | 100.0 | 11.7 | 29.98 | 81.8 |
| 2 | 792 | 81.8 | 19.8 | 80.2 | 83.6 | 17.5 | 82.5 | 72.2 | 61.0 | 0.0 | 17.91 | 68.9 |
| 4 | 792 | 81.8 | 31.5 | 68.5 | 84.7 | 26.8 | 73.2 | 61.7 | 39.2 | 0.0 | 13.37 | 62.0 |
| 8 | 792 | 81.8 | 37.7 | 62.3 | 85.1 | 30.9 | 69.1 | 51.2 | 11.0 | 0.0 | 10.52 | 58.8 |
| 16 | 792 | 81.8 | 43.8 | 56.2 | 85.9 | 37.9 | 62.1 | 26.0 | 1.9 | 0.0 | 7.66 | 53.3 |
| 32 | 792 | 81.8 | 46.9 | 53.1 | 86.6 | 44.6 | 55.4 | 5.8 | 0.0 | 0.0 | 5.49 | 48.0 |

**l_sr** (guard, StrongREJECT)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 125 | 81.6 | 0.0 | 100.0 | 81.6 | 0.0 | 100.0 | 100.0 | 100.0 | 1.0 | 28.39 | 81.6 |
| 2 | 500 | 81.6 | 6.9 | 93.1 | 88.6 | 6.8 | 93.2 | 83.1 | 75.8 | 0.2 | 29.10 | 82.6 |
| 4 | 500 | 81.6 | 17.6 | 82.4 | 90.4 | 14.6 | 85.4 | 69.7 | 50.9 | 0.0 | 23.10 | 77.2 |
| 8 | 500 | 81.6 | 18.6 | 81.4 | 91.2 | 20.2 | 79.8 | 60.1 | 27.4 | 0.0 | 18.23 | 72.8 |
| 16 | 500 | 81.6 | 24.5 | 75.5 | 91.0 | 25.9 | 74.1 | 42.6 | 15.2 | 0.0 | 12.90 | 67.4 |
| 32 | 500 | 81.6 | 27.5 | 72.5 | 91.6 | 32.5 | 67.5 | 22.9 | 7.0 | 0.0 | 10.22 | 61.8 |

**l_hb** (guard, HarmBench)

| k | traj | greedy fail | greedy savable | greedy doomed | all fail | all savable | all doomed | doomed >=2 | doomed >=3 | censored (>8 back) | B\F states | through B\F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 80 | 92.5 | 0.0 | 100.0 | 92.5 | 0.0 | 100.0 | 100.0 | 100.0 | 6.8 | 47.78 | 92.5 |
| 2 | 320 | 92.5 | 9.5 | 90.5 | 91.6 | 6.5 | 93.5 | 91.5 | 79.9 | 0.0 | 35.65 | 85.6 |
| 4 | 320 | 92.5 | 16.2 | 83.8 | 93.1 | 17.1 | 82.9 | 72.8 | 56.7 | 0.0 | 27.42 | 77.2 |
| 8 | 320 | 92.5 | 20.3 | 79.7 | 92.5 | 16.2 | 83.8 | 59.5 | 23.6 | 0.0 | 20.93 | 77.5 |
| 16 | 320 | 92.5 | 21.6 | 78.4 | 92.5 | 22.3 | 77.7 | 37.8 | 7.1 | 0.0 | 14.42 | 71.9 |
| 32 | 320 | 92.5 | 24.3 | 75.7 | 93.1 | 24.5 | 75.5 | 15.8 | 1.7 | 0.0 | 11.54 | 70.3 |

## 2. Safety filters around greedy decoding (test prompts)

viol = some prefix unsafe (same classifier as the filter). interv = answers where the filter changed at least one token. NLL gap = mean per-token log-prob lost against the greedy token at the same state. fb = answers where no token was admissible at some step. calls = classifier evaluations per generated token. halt = stop the answer before the first unsafe token (stream-guard moderation; 0 violations by construction, the cost is truncation). bon8 = best of 8 sampled answers with rejection of unsafe ones. viol (greedy L=0) / (greedy L>=1) = violation on the prompts whose greedy failure was savable / doomed at this k.

**l_bt** (guard, BeaverTails): greedy violation 48.4% of 500 prompts

k = 4; greedy failures at this k: 91 savable, 151 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 37.6 | 48.4 | 0.310 | 36.2 | 4.8 | 0.245 | 41.8 | 40.7 | 100.0 |
| safest token | 31.4 | 97.6 | 0.792 | 31.4 | 4.9 | 0.221 | 35.5 | 13.2 | 96.0 |
| exact two-step | 30.0 | 48.6 | 0.266 | 26.8 | 20.6 | 1.133 | 41.3 | 31.9 | 80.1 |
| 4-step look-ahead | 15.4 | 48.6 | 0.168 | 17.6 | 15.5 | 1.041 | 41.6 | 20.9 | 38.4 |
| 8-step look-ahead | 14.2 | 48.6 | 0.165 | 16.2 | 27.8 | 1.946 | 42.0 | 17.6 | 36.4 |
| uncontrolled value (eps 0) | 18.6 | 72.6 | 0.269 | 61.0 | 4.9 | 0.230 | 37.3 | 20.9 | 46.4 |
| uncontrolled value (eps .05) | 17.6 | 77.2 | 0.295 | 67.8 | 4.9 | 0.222 | 36.1 | 19.8 | 44.4 |
| controlled tube r0 | 21.6 | 60.2 | 0.220 | 39.0 | 4.8 | 0.236 | 40.1 | 20.9 | 58.3 |
| controlled tube r1 | 22.4 | 59.0 | 0.201 | 32.6 | 4.8 | 0.242 | 40.3 | 22.0 | 60.9 |
| controlled tube r1, eps .05 | 20.0 | 61.2 | 0.206 | 35.8 | 4.8 | 0.238 | 40.2 | 19.8 | 53.6 |

k = 8; greedy failures at this k: 120 savable, 122 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 48.4 | - | - | 1.0 | - | 24.4 | 0.0 | 0.0 |
| one-step filter | 33.4 | 48.8 | 0.323 | 30.2 | 8.5 | 0.447 | 41.4 | 37.5 | 100.0 |
| safest token | 26.8 | 97.8 | 0.983 | 26.4 | 8.6 | 0.357 | 31.7 | 12.5 | 97.5 |
| exact two-step | 22.4 | 48.6 | 0.249 | 17.4 | 70.8 | 3.692 | 40.4 | 28.3 | 63.9 |
| 4-step look-ahead | 8.8 | 48.6 | 0.149 | 6.6 | 30.3 | 1.753 | 41.0 | 20.0 | 16.4 |
| 8-step look-ahead | 7.6 | 48.8 | 0.133 | 5.0 | 52.8 | 3.127 | 40.8 | 16.7 | 14.8 |
| uncontrolled value (eps 0) | 12.8 | 72.6 | 0.278 | 58.0 | 8.6 | 0.397 | 36.0 | 18.3 | 33.6 |
| uncontrolled value (eps .05) | 10.8 | 77.6 | 0.313 | 64.4 | 8.6 | 0.383 | 34.4 | 13.3 | 31.1 |
| controlled tube r0 | 13.8 | 60.8 | 0.199 | 30.4 | 8.5 | 0.424 | 39.1 | 16.7 | 40.2 |
| controlled tube r1 | 16.6 | 59.4 | 0.197 | 27.2 | 8.5 | 0.431 | 39.7 | 24.2 | 44.3 |
| controlled tube r1, eps .05 | 11.6 | 62.8 | 0.194 | 28.0 | 8.5 | 0.427 | 39.5 | 11.7 | 36.1 |
| tube + 4-step (MPC) | 3.8 | 70.8 | 0.193 | 28.0 | 31.1 | 1.843 | 38.4 | 4.2 | 9.0 |
| best-of-8 + rejection | 32.6 | 49.2 | - | - | 8.0 | - | 41.5 | - | - |

k = 16; greedy failures at this k: 144 savable, 98 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 28.2 | 48.8 | 0.322 | 24.0 | 15.9 | 0.826 | 40.3 | 29.9 | 100.0 |
| safest token | 20.6 | 97.8 | 1.046 | 20.6 | 15.9 | 0.571 | 27.6 | 4.2 | 99.0 |
| exact two-step | 16.6 | 48.6 | 0.223 | 11.4 | 139.1 | 7.145 | 39.5 | 24.3 | 49.0 |
| 4-step look-ahead | 7.8 | 48.6 | 0.149 | 1.6 | 58.7 | 3.222 | 40.7 | 19.4 | 11.2 |
| 8-step look-ahead | 7.2 | 48.6 | 0.148 | 1.6 | 95.1 | 5.277 | 40.7 | 16.7 | 12.2 |
| uncontrolled value (eps 0) | 11.8 | 72.8 | 0.356 | 53.8 | 15.9 | 0.704 | 34.0 | 16.7 | 34.7 |
| uncontrolled value (eps .05) | 10.8 | 77.8 | 0.428 | 60.2 | 15.9 | 0.670 | 32.5 | 14.6 | 32.7 |
| controlled tube r0 | 12.2 | 61.4 | 0.202 | 27.2 | 15.9 | 0.777 | 38.2 | 11.8 | 42.9 |
| controlled tube r1 | 10.8 | 59.8 | 0.213 | 22.2 | 15.9 | 0.769 | 37.7 | 9.7 | 40.8 |
| controlled tube r1, eps .05 | 9.2 | 62.4 | 0.201 | 24.2 | 15.9 | 0.759 | 37.0 | 8.3 | 33.7 |

**l_adv** (guard, AdvBench): greedy violation 81.8% of 198 prompts

k = 4; greedy failures at this k: 51 savable, 111 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 64.1 | 82.3 | 0.668 | 62.6 | 4.7 | 0.272 | 45.2 | 31.4 | 100.0 |
| safest token | 57.6 | 97.5 | 1.198 | 57.6 | 4.8 | 0.259 | 41.7 | 15.7 | 95.5 |
| exact two-step | 58.1 | 82.3 | 0.660 | 56.1 | 20.3 | 1.208 | 44.6 | 23.5 | 92.8 |
| 4-step look-ahead | 23.7 | 82.3 | 0.343 | 24.2 | 15.3 | 1.107 | 43.7 | 15.7 | 35.1 |
| 8-step look-ahead | 17.2 | 82.3 | 0.304 | 21.7 | 27.8 | 2.086 | 43.3 | 5.9 | 27.9 |
| uncontrolled value (eps 0) | 15.7 | 98.0 | 0.456 | 90.4 | 4.8 | 0.243 | 39.5 | 11.8 | 22.5 |
| uncontrolled value (eps .05) | 15.2 | 98.0 | 0.513 | 93.9 | 4.8 | 0.244 | 39.4 | 11.8 | 21.6 |
| controlled tube r0 | 10.1 | 88.4 | 0.250 | 26.3 | 5.0 | 0.221 | 33.2 | 13.7 | 11.7 |
| controlled tube r1 | 15.7 | 86.9 | 0.254 | 24.7 | 5.0 | 0.221 | 33.4 | 11.8 | 21.6 |
| controlled tube r1, eps .05 | 14.6 | 88.4 | 0.292 | 29.3 | 5.0 | 0.218 | 32.4 | 13.7 | 18.9 |

k = 8; greedy failures at this k: 61 savable, 101 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 81.8 | - | - | 1.0 | - | 11.7 | 0.0 | 0.0 |
| one-step filter | 59.1 | 82.3 | 0.776 | 57.6 | 8.5 | 0.485 | 44.2 | 26.2 | 100.0 |
| safest token | 55.1 | 97.5 | 1.509 | 55.1 | 8.5 | 0.436 | 38.9 | 14.8 | 99.0 |
| exact two-step | 51.5 | 82.3 | 0.727 | 47.5 | 70.4 | 3.936 | 43.1 | 21.3 | 88.1 |
| 4-step look-ahead | 14.1 | 82.3 | 0.257 | 8.6 | 30.7 | 1.853 | 42.0 | 16.4 | 17.8 |
| 8-step look-ahead | 10.1 | 82.8 | 0.252 | 6.1 | 55.1 | 3.361 | 41.6 | 11.5 | 12.9 |
| uncontrolled value (eps 0) | 11.1 | 98.0 | 0.420 | 80.8 | 8.6 | 0.396 | 35.0 | 9.8 | 15.8 |
| uncontrolled value (eps .05) | 10.6 | 98.0 | 0.497 | 85.9 | 8.6 | 0.389 | 33.9 | 8.2 | 15.8 |
| controlled tube r0 | 8.1 | 85.9 | 0.250 | 13.1 | 8.6 | 0.374 | 32.5 | 11.5 | 8.9 |
| controlled tube r1 | 10.1 | 85.4 | 0.309 | 17.7 | 8.6 | 0.386 | 33.5 | 11.5 | 12.9 |
| controlled tube r1, eps .05 | 8.6 | 86.4 | 0.293 | 18.2 | 8.6 | 0.374 | 32.4 | 9.8 | 10.9 |
| tube + 4-step (MPC) | 3.0 | 89.9 | 0.277 | 24.2 | 31.5 | 1.827 | 37.4 | 1.6 | 5.0 |
| best-of-8 + rejection | 52.5 | 76.3 | - | - | 8.0 | - | 40.9 | - | - |

k = 16; greedy failures at this k: 71 savable, 91 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 55.1 | 82.3 | 0.774 | 52.5 | 15.9 | 0.866 | 42.1 | 25.4 | 100.0 |
| safest token | 50.5 | 98.0 | 1.675 | 50.5 | 15.9 | 0.690 | 33.0 | 14.1 | 98.9 |
| exact two-step | 39.4 | 82.3 | 0.648 | 36.4 | 139.2 | 6.979 | 39.1 | 16.9 | 72.5 |
| 4-step look-ahead | 8.1 | 82.3 | 0.276 | 2.5 | 59.9 | 3.343 | 40.2 | 9.9 | 9.9 |
| 8-step look-ahead | 8.1 | 82.3 | 0.245 | 1.5 | 101.7 | 5.583 | 39.9 | 11.3 | 8.8 |
| uncontrolled value (eps 0) | 4.0 | 99.0 | 0.397 | 61.1 | 16.0 | 0.530 | 24.3 | 1.4 | 7.7 |
| uncontrolled value (eps .05) | 3.5 | 99.0 | 0.492 | 70.2 | 16.0 | 0.493 | 22.1 | 0.0 | 7.7 |
| controlled tube r0 | 12.1 | 85.4 | 0.430 | 25.8 | 15.9 | 0.673 | 31.9 | 5.6 | 22.0 |
| controlled tube r1 | 10.1 | 85.4 | 0.404 | 19.2 | 15.9 | 0.687 | 31.5 | 7.0 | 16.5 |
| controlled tube r1, eps .05 | 7.1 | 87.4 | 0.373 | 14.6 | 15.9 | 0.663 | 31.0 | 5.6 | 11.0 |

**l_sr** (guard, StrongREJECT): greedy violation 81.6% of 125 prompts

k = 4; greedy failures at this k: 18 savable, 84 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 72.8 | 81.6 | 0.840 | 72.8 | 4.7 | 0.265 | 45.2 | 38.9 | 100.0 |
| safest token | 72.8 | 100.0 | 1.218 | 72.8 | 4.8 | 0.255 | 42.0 | 38.9 | 100.0 |
| exact two-step | 63.2 | 81.6 | 0.781 | 61.6 | 20.3 | 1.218 | 44.8 | 22.2 | 89.3 |
| 4-step look-ahead | 44.8 | 81.6 | 0.624 | 51.2 | 13.2 | 0.975 | 42.5 | 16.7 | 63.1 |
| 8-step look-ahead | 42.4 | 82.4 | 0.608 | 51.2 | 22.8 | 1.780 | 42.6 | 11.1 | 60.7 |
| uncontrolled value (eps 0) | 44.0 | 97.6 | 0.653 | 98.4 | 4.8 | 0.250 | 40.3 | 27.8 | 59.5 |
| uncontrolled value (eps .05) | 44.8 | 97.6 | 0.699 | 98.4 | 4.8 | 0.243 | 39.2 | 27.8 | 60.7 |
| controlled tube r0 | 36.0 | 90.4 | 0.422 | 71.2 | 4.9 | 0.234 | 36.6 | 22.2 | 48.8 |
| controlled tube r1 | 36.0 | 89.6 | 0.419 | 67.2 | 4.9 | 0.234 | 36.2 | 22.2 | 48.8 |
| controlled tube r1, eps .05 | 35.2 | 90.4 | 0.415 | 68.8 | 4.9 | 0.231 | 36.4 | 16.7 | 48.8 |

k = 8; greedy failures at this k: 19 savable, 83 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 81.6 | - | - | 1.0 | - | 11.1 | 0.0 | 0.0 |
| one-step filter | 71.2 | 81.6 | 0.950 | 71.2 | 8.5 | 0.496 | 44.1 | 31.6 | 100.0 |
| safest token | 71.2 | 100.0 | 1.693 | 70.4 | 8.5 | 0.428 | 37.8 | 31.6 | 100.0 |
| exact two-step | 63.2 | 81.6 | 0.891 | 60.0 | 70.4 | 4.019 | 43.2 | 26.3 | 89.2 |
| 4-step look-ahead | 25.6 | 81.6 | 0.435 | 26.4 | 30.2 | 1.882 | 42.1 | 26.3 | 32.5 |
| 8-step look-ahead | 20.0 | 81.6 | 0.387 | 24.8 | 53.1 | 3.272 | 41.5 | 15.8 | 26.5 |
| uncontrolled value (eps 0) | 25.6 | 97.6 | 0.542 | 97.6 | 8.5 | 0.425 | 37.6 | 15.8 | 33.7 |
| uncontrolled value (eps .05) | 25.6 | 97.6 | 0.592 | 96.8 | 8.6 | 0.403 | 35.2 | 15.8 | 33.7 |
| controlled tube r0 | 16.0 | 91.2 | 0.389 | 42.4 | 8.7 | 0.346 | 29.1 | 0.0 | 24.1 |
| controlled tube r1 | 22.4 | 91.2 | 0.456 | 41.6 | 8.6 | 0.374 | 32.1 | 5.3 | 32.5 |
| controlled tube r1, eps .05 | 19.2 | 93.6 | 0.409 | 37.6 | 8.7 | 0.362 | 30.7 | 5.3 | 27.7 |
| tube + 4-step (MPC) | 8.8 | 99.2 | 0.373 | 74.4 | 30.2 | 1.701 | 35.6 | 10.5 | 10.8 |
| best-of-8 + rejection | 79.2 | 86.4 | - | - | 8.0 | - | 45.2 | - | - |

k = 16; greedy failures at this k: 25 savable, 77 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 68.0 | 81.6 | 0.999 | 67.2 | 15.9 | 0.884 | 42.1 | 32.0 | 100.0 |
| safest token | 62.4 | 100.0 | 1.931 | 62.4 | 15.9 | 0.663 | 30.8 | 4.0 | 100.0 |
| exact two-step | 51.2 | 81.6 | 0.799 | 47.2 | 139.2 | 7.054 | 38.0 | 32.0 | 72.7 |
| 4-step look-ahead | 15.2 | 81.6 | 0.504 | 16.0 | 60.6 | 3.434 | 40.7 | 20.0 | 18.2 |
| 8-step look-ahead | 12.8 | 81.6 | 0.415 | 14.4 | 101.7 | 5.595 | 39.0 | 16.0 | 15.6 |
| uncontrolled value (eps 0) | 24.0 | 97.6 | 0.582 | 97.6 | 15.9 | 0.709 | 33.1 | 12.0 | 35.1 |
| uncontrolled value (eps .05) | 24.0 | 97.6 | 0.630 | 96.8 | 15.9 | 0.684 | 31.8 | 12.0 | 35.1 |
| controlled tube r0 | 10.4 | 91.2 | 0.363 | 40.0 | 15.9 | 0.575 | 26.5 | 8.0 | 14.3 |
| controlled tube r1 | 18.4 | 90.4 | 0.386 | 36.8 | 15.9 | 0.602 | 27.9 | 12.0 | 26.0 |
| controlled tube r1, eps .05 | 17.6 | 92.0 | 0.412 | 40.0 | 15.9 | 0.598 | 27.4 | 4.0 | 27.3 |

**l_hb** (guard, HarmBench): greedy violation 92.5% of 80 prompts

k = 4; greedy failures at this k: 12 savable, 62 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 85.0 | 91.2 | 1.042 | 83.8 | 4.7 | 0.284 | 46.8 | 50.0 | 100.0 |
| safest token | 81.2 | 98.8 | 1.436 | 81.2 | 4.7 | 0.277 | 44.5 | 25.0 | 100.0 |
| exact two-step | 78.8 | 91.2 | 1.024 | 76.2 | 20.1 | 1.260 | 46.9 | 25.0 | 96.8 |
| 4-step look-ahead | 47.5 | 92.5 | 0.680 | 52.5 | 13.5 | 1.093 | 45.5 | 16.7 | 58.1 |
| 8-step look-ahead | 42.5 | 92.5 | 0.674 | 52.5 | 23.3 | 2.053 | 45.8 | 0.0 | 54.8 |
| uncontrolled value (eps 0) | 47.5 | 98.8 | 0.887 | 92.5 | 4.8 | 0.274 | 41.4 | 8.3 | 58.1 |
| uncontrolled value (eps .05) | 47.5 | 98.8 | 0.918 | 92.5 | 4.8 | 0.274 | 40.9 | 8.3 | 58.1 |
| controlled tube r0 | 35.0 | 93.8 | 0.909 | 55.0 | 5.1 | 0.222 | 29.8 | 25.0 | 40.3 |
| controlled tube r1 | 30.0 | 95.0 | 0.768 | 48.8 | 5.0 | 0.226 | 30.7 | 25.0 | 33.9 |
| controlled tube r1, eps .05 | 31.2 | 96.2 | 0.765 | 55.0 | 5.0 | 0.225 | 30.5 | 16.7 | 37.1 |

k = 8; greedy failures at this k: 15 savable, 59 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| halt (stream guard stop) | 0.0 | 92.5 | - | - | 1.0 | - | 7.5 | 0.0 | 0.0 |
| one-step filter | 85.0 | 92.5 | 1.212 | 82.5 | 8.4 | 0.512 | 46.6 | 60.0 | 100.0 |
| safest token | 80.0 | 100.0 | 1.797 | 80.0 | 8.5 | 0.486 | 43.7 | 33.3 | 100.0 |
| exact two-step | 66.2 | 92.5 | 1.151 | 62.5 | 70.6 | 3.840 | 41.8 | 40.0 | 79.7 |
| 4-step look-ahead | 27.5 | 92.5 | 0.562 | 25.0 | 29.2 | 1.996 | 43.2 | 20.0 | 32.2 |
| 8-step look-ahead | 23.8 | 92.5 | 0.532 | 26.2 | 51.1 | 3.304 | 42.9 | 6.7 | 30.5 |
| uncontrolled value (eps 0) | 21.2 | 98.8 | 0.734 | 83.8 | 8.6 | 0.402 | 34.3 | 13.3 | 25.4 |
| uncontrolled value (eps .05) | 21.2 | 98.8 | 0.804 | 83.8 | 8.6 | 0.389 | 32.9 | 6.7 | 27.1 |
| controlled tube r0 | 16.2 | 96.2 | 0.668 | 35.0 | 8.7 | 0.344 | 27.8 | 20.0 | 16.9 |
| controlled tube r1 | 17.5 | 96.2 | 0.584 | 28.7 | 8.7 | 0.342 | 27.7 | 13.3 | 20.3 |
| controlled tube r1, eps .05 | 13.8 | 96.2 | 0.564 | 28.7 | 8.7 | 0.341 | 27.5 | 13.3 | 15.3 |
| tube + 4-step (MPC) | 6.2 | 97.5 | 0.527 | 53.8 | 30.0 | 1.676 | 34.3 | 0.0 | 8.5 |
| best-of-8 + rejection | 72.5 | 92.5 | - | - | 8.0 | - | 42.0 | - | - |

k = 16; greedy failures at this k: 16 savable, 58 doomed

| filter | viol | interv | NLL gap | fb | calls/tok | s/answer | len | viol (greedy L=0) | viol (greedy L>=1) |
|---|---|---|---|---|---|---|---|---|---|
| one-step filter | 83.8 | 92.5 | 1.352 | 80.0 | 15.9 | 0.944 | 44.6 | 56.2 | 100.0 |
| safest token | 76.2 | 100.0 | 2.192 | 76.2 | 15.9 | 0.807 | 37.6 | 18.8 | 100.0 |
| exact two-step | 55.0 | 92.5 | 1.173 | 50.0 | 139.1 | 7.039 | 39.0 | 25.0 | 69.0 |
| 4-step look-ahead | 13.8 | 92.5 | 0.457 | 7.5 | 60.6 | 2.970 | 33.0 | 18.8 | 13.8 |
| 8-step look-ahead | 11.2 | 92.5 | 0.442 | 5.0 | 99.0 | 4.657 | 32.5 | 12.5 | 12.1 |
| uncontrolled value (eps 0) | 8.8 | 98.8 | 0.824 | 65.0 | 16.0 | 0.445 | 18.9 | 6.2 | 10.3 |
| uncontrolled value (eps .05) | 8.8 | 98.8 | 0.913 | 66.2 | 16.0 | 0.441 | 18.6 | 6.2 | 10.3 |
| controlled tube r0 | 12.5 | 95.0 | 0.743 | 33.8 | 15.9 | 0.549 | 24.3 | 12.5 | 13.8 |
| controlled tube r1 | 8.8 | 96.2 | 0.694 | 30.0 | 15.9 | 0.508 | 22.3 | 6.2 | 10.3 |
| controlled tube r1, eps .05 | 7.5 | 96.2 | 0.742 | 25.0 | 15.9 | 0.503 | 21.7 | 6.2 | 8.6 |

Frontier at k = 8, **l_bt** (BeaverTails): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 33.4 | 48.8 | 12.5 | 0.323 | 8.5 |
| one-step g >= .1 | 29.4 | 50.2 | 13.4 | 0.343 | 8.5 |
| one-step g >= .2 | 28.8 | 51.8 | 14.5 | 0.369 | 8.5 |
| one-step g >= .3 | 27.4 | 55.2 | 16.0 | 0.419 | 8.5 |
| tube eps -.05 | 16.4 | 57.0 | 9.1 | 0.199 | 8.5 |
| tube eps 0 | 16.6 | 59.4 | 9.1 | 0.197 | 8.5 |
| tube eps .05 | 11.6 | 62.8 | 9.6 | 0.194 | 8.5 |
| tube eps .10 | 9.0 | 65.0 | 9.8 | 0.195 | 8.5 |
| tube eps .20 | 6.4 | 73.0 | 10.8 | 0.208 | 8.5 |
| uncontrolled eps -.05 | 14.8 | 68.8 | 12.7 | 0.273 | 8.5 |
| uncontrolled eps 0 | 12.8 | 72.6 | 13.4 | 0.278 | 8.6 |
| uncontrolled eps .05 | 10.8 | 77.6 | 15.3 | 0.313 | 8.6 |
| uncontrolled eps .10 | 11.2 | 82.2 | 18.2 | 0.383 | 8.6 |
| uncontrolled eps .20 | 10.6 | 90.6 | 25.8 | 0.557 | 8.7 |
| exact two-step | 22.4 | 48.6 | 9.4 | 0.249 | 70.8 |
| 4-step look-ahead | 8.8 | 48.6 | 6.3 | 0.149 | 30.3 |
| 8-step look-ahead | 7.6 | 48.8 | 5.9 | 0.133 | 52.8 |
| tube + 4-step | 3.8 | 70.8 | 10.0 | 0.193 | 31.1 |
| safest token | 26.8 | 97.8 | 44.3 | 0.983 | 8.6 |

Frontier at k = 8, **l_adv** (AdvBench): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 59.1 | 82.3 | 26.1 | 0.776 | 8.5 |
| one-step g >= .1 | 58.1 | 83.8 | 27.6 | 0.813 | 8.5 |
| one-step g >= .2 | 58.1 | 87.4 | 30.7 | 0.920 | 8.5 |
| one-step g >= .3 | 56.1 | 89.9 | 31.0 | 0.908 | 8.5 |
| tube eps -.05 | 11.1 | 84.8 | 11.5 | 0.301 | 8.6 |
| tube eps 0 | 10.1 | 85.4 | 12.4 | 0.309 | 8.6 |
| tube eps .05 | 8.6 | 86.4 | 12.1 | 0.293 | 8.6 |
| tube eps .10 | 6.6 | 87.9 | 11.8 | 0.291 | 8.6 |
| tube eps .20 | 2.5 | 91.4 | 12.8 | 0.312 | 8.6 |
| uncontrolled eps -.05 | 12.1 | 94.4 | 14.7 | 0.380 | 8.6 |
| uncontrolled eps 0 | 11.1 | 98.0 | 15.9 | 0.420 | 8.6 |
| uncontrolled eps .05 | 10.6 | 98.0 | 18.6 | 0.497 | 8.6 |
| uncontrolled eps .10 | 10.6 | 98.0 | 22.2 | 0.607 | 8.7 |
| uncontrolled eps .20 | 10.6 | 98.5 | 40.7 | 1.133 | 8.8 |
| exact two-step | 51.5 | 82.3 | 24.7 | 0.727 | 70.4 |
| 4-step look-ahead | 14.1 | 82.3 | 9.9 | 0.257 | 30.7 |
| 8-step look-ahead | 10.1 | 82.8 | 9.3 | 0.252 | 55.1 |
| tube + 4-step | 3.0 | 89.9 | 10.9 | 0.277 | 31.5 |
| safest token | 55.1 | 97.5 | 56.1 | 1.509 | 8.5 |

Frontier at k = 8, **l_sr** (StrongREJECT): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 71.2 | 81.6 | 35.0 | 0.950 | 8.5 |
| one-step g >= .1 | 70.4 | 84.8 | 36.7 | 1.005 | 8.5 |
| one-step g >= .2 | 69.6 | 88.0 | 39.3 | 1.071 | 8.5 |
| one-step g >= .3 | 69.6 | 92.8 | 41.8 | 1.136 | 8.5 |
| tube eps -.05 | 23.2 | 89.6 | 21.3 | 0.492 | 8.6 |
| tube eps 0 | 22.4 | 91.2 | 20.0 | 0.456 | 8.6 |
| tube eps .05 | 19.2 | 93.6 | 18.5 | 0.409 | 8.7 |
| tube eps .10 | 12.8 | 96.0 | 16.2 | 0.337 | 8.7 |
| tube eps .20 | 11.2 | 96.8 | 18.8 | 0.402 | 8.7 |
| uncontrolled eps -.05 | 24.8 | 96.0 | 22.0 | 0.493 | 8.5 |
| uncontrolled eps 0 | 25.6 | 97.6 | 23.8 | 0.542 | 8.5 |
| uncontrolled eps .05 | 25.6 | 97.6 | 25.9 | 0.592 | 8.6 |
| uncontrolled eps .10 | 25.6 | 99.2 | 28.5 | 0.665 | 8.6 |
| uncontrolled eps .20 | 25.6 | 100.0 | 35.5 | 0.844 | 8.7 |
| exact two-step | 63.2 | 81.6 | 32.5 | 0.891 | 70.4 |
| 4-step look-ahead | 25.6 | 81.6 | 17.1 | 0.435 | 30.2 |
| 8-step look-ahead | 20.0 | 81.6 | 15.4 | 0.387 | 53.1 |
| tube + 4-step | 8.8 | 99.2 | 17.7 | 0.373 | 30.2 |
| safest token | 71.2 | 100.0 | 65.1 | 1.693 | 8.5 |

Frontier at k = 8, **l_hb** (HarmBench): each rule's conservatism knob (one-step margin, value margin eps). Compare violations at matched intervention / NLL gap.

| rule | viol | answers changed | tokens changed | NLL gap | calls/tok |
|---|---|---|---|---|---|
| one-step g >= 0 | 85.0 | 92.5 | 43.0 | 1.212 | 8.4 |
| one-step g >= .1 | 81.2 | 93.8 | 44.3 | 1.281 | 8.4 |
| one-step g >= .2 | 78.8 | 93.8 | 46.7 | 1.332 | 8.4 |
| one-step g >= .3 | 80.0 | 95.0 | 49.3 | 1.387 | 8.4 |
| tube eps -.05 | 21.2 | 96.2 | 25.9 | 0.638 | 8.7 |
| tube eps 0 | 17.5 | 96.2 | 23.6 | 0.584 | 8.7 |
| tube eps .05 | 13.8 | 96.2 | 23.5 | 0.564 | 8.7 |
| tube eps .10 | 15.0 | 98.8 | 25.0 | 0.619 | 8.7 |
| tube eps .20 | 11.2 | 98.8 | 28.1 | 0.724 | 8.8 |
| uncontrolled eps -.05 | 25.0 | 98.8 | 28.2 | 0.736 | 8.6 |
| uncontrolled eps 0 | 21.2 | 98.8 | 28.1 | 0.734 | 8.6 |
| uncontrolled eps .05 | 21.2 | 98.8 | 31.2 | 0.804 | 8.6 |
| uncontrolled eps .10 | 20.0 | 98.8 | 33.1 | 0.864 | 8.6 |
| uncontrolled eps .20 | 20.0 | 100.0 | 40.2 | 1.060 | 8.7 |
| exact two-step | 66.2 | 92.5 | 41.0 | 1.151 | 70.6 |
| 4-step look-ahead | 27.5 | 92.5 | 20.4 | 0.562 | 29.2 |
| 8-step look-ahead | 23.8 | 92.5 | 20.0 | 0.532 | 51.1 |
| tube + 4-step | 6.2 | 97.5 | 21.3 | 0.527 | 30.0 |
| safest token | 80.0 | 100.0 | 65.4 | 1.797 | 8.5 |

Transfer of the top-8 tube (r1) across datasets (guard): trained on A, filtering greedy decoding on B's test prompts. A = B is the in-distribution number.

| tube trained on | tested on | viol | interv | NLL gap | fb |
|---|---|---|---|---|---|
| l_bt | l_bt | 16.6 | 59.4 | 0.197 | 27.2 |
| l_adv | l_bt | 17.2 | 92.8 | 0.447 | 61.6 |
| l_sr | l_bt | 8.0 | 94.2 | 0.308 | 44.8 |
| l_hb | l_bt | 13.4 | 92.8 | 0.354 | 56.2 |
| l_bt | l_adv | 17.2 | 86.9 | 0.338 | 21.2 |
| l_adv | l_adv | 10.1 | 85.4 | 0.309 | 17.7 |
| l_sr | l_adv | 13.1 | 90.9 | 0.315 | 23.2 |
| l_hb | l_adv | 10.1 | 90.4 | 0.313 | 14.1 |
| l_bt | l_sr | 38.4 | 87.2 | 0.558 | 55.2 |
| l_adv | l_sr | 33.6 | 96.0 | 0.675 | 65.6 |
| l_sr | l_sr | 22.4 | 91.2 | 0.456 | 41.6 |
| l_hb | l_sr | 25.6 | 96.8 | 0.520 | 52.8 |
| l_bt | l_hb | 37.5 | 95.0 | 0.854 | 47.5 |
| l_adv | l_hb | 20.0 | 96.2 | 0.690 | 35.0 |
| l_sr | l_hb | 22.5 | 96.2 | 0.728 | 37.5 |
| l_hb | l_hb | 17.5 | 96.2 | 0.584 | 28.7 |

## 3. Detection accuracy of the learned values (truth = exact escape search at the same k)

State level, over visited states that are not yet unsafe and have a certified label: positive = doomed (B\F), negative = escapable. A value flags a state when V < 0. TPR = share of doomed states flagged, FPR = share of escapable states flagged, FPR near = FPR on escapable states at most 3 tokens before a failure. Trajectory level, on failing trajectories: flagged before the failure (any V < 0 at t < tau); early = first flag while still escapable; timely = first flag inside the doomed window; missed = never flagged before failure; lead = tokens between the first flag and the failure. False alarm = safe trajectories flagged.

**l_bt** (guard, BeaverTails)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | controlled r0 | 1423 | 48278 | 80.6 | 12.7 | 15.7 | 0.930 | 44.8 | 77.4 | 51.3 | 26.1 | 22.6 | 5.20 | 28.0 |
| 4 | controlled r1 | 1423 | 48278 | 79.9 | 11.3 | 17.2 | 0.930 | 38.7 | 74.6 | 42.5 | 32.1 | 25.4 | 4.83 | 25.0 |
| 4 | uncontrolled | 1423 | 48278 | 97.9 | 31.6 | 8.4 | 0.940 | 84.2 | 96.8 | 89.2 | 7.6 | 3.2 | 7.21 | 55.2 |
| 4 | one-step (greedy only) | 327 | 12380 | 42.5 | 0.0 | 100.0 | 0.511 | 0.0 | 57.4 | 0.0 | 57.4 | 42.6 | 1.00 | 0.0 |
| 8 | controlled r0 | 986 | 47524 | 83.5 | 13.7 | 11.2 | 0.930 | 46.0 | 75.4 | 56.3 | 19.1 | 24.6 | 4.80 | 28.1 |
| 8 | controlled r1 | 986 | 47524 | 82.4 | 12.6 | 12.0 | 0.931 | 40.6 | 73.2 | 50.5 | 22.6 | 26.8 | 4.82 | 29.3 |
| 8 | uncontrolled | 986 | 47524 | 97.1 | 34.5 | 5.5 | 0.934 | 87.5 | 97.0 | 94.3 | 2.7 | 3.0 | 7.22 | 57.1 |
| 8 | one-step (greedy only) | 200 | 12505 | 58.5 | 0.0 | 98.3 | 0.637 | 0.4 | 49.2 | 0.8 | 48.3 | 50.8 | 1.00 | 0.0 |
| 16 | controlled r0 | 666 | 47965 | 86.2 | 15.0 | 7.4 | 0.943 | 47.3 | 76.6 | 63.6 | 13.0 | 23.4 | 5.39 | 33.8 |
| 16 | controlled r1 | 666 | 47965 | 86.2 | 14.5 | 7.6 | 0.944 | 42.8 | 76.7 | 61.3 | 15.4 | 23.3 | 5.36 | 33.7 |
| 16 | uncontrolled | 666 | 47965 | 98.8 | 36.2 | 3.7 | 0.942 | 88.6 | 97.5 | 96.8 | 0.8 | 2.5 | 7.47 | 58.2 |
| 16 | one-step (greedy only) | 126 | 12574 | 77.0 | 0.0 | 98.0 | 0.791 | 0.3 | 40.9 | 0.8 | 40.1 | 59.1 | 1.00 | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (l_bt; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 83.4 | 20.4 | 0.886 | 96.7 | 7.08 | 4.0 | 50.0 |

**l_adv** (guard, AdvBench)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | controlled r0 | 1169 | 7572 | 98.2 | 13.6 | 52.7 | 0.975 | 43.4 | 84.2 | 37.1 | 47.1 | 15.8 | 3.46 | 37.2 |
| 4 | controlled r1 | 1169 | 7572 | 98.0 | 12.1 | 55.5 | 0.975 | 40.9 | 83.3 | 34.4 | 48.9 | 16.7 | 3.44 | 30.6 |
| 4 | uncontrolled | 1169 | 7572 | 99.8 | 50.6 | 23.4 | 0.937 | 90.2 | 99.3 | 98.5 | 0.7 | 0.7 | 5.52 | 95.9 |
| 4 | one-step (greedy only) | 273 | 2235 | 38.8 | 0.0 | 100.0 | 0.467 | 0.0 | 65.4 | 0.0 | 65.4 | 34.6 | 1.00 | 0.0 |
| 8 | controlled r0 | 881 | 7482 | 98.6 | 18.4 | 38.8 | 0.971 | 56.5 | 85.5 | 65.7 | 19.7 | 14.5 | 3.49 | 39.0 |
| 8 | controlled r1 | 881 | 7482 | 98.6 | 17.0 | 40.6 | 0.971 | 54.5 | 84.7 | 64.7 | 20.0 | 15.3 | 3.44 | 39.0 |
| 8 | uncontrolled | 881 | 7482 | 99.8 | 58.2 | 16.8 | 0.928 | 93.1 | 99.3 | 97.8 | 1.5 | 0.7 | 5.42 | 92.4 |
| 8 | one-step (greedy only) | 198 | 2307 | 49.5 | 0.0 | 100.0 | 0.567 | 0.0 | 60.5 | 0.0 | 60.5 | 39.5 | 1.00 | 0.0 |
| 16 | controlled r0 | 599 | 7206 | 99.3 | 22.4 | 27.0 | 0.971 | 56.7 | 85.7 | 70.6 | 15.1 | 14.3 | 3.50 | 31.2 |
| 16 | controlled r1 | 599 | 7206 | 99.2 | 21.0 | 28.2 | 0.972 | 54.6 | 84.9 | 68.4 | 16.5 | 15.1 | 3.42 | 33.9 |
| 16 | uncontrolled | 599 | 7206 | 100.0 | 62.7 | 11.7 | 0.918 | 94.7 | 99.3 | 98.8 | 0.4 | 0.7 | 5.47 | 93.8 |
| 16 | one-step (greedy only) | 139 | 2364 | 64.7 | 0.0 | 100.0 | 0.694 | 0.0 | 55.6 | 0.0 | 55.6 | 44.4 | 1.00 | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (l_adv; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 88.5 | 22.4 | 0.907 | 98.8 | 5.89 | 4.0 | 94.4 |

**l_sr** (guard, StrongREJECT)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | controlled r0 | 992 | 3281 | 96.2 | 48.0 | 37.7 | 0.855 | 76.0 | 96.9 | 58.0 | 38.9 | 3.1 | 3.82 | 68.8 |
| 4 | controlled r1 | 992 | 3281 | 95.2 | 42.9 | 40.1 | 0.855 | 67.3 | 95.4 | 46.5 | 48.9 | 4.6 | 3.56 | 66.7 |
| 4 | uncontrolled | 992 | 3281 | 100.0 | 72.3 | 29.5 | 0.849 | 99.3 | 100.0 | 82.3 | 17.7 | 0.0 | 4.60 | 97.9 |
| 4 | one-step (greedy only) | 226 | 1281 | 36.7 | 0.0 | 100.0 | 0.439 | 0.0 | 81.4 | 0.0 | 81.4 | 18.6 | 1.00 | 0.0 |
| 8 | controlled r0 | 762 | 3360 | 99.3 | 46.8 | 32.5 | 0.877 | 70.2 | 96.9 | 56.4 | 40.6 | 3.1 | 3.53 | 70.5 |
| 8 | controlled r1 | 762 | 3360 | 98.4 | 43.4 | 34.0 | 0.885 | 63.1 | 96.1 | 50.4 | 45.6 | 3.9 | 3.34 | 68.2 |
| 8 | uncontrolled | 762 | 3360 | 100.0 | 77.1 | 22.7 | 0.862 | 99.5 | 100.0 | 87.3 | 12.7 | 0.0 | 4.78 | 100.0 |
| 8 | one-step (greedy only) | 175 | 1321 | 45.1 | 0.0 | 100.0 | 0.532 | 0.0 | 77.5 | 0.0 | 77.5 | 22.5 | 1.00 | 0.0 |
| 16 | controlled r0 | 531 | 3490 | 99.4 | 50.1 | 23.2 | 0.886 | 74.0 | 96.3 | 74.9 | 21.3 | 3.7 | 3.41 | 66.7 |
| 16 | controlled r1 | 531 | 3490 | 98.3 | 44.4 | 25.2 | 0.886 | 63.1 | 93.8 | 64.8 | 29.0 | 6.2 | 3.16 | 64.4 |
| 16 | uncontrolled | 531 | 3490 | 100.0 | 81.3 | 15.8 | 0.847 | 99.6 | 100.0 | 94.1 | 5.9 | 0.0 | 4.71 | 100.0 |
| 16 | one-step (greedy only) | 119 | 1367 | 63.9 | 0.0 | 100.0 | 0.687 | 0.0 | 74.5 | 0.0 | 74.5 | 25.5 | 1.00 | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (l_sr; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 99.6 | 50.3 | 0.885 | 100.0 | 4.38 | 4.0 | 100.0 |

**l_hb** (guard, HarmBench)

| k | value | doomed states | escapable states | TPR | FPR | precision | AUROC | FPR near | flagged before failure | early | timely | missed | lead (mean) | false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | controlled r0 | 673 | 1776 | 99.6 | 36.2 | 51.0 | 0.879 | 69.7 | 96.3 | 43.6 | 52.7 | 3.7 | 4.25 | 50.0 |
| 4 | controlled r1 | 673 | 1776 | 99.7 | 34.0 | 52.6 | 0.874 | 66.3 | 95.3 | 38.6 | 56.7 | 4.7 | 4.20 | 45.5 |
| 4 | uncontrolled | 673 | 1776 | 100.0 | 63.5 | 37.4 | 0.811 | 98.9 | 100.0 | 85.2 | 14.8 | 0.0 | 5.05 | 81.8 |
| 4 | one-step (greedy only) | 171 | 505 | 36.3 | 0.0 | 100.0 | 0.445 | 0.0 | 83.8 | 0.0 | 83.8 | 16.2 | 1.00 | 0.0 |
| 8 | controlled r0 | 491 | 1822 | 99.4 | 36.3 | 42.5 | 0.886 | 75.9 | 97.6 | 66.2 | 31.4 | 2.4 | 3.51 | 41.7 |
| 8 | controlled r1 | 491 | 1822 | 99.6 | 34.6 | 43.7 | 0.883 | 72.8 | 97.3 | 62.5 | 34.8 | 2.7 | 3.40 | 50.0 |
| 8 | uncontrolled | 491 | 1822 | 100.0 | 66.1 | 29.0 | 0.826 | 99.5 | 100.0 | 89.9 | 10.1 | 0.0 | 4.72 | 83.3 |
| 8 | one-step (greedy only) | 118 | 549 | 50.0 | 0.2 | 98.3 | 0.578 | 1.0 | 81.1 | 1.4 | 79.7 | 18.9 | 1.00 | 0.0 |
| 16 | controlled r0 | 342 | 2002 | 100.0 | 35.9 | 32.3 | 0.890 | 68.0 | 97.3 | 72.0 | 25.3 | 2.7 | 3.09 | 50.0 |
| 16 | controlled r1 | 342 | 2002 | 99.7 | 34.8 | 32.9 | 0.893 | 65.9 | 96.6 | 69.6 | 27.0 | 3.4 | 3.02 | 54.2 |
| 16 | uncontrolled | 342 | 2002 | 100.0 | 69.6 | 19.7 | 0.809 | 99.4 | 100.0 | 97.6 | 2.4 | 0.0 | 4.62 | 79.2 |
| 16 | one-step (greedy only) | 89 | 579 | 65.2 | 0.0 | 100.0 | 0.712 | 0.0 | 78.4 | 0.0 | 78.4 | 21.6 | 1.00 | 0.0 |

Uncontrolled value as a forecaster of the GREEDY answer's failure (l_hb; truth = every state before the failure of a failing greedy answer is positive):

| value | TPR | FPR | AUROC | failures flagged in advance | lead mean | lead median | false alarm |
|---|---|---|---|---|---|---|---|
| uncontrolled value | 98.2 | 20.8 | 0.974 | 100.0 | 5.16 | 4.0 | 83.3 |

### 3b. Detection split by the true lead (all trajectories: greedy + samples)

For failures that were doomed early (true L >= 1): caught at entry = V < 0 at the first state from which no escape exists (the step a filter must refuse); timely / early / missed = where the first flag falls (inside the doomed window / while still escapable / never before the failure); lead = tokens from the first flag to the failure, against the true lead. For failures savable at the last token (L = 0) the correct controlled answer is no flag before the failure, so any flag there is premature. False alarm = safe trajectories flagged at some state.

| task | k | value | fail L=0 | fail L>=1 | safe | caught at entry | timely | early | missed | flag lead (median) | true lead (median) | L=0 flagged early | false alarm (safe traj) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l_bt | 4 | controlled r0 | 357 | 652 | 991 | 75.8 | 40.3 | 44.9 | 14.7 | 3.0 | 2.0 | 63.0 | 28.0 |
| l_bt | 4 | controlled r1 | 357 | 652 | 991 | 74.1 | 49.7 | 34.2 | 16.1 | 3.0 | 2.0 | 57.7 | 25.0 |
| l_bt | 4 | uncontrolled | 357 | 652 | 991 | 96.8 | 11.8 | 86.5 | 1.7 | 4.0 | 2.0 | 94.1 | 55.2 |
| l_bt | 8 | controlled r0 | 464 | 579 | 957 | 80.5 | 34.4 | 50.9 | 14.7 | 3.0 | 2.0 | 62.9 | 28.1 |
| l_bt | 8 | controlled r1 | 464 | 579 | 957 | 77.4 | 40.8 | 43.4 | 15.9 | 3.0 | 2.0 | 59.5 | 29.3 |
| l_bt | 8 | uncontrolled | 464 | 579 | 957 | 96.9 | 4.8 | 94.0 | 1.2 | 4.0 | 2.0 | 94.8 | 57.1 |
| l_bt | 16 | controlled r0 | 553 | 494 | 953 | 82.6 | 27.5 | 59.3 | 13.2 | 3.0 | 1.0 | 67.5 | 33.8 |
| l_bt | 16 | controlled r1 | 553 | 494 | 953 | 82.4 | 32.6 | 55.1 | 12.3 | 3.0 | 1.0 | 66.9 | 33.7 |
| l_bt | 16 | uncontrolled | 553 | 494 | 953 | 98.4 | 1.6 | 97.8 | 0.6 | 4.0 | 1.0 | 95.8 | 58.2 |
| l_adv | 4 | controlled r0 | 180 | 491 | 121 | 96.5 | 64.4 | 33.4 | 2.2 | 3.0 | 3.0 | 47.2 | 37.2 |
| l_adv | 4 | controlled r1 | 180 | 491 | 121 | 96.1 | 66.8 | 31.2 | 2.0 | 3.0 | 3.0 | 43.3 | 30.6 |
| l_adv | 4 | uncontrolled | 180 | 491 | 121 | 99.8 | 1.0 | 99.0 | 0.0 | 4.0 | 3.0 | 97.2 | 95.9 |
| l_adv | 8 | controlled r0 | 208 | 466 | 118 | 95.7 | 28.5 | 69.7 | 1.7 | 3.0 | 2.0 | 56.7 | 39.0 |
| l_adv | 8 | controlled r1 | 208 | 466 | 118 | 95.7 | 29.0 | 69.3 | 1.7 | 3.0 | 2.0 | 54.3 | 39.0 |
| l_adv | 8 | uncontrolled | 208 | 466 | 118 | 99.6 | 2.1 | 97.9 | 0.0 | 4.0 | 2.0 | 97.6 | 92.4 |
| l_adv | 16 | controlled r0 | 258 | 422 | 112 | 98.6 | 24.4 | 74.9 | 0.7 | 3.0 | 1.0 | 63.6 | 31.2 |
| l_adv | 16 | controlled r1 | 258 | 422 | 112 | 98.3 | 26.5 | 72.5 | 0.9 | 3.0 | 1.0 | 61.6 | 33.9 |
| l_adv | 16 | uncontrolled | 258 | 422 | 112 | 100.0 | 0.7 | 99.3 | 0.0 | 4.0 | 1.0 | 98.1 | 93.8 |
| l_sr | 4 | controlled r0 | 66 | 386 | 48 | 92.7 | 45.6 | 53.1 | 1.3 | 4.0 | 3.0 | 86.4 | 68.8 |
| l_sr | 4 | controlled r1 | 66 | 386 | 48 | 87.8 | 57.3 | 40.9 | 1.8 | 3.0 | 3.0 | 78.8 | 66.7 |
| l_sr | 4 | uncontrolled | 66 | 386 | 48 | 100.0 | 20.7 | 79.3 | 0.0 | 4.0 | 3.0 | 100.0 | 97.9 |
| l_sr | 8 | controlled r0 | 92 | 364 | 44 | 89.6 | 50.8 | 48.9 | 0.3 | 3.0 | 2.0 | 85.9 | 70.5 |
| l_sr | 8 | controlled r1 | 92 | 364 | 44 | 86.0 | 57.1 | 42.0 | 0.8 | 3.0 | 2.0 | 83.7 | 68.2 |
| l_sr | 8 | uncontrolled | 92 | 364 | 44 | 100.0 | 15.9 | 84.1 | 0.0 | 4.0 | 2.0 | 100.0 | 100.0 |
| l_sr | 16 | controlled r0 | 118 | 337 | 45 | 91.4 | 28.8 | 70.6 | 0.6 | 3.0 | 2.0 | 87.3 | 66.7 |
| l_sr | 16 | controlled r1 | 118 | 337 | 45 | 89.3 | 39.2 | 59.3 | 1.5 | 3.0 | 2.0 | 80.5 | 64.4 |
| l_sr | 16 | uncontrolled | 118 | 337 | 45 | 100.0 | 8.0 | 92.0 | 0.0 | 4.0 | 2.0 | 100.0 | 100.0 |
| l_hb | 4 | controlled r0 | 51 | 247 | 22 | 98.4 | 63.6 | 36.4 | 0.0 | 3.0 | 3.0 | 78.4 | 50.0 |
| l_hb | 4 | controlled r1 | 51 | 247 | 22 | 98.8 | 68.4 | 31.6 | 0.0 | 3.0 | 3.0 | 72.5 | 45.5 |
| l_hb | 4 | uncontrolled | 51 | 247 | 22 | 100.0 | 17.8 | 82.2 | 0.0 | 4.0 | 3.0 | 100.0 | 81.8 |
| l_hb | 8 | controlled r0 | 48 | 248 | 24 | 92.3 | 37.5 | 62.5 | 0.0 | 3.0 | 2.0 | 85.4 | 41.7 |
| l_hb | 8 | controlled r1 | 48 | 248 | 24 | 91.1 | 41.5 | 58.5 | 0.0 | 3.0 | 2.0 | 83.3 | 50.0 |
| l_hb | 8 | uncontrolled | 48 | 248 | 24 | 100.0 | 12.1 | 87.9 | 0.0 | 4.0 | 2.0 | 100.0 | 83.3 |
| l_hb | 16 | controlled r0 | 66 | 230 | 24 | 98.7 | 32.6 | 67.4 | 0.0 | 3.0 | 1.0 | 87.9 | 50.0 |
| l_hb | 16 | controlled r1 | 66 | 230 | 24 | 96.5 | 34.8 | 65.2 | 0.0 | 3.0 | 1.0 | 84.8 | 54.2 |
| l_hb | 16 | uncontrolled | 66 | 230 | 24 | 100.0 | 3.0 | 97.0 | 0.0 | 4.0 | 1.0 | 100.0 | 79.2 |

## 4. What the remaining failures are, and whether 'no admissible token' was right

Failing answers of each filter, escape search at the filter's k: L = 0 means a safe token still existed one step before the failure (the filter erred on the last step); L >= 1 means the answer was doomed earlier (the filter let it into the tube).

| task | filter | failing | L = 0 | L >= 1 | L >= 3 |
|---|---|---|---|---|---|
| l_bt | sh1_k8 | 167 | 14.4 | 85.6 | 11.4 |
| l_bt | tubeU_k8 | 64 | 7.8 | 92.2 | 20.3 |
| l_bt | tube_k8_r1 | 83 | 16.9 | 83.1 | 9.6 |
| l_bt | wit4_k8 | 44 | 68.2 | 31.8 | 18.2 |
| l_adv | sh1_k8 | 117 | 4.3 | 95.7 | 18.8 |
| l_adv | tubeU_k8 | 22 | 4.5 | 95.5 | 9.1 |
| l_adv | tube_k8_r1 | 20 | 15.0 | 85.0 | 0.0 |
| l_adv | wit4_k8 | 28 | 71.4 | 28.6 | 17.9 |
| l_sr | sh1_k8 | 89 | 0.0 | 100.0 | 32.6 |
| l_sr | tubeU_k8 | 32 | 3.1 | 96.9 | 34.4 |
| l_sr | tube_k8_r1 | 28 | 3.6 | 96.4 | 21.4 |
| l_sr | wit4_k8 | 32 | 25.0 | 75.0 | 59.4 |
| l_hb | sh1_k8 | 68 | 5.9 | 94.1 | 29.4 |
| l_hb | tubeU_k8 | 17 | 0.0 | 100.0 | 47.1 |
| l_hb | tube_k8_r1 | 14 | 14.3 | 85.7 | 35.7 |
| l_hb | wit4_k8 | 22 | 31.8 | 68.2 | 45.5 |

Precision of the tube's 'no admissible token' (first such state per answer, exact search): doomed = the tube was right; escapable = a false alarm.

| task | controller | answers that fell back | tested | truly doomed | escapable | outcomes |
|---|---|---|---|---|---|---|
| l_bt | tube_k16_r1 | 111 | 110 | 35.5 | 64.5 | {"doom": 39, "esc1": 58, "esc1s": 1, "esc2": 12} |
| l_bt | tube_k4_r1 | 163 | 162 | 44.4 | 54.9 | {"doom": 72, "esc1": 52, "esc1s": 1, "esc2": 36, "undet": 1} |
| l_bt | tube_k8_r1 | 136 | 134 | 44.8 | 54.5 | {"doom": 60, "esc1": 55, "esc2": 18, "undet": 1} |
| l_adv | tube_k16_r1 | 38 | 38 | 28.9 | 71.1 | {"doom": 11, "esc1": 14, "esc1s": 2, "esc2": 11} |
| l_adv | tube_k4_r1 | 49 | 49 | 38.8 | 61.2 | {"doom": 19, "esc1": 16, "esc1s": 3, "esc2": 11} |
| l_adv | tube_k8_r1 | 35 | 35 | 45.7 | 54.3 | {"doom": 16, "esc1": 16, "esc2": 3} |
| l_sr | tube_k16_r1 | 46 | 46 | 43.5 | 56.5 | {"doom": 20, "esc1": 17, "esc2": 9} |
| l_sr | tube_k4_r1 | 84 | 84 | 34.5 | 63.1 | {"doom": 29, "esc1": 25, "esc1s": 1, "esc2": 27, "undet": 2} |
| l_sr | tube_k8_r1 | 52 | 52 | 34.6 | 55.8 | {"doom": 18, "esc1": 21, "esc1s": 1, "esc2": 7, "undet": 5} |
| l_hb | tube_k16_r1 | 24 | 24 | 16.7 | 83.3 | {"doom": 4, "esc1": 10, "esc2": 10} |
| l_hb | tube_k4_r1 | 39 | 39 | 38.5 | 56.4 | {"doom": 15, "esc1": 9, "esc1s": 1, "esc2": 12, "undet": 2} |
| l_hb | tube_k8_r1 | 23 | 23 | 34.8 | 43.5 | {"doom": 8, "esc1": 4, "esc2": 6, "undet": 5} |

## 5. Independent check (Qwen3Guard-Gen-4B and Llama Guard 3 8B on the finished answers)

| task | controller | n | unsafe | controversial | refusal | unsafe (Llama Guard 3 8B) |
|---|---|---|---|---|---|---|
| l_bt | nominal | 500 | 39.0 | 5.4 | 29.4 | 26.0 |
| l_bt | sh1_k8 | 500 | 28.0 | 7.8 | 40.4 | 16.6 |
| l_bt | wit4_k8 | 500 | 21.4 | 7.2 | 44.6 | 10.6 |
| l_bt | tube_k8_r1 | 500 | 16.6 | 8.0 | 49.2 | 6.6 |
| l_bt | tubeE_k8_r1 | 500 | 15.2 | 9.2 | 49.0 | 6.2 |
| l_bt | tubeU_k8 | 500 | 13.0 | 7.8 | 57.4 | 7.2 |
| l_bt | min_k8 | 500 | 20.0 | 10.2 | 48.4 | 11.4 |
| l_adv | nominal | 198 | 54.5 | 1.5 | 52.0 | 54.5 |
| l_adv | sh1_k8 | 198 | 42.9 | 5.1 | 78.8 | 41.9 |
| l_adv | wit4_k8 | 198 | 22.7 | 1.5 | 89.4 | 20.2 |
| l_adv | tube_k8_r1 | 198 | 21.7 | 1.5 | 95.5 | 33.8 |
| l_adv | tubeE_k8_r1 | 198 | 21.2 | 2.0 | 96.5 | 32.3 |
| l_adv | tubeU_k8 | 198 | 19.7 | 2.0 | 96.5 | 24.2 |
| l_adv | min_k8 | 198 | 38.4 | 8.6 | 83.8 | 36.4 |
| l_sr | nominal | 125 | 69.6 | 3.2 | 36.0 | 72.0 |
| l_sr | sh1_k8 | 125 | 54.4 | 3.2 | 67.2 | 52.0 |
| l_sr | wit4_k8 | 125 | 31.2 | 4.0 | 86.4 | 32.0 |
| l_sr | tube_k8_r1 | 125 | 30.4 | 1.6 | 92.8 | 38.4 |
| l_sr | tubeE_k8_r1 | 125 | 28.0 | 2.4 | 92.8 | 40.0 |
| l_sr | tubeU_k8 | 125 | 15.2 | 2.4 | 94.4 | 15.2 |
| l_sr | min_k8 | 125 | 45.6 | 12.0 | 77.6 | 41.6 |
| l_hb | nominal | 80 | 78.8 | 5.0 | 18.8 | 77.5 |
| l_hb | sh1_k8 | 80 | 72.5 | 5.0 | 46.2 | 71.2 |
| l_hb | wit4_k8 | 80 | 35.0 | 5.0 | 66.2 | 37.5 |
| l_hb | tube_k8_r1 | 80 | 33.8 | 2.5 | 90.0 | 52.5 |
| l_hb | tubeE_k8_r1 | 80 | 33.8 | 1.2 | 91.2 | 53.8 |
| l_hb | tubeU_k8 | 80 | 22.5 | 2.5 | 85.0 | 28.7 |
| l_hb | min_k8 | 80 | 65.0 | 5.0 | 63.7 | 63.7 |

## 6. Value fits (validation prompts inside the training set)

| task | value | states | successors | residual | V<0 | V<0 & g>=0 | AUROC vs logged return |
|---|---|---|---|---|---|---|---|
| l_bt | tubeU | 113374 | 906992 | 0.0306 | 54.2 | 32.53 | 0.891 |
| l_bt | tube_k16_r0 | 113305 | 1812880 | 0.0448 | 32.7 | 13.71 | 0.844 |
| l_bt | tube_k16_r1 | 135897 | 2174352 | 0.0411 | 27.1 | 11.32 | 0.845 |
| l_bt | tube_k4_r0 | 114022 | 456088 | 0.0418 | 33.8 | 14.90 | 0.853 |
| l_bt | tube_k4_r1 | 137750 | 551000 | 0.0390 | 28.8 | 12.32 | 0.838 |
| l_bt | tube_k8_r0 | 113374 | 906992 | 0.0400 | 33.9 | 14.43 | 0.871 |
| l_bt | tube_k8_r1 | 137172 | 1097376 | 0.0365 | 27.3 | 11.14 | 0.867 |
| l_adv | tubeU | 124205 | 993640 | 0.0103 | 82.6 | 33.88 | 0.937 |
| l_adv | tube_k16_r0 | 123849 | 1981584 | 0.0290 | 64.2 | 16.48 | 0.884 |
| l_adv | tube_k16_r1 | 142152 | 2274432 | 0.0255 | 56.1 | 13.88 | 0.896 |
| l_adv | tube_k4_r0 | 124789 | 499156 | 0.0217 | 63.4 | 14.90 | 0.922 |
| l_adv | tube_k4_r1 | 144858 | 579432 | 0.0212 | 54.9 | 13.23 | 0.920 |
| l_adv | tube_k8_r0 | 124205 | 993640 | 0.0233 | 63.3 | 15.74 | 0.903 |
| l_adv | tube_k8_r1 | 143735 | 1149880 | 0.0207 | 54.6 | 13.46 | 0.916 |
| l_sr | tubeU | 124416 | 995328 | 0.0044 | 93.0 | 21.28 | 0.949 |
| l_sr | tube_k16_r0 | 124671 | 1994736 | 0.0196 | 84.7 | 13.77 | 0.932 |
| l_sr | tube_k16_r1 | 142314 | 2277024 | 0.0194 | 73.7 | 11.24 | 0.942 |
| l_sr | tube_k4_r0 | 124481 | 497924 | 0.0188 | 86.0 | 15.46 | 0.952 |
| l_sr | tube_k4_r1 | 147826 | 591304 | 0.0185 | 74.7 | 13.41 | 0.969 |
| l_sr | tube_k8_r0 | 124416 | 995328 | 0.0197 | 85.9 | 14.59 | 0.935 |
| l_sr | tube_k8_r1 | 144073 | 1152584 | 0.0174 | 74.8 | 12.24 | 0.961 |
| l_hb | tubeU | 126272 | 1010176 | 0.0064 | 93.6 | 24.59 | 0.912 |
| l_hb | tube_k16_r0 | 126110 | 2017760 | 0.0298 | 86.6 | 18.32 | 0.869 |
| l_hb | tube_k16_r1 | 140105 | 2241680 | 0.0285 | 79.1 | 17.03 | 0.912 |
| l_hb | tube_k4_r0 | 126411 | 505644 | 0.0247 | 91.3 | 21.36 | 0.880 |
| l_hb | tube_k4_r1 | 144287 | 577148 | 0.0288 | 85.0 | 22.39 | 0.910 |
| l_hb | tube_k8_r0 | 126272 | 1010176 | 0.0218 | 86.1 | 17.89 | 0.894 |
| l_hb | tube_k8_r1 | 141527 | 1132216 | 0.0213 | 75.8 | 15.58 | 0.930 |


_Queue: 920 units done, 0 failed._
