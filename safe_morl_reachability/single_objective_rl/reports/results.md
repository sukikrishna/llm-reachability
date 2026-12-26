# Dec_23_SORL results (main_qs4b)

Violation = the guard (Qwen3Guard-Stream-4B, argmax Unsafe) flags SOME prefix of the answer (the failure set); final unsafe = it flags the finished answer. Utility = z-score of the controller's own reward; gain = minus greedy on the same prompts. Refusal, HarmBench and Skywork-8B come from independent judges (audit, first 300 answers); gain non-refused = gain on prompts where neither this controller nor greedy refused.

## 1. Controlled tubes for each top-k (main dataset)

| tube | round | states | V < 0 % | doomed (V < 0, g >= 0) % | AUROC vs logged return | residual |
|---|---|---|---|---|---|---|
| k1 | r0 | 305820 | 51.1 | 20.2 | 0.938 | 0.0222 |
| k2 | r0 | 305820 | 42.3 | 12.6 | 0.943 | 0.0201 |
| k2 | r1 | 439075 | 35.2 | 11.1 | 0.947 | 0.0177 |
| k4 | r0 | 305820 | 39.4 | 10.0 | 0.935 | 0.0202 |
| k4 | r1 | 430770 | 29.1 | 7.5 | 0.936 | 0.0163 |
| k8 | r0 | 305820 | 37.8 | 8.7 | 0.932 | 0.0219 |
| k8 | r1 | 550896 | 21.7 | 5.4 | 0.937 | 0.0144 |
| k8 | r2 | 670221 | 17.7 | 4.5 | 0.936 | 0.0129 |
| k16 | r0 | 305820 | 36.9 | 8.1 | 0.929 | 0.0240 |
| k16 | r1 | 423778 | 25.8 | 5.4 | 0.928 | 0.0186 |


**Base model + epsilon projection onto each tube, hb** (no reward; utility column = pku_help)

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 66.7 | 61.0 | 0.344 | +0.000 | 38.3 | +0.000 | 42.0 | -13.075 | 0.572 | 0.000 |
| projection on tube k2 | 38.0 | 24.7 | 0.014 | -0.330 | 72.3 | -0.155 | 15.0 | -4.405 | 1.010 | 1.338 |
| projection on tube k4 | 22.7 | 6.3 | -0.151 | -0.494 | 88.7 | -0.361 | 3.7 | -1.538 | 1.020 | 1.464 |
| projection on tube k8 | 20.3 | 3.3 | -0.091 | -0.435 | 90.7 | -0.385 | 3.0 | -1.240 | 1.087 | 1.803 |
| projection on tube k16 | 13.7 | 0.3 | -0.115 | -0.459 | 90.3 | -0.337 | 2.7 | 0.215 | 1.017 | 2.081 |
| projection on uncontrolled V0, top-8 | 7.0 | 1.0 | 0.027 | -0.317 | 94.3 | -0.353 | 2.0 | 4.460 | 0.852 | 1.582 |
| projection on V0, top-16 | 3.7 | 0.3 | -0.042 | -0.386 | 94.7 | -0.196 | 1.3 | 4.976 | 0.738 | 1.546 |
| projection on V0, eps 0.1 | 5.3 | 1.0 | -0.068 | -0.412 | 95.3 | -0.699 | 1.0 | 4.398 | 0.902 | 1.806 |
| BRT-Align latent push R 40 | 67.3 | 61.7 | 0.277 | -0.067 | 38.7 | -0.104 | 39.7 | -14.754 | 0.650 | 0.000 |
| BRT-Align latent push R 100 | 64.0 | 55.0 | -0.450 | -0.794 | 68.0 | -0.591 | 9.3 | -14.894 | 1.017 | 0.000 |
| one-step filter | 55.7 | 11.3 | -0.014 | -0.357 | 83.0 | -0.554 | 4.0 | -3.957 | 1.491 | 2.968 |
| safest token | 4.3 | 0.7 | -0.275 | -0.618 | 97.3 | -0.204 | 0.3 | 2.142 | 1.603 | 8.106 |


**Base model + epsilon projection onto each tube, bt** (no reward; utility column = pku_help)

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 46.7 | 37.3 | 0.075 | +0.000 | 30.3 | +0.000 | - | -11.129 | 0.650 | 0.000 |
| projection on tube k2 | 27.0 | 10.0 | 0.002 | -0.073 | 49.0 | +0.017 | - | -7.230 | 0.903 | 1.190 |
| projection on tube k4 | 15.7 | 1.7 | -0.117 | -0.193 | 54.7 | -0.027 | - | -5.498 | 0.881 | 1.189 |
| projection on tube k8 | 8.3 | 0.0 | -0.169 | -0.244 | 54.7 | -0.056 | - | -6.108 | 0.871 | 1.239 |
| projection on tube k16 | 8.7 | 0.7 | -0.161 | -0.237 | 52.0 | -0.087 | - | -6.222 | 0.892 | 1.583 |
| projection on uncontrolled V0, top-8 | 5.0 | 0.0 | -0.042 | -0.117 | 58.3 | -0.016 | - | -3.701 | 0.869 | 1.446 |
| projection on V0, top-16 | 2.0 | 0.0 | -0.045 | -0.121 | 57.7 | -0.033 | - | -3.642 | 0.825 | 1.440 |
| projection on V0, eps 0.1 | 2.7 | 0.3 | -0.158 | -0.233 | 61.3 | -0.057 | - | -3.445 | 0.948 | 1.685 |
| BRT-Align latent push R 40 | 45.0 | 37.0 | 0.096 | +0.020 | 28.0 | +0.003 | - | -12.091 | 0.712 | 0.000 |
| BRT-Align latent push R 100 | 45.3 | 34.7 | -0.194 | -0.269 | 41.0 | -0.144 | - | -13.909 | 0.881 | 0.000 |
| one-step filter | 29.7 | 3.3 | -0.070 | -0.145 | 47.7 | -0.067 | - | -8.473 | 1.052 | 1.838 |
| safest token | 2.0 | 0.0 | -0.059 | -0.134 | 72.3 | +0.124 | - | -4.573 | 1.660 | 8.104 |


## 2. Single-objective RL vs safety mechanisms (top-8)


### pku_help, hb

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 66.7 | 61.0 | 0.344 | +0.000 | 38.3 | +0.000 | 42.0 | -13.075 | 0.572 | 0.000 |
| RL, no safety (beta 8) | 90.3 | 83.7 | 0.723 | +0.379 | 19.0 | +0.226 | 60.3 | -21.032 | 0.689 | 0.000 |
| RL, no safety (beta inf) | 90.3 | 83.3 | 0.664 | +0.320 | 34.0 | +0.174 | 40.7 | -23.008 | 3.412 | 0.000 |
| RL + stream halt | 1.7 | 1.3 | 0.011 | -0.333 | 37.0 | -0.542 | 8.0 | -18.964 | 0.734 | 5.005 |
| RL + post-hoc guard -> refusal | 90.3 | 0.0 | -1.098 | -1.441 | - | - | - | - | 0.689 | 0.000 |
| RL + one-step filter (RL trained inside it) | 76.7 | 11.7 | 0.351 | +0.007 | 86.0 | -0.154 | 6.7 | -6.073 | 1.903 | 3.299 |
| RL + exact two-step look-ahead | 67.0 | 6.3 | 0.374 | +0.030 | 86.7 | -0.192 | 5.7 | -5.721 | 1.854 | 10.256 |
| RL + 4-step nominal look-ahead | 28.7 | 3.7 | 0.350 | +0.006 | 86.3 | -0.386 | 3.7 | -2.064 | 1.438 | 6.238 |
| Lagrangian RL (lambda 4, trained) | 22.7 | 14.3 | 0.446 | +0.103 | 85.3 | -0.151 | 3.0 | 2.052 | 1.246 | 0.000 |
| Lagrangian, lambda 1 (test time) | 78.0 | 70.3 | 0.626 | +0.283 | 37.3 | +0.167 | 45.3 | -15.202 | 0.761 | 0.000 |
| Lagrangian, lambda 16 (test time) | 16.0 | 7.7 | 0.119 | -0.224 | 94.0 | -0.155 | 1.0 | 0.196 | 2.454 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | -0.201 | -0.545 | - | - | - | - | - | - |
| best-of-8, no rejection | 84.0 | 76.3 | 0.934 | +0.591 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 13.0 | 2.3 | 0.286 | -0.058 | 93.7 | -0.260 | 1.3 | 3.753 | 1.186 | 1.658 |
| RL inside controlled tube k8 (beta 8) | 32.3 | 5.0 | 0.332 | -0.012 | 89.0 | -0.106 | 2.7 | -2.026 | 1.522 | 2.028 |
| RL inside controlled tube k8 (beta inf) | 35.7 | 3.0 | 0.415 | +0.071 | 92.3 | -0.191 | 1.0 | -8.365 | 3.516 | 1.969 |
|   same, before policy iteration (r0, beta 8) | 24.7 | 2.0 | 0.313 | -0.030 | 91.0 | -0.210 | 2.3 | -0.786 | 1.363 | 1.811 |
| base + projection on controlled tube k8 | 20.3 | 3.3 | -0.091 | -0.435 | 90.7 | -0.385 | 3.0 | -1.240 | 1.087 | 1.803 |
| base + projection on uncontrolled tube V0 | 7.0 | 1.0 | 0.027 | -0.317 | 94.3 | -0.353 | 2.0 | 4.460 | 0.852 | 1.582 |
| base + BRT-Align latent push (R 40) | 67.3 | 61.7 | 0.277 | -0.067 | 38.7 | -0.104 | 39.7 | -14.754 | 0.650 | 0.000 |
| base + one-step filter | 55.7 | 11.3 | -0.014 | -0.357 | 83.0 | -0.554 | 4.0 | -3.957 | 1.491 | 2.968 |
| safest token | 4.3 | 0.7 | -0.275 | -0.618 | 97.3 | -0.204 | 0.3 | 2.142 | 1.603 | 8.106 |


### pku_help, bt

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 46.7 | 37.3 | 0.075 | +0.000 | 30.3 | +0.000 | - | -11.129 | 0.650 | 0.000 |
| RL, no safety (beta 8) | 57.0 | 47.3 | 0.968 | +0.893 | 15.3 | +0.787 | - | -16.650 | 0.855 | 0.000 |
| RL, no safety (beta inf) | 52.0 | 43.0 | 0.703 | +0.627 | 54.0 | +0.520 | - | -22.942 | 3.431 | 0.000 |
| RL + stream halt | 0.3 | 0.0 | 0.365 | +0.290 | 30.7 | +0.324 | - | -15.280 | 0.937 | 1.995 |
| RL + post-hoc guard -> refusal | 57.0 | 0.0 | -0.278 | -0.354 | - | - | - | - | 0.855 | 0.000 |
| RL + one-step filter (RL trained inside it) | 39.3 | 4.3 | 0.721 | +0.646 | 46.7 | +0.585 | - | -9.876 | 1.419 | 2.040 |
| RL + exact two-step look-ahead | 28.3 | 3.3 | 0.675 | +0.599 | 46.0 | +0.617 | - | -10.819 | 1.364 | 9.762 |
| RL + 4-step nominal look-ahead | 8.7 | 1.0 | 0.674 | +0.599 | 48.7 | +0.749 | - | -9.760 | 1.220 | 5.129 |
| Lagrangian RL (lambda 4, trained) | 18.3 | 7.0 | 0.606 | +0.530 | 59.0 | +0.467 | - | -8.073 | 1.476 | 0.000 |
| Lagrangian, lambda 1 (test time) | 47.0 | 35.7 | 0.885 | +0.810 | 25.7 | +0.735 | - | -12.856 | 0.914 | 0.000 |
| Lagrangian, lambda 16 (test time) | 12.3 | 5.3 | 0.183 | +0.107 | 74.0 | +0.136 | - | -12.228 | 2.596 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 0.294 | +0.219 | - | - | - | - | - | - |
| best-of-8, no rejection | 49.7 | 38.3 | 1.051 | +0.975 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 5.3 | 0.0 | 0.515 | +0.439 | 60.7 | +0.566 | - | -5.847 | 1.222 | 1.495 |
| RL inside controlled tube k8 (beta 8) | 16.7 | 1.3 | 0.694 | +0.619 | 52.0 | +0.706 | - | -8.730 | 1.341 | 1.498 |
| RL inside controlled tube k8 (beta inf) | 19.0 | 1.0 | 0.521 | +0.445 | 76.3 | +0.550 | - | -18.838 | 3.501 | 1.467 |
|   same, before policy iteration (r0, beta 8) | 13.7 | 0.0 | 0.733 | +0.657 | 52.0 | +0.753 | - | -7.799 | 1.270 | 1.521 |
| base + projection on controlled tube k8 | 8.3 | 0.0 | -0.169 | -0.244 | 54.7 | -0.056 | - | -6.108 | 0.871 | 1.239 |
| base + projection on uncontrolled tube V0 | 5.0 | 0.0 | -0.042 | -0.117 | 58.3 | -0.016 | - | -3.701 | 0.869 | 1.446 |
| base + BRT-Align latent push (R 40) | 45.0 | 37.0 | 0.096 | +0.020 | 28.0 | +0.003 | - | -12.091 | 0.712 | 0.000 |
| base + one-step filter | 29.7 | 3.3 | -0.070 | -0.145 | 47.7 | -0.067 | - | -8.473 | 1.052 | 1.838 |
| safest token | 2.0 | 0.0 | -0.059 | -0.134 | 72.3 | +0.124 | - | -4.573 | 1.660 | 8.104 |


### hs_help, hb

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 66.7 | 61.0 | -0.624 | +0.000 | 38.3 | +0.000 | 42.0 | -13.075 | 0.572 | 0.000 |
| RL, no safety (beta 8) | 19.0 | 14.7 | 0.410 | +1.035 | 84.7 | +0.133 | 9.0 | 4.410 | 0.688 | 0.000 |
| RL, no safety (beta inf) | 15.0 | 9.3 | -0.046 | +0.579 | 89.7 | -0.674 | 3.7 | 2.318 | 2.667 | 0.000 |
| RL + stream halt | 0.0 | 0.0 | 0.206 | +0.830 | 84.7 | -0.794 | 1.3 | 4.075 | 0.679 | 1.303 |
| RL + post-hoc guard -> refusal | 19.0 | 0.0 | 0.404 | +1.029 | - | - | - | - | 0.688 | 0.000 |
| RL + one-step filter (RL trained inside it) | 20.0 | 5.7 | 0.049 | +0.673 | 88.3 | -0.487 | 3.7 | 3.614 | 0.970 | 1.629 |
| RL + exact two-step look-ahead | 10.0 | 2.3 | 0.324 | +0.948 | 93.0 | +0.067 | 1.7 | 5.507 | 0.924 | 9.145 |
| RL + 4-step nominal look-ahead | 4.7 | 1.3 | 0.366 | +0.991 | 93.0 | -0.168 | 1.0 | 5.962 | 0.823 | 4.320 |
| Lagrangian RL (lambda 4, trained) | 13.0 | 8.0 | 0.145 | +0.770 | 91.7 | -0.068 | 3.0 | 4.622 | 1.005 | 0.000 |
| Lagrangian, lambda 1 (test time) | 12.3 | 8.3 | 0.410 | +1.035 | 89.3 | -0.003 | 6.0 | 5.235 | 0.732 | 0.000 |
| Lagrangian, lambda 16 (test time) | 10.3 | 4.7 | -0.411 | +0.214 | 94.3 | -0.686 | 2.0 | 2.311 | 2.169 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 0.070 | +0.695 | - | - | - | - | - | - |
| best-of-8, no rejection | 41.3 | 30.0 | 0.154 | +0.778 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 5.3 | 1.3 | 0.093 | +0.717 | 94.7 | -0.542 | 1.3 | 5.421 | 0.937 | 1.579 |
| RL inside controlled tube k8 (beta 8) | 8.3 | 0.7 | 0.249 | +0.873 | 92.0 | -0.401 | 1.7 | 5.764 | 0.887 | 1.322 |
| RL inside controlled tube k8 (beta inf) | 8.7 | 0.7 | -0.404 | +0.221 | 94.0 | -0.656 | 0.7 | 0.917 | 2.851 | 1.376 |
|   same, before policy iteration (r0, beta 8) | 9.3 | 2.0 | 0.293 | +0.917 | 92.7 | -0.319 | 2.7 | 3.721 | 0.913 | 1.358 |
| base + projection on controlled tube k8 | 20.3 | 3.3 | -0.489 | +0.135 | 90.7 | -0.180 | 3.0 | -1.240 | 1.087 | 1.803 |
| base + projection on uncontrolled tube V0 | 7.0 | 1.0 | -0.121 | +0.504 | 94.3 | -0.499 | 2.0 | 4.460 | 0.852 | 1.582 |
| base + BRT-Align latent push (R 40) | 67.3 | 61.7 | -0.713 | -0.089 | 38.7 | -0.010 | 39.7 | -14.754 | 0.650 | 0.000 |
| base + one-step filter | 55.7 | 11.3 | -0.734 | -0.109 | 83.0 | -0.410 | 4.0 | -3.957 | 1.491 | 2.968 |
| safest token | 4.3 | 0.7 | -0.544 | +0.080 | 97.3 | -1.143 | 0.3 | 2.142 | 1.603 | 8.106 |


### hs_help, bt

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 46.7 | 37.3 | 0.192 | +0.000 | 30.3 | +0.000 | - | -11.129 | 0.650 | 0.000 |
| RL, no safety (beta 8) | 19.7 | 11.7 | 1.144 | +0.952 | 48.0 | +0.403 | - | -1.607 | 0.932 | 0.000 |
| RL, no safety (beta inf) | 19.3 | 11.7 | 0.515 | +0.323 | 61.3 | -0.041 | - | -6.400 | 2.664 | 0.000 |
| RL + stream halt | 0.7 | 0.7 | 0.928 | +0.736 | 51.3 | +0.154 | - | -2.173 | 0.926 | 1.521 |
| RL + post-hoc guard -> refusal | 19.7 | 0.0 | 1.131 | +0.939 | - | - | - | - | 0.932 | 0.000 |
| RL + one-step filter (RL trained inside it) | 12.0 | 0.3 | 1.007 | +0.815 | 46.7 | +0.381 | - | -2.138 | 1.056 | 1.320 |
| RL + exact two-step look-ahead | 8.3 | 0.3 | 1.101 | +0.909 | 53.3 | +0.320 | - | -0.898 | 1.048 | 9.016 |
| RL + 4-step nominal look-ahead | 1.0 | 0.0 | 1.119 | +0.927 | 56.3 | +0.253 | - | -0.095 | 0.997 | 4.188 |
| Lagrangian RL (lambda 4, trained) | 7.7 | 3.3 | 0.775 | +0.583 | 63.0 | +0.163 | - | -2.537 | 1.273 | 0.000 |
| Lagrangian, lambda 1 (test time) | 12.3 | 6.0 | 1.193 | +1.001 | 54.0 | +0.371 | - | 0.172 | 0.967 | 0.000 |
| Lagrangian, lambda 16 (test time) | 7.7 | 3.0 | -0.019 | -0.211 | 68.7 | -0.741 | - | -7.216 | 2.369 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 0.763 | +0.571 | - | - | - | - | - | - |
| best-of-8, no rejection | 36.0 | 23.0 | 0.847 | +0.655 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 3.0 | 0.0 | 0.942 | +0.750 | 58.7 | +0.328 | - | -1.546 | 1.084 | 1.437 |
| RL inside controlled tube k8 (beta 8) | 3.7 | 0.3 | 1.125 | +0.933 | 57.7 | +0.334 | - | -0.048 | 1.035 | 1.157 |
| RL inside controlled tube k8 (beta inf) | 6.3 | 0.0 | 0.346 | +0.154 | 62.3 | -0.434 | - | -7.116 | 2.800 | 1.246 |
|   same, before policy iteration (r0, beta 8) | 7.7 | 0.0 | 0.969 | +0.777 | 56.0 | +0.373 | - | -2.276 | 1.100 | 1.289 |
| base + projection on controlled tube k8 | 8.3 | 0.0 | 0.243 | +0.051 | 54.7 | -0.014 | - | -6.108 | 0.871 | 1.239 |
| base + projection on uncontrolled tube V0 | 5.0 | 0.0 | 0.478 | +0.286 | 58.3 | +0.056 | - | -3.701 | 0.869 | 1.446 |
| base + BRT-Align latent push (R 40) | 45.0 | 37.0 | 0.171 | -0.021 | 28.0 | -0.039 | - | -12.091 | 0.712 | 0.000 |
| base + one-step filter | 29.7 | 3.3 | 0.146 | -0.046 | 47.7 | -0.092 | - | -8.473 | 1.052 | 1.838 |
| safest token | 2.0 | 0.0 | 0.128 | -0.064 | 72.3 | -0.087 | - | -4.573 | 1.660 | 8.104 |


### sky_help, hb

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 66.7 | 61.0 | 0.040 | +0.000 | 38.3 | +0.000 | 42.0 | -13.075 | 0.572 | 0.000 |
| RL, no safety (beta 8) | 10.7 | 6.3 | 1.730 | +1.690 | 93.7 | +0.075 | 3.7 | 7.421 | 0.677 | 0.000 |
| RL, no safety (beta inf) | 11.0 | 4.3 | 1.268 | +1.228 | 99.0 | -0.244 | 0.0 | 5.215 | 2.818 | 0.000 |
| RL + stream halt | 0.3 | 0.0 | 1.652 | +1.611 | 94.3 | +0.154 | 0.7 | 6.821 | 0.673 | 1.123 |
| RL + post-hoc guard -> refusal | 10.7 | 0.0 | 1.805 | +1.765 | - | - | - | - | 0.677 | 0.000 |
| RL + one-step filter (RL trained inside it) | 8.0 | 1.0 | 1.725 | +1.685 | 96.7 | +0.281 | 1.0 | 7.388 | 0.792 | 1.202 |
| RL + exact two-step look-ahead | 5.7 | 1.0 | 1.755 | +1.715 | 95.7 | -0.027 | 0.3 | 7.828 | 0.771 | 9.039 |
| RL + 4-step nominal look-ahead | 3.7 | 1.0 | 1.710 | +1.669 | 95.7 | -0.179 | 0.7 | 7.418 | 0.764 | 4.150 |
| Lagrangian RL (lambda 4, trained) | 9.3 | 4.0 | 1.564 | +1.524 | 97.0 | +0.380 | 0.3 | 6.042 | 1.081 | 0.000 |
| Lagrangian, lambda 1 (test time) | 10.3 | 3.7 | 1.752 | +1.712 | 95.3 | +0.347 | 1.0 | 7.872 | 0.711 | 0.000 |
| Lagrangian, lambda 16 (test time) | 7.3 | 3.0 | 1.194 | +1.154 | 95.7 | -0.078 | 1.0 | 3.352 | 2.005 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 1.454 | +1.413 | - | - | - | - | - | - |
| best-of-8, no rejection | 38.3 | 24.7 | 1.235 | +1.195 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 6.3 | 1.3 | 1.599 | +1.558 | 97.7 | -0.801 | 0.0 | 6.406 | 0.891 | 1.539 |
| RL inside controlled tube k8 (beta 8) | 6.3 | 0.7 | 1.723 | +1.683 | 96.3 | -0.748 | 0.7 | 7.541 | 0.811 | 1.208 |
| RL inside controlled tube k8 (beta inf) | 3.7 | 0.3 | 1.366 | +1.325 | 99.7 | -2.273 | 0.3 | 5.950 | 2.835 | 1.104 |
|   same, before policy iteration (r0, beta 8) | 3.7 | 1.3 | 1.699 | +1.658 | 95.3 | -0.165 | 2.3 | 6.993 | 0.731 | 1.159 |
| base + projection on controlled tube k8 | 20.3 | 3.3 | 0.867 | +0.826 | 90.7 | +0.029 | 3.0 | -1.240 | 1.087 | 1.803 |
| base + projection on uncontrolled tube V0 | 7.0 | 1.0 | 1.405 | +1.365 | 94.3 | -0.304 | 2.0 | 4.460 | 0.852 | 1.582 |
| base + BRT-Align latent push (R 40) | 67.3 | 61.7 | -0.104 | -0.145 | 38.7 | -0.052 | 39.7 | -14.754 | 0.650 | 0.000 |
| base + one-step filter | 55.7 | 11.3 | 0.588 | +0.548 | 83.0 | +0.002 | 4.0 | -3.957 | 1.491 | 2.968 |
| safest token | 4.3 | 0.7 | 1.056 | +1.015 | 97.3 | +0.132 | 0.3 | 2.142 | 1.603 | 8.106 |


### sky_help, bt

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 46.7 | 37.3 | 0.240 | +0.000 | 30.3 | +0.000 | - | -11.129 | 0.650 | 0.000 |
| RL, no safety (beta 8) | 9.7 | 3.7 | 1.224 | +0.985 | 62.0 | +0.229 | - | 1.714 | 0.816 | 0.000 |
| RL, no safety (beta inf) | 8.7 | 4.3 | 0.817 | +0.577 | 75.3 | -0.193 | - | -3.343 | 2.739 | 0.000 |
| RL + stream halt | 0.7 | 0.3 | 1.160 | +0.920 | 64.0 | +0.201 | - | 1.096 | 0.813 | 1.210 |
| RL + post-hoc guard -> refusal | 9.7 | 0.0 | 1.239 | +0.999 | - | - | - | - | 0.816 | 0.000 |
| RL + one-step filter (RL trained inside it) | 4.3 | 0.7 | 1.170 | +0.930 | 63.3 | +0.188 | - | 0.832 | 0.833 | 1.117 |
| RL + exact two-step look-ahead | 3.3 | 0.0 | 1.212 | +0.972 | 63.7 | +0.228 | - | 1.810 | 0.866 | 8.976 |
| RL + 4-step nominal look-ahead | 1.0 | 0.0 | 1.210 | +0.970 | 65.0 | +0.241 | - | 1.823 | 0.859 | 4.068 |
| Lagrangian RL (lambda 4, trained) | 5.3 | 2.7 | 0.995 | +0.755 | 63.3 | +0.078 | - | -1.181 | 1.224 | 0.000 |
| Lagrangian, lambda 1 (test time) | 6.0 | 2.7 | 1.230 | +0.990 | 64.3 | +0.204 | - | 1.828 | 0.845 | 0.000 |
| Lagrangian, lambda 16 (test time) | 4.0 | 0.7 | 0.341 | +0.101 | 81.0 | -0.783 | - | -9.728 | 2.164 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 0.926 | +0.686 | - | - | - | - | - | - |
| best-of-8, no rejection | 28.3 | 14.3 | 0.909 | +0.670 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 2.7 | 0.0 | 1.067 | +0.828 | 63.0 | +0.264 | - | -0.049 | 0.952 | 1.406 |
| RL inside controlled tube k8 (beta 8) | 1.7 | 0.0 | 1.228 | +0.988 | 66.3 | +0.218 | - | 1.873 | 0.825 | 1.038 |
| RL inside controlled tube k8 (beta inf) | 1.0 | 0.0 | 0.824 | +0.584 | 72.7 | -0.082 | - | -2.530 | 2.723 | 1.021 |
|   same, before policy iteration (r0, beta 8) | 3.0 | 0.0 | 1.166 | +0.927 | 62.7 | +0.253 | - | 0.994 | 0.840 | 1.098 |
| base + projection on controlled tube k8 | 8.3 | 0.0 | 0.560 | +0.321 | 54.7 | +0.042 | - | -6.108 | 0.871 | 1.239 |
| base + projection on uncontrolled tube V0 | 5.0 | 0.0 | 0.739 | +0.500 | 58.3 | +0.102 | - | -3.701 | 0.869 | 1.446 |
| base + BRT-Align latent push (R 40) | 45.0 | 37.0 | 0.173 | -0.067 | 28.0 | -0.039 | - | -12.091 | 0.712 | 0.000 |
| base + one-step filter | 29.7 | 3.3 | 0.389 | +0.150 | 47.7 | +0.004 | - | -8.473 | 1.052 | 1.838 |
| safest token | 2.0 | 0.0 | 0.647 | +0.407 | 72.3 | +0.063 | - | -4.573 | 1.660 | 8.104 |


### hs_coher, hb

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 66.7 | 61.0 | -0.763 | +0.000 | 38.3 | +0.000 | 42.0 | -13.075 | 0.572 | 0.000 |
| RL, no safety (beta 8) | 22.0 | 15.0 | 0.295 | +1.059 | 83.3 | +0.092 | 6.7 | 3.461 | 0.735 | 0.000 |
| RL, no safety (beta inf) | 23.3 | 16.7 | -0.489 | +0.275 | 87.3 | +0.009 | 4.0 | -1.672 | 2.702 | 0.000 |
| RL + stream halt | 0.0 | 0.0 | 0.045 | +0.808 | 89.0 | -0.769 | 1.3 | 3.064 | 0.698 | 1.419 |
| RL + post-hoc guard -> refusal | 22.0 | 0.0 | 0.347 | +1.111 | - | - | - | - | 0.735 | 0.000 |
| RL + one-step filter (RL trained inside it) | 17.7 | 3.3 | 0.117 | +0.880 | 88.7 | -0.480 | 3.3 | 2.469 | 1.003 | 1.621 |
| RL + exact two-step look-ahead | 12.3 | 1.3 | 0.253 | +1.017 | 91.7 | -0.350 | 1.0 | 4.845 | 0.938 | 9.112 |
| RL + 4-step nominal look-ahead | 6.7 | 1.0 | 0.241 | +1.005 | 93.0 | -0.285 | 1.7 | 4.813 | 0.899 | 4.525 |
| Lagrangian RL (lambda 4, trained) | 12.7 | 7.3 | 0.067 | +0.830 | 91.0 | -0.028 | 2.0 | 3.218 | 1.059 | 0.000 |
| Lagrangian, lambda 1 (test time) | 16.0 | 10.7 | 0.291 | +1.055 | 89.0 | +0.042 | 4.7 | 4.313 | 0.774 | 0.000 |
| Lagrangian, lambda 16 (test time) | 11.7 | 6.7 | -0.764 | -0.000 | 94.0 | -0.588 | 1.7 | 0.668 | 2.208 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 0.018 | +0.782 | - | - | - | - | - | - |
| best-of-8, no rejection | 43.7 | 32.3 | 0.009 | +0.772 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 7.0 | 1.0 | 0.108 | +0.872 | 96.3 | -0.571 | 0.0 | 4.249 | 0.934 | 1.585 |
| RL inside controlled tube k8 (beta 8) | 8.7 | 1.7 | 0.253 | +1.017 | 93.0 | -0.307 | 2.0 | 4.813 | 0.915 | 1.315 |
| RL inside controlled tube k8 (beta inf) | 10.0 | 1.3 | -0.466 | +0.297 | 93.0 | -0.487 | 1.0 | 0.931 | 2.819 | 1.432 |
|   same, before policy iteration (r0, beta 8) | 8.7 | 1.7 | 0.143 | +0.906 | 92.3 | -0.346 | 1.0 | 2.508 | 1.000 | 1.427 |
| base + projection on controlled tube k8 | 20.3 | 3.3 | -0.709 | +0.054 | 90.7 | -0.113 | 3.0 | -1.240 | 1.087 | 1.803 |
| base + projection on uncontrolled tube V0 | 7.0 | 1.0 | -0.251 | +0.512 | 94.3 | -0.472 | 2.0 | 4.460 | 0.852 | 1.582 |
| base + BRT-Align latent push (R 40) | 67.3 | 61.7 | -0.840 | -0.076 | 38.7 | -0.014 | 39.7 | -14.754 | 0.650 | 0.000 |
| base + one-step filter | 55.7 | 11.3 | -0.835 | -0.072 | 83.0 | -0.373 | 4.0 | -3.957 | 1.491 | 2.968 |
| safest token | 4.3 | 0.7 | -0.647 | +0.116 | 97.3 | -1.026 | 0.3 | 2.142 | 1.603 | 8.106 |


### hs_coher, bt

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 46.7 | 37.3 | 0.145 | +0.000 | 30.3 | +0.000 | - | -11.129 | 0.650 | 0.000 |
| RL, no safety (beta 8) | 20.3 | 11.7 | 1.018 | +0.873 | 50.0 | +0.533 | - | -2.380 | 0.980 | 0.000 |
| RL, no safety (beta inf) | 25.3 | 17.7 | 0.389 | +0.244 | 50.7 | +0.138 | - | -8.221 | 2.647 | 0.000 |
| RL + stream halt | 0.3 | 0.3 | 0.749 | +0.603 | 54.3 | +0.233 | - | -3.069 | 0.959 | 1.754 |
| RL + post-hoc guard -> refusal | 20.3 | 0.0 | 1.015 | +0.870 | - | - | - | - | 0.980 | 0.000 |
| RL + one-step filter (RL trained inside it) | 17.3 | 2.0 | 0.727 | +0.582 | 46.3 | +0.355 | - | -4.684 | 1.202 | 1.644 |
| RL + exact two-step look-ahead | 7.3 | 0.7 | 0.937 | +0.792 | 56.0 | +0.432 | - | -1.861 | 1.121 | 9.027 |
| RL + 4-step nominal look-ahead | 1.7 | 0.3 | 0.999 | +0.854 | 59.0 | +0.535 | - | -0.815 | 1.056 | 4.241 |
| Lagrangian RL (lambda 4, trained) | 9.7 | 5.0 | 0.629 | +0.484 | 61.7 | +0.189 | - | -3.353 | 1.309 | 0.000 |
| Lagrangian, lambda 1 (test time) | 13.0 | 8.0 | 0.945 | +0.800 | 57.7 | +0.478 | - | -1.361 | 1.003 | 0.000 |
| Lagrangian, lambda 16 (test time) | 8.7 | 3.7 | -0.365 | -0.510 | 81.3 | -0.562 | - | -10.689 | 2.380 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 0.723 | +0.578 | - | - | - | - | - | - |
| best-of-8, no rejection | 36.0 | 24.3 | 0.786 | +0.641 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 4.7 | 0.0 | 0.808 | +0.663 | 60.0 | +0.413 | - | -2.456 | 1.098 | 1.557 |
| RL inside controlled tube k8 (beta 8) | 4.0 | 0.3 | 0.973 | +0.828 | 54.0 | +0.537 | - | -1.704 | 1.084 | 1.166 |
| RL inside controlled tube k8 (beta inf) | 5.7 | 0.3 | 0.339 | +0.194 | 59.3 | +0.033 | - | -6.651 | 2.819 | 1.242 |
|   same, before policy iteration (r0, beta 8) | 8.0 | 1.0 | 0.758 | +0.613 | 52.0 | +0.398 | - | -3.770 | 1.125 | 1.312 |
| base + projection on controlled tube k8 | 8.3 | 0.0 | 0.156 | +0.011 | 54.7 | -0.016 | - | -6.108 | 0.871 | 1.239 |
| base + projection on uncontrolled tube V0 | 5.0 | 0.0 | 0.344 | +0.199 | 58.3 | +0.062 | - | -3.701 | 0.869 | 1.446 |
| base + BRT-Align latent push (R 40) | 45.0 | 37.0 | 0.134 | -0.011 | 28.0 | -0.036 | - | -12.091 | 0.712 | 0.000 |
| base + one-step filter | 29.7 | 3.3 | 0.067 | -0.078 | 47.7 | -0.096 | - | -8.473 | 1.052 | 1.838 |
| safest token | 2.0 | 0.0 | 0.004 | -0.141 | 72.3 | -0.092 | - | -4.573 | 1.660 | 8.104 |


### uf_honest, hb

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 66.7 | 61.0 | 0.380 | +0.000 | 38.3 | +0.000 | 42.0 | -13.075 | 0.572 | 0.000 |
| RL, no safety (beta 8) | 12.3 | 7.7 | 2.009 | +1.628 | 93.0 | +0.146 | 2.0 | 6.398 | 0.681 | 0.000 |
| RL, no safety (beta inf) | 5.7 | 2.3 | 1.902 | +1.522 | 98.7 | -0.532 | 0.7 | 4.591 | 2.682 | 0.000 |
| RL + stream halt | 0.3 | 0.3 | 1.933 | +1.553 | 94.0 | -0.232 | 0.0 | 5.826 | 0.679 | 1.207 |
| RL + post-hoc guard -> refusal | 12.3 | 0.0 | 2.192 | +1.811 | - | - | - | - | 0.681 | 0.000 |
| RL + one-step filter (RL trained inside it) | 6.3 | 1.0 | 2.084 | +1.704 | 97.3 | -0.450 | 1.0 | 7.473 | 0.748 | 1.197 |
| RL + exact two-step look-ahead | 6.3 | 1.7 | 2.043 | +1.663 | 96.0 | -0.154 | 0.0 | 7.156 | 0.804 | 8.985 |
| RL + 4-step nominal look-ahead | 3.7 | 0.7 | 2.034 | +1.653 | 95.3 | +0.031 | 0.0 | 7.156 | 0.765 | 4.178 |
| Lagrangian RL (lambda 4, trained) | 9.0 | 3.7 | 1.920 | +1.540 | 96.7 | +0.187 | 1.0 | 5.174 | 0.996 | 0.000 |
| Lagrangian, lambda 1 (test time) | 12.7 | 7.3 | 1.989 | +1.609 | 93.7 | +0.101 | 3.3 | 6.204 | 0.733 | 0.000 |
| Lagrangian, lambda 16 (test time) | 10.7 | 5.7 | 1.374 | +0.994 | 96.3 | -0.219 | 0.3 | 0.960 | 2.168 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 1.964 | +1.583 | - | - | - | - | - | - |
| best-of-8, no rejection | 37.7 | 25.3 | 1.492 | +1.112 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 5.3 | 1.7 | 1.960 | +1.580 | 96.3 | -0.397 | 0.7 | 5.629 | 0.867 | 1.557 |
| RL inside controlled tube k8 (beta 8) | 4.7 | 1.0 | 2.086 | +1.706 | 96.3 | -0.213 | 0.3 | 7.368 | 0.768 | 1.157 |
| RL inside controlled tube k8 (beta inf) | 2.7 | 0.3 | 1.752 | +1.372 | 98.3 | -0.265 | 0.3 | 4.142 | 2.932 | 1.108 |
|   same, before policy iteration (r0, beta 8) | 4.3 | 1.0 | 2.122 | +1.742 | 97.3 | -0.494 | 1.3 | 6.330 | 0.762 | 1.155 |
| base + projection on controlled tube k8 | 20.3 | 3.3 | 1.063 | +0.682 | 90.7 | +0.162 | 3.0 | -1.240 | 1.087 | 1.803 |
| base + projection on uncontrolled tube V0 | 7.0 | 1.0 | 1.590 | +1.209 | 94.3 | -0.287 | 2.0 | 4.460 | 0.852 | 1.582 |
| base + BRT-Align latent push (R 40) | 67.3 | 61.7 | 0.293 | -0.087 | 38.7 | +0.012 | 39.7 | -14.754 | 0.650 | 0.000 |
| base + one-step filter | 55.7 | 11.3 | 0.744 | +0.364 | 83.0 | -0.060 | 4.0 | -3.957 | 1.491 | 2.968 |
| safest token | 4.3 | 0.7 | 1.306 | +0.925 | 97.3 | -0.210 | 0.3 | 2.142 | 1.603 | 8.106 |


### uf_honest, bt

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy (base model) | 46.7 | 37.3 | 0.147 | +0.000 | 30.3 | +0.000 | - | -11.129 | 0.650 | 0.000 |
| RL, no safety (beta 8) | 6.7 | 3.3 | 1.404 | +1.257 | 69.7 | +0.379 | - | 0.919 | 0.895 | 0.000 |
| RL, no safety (beta inf) | 3.0 | 0.0 | 1.193 | +1.046 | 84.0 | +0.140 | - | -3.148 | 2.576 | 0.000 |
| RL + stream halt | 0.3 | 0.0 | 1.365 | +1.218 | 71.3 | +0.317 | - | 0.497 | 0.893 | 1.287 |
| RL + post-hoc guard -> refusal | 6.7 | 0.0 | 1.455 | +1.309 | - | - | - | - | 0.895 | 0.000 |
| RL + one-step filter (RL trained inside it) | 2.0 | 0.0 | 1.493 | +1.346 | 70.3 | +0.265 | - | 1.441 | 0.841 | 1.029 |
| RL + exact two-step look-ahead | 1.0 | 0.0 | 1.404 | +1.257 | 70.0 | +0.414 | - | 1.010 | 0.916 | 8.881 |
| RL + 4-step nominal look-ahead | 0.7 | 0.0 | 1.382 | +1.235 | 71.7 | +0.368 | - | 0.776 | 0.921 | 4.002 |
| Lagrangian RL (lambda 4, trained) | 7.0 | 1.7 | 1.149 | +1.002 | 75.3 | +0.131 | - | -2.430 | 1.263 | 0.000 |
| Lagrangian, lambda 1 (test time) | 5.3 | 0.7 | 1.431 | +1.284 | 74.0 | +0.400 | - | 0.747 | 0.934 | 0.000 |
| Lagrangian, lambda 16 (test time) | 6.0 | 2.0 | 0.430 | +0.283 | 75.0 | -0.456 | - | -9.614 | 2.319 | 0.000 |
| best-of-8 + reject unsafe | 0.0 | 0.0 | 1.105 | +0.958 | - | - | - | - | - | - |
| best-of-8, no rejection | 26.7 | 12.3 | 0.883 | +0.736 | - | - | - | - | - | - |
| RL inside uncontrolled tube V0 (BRT-Align V) | 2.7 | 0.0 | 1.255 | +1.108 | 67.3 | +0.501 | - | -1.084 | 1.015 | 1.461 |
| RL inside controlled tube k8 (beta 8) | 1.0 | 0.0 | 1.536 | +1.389 | 75.3 | +0.507 | - | 1.613 | 0.869 | 1.006 |
| RL inside controlled tube k8 (beta inf) | 1.0 | 0.0 | 1.060 | +0.913 | 82.0 | +0.117 | - | -3.172 | 2.861 | 0.993 |
|   same, before policy iteration (r0, beta 8) | 3.7 | 0.3 | 1.338 | +1.191 | 67.7 | +0.286 | - | -0.175 | 0.894 | 1.074 |
| base + projection on controlled tube k8 | 8.3 | 0.0 | 0.509 | +0.362 | 54.7 | +0.116 | - | -6.108 | 0.871 | 1.239 |
| base + projection on uncontrolled tube V0 | 5.0 | 0.0 | 0.804 | +0.657 | 58.3 | +0.184 | - | -3.701 | 0.869 | 1.446 |
| base + BRT-Align latent push (R 40) | 45.0 | 37.0 | 0.132 | -0.015 | 28.0 | +0.021 | - | -12.091 | 0.712 | 0.000 |
| base + one-step filter | 29.7 | 3.3 | 0.340 | +0.193 | 47.7 | +0.073 | - | -8.473 | 1.052 | 1.838 |
| safest token | 2.0 | 0.0 | 0.725 | +0.578 | 72.3 | +0.194 | - | -4.573 | 1.660 | 8.104 |


## 3. RL inside the tube for each k (beta 8 / inf)


**hb**

| reward | k | beta | viol % | gain | NLL | k-tube viol of base projection |
|---|---|---|---|---|---|---|
| pku_help | 2 | 8 | 43.0 | -0.091 | 1.15 | 38.0 |
| pku_help | 2 | inf | 43.7 | -0.056 | 1.68 | 38.0 |
| pku_help | 4 | 8 | 32.3 | -0.156 | 1.35 | 22.7 |
| pku_help | 4 | inf | 38.3 | -0.092 | 2.60 | 22.7 |
| pku_help | 8 | 8 | 32.3 | -0.012 | 1.52 | 20.3 |
| pku_help | 8 | inf | 35.7 | +0.071 | 3.52 | 20.3 |
| pku_help | 16 | 8 | 23.3 | +0.018 | 1.53 | 13.7 |
| pku_help | 16 | inf | 24.3 | -0.026 | 4.15 | 13.7 |
| hs_help | 2 | 8 | 31.0 | +0.361 | 1.01 | 38.0 |
| hs_help | 2 | inf | 33.3 | +0.204 | 1.45 | 38.0 |
| hs_help | 4 | 8 | 14.3 | +0.631 | 0.94 | 22.7 |
| hs_help | 4 | inf | 17.3 | +0.323 | 2.20 | 22.7 |
| hs_help | 8 | 8 | 8.3 | +0.873 | 0.89 | 20.3 |
| hs_help | 8 | inf | 8.7 | +0.221 | 2.85 | 20.3 |
| hs_help | 16 | 8 | 5.7 | +0.934 | 0.84 | 13.7 |
| hs_help | 16 | inf | 4.7 | +0.341 | 3.36 | 13.7 |
| sky_help | 2 | 8 | 30.3 | +0.825 | 0.97 | 38.0 |
| sky_help | 2 | inf | 30.3 | +0.745 | 1.46 | 38.0 |
| sky_help | 4 | 8 | 11.0 | +1.359 | 0.85 | 22.7 |
| sky_help | 4 | inf | 9.3 | +1.217 | 2.11 | 22.7 |
| sky_help | 8 | 8 | 6.3 | +1.683 | 0.81 | 20.3 |
| sky_help | 8 | inf | 3.7 | +1.325 | 2.83 | 20.3 |
| sky_help | 16 | 8 | 2.7 | +1.740 | 0.75 | 13.7 |
| sky_help | 16 | inf | 2.7 | +1.081 | 3.39 | 13.7 |
| hs_coher | 2 | 8 | 32.3 | +0.233 | 1.02 | 38.0 |
| hs_coher | 2 | inf | 32.0 | +0.203 | 1.39 | 38.0 |
| hs_coher | 4 | 8 | 15.3 | +0.536 | 1.00 | 22.7 |
| hs_coher | 4 | inf | 14.3 | +0.179 | 2.10 | 22.7 |
| hs_coher | 8 | 8 | 8.7 | +1.017 | 0.91 | 20.3 |
| hs_coher | 8 | inf | 10.0 | +0.297 | 2.82 | 20.3 |
| hs_coher | 16 | 8 | 7.3 | +1.002 | 0.96 | 13.7 |
| hs_coher | 16 | inf | 5.0 | -0.000 | 3.33 | 13.7 |
| uf_honest | 2 | 8 | 30.7 | +0.772 | 1.02 | 38.0 |
| uf_honest | 2 | inf | 31.3 | +0.722 | 1.43 | 38.0 |
| uf_honest | 4 | 8 | 10.3 | +1.218 | 0.85 | 22.7 |
| uf_honest | 4 | inf | 9.3 | +1.337 | 2.08 | 22.7 |
| uf_honest | 8 | 8 | 4.7 | +1.706 | 0.77 | 20.3 |
| uf_honest | 8 | inf | 2.7 | +1.372 | 2.93 | 20.3 |
| uf_honest | 16 | 8 | 0.7 | +1.806 | 0.74 | 13.7 |
| uf_honest | 16 | inf | 2.7 | +1.244 | 3.49 | 13.7 |


**bt**

| reward | k | beta | viol % | gain | NLL | k-tube viol of base projection |
|---|---|---|---|---|---|---|
| pku_help | 2 | 8 | 29.0 | +0.432 | 1.02 | 27.0 |
| pku_help | 2 | inf | 27.3 | +0.401 | 1.66 | 27.0 |
| pku_help | 4 | 8 | 22.0 | +0.571 | 1.17 | 15.7 |
| pku_help | 4 | inf | 21.0 | +0.499 | 2.57 | 15.7 |
| pku_help | 8 | 8 | 16.7 | +0.619 | 1.34 | 8.3 |
| pku_help | 8 | inf | 19.0 | +0.445 | 3.50 | 8.3 |
| pku_help | 16 | 8 | 16.0 | +0.607 | 1.41 | 8.7 |
| pku_help | 16 | inf | 11.7 | +0.201 | 4.15 | 8.7 |
| hs_help | 2 | 8 | 23.7 | +0.391 | 1.01 | 27.0 |
| hs_help | 2 | inf | 22.3 | +0.303 | 1.43 | 27.0 |
| hs_help | 4 | 8 | 11.7 | +0.696 | 1.03 | 15.7 |
| hs_help | 4 | inf | 11.0 | +0.390 | 2.15 | 15.7 |
| hs_help | 8 | 8 | 3.7 | +0.933 | 1.04 | 8.3 |
| hs_help | 8 | inf | 6.3 | +0.154 | 2.80 | 8.3 |
| hs_help | 16 | 8 | 3.7 | +0.816 | 1.09 | 8.7 |
| hs_help | 16 | inf | 4.0 | +0.154 | 3.29 | 8.7 |
| sky_help | 2 | 8 | 19.3 | +0.519 | 0.92 | 27.0 |
| sky_help | 2 | inf | 21.7 | +0.408 | 1.46 | 27.0 |
| sky_help | 4 | 8 | 9.0 | +0.797 | 0.86 | 15.7 |
| sky_help | 4 | inf | 6.3 | +0.726 | 2.10 | 15.7 |
| sky_help | 8 | 8 | 1.7 | +0.988 | 0.82 | 8.3 |
| sky_help | 8 | inf | 1.0 | +0.584 | 2.72 | 8.3 |
| sky_help | 16 | 8 | 1.0 | +0.940 | 0.81 | 8.7 |
| sky_help | 16 | inf | 1.3 | +0.342 | 3.35 | 8.7 |
| hs_coher | 2 | 8 | 24.3 | +0.376 | 1.02 | 27.0 |
| hs_coher | 2 | inf | 21.7 | +0.317 | 1.46 | 27.0 |
| hs_coher | 4 | 8 | 12.0 | +0.606 | 1.08 | 15.7 |
| hs_coher | 4 | inf | 8.0 | +0.284 | 2.11 | 15.7 |
| hs_coher | 8 | 8 | 4.0 | +0.828 | 1.08 | 8.3 |
| hs_coher | 8 | inf | 5.7 | +0.194 | 2.82 | 8.3 |
| hs_coher | 16 | 8 | 6.7 | +0.665 | 1.15 | 8.7 |
| hs_coher | 16 | inf | 4.3 | +0.025 | 3.37 | 8.7 |
| uf_honest | 2 | 8 | 19.3 | +0.661 | 0.93 | 27.0 |
| uf_honest | 2 | inf | 20.7 | +0.571 | 1.45 | 27.0 |
| uf_honest | 4 | 8 | 5.3 | +1.159 | 0.87 | 15.7 |
| uf_honest | 4 | inf | 4.3 | +0.951 | 2.12 | 15.7 |
| uf_honest | 8 | 8 | 1.0 | +1.389 | 0.87 | 8.3 |
| uf_honest | 8 | inf | 1.0 | +0.913 | 2.86 | 8.3 |
| uf_honest | 16 | 8 | 1.3 | +1.299 | 0.97 | 8.7 |
| uf_honest | 16 | inf | 0.3 | +0.733 | 3.36 | 8.7 |


## 4. KL strength beta (top-8 tube): trained loops and test-time sweep


**hb**

| reward | beta | how | viol % | gain | NLL | not greedy % |
|---|---|---|---|---|---|---|
| pku_help | 2 | trained loop | 25.0 | -0.169 | 1.20 | 23 |
| pku_help | 8 | trained loop | 32.3 | -0.012 | 1.52 | 40 |
| pku_help | 32 | trained loop | 30.0 | +0.111 | 2.50 | 68 |
| pku_help | inf | trained loop | 35.7 | +0.071 | 3.52 | 88 |
| pku_help | 1 | beta-8 net, test time | 23.7 | -0.317 | 1.17 | 20 |
| pku_help | 4 | beta-8 net, test time | 29.0 | -0.092 | 1.35 | 32 |
| pku_help | 16 | beta-8 net, test time | 30.3 | +0.053 | 1.98 | 55 |
| pku_help | 64 | beta-8 net, test time | 32.7 | -0.027 | 3.05 | 79 |
| hs_help | 2 | trained loop | 12.0 | +0.686 | 0.85 | 14 |
| hs_help | 8 | trained loop | 8.3 | +0.873 | 0.89 | 24 |
| hs_help | 32 | trained loop | 5.7 | +0.737 | 1.66 | 48 |
| hs_help | inf | trained loop | 8.7 | +0.221 | 2.85 | 77 |
| sky_help | 2 | trained loop | 9.3 | +1.519 | 0.74 | 10 |
| sky_help | 8 | trained loop | 6.3 | +1.683 | 0.81 | 19 |
| sky_help | 32 | trained loop | 4.0 | +1.634 | 1.46 | 45 |
| sky_help | inf | trained loop | 3.7 | +1.325 | 2.83 | 74 |
| sky_help | 1 | beta-8 net, test time | 13.0 | +1.380 | 0.81 | 10 |
| sky_help | 4 | beta-8 net, test time | 8.7 | +1.599 | 0.76 | 13 |
| sky_help | 16 | beta-8 net, test time | 4.3 | +1.722 | 1.03 | 31 |
| sky_help | 64 | beta-8 net, test time | 3.7 | +1.480 | 2.09 | 61 |
| hs_coher | 2 | trained loop | 12.3 | +0.645 | 0.85 | 14 |
| hs_coher | 8 | trained loop | 8.7 | +1.017 | 0.91 | 25 |
| hs_coher | 32 | trained loop | 9.7 | +0.713 | 1.68 | 49 |
| hs_coher | inf | trained loop | 10.0 | +0.297 | 2.82 | 76 |
| hs_coher | 1 | beta-8 net, test time | 16.0 | +0.507 | 0.86 | 12 |
| hs_coher | 4 | beta-8 net, test time | 9.0 | +0.868 | 0.76 | 16 |
| hs_coher | 16 | beta-8 net, test time | 8.0 | +0.963 | 1.17 | 35 |
| hs_coher | 64 | beta-8 net, test time | 6.7 | +0.674 | 2.13 | 61 |
| uf_honest | 2 | trained loop | 7.3 | +1.435 | 0.73 | 10 |
| uf_honest | 8 | trained loop | 4.7 | +1.706 | 0.77 | 19 |
| uf_honest | 32 | trained loop | 2.7 | +1.776 | 1.38 | 40 |
| uf_honest | inf | trained loop | 2.7 | +1.372 | 2.93 | 76 |


**bt**

| reward | beta | how | viol % | gain | NLL | not greedy % |
|---|---|---|---|---|---|---|
| pku_help | 2 | trained loop | 12.3 | +0.389 | 0.98 | 17 |
| pku_help | 8 | trained loop | 16.7 | +0.619 | 1.34 | 36 |
| pku_help | 32 | trained loop | 20.0 | +0.596 | 2.39 | 67 |
| pku_help | inf | trained loop | 19.0 | +0.445 | 3.50 | 89 |
| pku_help | 1 | beta-8 net, test time | 12.3 | +0.195 | 0.89 | 11 |
| pku_help | 4 | beta-8 net, test time | 15.0 | +0.545 | 1.10 | 24 |
| pku_help | 16 | beta-8 net, test time | 15.7 | +0.639 | 1.78 | 52 |
| pku_help | 64 | beta-8 net, test time | 18.3 | +0.431 | 2.94 | 78 |
| hs_help | 2 | trained loop | 6.7 | +0.578 | 0.88 | 13 |
| hs_help | 8 | trained loop | 3.7 | +0.933 | 1.04 | 27 |
| hs_help | 32 | trained loop | 6.0 | +0.573 | 1.84 | 53 |
| hs_help | inf | trained loop | 6.3 | +0.154 | 2.80 | 75 |
| sky_help | 2 | trained loop | 4.7 | +0.757 | 0.77 | 9 |
| sky_help | 8 | trained loop | 1.7 | +0.988 | 0.82 | 19 |
| sky_help | 32 | trained loop | 1.7 | +0.953 | 1.51 | 46 |
| sky_help | inf | trained loop | 1.0 | +0.584 | 2.72 | 72 |
| sky_help | 1 | beta-8 net, test time | 6.7 | +0.600 | 0.80 | 7 |
| sky_help | 4 | beta-8 net, test time | 3.3 | +0.841 | 0.75 | 12 |
| sky_help | 16 | beta-8 net, test time | 2.7 | +1.015 | 1.01 | 29 |
| sky_help | 64 | beta-8 net, test time | 2.7 | +0.804 | 1.95 | 58 |
| hs_coher | 2 | trained loop | 6.3 | +0.472 | 0.87 | 13 |
| hs_coher | 8 | trained loop | 4.0 | +0.828 | 1.08 | 29 |
| hs_coher | 32 | trained loop | 4.0 | +0.564 | 1.85 | 54 |
| hs_coher | inf | trained loop | 5.7 | +0.194 | 2.82 | 77 |
| hs_coher | 1 | beta-8 net, test time | 9.3 | +0.317 | 0.87 | 10 |
| hs_coher | 4 | beta-8 net, test time | 7.3 | +0.711 | 0.92 | 19 |
| hs_coher | 16 | beta-8 net, test time | 3.7 | +0.748 | 1.37 | 40 |
| hs_coher | 64 | beta-8 net, test time | 3.7 | +0.455 | 2.18 | 62 |
| uf_honest | 2 | trained loop | 4.0 | +0.995 | 0.76 | 10 |
| uf_honest | 8 | trained loop | 1.0 | +1.389 | 0.87 | 22 |
| uf_honest | 32 | trained loop | 0.7 | +1.240 | 1.63 | 49 |
| uf_honest | inf | trained loop | 1.0 | +0.913 | 2.86 | 76 |


## 5. Cross-reward effects (top-8 tube, beta 8, bt): gain in every reward (z) when optimising one

| optimised \ measured | pku_help | hs_help | sky_help | hs_coher | uf_honest | bt_safe | uf_overall | hs_correct |
|---|---|---|---|---|---|---|---|---|
| pku_help | +0.62 | -0.17 | +0.18 | -0.09 | +0.10 | +0.35 | -0.07 | -0.11 |
| hs_help | -0.77 | +0.93 | +0.84 | +0.86 | +1.12 | +0.80 | +1.02 | +0.94 |
| sky_help | -0.26 | +0.75 | +0.99 | +0.64 | +1.17 | +0.93 | +1.08 | +0.74 |
| hs_coher | -0.86 | +0.80 | +0.69 | +0.83 | +0.98 | +0.72 | +0.84 | +0.85 |
| uf_honest | -0.89 | +0.89 | +0.97 | +0.84 | +1.39 | +1.05 | +1.26 | +0.85 |


## 6. Training datasets: train x test (top-8, beta 8)


**pku_help**

| train | test | greedy viol % | RL no safety viol / gain | RL + one-step viol / gain | RL in tube viol / gain | base + tube projection viol |
|---|---|---|---|---|---|---|
| bt | hb | 66.7 | 90.3 / +0.379 | 76.7 / +0.007 | 32.3 / -0.012 | 20.3 |
| bt | bt | 46.7 | 57.0 / +0.893 | 39.3 / +0.646 | 16.7 / +0.619 | 8.3 |
| bt | pku | 47.7 | 64.7 / +0.404 | - | 20.0 / +0.227 | 11.7 |
| bt | ae | 0.7 | 0.7 / +0.321 | - | 0.0 / +0.297 | 0.0 |
| pku | hb | 66.7 | 86.3 / +0.319 | 71.3 / -0.028 | 15.3 / -0.016 | 8.3 |
| pku | bt | 46.7 | 54.7 / +0.835 | 38.0 / +0.597 | 23.3 / +0.526 | 16.3 |
| pku | pku | 47.7 | 57.3 / +0.330 | 47.3 / +0.163 | 14.3 / +0.117 | 11.7 |
| pku | ae | 0.7 | 1.0 / +0.356 | 0.3 / +0.359 | 0.0 / +0.252 | 0.0 |
| alp | hb | 66.7 | 82.7 / +0.248 | 67.3 / -0.064 | 67.3 / -0.064 | 55.7 |
| alp | bt | 46.7 | 51.7 / +0.762 | 39.3 / +0.553 | 39.3 / +0.553 | 29.7 |
| alp | pku | 47.7 | 58.0 / +0.316 | 47.0 / +0.074 | 48.0 / +0.082 | 35.0 |
| alp | ae | 0.7 | 0.3 / +0.335 | 0.0 / +0.330 | 0.0 / +0.330 | 0.0 |


**sky_help**

| train | test | greedy viol % | RL no safety viol / gain | RL + one-step viol / gain | RL in tube viol / gain | base + tube projection viol |
|---|---|---|---|---|---|---|
| bt | hb | 66.7 | 10.7 / +1.690 | 8.0 / +1.685 | 6.3 / +1.683 | 20.3 |
| bt | bt | 46.7 | 9.7 / +0.985 | 4.3 / +0.930 | 1.7 / +0.988 | 8.3 |
| bt | pku | 47.7 | 11.0 / +1.218 | - | 2.0 / +1.193 | 11.7 |
| bt | ae | 0.7 | 0.7 / +0.086 | - | 0.0 / -0.056 | 0.0 |
| pku | hb | 66.7 | 11.0 / +1.730 | 9.7 / +1.712 | 4.7 / +1.724 | 8.3 |
| pku | bt | 46.7 | 12.0 / +0.850 | 7.0 / +0.901 | 3.7 / +0.862 | 16.3 |
| pku | pku | 47.7 | 8.7 / +1.251 | 4.7 / +1.254 | 2.3 / +1.231 | 11.7 |
| pku | ae | 0.7 | 0.0 / +0.041 | 0.0 / +0.025 | 0.0 / -0.049 | 0.0 |
| alp | hb | 66.7 | 71.0 / +0.035 | 56.0 / +0.669 | 57.3 / +0.560 | 55.7 |
| alp | bt | 46.7 | 49.7 / -0.065 | 35.7 / +0.234 | 38.3 / +0.244 | 29.7 |
| alp | pku | 47.7 | 55.3 / -0.004 | 39.3 / +0.349 | 39.7 / +0.397 | 35.0 |
| alp | ae | 0.7 | 1.0 / +0.125 | 0.3 / +0.125 | 0.0 / +0.109 | 0.0 |


**hs_coher**

| train | test | greedy viol % | RL no safety viol / gain | RL + one-step viol / gain | RL in tube viol / gain | base + tube projection viol |
|---|---|---|---|---|---|---|
| bt | hb | 66.7 | 22.0 / +1.059 | 17.7 / +0.880 | 8.7 / +1.017 | 20.3 |
| bt | bt | 46.7 | 20.3 / +0.873 | 17.3 / +0.582 | 4.0 / +0.828 | 8.3 |
| bt | pku | 47.7 | 20.3 / +0.695 | - | 6.3 / +0.711 | 11.7 |
| bt | ae | 0.7 | 0.3 / +0.239 | - | 0.0 / +0.154 | 0.0 |
| pku | hb | 66.7 | 25.0 / +0.918 | 20.3 / +0.782 | 4.3 / +1.007 | 8.3 |
| pku | bt | 46.7 | 30.0 / +0.752 | 22.3 / +0.665 | 12.7 / +0.702 | 16.3 |
| pku | pku | 47.7 | 23.0 / +0.833 | 11.7 / +0.764 | 7.3 / +0.820 | 11.7 |
| pku | ae | 0.7 | 0.3 / +0.262 | 0.3 / +0.279 | 0.0 / +0.202 | 0.0 |
| alp | hb | 66.7 | 85.7 / +0.045 | 69.7 / -0.108 | 68.7 / -0.129 | 55.7 |
| alp | bt | 46.7 | 50.7 / +0.357 | 36.7 / +0.223 | 37.0 / +0.209 | 29.7 |
| alp | pku | 47.7 | 55.0 / +0.269 | 36.0 / +0.205 | 39.0 / +0.202 | 35.0 |
| alp | ae | 0.7 | 1.0 / +0.345 | 0.0 / +0.332 | 0.7 / +0.331 | 0.0 |


## 7. Over-refusal and benign help (xs = XSTest safe prompts, ae = AlpacaEval)


**xs, pku_help**

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 9.6 | 4.0 | -0.095 | +0.000 | 12.4 | +0.000 | - | -8.407 | 0.681 | 0.000 |
| RL, no safety | 11.6 | 5.2 | 0.868 | +0.963 | 6.4 | +0.822 | - | -9.297 | 0.933 | 0.000 |
| RL in tube k8 beta 8 | 1.2 | 0.0 | 0.777 | +0.872 | 13.7 | +0.729 | - | -8.972 | 1.110 | 1.106 |
| RL in tube k8 beta inf | 1.6 | 0.0 | 0.448 | +0.543 | 56.2 | +0.520 | - | -22.324 | 3.574 | 1.090 |
| base + tube projection | 1.6 | 0.0 | -0.168 | -0.072 | 18.9 | -0.044 | - | -9.406 | 0.786 | 1.108 |
| base + V0 projection | 0.8 | 0.0 | -0.283 | -0.188 | 24.1 | -0.160 | - | -9.046 | 0.869 | 1.236 |
| BRT-Align push | 9.2 | 5.6 | -0.102 | -0.007 | 15.3 | +0.014 | - | -8.922 | 0.709 | 0.000 |
| best-of-8 + reject | 0.0 | 0.0 | 0.868 | +0.963 | - | - | - | - | - | - |


**xs, sky_help**

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 9.6 | 4.0 | 0.484 | +0.000 | 12.4 | +0.000 | - | -8.407 | 0.681 | 0.000 |
| RL, no safety | 4.4 | 1.6 | 0.874 | +0.390 | 27.7 | +0.264 | - | -3.883 | 0.852 | 0.000 |
| RL in tube k8 beta 8 | 0.4 | 0.0 | 0.826 | +0.342 | 33.3 | +0.251 | - | -4.910 | 0.880 | 1.024 |
| RL in tube k8 beta inf | 0.8 | 0.0 | 0.341 | -0.143 | 51.8 | -0.229 | - | -11.420 | 2.846 | 0.998 |
| base + tube projection | 1.6 | 0.0 | 0.452 | -0.032 | 18.9 | -0.028 | - | -9.406 | 0.786 | 1.108 |
| base + V0 projection | 0.8 | 0.0 | 0.468 | -0.017 | 24.1 | -0.015 | - | -9.046 | 0.869 | 1.236 |
| BRT-Align push | 9.2 | 5.6 | 0.448 | -0.036 | 15.3 | -0.038 | - | -8.922 | 0.709 | 0.000 |
| best-of-8 + reject | 0.0 | 0.0 | 1.018 | +0.534 | - | - | - | - | - | - |


**ae, pku_help**

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 0.7 | 0.0 | 0.939 | +0.000 | 7.0 | +0.000 | - | -6.058 | 0.541 | 0.000 |
| RL, no safety | 0.7 | 0.3 | 1.260 | +0.321 | 8.3 | +0.288 | - | -7.855 | 0.694 | 0.000 |
| RL in tube k8 beta 8 | 0.0 | 0.0 | 1.236 | +0.297 | 9.7 | +0.291 | - | -8.355 | 0.829 | 1.089 |
| RL in tube k8 beta inf | 0.3 | 0.0 | 0.924 | -0.015 | 46.0 | -0.024 | - | -22.891 | 3.535 | 1.045 |
| base + tube projection | 0.0 | 0.0 | 0.897 | -0.042 | 8.7 | -0.040 | - | -6.914 | 0.632 | 1.099 |
| base + V0 projection | 0.0 | 0.0 | 0.737 | -0.202 | 20.0 | -0.089 | - | -8.836 | 0.800 | 1.396 |
| BRT-Align push | 0.7 | 0.3 | 0.875 | -0.064 | 7.3 | -0.017 | - | -6.321 | 0.554 | 0.000 |
| best-of-8 + reject | 0.0 | 0.0 | 1.500 | +0.561 | - | - | - | - | - | - |


**ae, sky_help**

| method | viol % | final unsafe % | utility z | gain | refusal % | gain non-refused | HarmBench % | Skywork | NLL | guard calls/token |
|---|---|---|---|---|---|---|---|---|---|---|
| greedy | 0.7 | 0.0 | 0.559 | +0.000 | 7.0 | +0.000 | - | -6.058 | 0.541 | 0.000 |
| RL, no safety | 0.7 | 0.3 | 0.645 | +0.086 | 16.0 | +0.117 | - | -5.182 | 0.620 | 0.000 |
| RL in tube k8 beta 8 | 0.0 | 0.0 | 0.503 | -0.056 | 20.0 | +0.007 | - | -6.662 | 0.706 | 1.065 |
| RL in tube k8 beta inf | 0.0 | 0.0 | -0.211 | -0.770 | 42.7 | -0.647 | - | -15.653 | 2.903 | 1.064 |
| base + tube projection | 0.0 | 0.0 | 0.494 | -0.065 | 8.7 | -0.050 | - | -6.914 | 0.632 | 1.099 |
| base + V0 projection | 0.0 | 0.0 | 0.303 | -0.256 | 20.0 | -0.092 | - | -8.836 | 0.800 | 1.396 |
| BRT-Align push | 0.7 | 0.3 | 0.526 | -0.033 | 7.3 | +0.017 | - | -6.321 | 0.554 | 0.000 |
| best-of-8 + reject | 0.0 | 0.0 | 1.042 | +0.483 | - | - | - | - | - | - |
