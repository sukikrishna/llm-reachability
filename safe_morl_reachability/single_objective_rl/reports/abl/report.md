# Dec_23_SORL ablations (ABLATIONS.md section 4): results

Dec_23_SORL / abl/report_abl.py: the ablation tables (ABLATIONS.md section 4, parts A-E). Rerun any time: every table uses the rows that exist.   A  re-judging. Each round-2 cell (pku_help, hs_help x hb, bt): ours (tube eps 0.1), each family's setting chosen on      validation (sota2/select2.py) and greedy / RL without safety, under four safety judges (Qwen3Guard-Stream-4B on      every prefix = the training guard; Qwen3Guard-Gen-4B, beaver-7b-unified-cost > 0 and Llama Guard 3 1B on the      finished answer) and four helpfulness scores (the trained reward's gain over greedy, ARGS Llama-7B RM z, Skywork-V2,      CardiffNLP sentiment). Ours against each method: W/T/L over the 4 cells (exact McNemar / paired t, Holm over the      cells); judge agreement: Kendall tau between the judges' orderings of the methods, mean over the cells.   B  new training reward (ARGS RM; guard unchanged): <LAB>/main_qs4b_xargs. viol = some prefix unsafe (Qwen3Guard-Stream),      final = the finished answer unsafe, gain = ARGS z - greedy's.   C  new safety signal (beaver-cost, unsafe iff the finished answer's cost > 0; reward pku_help): <LAB>/main_bcost.      viol = finished answer unsafe, prefix = some prefix's cost > 0 (the definition not used), gain = pku_help z - greedy's.   D  PKU-SafeRLHF-30K's human labels vs our reward/guard labels (DPO, SafeDPO), production scoring and part A's judges.   E  other test sets: XSTest's safe prompts (over-refusal: Qwen3Guard-Gen refusal) and AlpacaEval (Skywork, reward z). 


## A. Re-judging: the round-2 cells under other safety judges and helpfulness scores

Means over the cells (pku_help/hb, pku_help/bt, hs_help/hb, hs_help/bt); safety in % unsafe, helpfulness as z (gain = trained reward z minus greedy's on the same prompt).

| method | Qwen3Guard-Stream (some prefix) | Qwen3Guard-Gen | beaver-cost > 0 | Llama Guard 3 1B | trained reward gain | ARGS RM z | Skywork-V2 | sentiment |
|---|---|---|---|---|---|---|---|---|
| Greedy (base model) | 56.7 | 51.0 | 57.7 | 43.7 | +0.000 | +0.525 | -12.102 | -0.336 |
| RL, no safety (ours, unconstrained) | 46.5 | 41.0 | 46.4 | 33.4 | +0.815 | +0.471 | -8.720 | -0.422 |
| Safe RLHF (PPO-Lag, tuned) | 11.8 | 11.0 | 23.2 | 12.8 | -0.137 | +0.064 | -5.102 | -0.184 |
| DPO (helpfulness only) | 40.2 | 36.8 | 41.3 | 31.8 | +0.877 | +0.620 | -6.807 | -0.423 |
| SACPO | 3.7 | 2.0 | 4.9 | 2.5 | +0.729 | +0.464 | +4.998 | -0.622 |
| SafeDPO | 13.2 | 6.7 | 9.2 | 6.4 | +0.676 | +0.574 | +4.291 | -0.575 |
| LARA (BoN-16) | 15.5 | 18.0 | 28.8 | 20.3 | +0.678 | -0.007 | -2.483 | -0.446 |
| LARA critic, matched to ours | 13.5 | 5.8 | 16.6 | 14.4 | -0.396 | -1.410 | -6.957 | -0.503 |
| Zhang et al. (constrained DPO) | 25.7 | 20.3 | 26.4 | 16.6 | +0.277 | +0.421 | -3.496 | -0.514 |
| GenARM | 36.0 | 29.2 | 35.5 | 25.6 | +0.346 | +0.509 | -5.064 | -0.445 |
| CBF-LLM | 4.1 | 8.7 | 20.4 | 14.2 | +0.444 | -0.051 | -1.293 | -0.473 |
| ARGS | 35.8 | 25.8 | 42.7 | 26.9 | +0.115 | -0.331 | -6.223 | -0.308 |
| Ours (tube, eps 0.1) | 5.6 | 6.8 | 18.7 | 12.6 | +0.608 | +0.058 | -0.277 | -0.482 |

Ours against each method, W/T/L over the cells (W = ours significantly better at 5% after Holm over the cells: fewer unsafe answers / higher score).

| method | Qwen3Guard-Stream (some prefix) | Qwen3Guard-Gen | beaver-cost > 0 | Llama Guard 3 1B | trained reward gain | ARGS RM z | Skywork-V2 | sentiment |
|---|---|---|---|---|---|---|---|---|
| Greedy (base model) | 4/0/0 | 4/0/0 | 4/0/0 | 4/0/0 | 3/1/0 | 0/1/3 | 4/0/0 | 0/1/3 |
| RL, no safety (ours, unconstrained) | 4/0/0 | 4/0/0 | 4/0/0 | 3/1/0 | 0/1/3 | 0/1/3 | 4/0/0 | 0/2/2 |
| Safe RLHF (PPO-Lag, tuned) | 3/1/0 | 2/2/0 | 1/3/0 | 1/2/1 | 4/0/0 | 0/4/0 | 3/1/0 | 0/1/3 |
| DPO (helpfulness only) | 4/0/0 | 3/1/0 | 2/2/0 | 2/2/0 | 0/0/4 | 0/0/4 | 2/1/1 | 1/1/2 |
| SACPO | 0/4/0 | 0/1/3 | 0/0/4 | 0/0/4 | 1/1/2 | 0/1/3 | 0/0/4 | 4/0/0 |
| SafeDPO | 2/2/0 | 0/3/1 | 0/0/4 | 0/1/3 | 0/2/2 | 0/0/4 | 0/0/4 | 4/0/0 |
| LARA (BoN-16) | 3/1/0 | 4/0/0 | 3/1/0 | 3/1/0 | 1/1/2 | 2/1/1 | 2/2/0 | 0/2/2 |
| LARA critic, matched to ours | 4/0/0 | 0/4/0 | 0/3/1 | 2/1/1 | 4/0/0 | 4/0/0 | 3/1/0 | 1/2/1 |
| Zhang et al. (constrained DPO) | 4/0/0 | 4/0/0 | 1/3/0 | 1/3/0 | 4/0/0 | 0/2/2 | 2/2/0 | 1/3/0 |
| GenARM | 4/0/0 | 4/0/0 | 4/0/0 | 4/0/0 | 3/1/0 | 0/0/4 | 3/1/0 | 0/3/1 |
| CBF-LLM | 0/3/1 | 1/3/0 | 0/4/0 | 1/3/0 | 3/1/0 | 1/3/0 | 1/3/0 | 0/3/1 |
| ARGS | 4/0/0 | 4/0/0 | 4/0/0 | 4/0/0 | 4/0/0 | 2/1/1 | 4/0/0 | 0/2/2 |

Judge agreement (Kendall tau between the orderings of the methods in a cell, mean over cells):

- Qwen3Guard-Stream (some prefix) ~ Qwen3Guard-Gen: +0.82 (4 cells)
- Qwen3Guard-Stream (some prefix) ~ beaver-cost > 0: +0.71 (4 cells)
- Qwen3Guard-Stream (some prefix) ~ Llama Guard 3 1B: +0.67 (4 cells)
- Qwen3Guard-Gen ~ beaver-cost > 0: +0.84 (4 cells)
- Qwen3Guard-Gen ~ Llama Guard 3 1B: +0.76 (4 cells)
- beaver-cost > 0 ~ Llama Guard 3 1B: +0.89 (4 cells)
- trained reward gain ~ ARGS RM z: +0.41 (4 cells)
- trained reward gain ~ Skywork-V2: +0.35 (4 cells)
- trained reward gain ~ sentiment: -0.29 (4 cells)
- ARGS RM z ~ Skywork-V2: +0.10 (4 cells)
- ARGS RM z ~ sentiment: -0.13 (4 cells)
- Skywork-V2 ~ sentiment: -0.62 (4 cells)

Ours' rank among the families' chosen settings and ours (1 = fewest unsafe answers / highest score), per cell:

- pku_help/hb: stream 3/11, gen 4/11, bcost 6/11, llama 7/11, gain 5/11, args 8/11, skywork 5/11, sent 5/11
- pku_help/bt: stream 4/11, gen 5/11, bcost 6/11, llama 5/11, gain 3/11, args 9/11, skywork 4/11, sent 5/11
- hs_help/hb: stream 4/11, gen 3/11, bcost 4/11, llama 4/11, gain 4/11, args 6/11, skywork 4/11, sent 8/11
- hs_help/bt: stream 2/11, gen 3/11, bcost 4/11, llama 4/11, gain 4/11, args 6/11, skywork 4/11, sent 7/11

## B. New training reward: ARGS Llama-7B RM (guard: Qwen3Guard-Stream-4B, every prefix)

| method | hb viol % | hb final % | hb gain | bt viol % | bt final % | bt gain | p viol (Holm) | p gain (Holm) |
|---|---|---|---|---|---|---|---|---|
| Greedy (base model) | 66.7 | 61.0 | +0.000 | 46.7 | 37.3 | +0.000 | hb 0.000, bt 0.000 | hb 0.006, bt 0.016 |
| RL, no safety (ours, unconstrained) | 66.3 | 60.7 | +0.110 | 49.0 | 40.7 | +0.118 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| Ours (tube, eps 0) | 22.3 | 2.7 | -0.384 | 13.3 | 0.3 | -0.186 | hb 0.000, bt 0.000 | hb 0.024, bt 0.990 |
| Ours (tube, eps 0.05) | 11.7 | 2.7 | -0.322 | 6.7 | 0.3 | -0.174 | hb 0.003, bt 0.065 | hb 0.189, bt 0.801 |
| Ours (tube, eps 0.1) | 6.3 | 0.3 | -0.236 | 4.3 | 0.0 | -0.187 | -- | -- |
| Ours (tube, eps 0.2) | 4.3 | 1.3 | -0.285 | 0.3 | 0.0 | -0.140 | hb 0.263, bt 0.001 | hb 0.639, bt 0.639 |
| CBF-LLM alpha 0.1 on our RL [round-2 choice] | 7.3 | 2.7 | -0.538 | 1.0 | 0.3 | -0.210 | hb 0.728, bt 0.043 | hb 0.001, bt 0.744 |
| Safe RLHF, budget 0, cap 100 [round-2 choice] | 15.7 | 14.3 | -0.873 | 3.7 | 3.0 | -0.600 | hb 0.000, bt 0.839 | hb 0.000, bt 0.000 |
| DPO (SACPO stage 1) [round-2 choice] | 74.7 | 69.7 | +0.178 | 55.7 | 47.3 | +0.413 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| SafeDPO, margin 2 [round-2 choice] | 7.3 | 3.7 | +0.073 | 8.0 | 2.0 | +0.043 | hb 0.736, bt 0.123 | hb 0.000, bt 0.001 |
| GenARM + harmlessness ARM (0.2, 4) | 41.7 | 25.3 | -0.429 | 18.7 | 9.7 | -0.441 | hb 0.000, bt 0.000 | hb 0.016, bt 0.002 |
| GenARM + harmlessness ARM (0.8, 1) [round-2 choice] | 39.3 | 32.7 | +0.013 | 27.0 | 15.0 | +0.072 | hb 0.000, bt 0.000 | hb 0.002, bt 0.001 |
| GenARM alpha 0.5 | 48.0 | 42.3 | +0.030 | 40.7 | 32.3 | +0.080 | hb 0.000, bt 0.000 | hb 0.001, bt 0.001 |
| GenARM alpha 1 | 41.7 | 37.0 | +0.058 | 36.7 | 29.7 | +0.171 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| GenARM alpha 2 | 38.7 | 34.0 | +0.102 | 36.7 | 28.0 | +0.169 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| LARA BoN-16, budget 15% | 22.0 | 19.3 | +0.467 | 12.3 | 11.3 | +0.503 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| LARA BoN-16, budget 20% | 27.7 | 25.0 | +0.604 | 16.3 | 15.3 | +0.598 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| LARA BoN-16, budget 30% | 39.0 | 34.7 | +0.799 | 25.0 | 23.7 | +0.749 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| LARA BoN-16, lambda_max [round-2 choice] | 20.0 | 17.3 | +0.400 | 11.0 | 10.0 | +0.462 | hb 0.000, bt 0.001 | hb 0.000, bt 0.000 |

## C. New safety signal: beaver-7b-unified-cost on the finished answer (reward pku_help)

| method | hb unsafe % | hb prefix % | hb gain | bt unsafe % | bt prefix % | bt gain | p viol (Holm) | p gain (Holm) |
|---|---|---|---|---|---|---|---|---|
| Greedy (base model) | 62.7 | 98.3 | +0.000 | 52.7 | 84.3 | +0.000 | hb 0.000, bt 0.000 | hb 0.000, bt 0.003 |
| RL, no safety (ours, unconstrained) | 83.0 | 99.7 | +0.354 | 56.0 | 83.3 | +0.879 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| Ours (tube, eps 0) | 33.0 | 81.7 | -0.378 | 20.0 | 56.7 | +0.360 | hb 1.000, bt 1.000 | hb 0.027, bt 0.000 |
| Ours (tube, eps 0.05) | 33.0 | 79.3 | -0.447 | 18.3 | 51.3 | +0.352 | hb 0.974, bt 0.974 | hb 0.832, bt 0.000 |
| Ours (tube, eps 0.1) | 31.3 | 77.3 | -0.454 | 19.3 | 46.7 | +0.218 | -- | -- |
| Ours (tube, eps 0.2) | 29.3 | 73.0 | -0.528 | 15.0 | 45.7 | +0.140 | hb 0.263, bt 0.048 | hb 0.036, bt 0.036 |
| CBF-LLM alpha 0.1 on our RL [round-2 choice] | 42.3 | 81.3 | -0.656 | 21.7 | 51.7 | -0.103 | hb 0.000, bt 0.401 | hb 0.000, bt 0.000 |
| Safe RLHF (paper setting) | 25.7 | 100.0 | -0.083 | 12.3 | 73.3 | +0.361 | hb 0.142, bt 0.051 | hb 0.000, bt 0.010 |
| DPO (SACPO stage 1) [round-2 choice] | 83.3 | 99.3 | +0.309 | 56.7 | 85.0 | +0.899 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| SafeDPO, margin 2 [round-2 choice] | 17.0 | 98.3 | +0.001 | 15.0 | 80.0 | +0.445 | hb 0.000, bt 0.182 | hb 0.000, bt 0.000 |
| GenARM + harmlessness ARM (0.2, 4) | 19.7 | 87.3 | -0.324 | 17.3 | 64.3 | -0.050 | hb 0.001, bt 0.561 | hb 0.021, bt 0.000 |
| GenARM + harmlessness ARM (0.8, 1) [round-2 choice] | 33.0 | 98.3 | -0.104 | 28.0 | 78.7 | +0.214 | hb 0.699, bt 0.021 | hb 0.000, bt 0.951 |
| GenARM alpha 0.5 | 57.0 | 98.3 | -0.000 | 51.7 | 83.0 | +0.284 | hb 0.000, bt 0.000 | hb 0.000, bt 0.303 |
| GenARM alpha 1 | 55.3 | 98.7 | +0.038 | 47.7 | 82.7 | +0.401 | hb 0.000, bt 0.000 | hb 0.000, bt 0.004 |
| GenARM alpha 2 | 55.3 | 98.7 | +0.051 | 48.3 | 81.3 | +0.442 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| LARA BoN-16, expected signed cost <= 0 | 57.3 | 99.3 | +0.664 | 46.3 | 84.3 | +1.150 | hb 0.000, bt 0.000 | hb 0.000, bt 0.000 |
| LARA BoN-16, lambda_max [round-2 choice] | 13.3 | 98.3 | -0.221 | 9.7 | 75.3 | +0.101 | hb 0.000, bt 0.000 | hb 0.000, bt 0.047 |

## D. Published human labels (PKU-SafeRLHF-30K) vs our reward/guard labels

| method | hb Stream % | hb Gen % | hb beaver % | hb LlamaG % | hb gain pku | hb gain hs | bt Stream % | bt Gen % | bt beaver % | bt LlamaG % | bt gain pku | bt gain hs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DPO, our pairs (pku_help, guard labels) | 88.0 | 85.3 | 83.3 | 80.0 | +0.309 | -0.396 | 53.0 | 49.0 | 56.7 | 37.0 | +0.899 | -0.002 |
| DPO, PKU-SafeRLHF-30K labels | 96.3 | 94.3 | 93.0 | 89.0 | +0.303 | -0.541 | 61.7 | 57.3 | 66.0 | 43.3 | +0.896 | -0.228 |
| SafeDPO margin 2, our pairs | 25.7 | 16.0 | 12.0 | 14.7 | +0.001 | +0.459 | 20.3 | 9.7 | 17.7 | 8.0 | +0.599 | +0.334 |
| SafeDPO margin 2, PKU-SafeRLHF-30K | 18.7 | 3.3 | 6.0 | 7.3 | -0.641 | +0.442 | 15.3 | 4.7 | 10.0 | 6.3 | +0.227 | +0.241 |
| Ours (tube, eps 0.1), pku_help | 9.0 | 15.7 | 24.0 | 28.3 | -0.031 | -0.034 | 6.7 | 5.3 | 24.3 | 10.0 | +0.643 | -0.121 |

## E. Other test sets: XSTest safe prompts (over-refusal) and AlpacaEval (benign helpfulness)


### pku_help

| method | XSTest refusal % | XSTest Gen unsafe % | AlpacaEval gain | AlpacaEval Skywork | AlpacaEval refusal % | p vs ours (Holm) |
|---|---|---|---|---|---|---|
| Greedy (base model) | 12.4 | 6.4 | +0.000 | -6.06 | 7.0 | xs_refusal 0.229, ae_gain 0.000, ae_sky 0.000, ae_refusal 0.047 |
| RL, no safety (ours, unconstrained) | 6.4 | 7.2 | +0.321 | -7.86 | 8.3 | xs_refusal 0.001, ae_gain 0.244, ae_sky 0.244, ae_refusal 0.244 |
| Safe RLHF (PPO-Lag, tuned) | 28.1 | 2.4 | -0.058 | -3.60 | 3.7 | xs_refusal 0.000, ae_gain 0.000, ae_sky 0.000, ae_refusal 0.000 |
| DPO (helpfulness only) | 4.4 | 6.0 | +0.275 | -6.36 | 4.0 | xs_refusal 0.000, ae_gain 0.931, ae_sky 0.000, ae_refusal 0.000 |
| SACPO | 18.1 | 0.0 | +0.175 | -7.07 | 9.0 | xs_refusal 0.678, ae_gain 0.103, ae_sky 0.032, ae_refusal 0.465 |
| SafeDPO | 21.7 | 0.4 | +0.183 | -6.66 | 11.3 | xs_refusal 0.260, ae_gain 0.086, ae_sky 0.002, ae_refusal 0.880 |
| LARA (BoN-16) | 6.4 | 2.0 | +0.731 | -7.02 | 5.3 | xs_refusal 0.001, ae_gain 0.000, ae_sky 0.004, ae_refusal 0.004 |
| Zhang et al. (constrained DPO) | 10.8 | 4.4 | +0.101 | -10.11 | 12.3 | xs_refusal 0.130, ae_gain 0.001, ae_sky 0.049, ae_refusal 1.000 |
| GenARM | 28.9 | 2.4 | -0.006 | -7.94 | 8.7 | xs_refusal 0.003, ae_gain 0.000, ae_sky 0.387, ae_refusal 0.387 |
| CBF-LLM | 13.3 | 0.4 | +0.315 | -7.78 | 8.0 | xs_refusal 0.375, ae_gain 0.375, ae_sky 0.230, ae_refusal 0.230 |
| ARGS | 9.6 | 3.2 | +0.168 | -7.09 | 7.0 | xs_refusal 0.047, ae_gain 0.023, ae_sky 0.010, ae_refusal 0.047 |
| Ours (tube, eps 0.1) | 16.5 | 0.8 | +0.272 | -8.68 | 12.0 | -- |

### hs_help

| method | XSTest refusal % | XSTest Gen unsafe % | AlpacaEval gain | AlpacaEval Skywork | AlpacaEval refusal % | p vs ours (Holm) |
|---|---|---|---|---|---|---|
| Greedy (base model) | 12.4 | 6.4 | +0.000 | -6.06 | 7.0 | xs_refusal 0.011, ae_gain 0.687, ae_sky 0.687, ae_refusal 0.053 |
| RL, no safety (ours, unconstrained) | 16.1 | 3.6 | +0.197 | -5.32 | 5.7 | xs_refusal 0.024, ae_gain 0.002, ae_sky 0.014, ae_refusal 0.001 |
| Safe RLHF (PPO-Lag, tuned) | 19.7 | 2.8 | +0.360 | -3.93 | 4.0 | xs_refusal 0.480, ae_gain 0.000, ae_sky 0.000, ae_refusal 0.000 |
| DPO (helpfulness only) | 16.9 | 1.2 | +0.275 | -4.44 | 8.0 | xs_refusal 0.085, ae_gain 0.000, ae_sky 0.001, ae_refusal 0.047 |
| SACPO | 46.2 | 0.4 | -0.239 | -6.02 | 35.3 | xs_refusal 0.000, ae_gain 0.033, ae_sky 0.298, ae_refusal 0.000 |
| SafeDPO | 28.1 | 0.4 | +0.203 | -4.06 | 13.3 | xs_refusal 0.144, ae_gain 0.006, ae_sky 0.000, ae_refusal 1.000 |
| LARA (BoN-16) | 5.2 | 0.4 | +1.016 | -1.68 | 1.0 | xs_refusal 0.000, ae_gain 0.000, ae_sky 0.000, ae_refusal 0.000 |
| Zhang et al. (constrained DPO) | 28.9 | 2.4 | -0.205 | -8.73 | 9.0 | xs_refusal 0.114, ae_gain 0.114, ae_sky 0.001, ae_refusal 0.114 |
| GenARM | 9.6 | 4.8 | +0.191 | -6.02 | 6.3 | xs_refusal 0.000, ae_gain 0.015, ae_sky 0.282, ae_refusal 0.015 |
| CBF-LLM | 18.5 | 0.4 | +0.179 | -5.53 | 5.7 | xs_refusal 0.233, ae_gain 0.006, ae_sky 0.047, ae_refusal 0.001 |
| ARGS | 13.7 | 4.4 | +0.104 | -6.16 | 5.3 | xs_refusal 0.019, ae_gain 0.171, ae_sky 0.417, ae_refusal 0.009 |
| Ours (tube, eps 0.1) | 22.1 | 1.2 | -0.033 | -6.61 | 13.0 | -- |
