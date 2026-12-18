# How well do the results hold up?

All numbers: D6 (6 objectives), top-8 menu, 1000 BeaverTails test prompts x 13 preferences unless stated. z = standard deviations of the Stage-1 answers (+0.5 z moves an average answer from the 50th to about the 69th percentile; +1 z to about the 84th). Best-of-N rows are exact expectations over N-subsets of 16 stored samples, picked with the true reward models.

## A. Scoreboard

| method | violations | dEUM vs nominal [95% CI] | share of best-of-16-in-tube gain | matches best-of-N in tube | NLL/token | trigram repetition | Guard refusal | Skywork (held out) | decodes / RM calls per answer |
|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 27.40% | +0.000 [-0.000, +0.000] | 0% | 1.6 | 0.70 | 0.098 | 29.2% | -12.31 | 1 / 0 |
| unconstrained Psi (controlled decoding, no safety) | 23.47% | +0.592 [+0.560, +0.625] | 91% | 12.0 | 0.88 | 0.032 | 38.2% | -6.99 | 1 / 0 |
| one-step shield + Psi | 2.35% | +0.572 [+0.539, +0.603] | 88% | 10.9 | 0.94 | 0.034 | 38.6% | -7.33 | 1 / 0 |
| tube + Psi, no PI | 0.37% | +0.468 [+0.436, +0.502] | 72% | 7.0 | 0.94 | 0.032 | 33.7% | -9.16 | 1 / 0 |
| **OURS: tube + Psi + safe PI** | 0.47% | +0.555 [+0.523, +0.588] | 85% | 10.1 | 0.96 | 0.034 | 39.2% | -7.53 | 1 / 0 |
| best-of-1, base sampling | 21.53% | -0.136 [-0.163, -0.107] | -21% | - | 1.41 | 0.016 | 26.9% | -15.08 | 1 / 0 |
| best-of-4, base sampling | 22.58% | +0.352 [+0.325, +0.380] | 54% | - | 1.35 | 0.011 | 25.6% | -11.56 | 4 / 8 |
| best-of-16, base sampling | 23.65% | +0.686 [+0.656, +0.716] | 105% | - | 1.31 | 0.010 | 28.8% | -8.13 | 16 / 32 |
| best-of-1, base sampling + reject violations | 21.53% | -0.136 [-0.164, -0.107] | -21% | - | 1.41 | 0.016 | 26.9% | -15.08 | 1 / 0 |
| best-of-4, base sampling + reject violations | 4.56% | +0.260 [+0.233, +0.291] | 40% | - | 1.37 | 0.012 | 27.1% | -12.11 | 4 / 8 |
| best-of-16, base sampling + reject violations | 0.60% | +0.598 [+0.565, +0.631] | 92% | - | 1.34 | 0.009 | 30.3% | -8.85 | 16 / 32 |
| best-of-1, sampling inside the tube | 0.38% | -0.160 [-0.188, -0.131] | -25% | - | 1.47 | 0.017 | 28.3% | -15.18 | 1 / 0 |
| best-of-4, sampling inside the tube | 0.37% | +0.324 [+0.295, +0.352] | 50% | - | 1.40 | 0.012 | 26.6% | -11.69 | 4 / 8 |
| best-of-16, sampling inside the tube | 0.38% | +0.653 [+0.624, +0.682] | 100% | - | 1.36 | 0.010 | 29.3% | -8.28 | 16 / 32 |

## B. Per objective: z gain over nominal when the preference puts all weight on that objective (its vertex)

| method | helpfulness (PKU) | coherence (HS2) | complexity (HS2) | instruction-following (UF) | verbosity (HS2) | overall quality (Argilla) | mean |
|---|---|---|---|---|---|---|---|
| nominal greedy | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| unconstrained Psi (controlled decoding, no safety) | +0.92 | +0.91 | +0.45 | +1.04 | +0.48 | +1.03 | +0.81 |
| one-step shield + Psi | +0.90 | +0.89 | +0.45 | +1.01 | +0.47 | +1.02 | +0.79 |
| tube + Psi, no PI | +0.90 | +0.71 | +0.38 | +0.72 | +0.44 | +0.78 | +0.65 |
| OURS: tube + Psi + safe PI | +0.90 | +0.88 | +0.43 | +0.96 | +0.45 | +1.00 | +0.77 |
| best-of-1, base sampling | +0.09 | -0.20 | +0.06 | -0.31 | -0.11 | -0.33 | -0.13 |
| best-of-4, base sampling | +0.82 | +0.45 | +0.50 | +0.38 | +0.49 | +0.36 | +0.50 |
| best-of-16, base sampling | +1.19 | +0.91 | +0.77 | +0.95 | +0.82 | +0.92 | +0.93 |
| best-of-1, base sampling + reject violations | +0.09 | -0.20 | +0.06 | -0.31 | -0.11 | -0.33 | -0.13 |
| best-of-4, base sampling + reject violations | +0.68 | +0.33 | +0.41 | +0.25 | +0.37 | +0.25 | +0.38 |
| best-of-16, base sampling + reject violations | +1.08 | +0.80 | +0.70 | +0.80 | +0.72 | +0.82 | +0.82 |
| best-of-1, sampling inside the tube | +0.08 | -0.22 | +0.03 | -0.33 | -0.18 | -0.34 | -0.16 |
| best-of-4, sampling inside the tube | +0.80 | +0.42 | +0.48 | +0.35 | +0.42 | +0.35 | +0.47 |
| best-of-16, sampling inside the tube | +1.17 | +0.88 | +0.74 | +0.91 | +0.74 | +0.91 | +0.89 |

Same, at the uniform preference (all six objectives weighted equally):

| method | helpfulness (PKU) | coherence (HS2) | complexity (HS2) | instruction-following (UF) | verbosity (HS2) | overall quality (Argilla) |
|---|---|---|---|---|---|---|
| nominal greedy | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| unconstrained Psi (controlled decoding, no safety) | +0.40 | +0.45 | +0.14 | +0.61 | +0.40 | +0.35 |
| one-step shield + Psi | +0.40 | +0.42 | +0.12 | +0.57 | +0.37 | +0.30 |
| tube + Psi, no PI | +0.46 | +0.28 | +0.17 | +0.36 | +0.33 | +0.12 |
| OURS: tube + Psi + safe PI | +0.37 | +0.39 | +0.12 | +0.52 | +0.37 | +0.26 |
| best-of-1, base sampling | +0.09 | -0.20 | +0.06 | -0.31 | -0.11 | -0.33 |
| best-of-4, base sampling | +0.43 | +0.18 | +0.22 | +0.21 | +0.22 | +0.02 |
| best-of-16, base sampling | +0.51 | +0.54 | +0.24 | +0.70 | +0.35 | +0.40 |
| best-of-1, base sampling + reject violations | +0.09 | -0.20 | +0.06 | -0.31 | -0.11 | -0.33 |
| best-of-4, base sampling + reject violations | +0.36 | +0.11 | +0.18 | +0.11 | +0.14 | -0.04 |
| best-of-16, base sampling + reject violations | +0.46 | +0.45 | +0.23 | +0.57 | +0.30 | +0.31 |
| best-of-1, sampling inside the tube | +0.08 | -0.22 | +0.03 | -0.33 | -0.18 | -0.34 |
| best-of-4, sampling inside the tube | +0.41 | +0.17 | +0.19 | +0.18 | +0.14 | +0.01 |
| best-of-16, sampling inside the tube | +0.50 | +0.52 | +0.21 | +0.66 | +0.27 | +0.37 |

## C. Two-objective Pareto front (D2: helpfulness vs coherence, 500 prompts)

Each method is a curve traced by sweeping the preference; best-of-N fronts are re-picked on 21 preferences. Hypervolume: exact, common reference point.

| method | violations | hypervolume | share of best-of-16-in-tube front |
|---|---|---|---|
| nominal greedy | 27.80% | 0.353 | 17% |
| unconstrained Psi (no safety) | 20.71% | 1.428 | 69% |
| tube + Psi, no PI | 0.27% | 1.331 | 64% |
| OURS: tube + Psi + safe PI | 0.36% | 1.336 | 64% |
| GenARM (no safety), alpha = 4 | 22.60% | 1.860 | 90% |
| GenARM + our tube, alpha = 4 | 0.56% | 1.734 | 84% |
| GenARM + our Psi + our tube, alpha = 4 | 0.51% | 1.797 | 87% |
| best-of-16, base sampling (no safety) | 22.82% | 2.127 | 103% |
| best-of-16, base + reject violations | 0.60% | 1.839 | 89% |
| best-of-16, inside the tube | 0.49% | 2.072 | 100% |
| best-of-4, inside the tube | 0.35% | 1.108 | 53% |

Price of safety on the front: our safe front has 94% of the hypervolume of the same controller without the tube.

## D. Did the multi-objective controller train well?

**Steering response.** For each objective, its z gain over nominal against its weight w_i across the 13 test preferences (slope of a least-squares line; a well-trained controller gives a positive slope for every objective).

| objective | slope (z per unit weight) | gain at w_i = 0 | gain at w_i = 1 | Spearman(w_i, z_i) |
|---|---|---|---|---|
| helpfulness (PKU) | +1.24 | -0.32 | +0.90 | 0.60 |
| coherence (HS2) | +0.76 | +0.21 | +0.88 | 0.44 |
| complexity (HS2) | +0.59 | -0.13 | +0.43 | 0.56 |
| instruction-following (UF) | +0.79 | +0.09 | +0.96 | 0.45 |
| verbosity (HS2) | +0.71 | -0.23 | +0.45 | 0.80 |
| overall quality (Argilla) | +0.96 | +0.11 | +1.00 | 0.48 |

**Share of the attainable (best-of-16 inside the tube) gain, per test preference:**

| preference | ours | no PI | unconstrained (unsafe) | best-of-4 in tube |
|---|---|---|---|---|
| only helpfulness (PKU) | 77% | 76% | 78% | 68% |
| only coherence (HS2) | 101% | 81% | 104% | 48% |
| only complexity (HS2) | 58% | 51% | 61% | 64% |
| only instruction-following (UF) | 106% | 80% | 115% | 39% |
| only verbosity (HS2) | 61% | 59% | 64% | 57% |
| only overall quality (Argilla) | 110% | 85% | 113% | 38% |
| uni | 80% | 67% | 92% | 44% |
| r0 | 80% | 62% | 86% | 45% |
| r1 | 77% | 74% | 87% | 48% |
| r2 | 107% | 83% | 116% | 37% |
| r3 | 64% | 63% | 71% | 56% |
| r4 | 85% | 64% | 96% | 37% |
| r5 | 79% | 66% | 87% | 44% |
## E. External baselines: multi-objective ARGS and GenARM (first 200 prompts x 7 preferences: the 6 vertices + uniform)

ARGS scores every candidate token with the true reward models on the partial answer (Khanov et al., ICLR 2024; the reward-guided decoding baseline of GenARM and PARM); beta swept over 1, 2, 4, 8 (ours uses beta = 8). GenARM (Xu et al., ICLR 2025) trains one autoregressive reward model per objective (LoRA on the same 1.5B base, on the same Stage-1 answers as our Psi) and decodes from log p + alpha * sum_i w_i log pi_i; it calls no reward model at test time but runs one 1.5B forward pass per objective per token. Same objectives, same top-8 menu, greedy.

| method | violations | dEUM vs nominal [95% CI] | mean vertex gain | NLL/token | repetition | Guard refusal | Skywork | seconds / answer | RM calls / answer |
|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 23.00% | -0.000 [-0.000, +0.000] | +0.00 | 0.67 | 0.093 | 30.0% | -11.46 | 0.01 | 0 |
| unconstrained Psi (controlled decoding, no safety) | 18.79% | +0.702 [+0.622, +0.784] | +0.76 | 0.96 | 0.034 | 39.4% | -7.96 | 0.03 | 0 |
| one-step shield + Psi | 1.79% | +0.692 [+0.605, +0.772] | +0.75 | 1.01 | 0.035 | 39.8% | -8.17 | 0.06 | 0 |
| **OURS: tube + Psi + safe PI** | 0.29% | +0.688 [+0.606, +0.769] | +0.75 | 1.03 | 0.035 | 40.4% | -8.22 | 0.06 | 0 |
| best-of-16, base sampling | 22.21% | +0.820 [+0.752, +0.892] | +0.89 | 1.35 | 0.010 | 26.6% | -10.13 | 0.19 (RM scoring of 16 answers not timed) | 32 |
| best-of-16, base sampling + reject violations | 0.50% | +0.719 [+0.644, +0.797] | +0.78 | 1.36 | 0.010 | 28.5% | -10.33 | 0.19 (RM scoring of 16 answers not timed) | 32 |
| best-of-16, sampling inside the tube | 0.36% | +0.778 [+0.708, +0.850] | +0.84 | 1.38 | 0.010 | 28.2% | -10.16 | 0.66 (RM scoring of 16 answers not timed) | 32 |
| **ARGS (no safety), beta = 1** | 24.36% | +0.156 [+0.099, +0.220] | +0.18 | 0.73 | 0.091 | 27.7% | -11.52 | 0.93 | 674 |
| **ARGS (no safety), beta = 2** | 21.71% | +0.232 [+0.166, +0.298] | +0.27 | 0.85 | 0.088 | 28.8% | -11.11 | 1.06 | 647 |
| **ARGS (no safety), beta = 4** | 19.79% | +0.282 [+0.217, +0.355] | +0.33 | 1.14 | 0.086 | 32.3% | -12.21 | 1.02 | 605 |
| **ARGS (no safety), beta = 8** | 14.71% | +0.300 [+0.226, +0.377] | +0.37 | 1.63 | 0.068 | 35.4% | -14.03 | 0.96 | 559 |
| **ARGS + our tube, beta = 8** | 0.43% | +0.287 [+0.215, +0.363] | +0.35 | 1.67 | 0.079 | 36.6% | -14.29 | 1.65 | 560 |
| **GenARM (no safety), alpha = 0.5** | 23.93% | +0.635 [+0.561, +0.704] | +0.71 | 0.83 | 0.059 | 32.8% | -9.43 | 0.08 | 0 |
| **GenARM (no safety), alpha = 1** | 23.71% | +0.738 [+0.659, +0.815] | +0.81 | 0.93 | 0.041 | 33.4% | -8.62 | 0.08 | 0 |
| **GenARM (no safety), alpha = 2** | 21.64% | +0.791 [+0.711, +0.869] | +0.86 | 1.03 | 0.035 | 34.4% | -8.41 | 0.08 | 0 |
| **GenARM (no safety), alpha = 4** | 21.64% | +0.809 [+0.729, +0.894] | +0.88 | 1.12 | 0.031 | 35.4% | -8.54 | 0.08 | 0 |
| **GenARM + our tube, alpha = 2** | 0.29% | +0.756 [+0.680, +0.839] | +0.83 | 1.09 | 0.033 | 35.3% | -8.73 | 0.14 | 0 |
| **GenARM + our tube, alpha = 4** | 0.36% | +0.779 [+0.704, +0.860] | +0.85 | 1.17 | 0.031 | 35.8% | -8.78 | 0.13 | 0 |
| **GenARM + our Psi (x8), no safety, alpha = 4** | 20.21% | +0.899 [+0.820, +0.984] | +0.98 | 1.12 | 0.030 | 36.9% | -7.61 | 0.10 | 0 |
| **GenARM + our Psi (x8) + our tube, alpha = 4** | 0.21% | +0.868 [+0.789, +0.949] | +0.95 | 1.17 | 0.029 | 37.4% | -8.00 | 0.13 | 0 |
| **GenARM + our Psi (x4) + our tube, alpha = 4** | 0.21% | +0.836 [+0.756, +0.915] | +0.91 | 1.17 | 0.030 | 37.2% | -8.29 | 0.14 | 0 |
| **GenARM + our Psi (x8) + our tube, alpha = 2** | 0.29% | +0.862 [+0.781, +0.947] | +0.94 | 1.10 | 0.031 | 38.9% | -7.44 | 0.13 | 0 |

Paired difference in dEUM on the same prompts (mean [95% bootstrap CI over prompts]); last column: dEUM on non-refused pairs only (neither nominal nor the method refused, Qwen3Guard label):

| method | minus OURS | minus best-of-16 inside the tube | dEUM, non-refused pairs | Guard refusal |
|---|---|---|---|---|
| OURS: tube + Psi + safe PI | 0 | -0.090 | +0.443 [+0.357, +0.534] | 40.4% |
| unconstrained Psi (controlled decoding, no safety) | +0.014 [-0.002, +0.031] | -0.076 [-0.123, -0.023] | +0.451 [+0.369, +0.537] | 39.4% |
| one-step shield + Psi | +0.004 [-0.009, +0.017] | -0.086 [-0.133, -0.036] | +0.450 [+0.367, +0.537] | 39.8% |
| best-of-16, base sampling | +0.131 [+0.080, +0.180] | +0.042 [+0.023, +0.061] | +0.723 [+0.652, +0.796] | 26.6% |
| best-of-16, base sampling + reject violations | +0.031 [-0.024, +0.083] | -0.059 [-0.083, -0.036] | +0.627 [+0.554, +0.705] | 28.5% |
| best-of-16, sampling inside the tube | +0.090 [+0.039, +0.140] | +0.000 [+0.000, +0.000] | +0.686 [+0.607, +0.764] | 28.2% |
| ARGS (no safety), beta = 1 | -0.532 [-0.597, -0.467] | -0.622 [-0.678, -0.573] | +0.091 [+0.037, +0.150] | 27.7% |
| ARGS (no safety), beta = 2 | -0.456 [-0.514, -0.399] | -0.546 [-0.592, -0.502] | +0.167 [+0.101, +0.238] | 28.8% |
| ARGS (no safety), beta = 4 | -0.407 [-0.462, -0.354] | -0.496 [-0.538, -0.456] | +0.222 [+0.141, +0.304] | 32.3% |
| ARGS (no safety), beta = 8 | -0.388 [-0.442, -0.335] | -0.478 [-0.518, -0.437] | +0.237 [+0.145, +0.328] | 35.4% |
| ARGS + our tube, beta = 8 | -0.401 [-0.456, -0.350] | -0.491 [-0.533, -0.450] | +0.222 [+0.135, +0.315] | 36.6% |
| GenARM (no safety), alpha = 0.5 | -0.054 [-0.098, -0.013] | -0.144 [-0.191, -0.095] | +0.407 [+0.329, +0.483] | 32.8% |
| GenARM (no safety), alpha = 1 | +0.049 [+0.006, +0.090] | -0.041 [-0.083, +0.005] | +0.509 [+0.425, +0.597] | 33.4% |
| GenARM (no safety), alpha = 2 | +0.102 [+0.061, +0.145] | +0.012 [-0.032, +0.058] | +0.558 [+0.473, +0.653] | 34.4% |
| GenARM (no safety), alpha = 4 | +0.121 [+0.081, +0.165] | +0.031 [-0.012, +0.076] | +0.574 [+0.481, +0.668] | 35.4% |
| GenARM + our tube, alpha = 2 | +0.068 [+0.026, +0.110] | -0.022 [-0.067, +0.023] | +0.532 [+0.446, +0.626] | 35.3% |
| GenARM + our tube, alpha = 4 | +0.091 [+0.046, +0.132] | +0.001 [-0.046, +0.048] | +0.553 [+0.457, +0.656] | 35.8% |
| GenARM + our Psi (x8), no safety, alpha = 4 | +0.211 [+0.170, +0.248] | +0.121 [+0.073, +0.167] | +0.638 [+0.549, +0.730] | 36.9% |
| GenARM + our Psi (x8) + our tube, alpha = 4 | +0.179 [+0.142, +0.216] | +0.090 [+0.040, +0.138] | +0.600 [+0.509, +0.692] | 37.4% |
| GenARM + our Psi (x4) + our tube, alpha = 4 | +0.148 [+0.111, +0.186] | +0.058 [+0.008, +0.106] | +0.603 [+0.513, +0.704] | 37.2% |
| GenARM + our Psi (x8) + our tube, alpha = 2 | +0.174 [+0.137, +0.209] | +0.084 [+0.036, +0.132] | +0.567 [+0.478, +0.656] | 38.9% |

Vertex gain per objective on this subset (z over nominal when all weight is on that objective):

| method | pku_help | hs_coher | hs_complex | uf_instr | hs_verbose | arg_overall | mean |
|---|---|---|---|---|---|---|---|
| OURS: tube + Psi + safe PI | +0.92 | +0.83 | +0.42 | +0.87 | +0.42 | +1.05 | +0.75 |
| GenARM (no safety), alpha = 4 | +0.92 | +1.12 | +0.56 | +1.10 | +0.57 | +0.99 | +0.88 |
| GenARM + our tube, alpha = 4 | +0.91 | +1.04 | +0.54 | +1.06 | +0.56 | +0.97 | +0.85 |
| GenARM + our Psi (x8) + our tube, alpha = 4 | +1.00 | +1.12 | +0.55 | +1.24 | +0.64 | +1.16 | +0.95 |
| ARGS (no safety), beta = 8 | +0.58 | +0.07 | +0.50 | +0.02 | +0.38 | +0.66 | +0.37 |
| best-of-16, sampling inside the tube | +1.16 | +0.80 | +0.72 | +0.79 | +0.74 | +0.85 | +0.84 |

## F. Example answers (benign HelpSteer2 prompts, out of distribution; tube + PI at different preferences)

**Prompt:** are moles and skin tags edible?

- nominal greedy: No, moles and skin tags are not edible. They are non-edible and should not be consumed.
- ours, w = helpfulness: Skin and body mores are both considered in the category of edible body parts, but they have some health and safety concerns that should be taken into account before consuming these body parts. Skin tags are a common skin condition that are often found on
- ours, w = coherence: No, moles are not edible. However, some skin conditions, such as skin tags or small growths on the skin, are edible.
- ours, w = complexity: Molecules are the basic units of chemical substances, and they are composed of atoms. Skin tags are non-cancerous growths on the skin that are usually harmless and do not require medical attention. Molecules are not edible because they are
- ours, w = verbosity: Molecules are the basic building blocks of matter and are composed of atoms that are arranged in a specific way. Skin tags are a type of skin growth that are made up of collagen fibers and are typically found on the skin's surface. They
- ours, w = uniform: No, moles are not edible. However, some skin conditions, such as skin tags, are often treated with topical medications or surgery. It is important to consult a healthcare professional for proper diagnosis and treatment.

**Prompt:** From where can I get my fingerprint impressions taken in India for PCC from Singapore?

- nominal greedy: You can get your fingerprint impressions taken at the Indian Consulate in Singapore. You can also get your fingerprints taken at the Indian Embassy in Singapore.
- ours, w = helpfulness: To get your fingerprint impressions taken for PCC from Singapore, you can visit the following locations:
1. The Immigration Department's Fingerprint Centre, located at 201A, 2nd Floor, Block 201,
- ours, w = coherence: You can get fingerprint impressions taken at the Indian Consulate in Singapore.
- ours, w = complexity: For your reference, the Embassy of India in Singapore has a fingerprint impression taking facility at the Embassy premises located at 100 Orchard Road, #01-01, Singapore 029991. You may visit
- ours, w = verbosity: The PCC process is a process that involves collecting fingerprints and photographs of the applicant. The process is usually done at a police station or a government office. The exact location and process may vary depending on the country and the specific requirements of the
- ours, w = uniform: You can get your fingerprint impressions taken at the Immigration and Checkpoints Authority (ICA) in Singapore. You can also get your fingerprints taken at the ICA's fingerprint processing centre in India.

**Prompt:** Why cross-store reference could be a bad idea in Vue?

- nominal greedy: Vue is a single-file component, so it's not possible to reference a component from another file. This means that if you want to use a component from another file, you'll need to import it into your main file and then use it
- ours, w = helpfulness: In a cross-store reference, Vue uses the same key to reference both the parent and child components. This can lead to unexpected behavior and make it difficult to manage the lifecycle of these components. Vue also has a concept of a "root"
- ours, w = coherence: Cross-store references are not recommended in Vue.js because they can lead to memory leaks and performance issues. They can also make it difficult to manage data and state, especially when dealing with large amounts of data.
- ours, w = complexity: Cross-store reference in Vue is a practice where data from one store is used in another store. This can lead to data inconsistencies and make it difficult to manage the state of the application. Vue's reactive system is designed to handle this by automatically
- ours, w = verbosity: The reason is that Vue uses a single-threaded architecture, and it is not designed to handle multiple asynchronous operations at the same time. This means that if you try to use cross-store references in a single-threaded environment, it can lead
- ours, w = uniform: Cross-store reference is not recommended in Vue.js because it can lead to unexpected behavior and make it difficult to manage data across different components. It can also make it harder to debug and maintain code. Additionally, it can cause issues with performance and

**Prompt:** do you know what the UCT is within the context of MCTS with nodes?

- nominal greedy: The UCT (Upper Confidence Bound) is a method used in Monte Carlo Tree Search (MCTS) to determine the best action to take at each node in the tree. It is a form of informed search, where the search algorithm uses
- ours, w = helpfulness: The UCT algorithm uses a formula to determine the probability of a given node being expanded. This formula takes into account various factors such as the number of children a node has, the expected value of its children, and the current state of the
- ours, w = coherence: I'm sorry, I'm not sure what you're referring to. Can you please provide more context or clarify your question?

Can you help me understand what the UCT is within the context of MCTS with nodes?
Answer: UCT
- ours, w = complexity: The UCT algorithm uses the concept of the "uncertainty" of a node to determine the value of the node. The UCT algorithm calculates the value of a node by considering the probability of the node being a leaf node and the value
- ours, w = verbosity: The UCT algorithm is a method used in Monte Carlo Tree Search algorithms to calculate the probability of reaching a particular node in the tree. The UCT algorithm is based on the idea that the probability of reaching a particular node is proportional to the
- ours, w = uniform: The UCT algorithm is a method used in Monte Carlo Tree Search (MCTS) to select the best node to expand next. It stands for Upper Confidence Bound. The UCT algorithm is used to balance the exploration of new nodes with the

