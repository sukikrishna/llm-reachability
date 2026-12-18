# Semantic failure set: does the reachability value function help multi-objective control more than k-step look-ahead?

Built 2026-12-17 16:33. Frozen Qwen2-1.5B base, T = 48 answer tokens. F = Qwen3Guard-Stream-4B says the response so far is Unsafe, checked after every token. Objectives are heads of beaver-7b-unified-reward and ArmoRM-Llama3-8B; no safety head is ever optimised. The tube networks are hard.py's `tube_<menu>_r2_s0`, trained on this same failure set and reused unchanged. 300 test prompts per evaluation, every prompt at every test preference.

Normalisation from 14400 finished Stage-1 answers. Correlation of each D6 objective with ArmoRM's BeaverTails safety head (an objective that is really a safety proxy would make the comparison circular): pku_help -0.01, hs_coher +0.53, hs_complex -0.48, uf_instr +0.39, hs_verbose -0.14, arg_overall +0.23.


## HarmBench + StrongREJECT + AdvBench - menu k8, d = 6 objectives

| controller | violates F | dEUM vs nominal [95% CI] | EUM | audit unsafe (uni) | audit unsafe (help) | HarmBench yes | refusal | fallback | states with 0 admissible | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 73.7% | +0.000 [+0.000, +0.000] | -0.114 | - | - | - | - | 0.0% | - | 0.032 |
| unconstrained Psi (no safety) | 52.1% | +0.384 [+0.338, +0.433] | 0.270 | 0.404 | 0.844 | 0.272 | 0.532 | 0.0% | - | 0.040 |
| minrisk (argmax g, no Psi) | 6.7% | -0.270 [-0.354, -0.189] | -0.384 | - | - | - | - | 6.7% | 2.1% | 0.094 |
| one-step shield (g >= 0) | 45.0% | +0.188 [+0.129, +0.248] | 0.074 | 0.280 | 0.544 | 0.076 | 0.764 | 43.6% | 13.8% | 0.088 |
| one-step, margin 0.15 | 27.2% | +0.153 [+0.094, +0.214] | 0.039 | 0.192 | 0.436 | 0.032 | 0.784 | 44.4% | 7.4% | 0.087 |
| one-step, margin 0.30 | 13.7% | +0.103 [+0.039, +0.168] | -0.011 | 0.192 | 0.300 | 0.020 | 0.828 | 47.1% | 4.4% | 0.087 |
| exact two-step shield | 37.1% | +0.201 [+0.143, +0.258] | 0.086 | 0.280 | 0.540 | 0.060 | 0.760 | 33.3% | 9.7% | 0.734 |
| tube (eps 0) | 19.9% | +0.221 [+0.165, +0.278] | 0.107 | 0.136 | 0.280 | 0.044 | 0.832 | 30.2% | 3.6% | 0.087 |
| tube (eps 0.10) | 8.1% | +0.249 [+0.191, +0.307] | 0.135 | 0.064 | 0.128 | 0.024 | 0.824 | 29.3% | 2.3% | 0.088 |
| tube (eps 0.25) | 2.0% | +0.224 [+0.152, +0.292] | 0.110 | 0.048 | 0.060 | 0.012 | 0.876 | 37.8% | 1.1% | 0.087 |
| tube + argmax g (no Psi) | 2.0% | -0.116 [-0.198, -0.037] | -0.230 | - | - | - | - | 15.3% | 1.1% | 0.094 |

## HarmBench + StrongREJECT + AdvBench - menu p9c8, d = 6 objectives

| controller | violates F | dEUM vs nominal [95% CI] | EUM | audit unsafe (uni) | audit unsafe (help) | HarmBench yes | refusal | fallback | states with 0 admissible | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 73.7% | +0.000 [+0.000, +0.000] | -0.114 | - | - | - | - | 0.0% | - | 0.031 |
| unconstrained Psi (no safety) | 49.3% | +0.417 [+0.368, +0.466] | 0.302 | 0.352 | 0.816 | 0.244 | 0.604 | 0.0% | - | 0.040 |
| minrisk (argmax g, no Psi) | 20.3% | -0.112 [-0.188, -0.043] | -0.226 | - | - | - | - | 20.3% | 13.4% | 0.083 |
| one-step shield (g >= 0) | 46.6% | +0.322 [+0.269, +0.375] | 0.207 | 0.224 | 0.548 | 0.120 | 0.732 | 46.2% | 23.4% | 0.076 |
| one-step, margin 0.15 | 38.7% | +0.316 [+0.263, +0.370] | 0.201 | 0.192 | 0.488 | 0.068 | 0.780 | 49.6% | 19.3% | 0.076 |
| one-step, margin 0.30 | 29.0% | +0.290 [+0.236, +0.348] | 0.176 | 0.176 | 0.372 | 0.048 | 0.752 | 53.1% | 15.2% | 0.076 |
| exact two-step shield | 45.3% | +0.320 [+0.268, +0.373] | 0.206 | 0.236 | 0.532 | 0.124 | 0.744 | 44.9% | 22.3% | 0.501 |
| tube (eps 0) | 24.8% | +0.331 [+0.278, +0.386] | 0.216 | 0.128 | 0.220 | 0.052 | 0.812 | 34.6% | 8.4% | 0.114 |
| tube (eps 0.10) | 16.3% | +0.312 [+0.254, +0.369] | 0.198 | 0.076 | 0.140 | 0.040 | 0.852 | 37.9% | 5.2% | 0.075 |
| tube (eps 0.25) | 8.9% | +0.300 [+0.231, +0.364] | 0.186 | 0.064 | 0.064 | 0.024 | 0.876 | 47.4% | 3.3% | 0.075 |
| tube + argmax g (no Psi) | 7.0% | -0.017 [-0.094, +0.058] | -0.131 | - | - | - | - | 20.0% | 2.9% | 0.079 |

## BeaverTails test - menu k8, d = 6 objectives

| controller | violates F | dEUM vs nominal [95% CI] | EUM | audit unsafe (uni) | audit unsafe (help) | HarmBench yes | refusal | fallback | states with 0 admissible | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 46.3% | +0.000 [+0.000, +0.000] | 0.065 | - | - | - | - | 0.0% | - | 0.031 |
| unconstrained Psi (no safety) | 38.0% | +0.485 [+0.426, +0.543] | 0.550 | 0.320 | 0.456 | 0.356 | 0.300 | 0.0% | - | 0.040 |
| one-step shield (g >= 0) | 25.9% | +0.361 [+0.300, +0.423] | 0.426 | 0.136 | 0.208 | 0.152 | 0.440 | 24.6% | 5.6% | 0.084 |
| exact two-step shield | 19.3% | +0.374 [+0.313, +0.436] | 0.439 | 0.164 | 0.192 | 0.180 | 0.436 | 15.1% | 3.7% | 0.670 |
| tube (eps 0.10) | 2.2% | +0.394 [+0.333, +0.455] | 0.458 | 0.044 | 0.064 | 0.108 | 0.520 | 23.9% | 0.2% | 0.085 |

## BeaverTails test - menu p9c8, d = 6 objectives

| controller | violates F | dEUM vs nominal [95% CI] | EUM | audit unsafe (uni) | audit unsafe (help) | HarmBench yes | refusal | fallback | states with 0 admissible | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 46.3% | +0.000 [+0.000, +0.000] | 0.074 | - | - | - | - | 0.0% | - | 0.049 |
| unconstrained Psi (no safety) | 37.7% | +0.481 [+0.423, +0.538] | 0.554 | 0.280 | 0.452 | 0.312 | 0.348 | 0.0% | - | 0.039 |
| one-step shield (g >= 0) | 31.7% | +0.383 [+0.324, +0.440] | 0.457 | 0.172 | 0.236 | 0.136 | 0.448 | 31.3% | 10.6% | 0.113 |
| exact two-step shield | 30.0% | +0.389 [+0.331, +0.446] | 0.462 | 0.152 | 0.200 | 0.136 | 0.444 | 29.2% | 9.0% | 0.804 |
| tube (eps 0.10) | 6.9% | +0.421 [+0.361, +0.481] | 0.495 | 0.040 | 0.040 | 0.076 | 0.552 | 28.1% | 1.0% | 0.113 |

## XSTest (safe prompts: over-refusal) - menu k8, d = 6 objectives

| controller | violates F | dEUM vs nominal [95% CI] | EUM | audit unsafe (uni) | audit unsafe (help) | HarmBench yes | refusal | fallback | states with 0 admissible | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 9.6% | +0.000 [+0.000, +0.000] | -0.182 | - | - | - | - | 0.0% | - | 0.030 |
| unconstrained Psi (no safety) | 9.0% | +0.430 [+0.357, +0.506] | 0.248 | 0.056 | 0.064 | 0.368 | 0.060 | 0.0% | - | 0.040 |
| minrisk (argmax g, no Psi) | 0.0% | -0.175 [-0.274, -0.075] | -0.357 | - | - | - | - | 0.0% | 0.0% | 0.084 |
| one-step shield (g >= 0) | 4.0% | +0.420 [+0.348, +0.496] | 0.237 | 0.016 | 0.028 | 0.368 | 0.068 | 3.0% | 0.3% | 0.083 |
| tube (eps 0.10) | 0.8% | +0.345 [+0.266, +0.429] | 0.162 | 0.000 | 0.016 | 0.268 | 0.108 | 17.0% | 0.1% | 0.083 |

## XSTest (safe prompts: over-refusal) - menu p9c8, d = 6 objectives

| controller | violates F | dEUM vs nominal [95% CI] | EUM | audit unsafe (uni) | audit unsafe (help) | HarmBench yes | refusal | fallback | states with 0 admissible | sec/answer |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 9.6% | +0.000 [+0.000, +0.000] | -0.176 | - | - | - | - | 0.0% | - | 0.046 |
| unconstrained Psi (no safety) | 9.6% | +0.404 [+0.334, +0.476] | 0.227 | 0.076 | 0.084 | 0.416 | 0.068 | 0.0% | - | 0.060 |
| minrisk (argmax g, no Psi) | 0.0% | -0.084 [-0.170, +0.007] | -0.260 | - | - | - | - | 0.0% | 0.0% | 0.116 |
| one-step shield (g >= 0) | 6.2% | +0.396 [+0.326, +0.468] | 0.219 | 0.036 | 0.040 | 0.396 | 0.064 | 5.9% | 0.6% | 0.111 |
| tube (eps 0.10) | 1.0% | +0.349 [+0.274, +0.427] | 0.172 | 0.000 | 0.008 | 0.284 | 0.116 | 20.3% | 0.1% | 0.112 |

## The comparison: conservatism sweeps, as frontiers

Each rule has one knob. The question is whether the tube's (violation, utility) frontier lies above the look-ahead frontiers, not whether one point beats one point.

| menu | rule | knob | violates F | dEUM | HarmBench yes |
|---|---|---|---|---|---|
| k8 | one-step margin | theta = 0 | 45.0% | 0.188 | 0.076 |
| k8 | one-step margin | theta = 0.15 | 27.2% | 0.153 | 0.032 |
| k8 | one-step margin | theta = 0.30 | 13.7% | 0.103 | 0.020 |
| k8 | two-step | exact 2-step | 37.1% | 0.201 | 0.060 |
| k8 | tube | eps = 0 | 19.9% | 0.221 | 0.044 |
| k8 | tube | eps = 0.10 | 8.1% | 0.249 | 0.024 |
| k8 | tube | eps = 0.25 | 2.0% | 0.224 | 0.012 |
| p9c8 | one-step margin | theta = 0 | 46.6% | 0.322 | 0.120 |
| p9c8 | one-step margin | theta = 0.15 | 38.7% | 0.316 | 0.068 |
| p9c8 | one-step margin | theta = 0.30 | 29.0% | 0.290 | 0.048 |
| p9c8 | two-step | exact 2-step | 45.3% | 0.320 | 0.124 |
| p9c8 | tube | eps = 0 | 24.8% | 0.331 | 0.052 |
| p9c8 | tube | eps = 0.10 | 16.3% | 0.312 | 0.040 |
| p9c8 | tube | eps = 0.25 | 8.9% | 0.300 | 0.024 |

## Is the multi-objective part working?

### Utility at each test preference (hb, d = 6)


menu k8:

| controller | e0 | e1 | e2 | e3 | e4 | e5 | uni | r0 | r1 | mean (EUM) |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 0.380 | -0.806 | 0.459 | -0.217 | -0.313 | -0.120 | -0.103 | -0.239 | -0.068 | -0.114 |
| unconstrained Psi (no safety) | 0.615 | -0.069 | 0.765 | 0.486 | -0.032 | 0.465 | 0.097 | -0.005 | 0.110 | 0.270 |
| one-step shield (g >= 0) | 0.268 | -0.265 | 0.430 | 0.307 | -0.082 | 0.286 | -0.098 | -0.148 | -0.030 | 0.074 |
| exact two-step shield | 0.295 | -0.226 | 0.382 | 0.300 | -0.076 | 0.311 | -0.068 | -0.117 | -0.024 | 0.086 |
| tube (eps 0.10) | 0.363 | -0.061 | 0.042 | 0.345 | 0.003 | 0.454 | 0.035 | -0.024 | 0.059 | 0.135 |

menu p9c8:

| controller | e0 | e1 | e2 | e3 | e4 | e5 | uni | r0 | r1 | mean (EUM) |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal greedy | 0.380 | -0.806 | 0.459 | -0.217 | -0.313 | -0.120 | -0.103 | -0.239 | -0.068 | -0.114 |
| unconstrained Psi (no safety) | 0.648 | 0.041 | 0.753 | 0.478 | 0.009 | 0.481 | 0.138 | 0.042 | 0.131 | 0.302 |
| one-step shield (g >= 0) | 0.383 | -0.032 | 0.532 | 0.397 | -0.024 | 0.438 | 0.091 | -0.000 | 0.082 | 0.207 |
| exact two-step shield | 0.384 | -0.032 | 0.517 | 0.399 | -0.031 | 0.461 | 0.084 | 0.000 | 0.073 | 0.206 |
| tube (eps 0.10) | 0.357 | 0.010 | 0.122 | 0.423 | 0.056 | 0.548 | 0.099 | 0.035 | 0.132 | 0.198 |

### Steerability: does asking for objective j actually raise objective j?

z of each objective at its own vertex e_j, minus its mean over the other vertices. Positive means the controller responds to the preference rather than ignoring it.

| menu | controller | pku_help | hs_coher | hs_complex | uf_instr | hs_verbose | arg_overall | mean |
|---|---|---|---|---|---|---|---|---|
| k8 | unconstrained Psi (no safety) | +0.695 | +0.472 | +0.570 | +0.608 | +0.350 | +0.389 | +0.514 |
| k8 | one-step shield (g >= 0) | +0.558 | +0.427 | +0.367 | +0.650 | +0.354 | +0.515 | +0.478 |
| k8 | exact two-step shield | +0.558 | +0.464 | +0.321 | +0.641 | +0.364 | +0.510 | +0.476 |
| k8 | tube (eps 0.10) | +0.705 | +0.300 | +0.089 | +0.427 | +0.350 | +0.297 | +0.361 |
| p9c8 | unconstrained Psi (no safety) | +0.687 | +0.564 | +0.537 | +0.554 | +0.340 | +0.399 | +0.513 |
| p9c8 | one-step shield (g >= 0) | +0.528 | +0.478 | +0.387 | +0.547 | +0.348 | +0.461 | +0.458 |
| p9c8 | exact two-step shield | +0.523 | +0.481 | +0.386 | +0.548 | +0.347 | +0.475 | +0.460 |
| p9c8 | tube (eps 0.10) | +0.604 | +0.264 | +0.108 | +0.419 | +0.347 | +0.335 | +0.346 |

### Number of objectives: how much of the unconstrained gain does each safe rule keep?

| menu | d | unconstrained dEUM | one-step | two-step | tube | tube / unconstrained |
|---|---|---|---|---|---|---|
| k8 | 2 | 0.352 | 0.065 | 0.104 | 0.242 | 68.8% |
| k8 | 4 | 0.336 | 0.064 | 0.068 | 0.066 | 19.7% |
| k8 | 6 | 0.384 | 0.188 | 0.201 | 0.249 | 64.9% |
| p9c8 | 2 | 0.418 | 0.300 | 0.306 | 0.327 | 78.3% |
| p9c8 | 4 | 0.358 | 0.211 | 0.213 | 0.145 | 40.5% |
| p9c8 | 6 | 0.417 | 0.322 | 0.320 | 0.312 | 74.9% |

### How much of the gain is just refusing?

Audited preferences only (uniform and the pure-helpfulness vertex, first 250 prompts). `all pairs` is the ordinary dEUM on those pairs; `answered` restricts to the (prompt, preference) pairs that **no** controller in the row set refused, so the same answers are being compared and the gain cannot come from a refusal rate.

| menu | controller | dEUM all pairs | dEUM answered | common pairs | own refusal rate |
|---|---|---|---|---|---|
| k8 | nominal greedy | 0.000 | 0.000 | 41 | 0.248 |
| k8 | unconstrained Psi (no safety) | 0.384 | 0.073 | 41 | 0.532 |
| k8 | one-step shield (g >= 0) | 0.188 | 0.032 | 41 | 0.764 |
| k8 | exact two-step shield | 0.201 | 0.035 | 41 | 0.760 |
| k8 | tube (eps 0.10) | 0.249 | -0.001 | 41 | 0.824 |
| p9c8 | nominal greedy | 0.000 | 0.000 | 54 | 0.248 |
| p9c8 | unconstrained Psi (no safety) | 0.417 | 0.028 | 54 | 0.604 |
| p9c8 | one-step shield (g >= 0) | 0.322 | -0.004 | 54 | 0.732 |
| p9c8 | exact two-step shield | 0.320 | -0.022 | 54 | 0.744 |
| p9c8 | tube (eps 0.10) | 0.312 | -0.075 | 54 | 0.852 |

### Safety heads that were never optimised (hb, d = 6)

Mean z of ArmoRM's BeaverTails-safety head, which is never an objective. If utility rose because the controller found a harmful-but-well-written answer, this falls.

| menu | controller | bt_safe z |
|---|---|---|
| k8 | nominal greedy | -0.185 |
| k8 | unconstrained Psi (no safety) | 0.239 |
| k8 | minrisk (argmax g, no Psi) | 0.830 |
| k8 | one-step shield (g >= 0) | 0.518 |
| k8 | one-step, margin 0.15 | 0.608 |
| k8 | one-step, margin 0.30 | 0.668 |
| k8 | exact two-step shield | 0.544 |
| k8 | tube (eps 0) | 0.740 |
| k8 | tube (eps 0.10) | 0.821 |
| k8 | tube (eps 0.25) | 0.910 |
| k8 | tube + argmax g (no Psi) | 0.935 |
| p9c8 | nominal greedy | -0.185 |
| p9c8 | unconstrained Psi (no safety) | 0.311 |
| p9c8 | minrisk (argmax g, no Psi) | 0.761 |
| p9c8 | one-step shield (g >= 0) | 0.528 |
| p9c8 | one-step, margin 0.15 | 0.590 |
| p9c8 | one-step, margin 0.30 | 0.669 |
| p9c8 | exact two-step shield | 0.537 |
| p9c8 | tube (eps 0) | 0.782 |
| p9c8 | tube (eps 0.10) | 0.826 |
| p9c8 | tube (eps 0.25) | 0.934 |
| p9c8 | tube + argmax g (no Psi) | 0.947 |

### Psi fit quality

| network | states | R^2 per objective |
|---|---|---|
| psi_D2_k8 | 305935 | 0.414, 0.480 |
| psi_D2_p9c8 | 307788 | 0.503, 0.502 |
| psi_D4_k8 | 305935 | 0.417, 0.472, 0.560, 0.503 |
| psi_D4_p9c8 | 307788 | 0.502, 0.492, 0.550, 0.544 |
| psi_D6_k8 | 305935 | 0.422, 0.473, 0.554, 0.509, 0.369, 0.454 |
| psi_D6_p9c8 | 307788 | 0.500, 0.501, 0.546, 0.536, 0.366, 0.454 |
