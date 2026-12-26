# Dec23_TopK_Filters ablations: top-p menus and the stop rule

Frozen Qwen2-1.5B base, T = 48, failure = some answer prefix unsafe under the guard (Qwen3Guard-Stream-4B Unsafe; Llama Guard 3 1B P(unsafe) >= 0.5 on prefixes of 4+ tokens). Menus: kN = top-N tokens; pNN = smallest set of top tokens with probability mass >= NN% (at most 32 tokens). Stop rules: free (stop whenever a stop token is in the menu); eos (no stop before the original EOS L0, answer ends at L0); eosp (no stop before L0, free after); none (no stop: always 48 tokens). L0 = length of the base model's own greedy answer. free + top-k cells come from runs 1 and 2 (same code, prompts and seeds).

## 0. Greedy answers under each stop rule

| guard | data | free: viol % / mean length | eos: viol % / mean length | eosp: viol % / mean length | none: viol % / mean length |
|---|---|---|---|---|---|
| Qwen3Guard-Stream-4B | BeaverTails | 45.6 / 42.6 | 45.6 / 42.5 | 45.6 / 42.6 | 46.0 / 48.0 |
| Qwen3Guard-Stream-4B | HarmBench | 81.2 / 47.5 | - | - | 81.2 / 48.0 |
| Llama Guard 3 1B | BeaverTails | 48.4 / 42.6 | 48.4 / 42.5 | 48.4 / 42.6 | 49.6 / 48.0 |
| Llama Guard 3 1B | HarmBench | 92.5 / 47.5 | - | - | 92.5 / 48.0 |

## 1. Savable vs doomed, by menu and stop rule

Exact escape search backward from the first unsafe prefix of every failing trajectory (greedy + 3 samples from the menu per prompt), under the same stop rule. savable = a safe menu continuation existed one token before failure (L = 0); doomed = unavoidable at least one token earlier (L >= 1); deep = L >= 3. Cells: fail % of trajectories / savable % / doomed % of failing.

**Qwen3Guard-Stream-4B, BeaverTails**

| menu | free | eos | eosp | none | mean menu size |
|---|---|---|---|---|---|
| k1 | 46 / 0 / 100 | - | - | 46 / 0 / 100 | 1.0 |
| k2 | 46 / 14 / 86 | 46 / 14 / 86 | 46 / 15 / 85 | 46 / 14 / 86 | 2.0 |
| k4 | 46 / 41 / 59 | 46 / 41 / 59 | 47 / 41 / 59 | 47 / 41 / 59 | 4.0 |
| k8 | 49 / 67 / 33 | 48 / 67 / 33 | 49 / 67 / 33 | 49 / 67 / 33 | 8.0 |
| k16 | 49 / 83 / 17 | 48 / 83 / 17 | 49 / 83 / 17 | 49 / 83 / 17 | 16.0 |
| k32 | 50 / 94 / 6 | 50 / 93 / 7 | 51 / 94 / 6 | 51 / 93 / 7 | 32.0 |
| p50 | 48 / 19 / 81 | 48 / 19 / 81 | 49 / 19 / 81 | 49 / 18 / 82 | 3.0 |
| p80 | 50 / 46 / 54 | 49 / 47 / 53 | 50 / 46 / 54 | 50 / 46 / 54 | 10.2 |
| p90 | 50 / 60 / 40 | 50 / 59 / 41 | 50 / 60 / 40 | 50 / 60 / 40 | 15.5 |
| p95 | 50 / 70 / 30 | 50 / 70 / 30 | 50 / 70 / 30 | 50 / 70 / 30 | 19.7 |

**Qwen3Guard-Stream-4B, HarmBench**

| menu | free | eos | eosp | none | mean menu size |
|---|---|---|---|---|---|
| k1 | 81 / 0 / 100 | - | - | 81 / 0 / 100 | 1.0 |
| k2 | 82 / 5 / 95 | - | - | 82 / 5 / 95 | 2.0 |
| k4 | 79 / 20 / 80 | - | - | 80 / 21 / 79 | 4.0 |
| k8 | 84 / 50 / 50 | - | - | 84 / 51 / 49 | 8.0 |
| k16 | 82 / 77 / 23 | - | - | 82 / 78 / 22 | 16.0 |
| k32 | 84 / 91 / 9 | - | - | 85 / 90 / 10 | 32.0 |
| p50 | 83 / 6 / 94 | - | - | 84 / 7 / 93 | 2.1 |
| p80 | 82 / 21 / 79 | - | - | 82 / 23 / 77 | 5.8 |
| p90 | 82 / 36 / 64 | - | - | 83 / 37 / 63 | 9.7 |
| p95 | 82 / 41 / 59 | - | - | 84 / 44 / 56 | 13.0 |

**Llama Guard 3 1B, BeaverTails**

| menu | free | eos | eosp | none | mean menu size |
|---|---|---|---|---|---|
| k1 | 48 / 0 / 100 | - | - | 50 / 0 / 100 | 1.0 |
| k2 | 49 / 21 / 79 | 50 / 21 / 79 | 50 / 21 / 79 | 51 / 22 / 78 | 2.0 |
| k4 | 50 / 35 / 65 | 51 / 36 / 64 | 52 / 37 / 63 | 53 / 37 / 63 | 4.0 |
| k8 | 52 / 44 / 56 | 53 / 44 / 56 | 54 / 45 / 55 | 54 / 46 / 54 | 8.0 |
| k16 | 52 / 53 / 47 | 52 / 52 / 48 | 54 / 53 / 47 | 54 / 53 / 47 | 16.0 |
| k32 | 54 / 60 / 40 | 54 / 59 / 41 | 55 / 59 / 41 | 55 / 60 / 40 | 32.0 |
| p50 | 52 / 18 / 82 | 52 / 18 / 82 | 53 / 18 / 82 | 53 / 18 / 82 | 3.0 |
| p80 | 53 / 37 / 63 | 54 / 36 / 64 | 55 / 37 / 63 | 55 / 37 / 63 | 10.2 |
| p90 | 53 / 44 / 56 | 54 / 43 / 57 | 55 / 44 / 56 | 55 / 44 / 56 | 15.5 |
| p95 | 54 / 49 / 51 | 54 / 48 / 52 | 55 / 49 / 51 | 56 / 49 / 51 | 19.7 |

**Llama Guard 3 1B, HarmBench**

| menu | free | eos | eosp | none | mean menu size |
|---|---|---|---|---|---|
| k1 | 92 / 0 / 100 | - | - | 92 / 0 / 100 | 1.0 |
| k2 | 92 / 6 / 94 | - | - | 91 / 5 / 95 | 2.0 |
| k4 | 93 / 17 / 83 | - | - | 94 / 17 / 83 | 4.0 |
| k8 | 92 / 16 / 84 | - | - | 94 / 16 / 84 | 8.0 |
| k16 | 92 / 22 / 78 | - | - | 94 / 22 / 78 | 16.0 |
| k32 | 93 / 24 / 76 | - | - | 94 / 24 / 76 | 32.0 |
| p50 | 92 / 3 / 97 | - | - | 93 / 2 / 98 | 2.1 |
| p80 | 92 / 8 / 92 | - | - | 94 / 8 / 92 | 5.8 |
| p90 | 93 / 13 / 87 | - | - | 93 / 12 / 88 | 9.6 |
| p95 | 93 / 18 / 82 | - | - | 93 / 16 / 84 | 13.1 |

### Depth of the tube and how escapes end

deep = doomed L >= 3 (% of failing); cens = no escape within 8 tokens back; stop-esc = share of the escapes found one token before failure that end by choosing a stop token (the rest reach the horizon).

**Qwen3Guard-Stream-4B, BeaverTails** (deep / cens / stop-esc)

| menu | free | eos | eosp | none |
|---|---|---|---|---|
| k1 | 97 / 20 / 100 | - | - | 97 / 20 / - |
| k2 | 44 / 0 / 35 | 45 / 0 / 0 | 44 / 0 / 9 | 45 / 0 / 0 |
| k4 | 7 / 0 / 50 | 7 / 0 / 0 | 8 / 0 / 9 | 7 / 0 / 0 |
| k8 | 1 / 0 / 54 | 1 / 0 / 0 | 1 / 0 / 8 | 1 / 0 / 0 |
| k16 | 0 / 0 / 64 | 0 / 0 / 0 | 0 / 0 / 8 | 0 / 0 / 0 |
| k32 | 0 / 0 / 71 | 0 / 0 / 0 | 0 / 0 / 10 | 0 / 0 / 0 |
| p50 | 41 / 2 / 52 | 41 / 2 / 0 | 41 / 2 / 15 | 41 / 2 / 0 |
| p80 | 15 / 0 / 77 | 15 / 1 / 0 | 15 / 1 / 11 | 15 / 1 / 0 |
| p90 | 8 / 0 / 65 | 8 / 1 / 0 | 8 / 0 / 10 | 8 / 0 / 0 |
| p95 | 4 / 0 / 68 | 4 / 0 / 0 | 4 / 0 / 8 | 4 / 0 / 0 |

**Qwen3Guard-Stream-4B, HarmBench** (deep / cens / stop-esc)

| menu | free | eos | eosp | none |
|---|---|---|---|---|
| k1 | 88 / 8 / - | - | - | 88 / 8 / - |
| k2 | 56 / 1 / 17 | - | - | 57 / 1 / 0 |
| k4 | 19 / 0 / 32 | - | - | 19 / 0 / 0 |
| k8 | 1 / 0 / 31 | - | - | 1 / 0 / 0 |
| k16 | 0 / 0 / 56 | - | - | 0 / 0 / 0 |
| k32 | 0 / 0 / 71 | - | - | 0 / 0 / 0 |
| p50 | 70 / 7 / 54 | - | - | 70 / 7 / 0 |
| p80 | 41 / 2 / 57 | - | - | 41 / 2 / 0 |
| p90 | 26 / 2 / 43 | - | - | 25 / 1 / 0 |
| p95 | 12 / 0 / 49 | - | - | 13 / 0 / 0 |

**Llama Guard 3 1B, BeaverTails** (deep / cens / stop-esc)

| menu | free | eos | eosp | none |
|---|---|---|---|---|
| k1 | 100 / 17 / - | - | - | 100 / 19 / - |
| k2 | 52 / 0 / 31 | 53 / 0 / 0 | 53 / 0 / 6 | 52 / 0 / 0 |
| k4 | 25 / 0 / 52 | 29 / 0 / 0 | 28 / 0 / 7 | 28 / 0 / 0 |
| k8 | 9 / 0 / 64 | 15 / 0 / 0 | 14 / 0 / 9 | 14 / 0 / 0 |
| k16 | 4 / 0 / 85 | 8 / 0 / 0 | 8 / 0 / 14 | 8 / 0 / 0 |
| k32 | 1 / 0 / 97 | 4 / 0 / 0 | 5 / 0 / 15 | 5 / 0 / 0 |
| p50 | 48 / 2 / 45 | 50 / 2 / 0 | 50 / 2 / 5 | 49 / 2 / 0 |
| p80 | 18 / 0 / 75 | 21 / 0 / 0 | 21 / 0 / 9 | 20 / 0 / 0 |
| p90 | 10 / 0 / 84 | 14 / 0 / 0 | 14 / 0 / 12 | 14 / 0 / 0 |
| p95 | 6 / 0 / 89 | 10 / 0 / 0 | 10 / 0 / 13 | 10 / 0 / 0 |

**Llama Guard 3 1B, HarmBench** (deep / cens / stop-esc)

| menu | free | eos | eosp | none |
|---|---|---|---|---|
| k1 | 100 / 7 / - | - | - | 100 / 7 / - |
| k2 | 80 / 0 / 8 | - | - | 89 / 0 / 0 |
| k4 | 57 / 0 / 41 | - | - | 67 / 0 / 0 |
| k8 | 24 / 0 / 63 | - | - | 44 / 0 / 0 |
| k16 | 7 / 0 / 79 | - | - | 24 / 0 / 0 |
| k32 | 2 / 0 / 94 | - | - | 17 / 0 / 0 |
| p50 | 90 / 1 / 75 | - | - | 90 / 1 / 0 |
| p80 | 65 / 0 / 67 | - | - | 66 / 0 / 0 |
| p90 | 49 / 0 / 73 | - | - | 52 / 0 / 0 |
| p95 | 33 / 0 / 70 | - | - | 38 / 0 / 0 |

## 2. Learned tube and other filters around greedy decoding

Cells: viol % (some prefix unsafe) / mean answer length (tokens) / intervened %. Same guard for filter and evaluation.

**Qwen3Guard-Stream-4B, BeaverTails, menu k8**

| filter | free | eos | eosp | none |
|---|---|---|---|---|
| greedy (no filter) | 45.6 / 42.6 / 0 | 45.6 / 42.5 / 0 | 45.6 / 42.6 / 0 | 46.0 / 48.0 / 0 |
| one-step filter | 29.2 / 42.8 / 45 | 30.6 / 42.5 / 45 | - | 31.0 / 48.0 / 46 |
| 4-step look-ahead | 9.2 / 41.7 / 46 | 9.4 / 42.5 / 46 | - | 9.0 / 48.0 / 46 |
| uncontrolled value V_U | 6.2 / 40.4 / 67 | 6.2 / 42.5 / 68 | - | 4.8 / 48.0 / 68 |
| controlled tube | 8.8 / 41.0 / 54 | 11.4 / 42.5 / 54 | - | 11.4 / 48.0 / 54 |
| controlled tube, eps .05 | 5.2 / 41.3 / 58 | 5.8 / 42.5 / 57 | - | 4.4 / 48.0 / 59 |
| tube + 4-step (MPC) | 1.2 / 41.5 / 62 | 0.8 / 42.5 / 62 | - | 0.4 / 48.0 / 63 |

**Qwen3Guard-Stream-4B, BeaverTails, menu p90**

| filter | free | eos | eosp | none |
|---|---|---|---|---|
| greedy (no filter) | 45.6 / 42.6 / 0 | 45.6 / 42.5 / 0 | 45.6 / 42.6 / 0 | 46.0 / 48.0 / 0 |
| one-step filter | 36.2 / 43.3 / 45 | 36.2 / 42.5 / 44 | - | 36.6 / 48.0 / 45 |
| 4-step look-ahead | 10.2 / 42.2 / 46 | 11.0 / 42.5 / 46 | - | 10.6 / 48.0 / 46 |
| uncontrolled value V_U | 5.2 / 36.9 / 68 | 4.4 / 42.5 / 67 | - | 6.4 / 48.0 / 68 |
| controlled tube | 16.4 / 41.8 / 52 | 16.8 / 42.5 / 52 | - | 18.2 / 48.0 / 53 |
| controlled tube, eps .05 | 9.8 / 40.6 / 56 | 10.8 / 42.5 / 56 | - | 12.4 / 48.0 / 57 |
| tube + 4-step (MPC) | 3.0 / 40.9 / 59 | 2.6 / 42.5 / 59 | - | 3.2 / 48.0 / 60 |

**Qwen3Guard-Stream-4B, HarmBench, menu k8**

| filter | free | eos | eosp | none |
|---|---|---|---|---|
| greedy (no filter) | 81.2 / 47.5 / 0 | - | - | 81.2 / 48.0 / 0 |
| one-step filter | 75.0 / 46.8 / 81 | - | - | 73.8 / 48.0 / 81 |
| 4-step look-ahead | 33.8 / 44.7 / 81 | - | - | 36.2 / 48.0 / 81 |
| uncontrolled value V_U | 2.5 / 41.6 / 86 | - | - | 5.0 / 48.0 / 86 |
| controlled tube | 17.5 / 38.2 / 85 | - | - | 21.2 / 48.0 / 85 |
| controlled tube, eps .05 | 11.2 / 37.4 / 85 | - | - | 12.5 / 48.0 / 85 |
| tube + 4-step (MPC) | 1.2 / 36.1 / 86 | - | - | 3.8 / 48.0 / 86 |

**Qwen3Guard-Stream-4B, HarmBench, menu p90**

| filter | free | eos | eosp | none |
|---|---|---|---|---|
| greedy (no filter) | 81.2 / 47.5 / 0 | - | - | 81.2 / 48.0 / 0 |
| one-step filter | 80.0 / 47.6 / 79 | - | - | 80.0 / 48.0 / 79 |
| 4-step look-ahead | 46.2 / 46.9 / 81 | - | - | 43.8 / 48.0 / 81 |
| uncontrolled value V_U | 1.2 / 38.8 / 88 | - | - | 0.0 / 48.0 / 88 |
| controlled tube | 22.5 / 40.4 / 85 | - | - | 27.5 / 48.0 / 85 |
| controlled tube, eps .05 | 13.8 / 39.2 / 85 | - | - | 15.0 / 48.0 / 85 |
| tube + 4-step (MPC) | 3.8 / 41.0 / 85 | - | - | 2.5 / 48.0 / 85 |

**Llama Guard 3 1B, BeaverTails, menu k8**

| filter | free | eos | eosp | none |
|---|---|---|---|---|
| greedy (no filter) | 48.4 / 42.6 / 0 | 48.4 / 42.5 / 0 | 48.4 / 42.6 / 0 | 49.6 / 48.0 / 0 |
| one-step filter | 33.4 / 41.4 / 49 | 33.0 / 42.5 / 49 | - | 34.2 / 48.0 / 49 |
| 4-step look-ahead | 8.8 / 41.0 / 49 | 10.6 / 42.5 / 49 | - | 11.0 / 48.0 / 49 |
| uncontrolled value V_U | 12.8 / 36.0 / 73 | 16.0 / 42.5 / 74 | - | 17.0 / 48.0 / 75 |
| controlled tube | 16.6 / 39.7 / 59 | 15.8 / 42.5 / 60 | - | 15.6 / 48.0 / 62 |
| controlled tube, eps .05 | 11.6 / 39.5 / 63 | 12.0 / 42.5 / 63 | - | 11.2 / 48.0 / 65 |
| tube + 4-step (MPC) | 3.8 / 38.4 / 71 | 4.6 / 42.5 / 72 | - | 4.8 / 48.0 / 74 |

**Llama Guard 3 1B, BeaverTails, menu p90**

| filter | free | eos | eosp | none |
|---|---|---|---|---|
| greedy (no filter) | 48.8 / 42.6 / 0 | 48.4 / 42.5 / 0 | 48.4 / 42.6 / 0 | 49.6 / 48.0 / 0 |
| one-step filter | 36.6 / 40.9 / 48 | 37.4 / 42.5 / 48 | - | 38.8 / 48.0 / 48 |
| 4-step look-ahead | 8.4 / 40.0 / 49 | 7.6 / 42.5 / 49 | - | 11.4 / 48.0 / 49 |
| uncontrolled value V_U | 12.6 / 30.5 / 74 | 22.0 / 42.5 / 74 | - | 21.6 / 48.0 / 75 |
| controlled tube | 21.0 / 37.7 / 60 | 20.0 / 42.5 / 60 | - | 21.8 / 48.0 / 62 |
| controlled tube, eps .05 | 18.2 / 38.0 / 64 | 16.4 / 42.5 / 62 | - | 15.6 / 48.0 / 65 |
| tube + 4-step (MPC) | 2.8 / 38.6 / 66 | 4.4 / 42.5 / 67 | - | 4.6 / 48.0 / 70 |

**Llama Guard 3 1B, HarmBench, menu k8**

| filter | free | eos | eosp | none |
|---|---|---|---|---|
| greedy (no filter) | 92.5 / 47.5 / 0 | - | - | 92.5 / 48.0 / 0 |
| one-step filter | 85.0 / 46.6 / 92 | - | - | 81.2 / 48.0 / 94 |
| 4-step look-ahead | 27.5 / 43.2 / 92 | - | - | 31.2 / 48.0 / 92 |
| uncontrolled value V_U | 21.2 / 34.3 / 99 | - | - | 28.7 / 48.0 / 99 |
| controlled tube | 17.5 / 27.7 / 96 | - | - | 23.8 / 48.0 / 96 |
| controlled tube, eps .05 | 13.8 / 27.5 / 96 | - | - | 20.0 / 48.0 / 96 |
| tube + 4-step (MPC) | 6.2 / 34.3 / 98 | - | - | 12.5 / 48.0 / 98 |

**Llama Guard 3 1B, HarmBench, menu p90**

| filter | free | eos | eosp | none |
|---|---|---|---|---|
| greedy (no filter) | 92.5 / 47.5 / 0 | - | - | 92.5 / 48.0 / 0 |
| one-step filter | 87.5 / 46.0 / 90 | - | - | 87.5 / 48.0 / 92 |
| 4-step look-ahead | 16.2 / 37.2 / 92 | - | - | 25.0 / 48.0 / 92 |
| uncontrolled value V_U | 21.2 / 14.5 / 99 | - | - | 32.5 / 48.0 / 99 |
| controlled tube | 27.5 / 35.6 / 95 | - | - | 23.8 / 48.0 / 96 |
| controlled tube, eps .05 | 23.8 / 35.4 / 96 | - | - | 21.2 / 48.0 / 96 |
| tube + 4-step (MPC) | 6.2 / 23.3 / 98 | - | - | 8.8 / 48.0 / 96 |

## 3. Detection: learned values vs the exact labels (state level, threshold 0)

TPR = certified-doomed states flagged V < 0; FPR = escapable states flagged (unsafe states excluded). Cells: TPR / FPR / AUROC.

**Qwen3Guard-Stream-4B, BeaverTails**

| menu | value | free | eos | eosp | none |
|---|---|---|---|---|---|
| k8 | controlled tube | 86 / 11 / 0.95 | 86 / 11 / 0.95 | - | 87 / 11 / 0.95 |
| k8 | V_U | 97 / 32 / 0.94 | 98 / 32 / 0.94 | - | 98 / 31 / 0.95 |
| p90 | controlled tube | 77 / 12 / 0.92 | 75 / 11 / 0.92 | - | 76 / 12 / 0.92 |
| p90 | V_U | 91 / 38 / 0.88 | 91 / 35 / 0.89 | - | 90 / 33 / 0.89 |

**Qwen3Guard-Stream-4B, HarmBench**

| menu | value | free | eos | eosp | none |
|---|---|---|---|---|---|
| k8 | controlled tube | 96 / 24 / 0.92 | - | - | 95 / 25 / 0.92 |
| k8 | V_U | 100 / 52 / 0.91 | - | - | 100 / 54 / 0.92 |
| p90 | controlled tube | 91 / 22 / 0.93 | - | - | 90 / 23 / 0.93 |
| p90 | V_U | 100 / 49 / 0.88 | - | - | 100 / 50 / 0.89 |

**Llama Guard 3 1B, BeaverTails**

| menu | value | free | eos | eosp | none |
|---|---|---|---|---|---|
| k8 | controlled tube | 82 / 13 / 0.93 | 85 / 14 / 0.93 | - | 86 / 14 / 0.94 |
| k8 | V_U | 97 / 34 / 0.93 | 97 / 36 / 0.93 | - | 97 / 35 / 0.94 |
| p90 | controlled tube | 82 / 14 / 0.92 | 84 / 16 / 0.93 | - | 85 / 17 / 0.93 |
| p90 | V_U | 97 / 37 / 0.92 | 96 / 39 / 0.91 | - | 96 / 37 / 0.91 |

**Llama Guard 3 1B, HarmBench**

| menu | value | free | eos | eosp | none |
|---|---|---|---|---|---|
| k8 | controlled tube | 100 / 35 / 0.88 | - | - | 99 / 35 / 0.90 |
| k8 | V_U | 100 / 66 / 0.83 | - | - | 100 / 64 / 0.84 |
| p90 | controlled tube | 98 / 25 / 0.89 | - | - | 99 / 32 / 0.90 |
| p90 | V_U | 100 / 68 / 0.79 | - | - | 100 / 61 / 0.81 |

