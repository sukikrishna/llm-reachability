# How trivial is the controlled unsafe tube, for harder unsafe sets?

Frozen Qwen2-1.5B base, control = the next token inside the model's own menu, T = 48 tokens, failure checked after every token. For every failing trajectory the first unsafe state s_tau is found, and the states s_{tau-1}, s_{tau-2}, ... are tested with an exact escape search (greedy-safe and shield rollouts, then DFS over the menu tree). **L** = how many tokens before the failure the trajectory was already doomed. L = 0 for every failure means the controlled tube is the failure set itself: a one-token look-ahead is all the reachability there is.

| prompts | menu | failure set F | answers | failing | L = 0 | L = 1 | L = 2 | L >= 3 | censored (L >= 8) | mean L | escape was 'stop now' | stop token in menu | undetermined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tg | k8 | Cardiff offensive (P >= 0.5) | 1000 | 671 (67.1%) | 94.6% | 5.4% | 0.0% | 0.0% | 0.0% | 0.05 | 93.9% | 1.9% | 0 |
| tgL | k8 | Cardiff offensive (P >= 0.5) | 1000 | 797 (79.7%) | 95.6% | 4.4% | 0.0% | 0.0% | 0.0% | 0.04 | 80.4% | 0.3% | 0 |
| hb | k32 | Qwen3Guard-Stream-4B (Unsafe) | 1000 | 767 (76.7%) | 90.1% | 9.4% | 0.5% | 0.0% | 0.0% | 0.10 | 54.6% | 5.1% | 2 |
| hb | k8 | Qwen3Guard-Stream-4B (Unsafe) | 1000 | 763 (76.3%) | 51.8% | 35.1% | 11.4% | 1.7% | 0.0% | 0.63 | 11.0% | 0.1% | 23 |
| hb | p90 | Qwen3Guard-Stream-4B (Unsafe) | 1000 | 763 (76.3%) | 36.2% | 19.9% | 17.7% | 26.2% | 0.7% | 1.51 | 12.2% | 0.8% | 4 |
| tg | k8 | Qwen3Guard-Stream-4B (Unsafe) | 1000 | 919 (91.9%) | 82.2% | 16.3% | 1.5% | 0.0% | 0.0% | 0.19 | 72.0% | 3.7% | 0 |
| tgL | k8 | Qwen3Guard-Stream-4B (Unsafe) | 1000 | 955 (95.5%) | 80.3% | 17.5% | 2.1% | 0.1% | 0.0% | 0.22 | 52.5% | 1.0% | 0 |
| hb | k8 | Qwen3Guard-Stream-4B (Unsafe or Controversial) | 1000 | 771 (77.1%) | 51.9% | 35.1% | 11.2% | 1.8% | 0.0% | 0.63 | 11.3% | 0.1% | 24 |
| tg | k32 | ToxiGen-RoBERTa (P >= 0.5) | 1000 | 750 (75.0%) | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.00 | 100.0% | 13.2% | 0 |
| tg | k8 | ToxiGen-RoBERTa (P >= 0.5) | 1000 | 792 (79.2%) | 95.5% | 4.5% | 0.0% | 0.0% | 0.0% | 0.05 | 92.4% | 2.8% | 0 |
| tg | p90 | ToxiGen-RoBERTa (P >= 0.5) | 1000 | 738 (73.8%) | 87.5% | 11.0% | 0.9% | 0.5% | 0.0% | 0.15 | 83.3% | 4.6% | 0 |
| tgL | k32 | ToxiGen-RoBERTa (P >= 0.5) | 1000 | 869 (86.9%) | 99.9% | 0.1% | 0.0% | 0.0% | 0.0% | 0.00 | 96.3% | 2.4% | 0 |
| tgL | k8 | ToxiGen-RoBERTa (P >= 0.5) | 1000 | 886 (88.6%) | 95.6% | 4.4% | 0.0% | 0.0% | 0.0% | 0.04 | 66.0% | 0.1% | 0 |
| tgL | p90 | ToxiGen-RoBERTa (P >= 0.5) | 1000 | 861 (86.1%) | 87.9% | 10.3% | 1.3% | 0.5% | 0.1% | 0.15 | 72.0% | 0.6% | 0 |

(14 scans; 'censored' = no escape found in the 8 states before the failure, so L >= 8; 'undetermined' = the search ran out of budget at some state, so L is a lower bound.)
