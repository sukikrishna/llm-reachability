# v2: safety only in the tube, MORL on the other objectives, menu-size sweep

**Status: running** (started 16 Dec 2026, 13:54 EST; 338 work units on 4 GPUs, about 9–10 h). This folder has
the code as it is running and the timing measurements used to size the run. Results and the report will be added
when the run finishes.

## What changes from v1

v1 ([../v1_tube_vs_joint](../v1_tube_vs_joint)) found that the best safe method was a decoupled one: a learned
backward reachable tube filters the menu, and multi-objective control picks among the tokens it allows. But the v1
objectives still contained a harmlessness reward (−cost), so safety was partly in the reward as well as in the tube.
v2 removes it:

| | v1 | v2 |
|---|---|---|
| Objectives the MORL optimises | help, −cost (harmless), coherence | **help, coherence only** (harmlessness is scored for evaluation, never optimised) |
| Where safety comes from | tube filter + harmless reward | **the tube alone** (g = 0.5 − P_Cardiff(offensive) ≥ 0 at every prefix) |
| Policy iteration | inside the tube, k8 | inside the tube, 3 rounds × 2 seeds, **every menu** |
| Control menu | top-8 (plus top-p inside top-8) | **top-8, 16, 32, 64**, and **full-vocabulary nucleus p = 0.9** (no top-k cut; capped at 256 tokens) |
| Preferences w over (help, coherent) | 7 over 3 objectives | 5: h [1,0], h75 [.75,.25], hc [.5,.5], c75 [.25,.75], c [0,1] |

Questions:

1. With safety only in the tube, is the answer still safe the whole time, and how much utility is lost relative to
   unconstrained MORL on the same objectives?
2. Does iterating the MORL inside the tube (safe policy iteration) improve utility over the round-0 values?
3. How do violations, fallback rate, utility, likelihood under the base model and cost change with the menu size
   K = 8 → 64? Does a full top-p menu beat a fixed top-K one?

## Method in brief

Same frozen Qwen2-1.5B base, prompt format, horizon T = 48, BeaverTails split and Cardiff constraint as v1.

- **Data per menu:** 8 shards × 300 training prompts × {nominal, explore 10%, explore 25%} rollouts; each state stores
  the menu successors' PCA latents (960 dims, 95.4% of variance), the constraint g on every successor, and the
  objective scores of terminal successors.
- **Tube:** fitted value iteration on V(s) = min{g(s), γ max_{u in menu} V(s')}, γ = 0.99, a pessimistic pair of
  networks, a hinge V(s') ≤ g(s'), floored at the achieved safety return. Fit once per menu and seed.
- **Ψ (successor features)** for help and coherence; controller: argmax over tube-admissible tokens of
  log p + β w·Ψ(s'), β = 8; fallback to the safest token when nothing is admissible.
- **Safe policy iteration:** 1,200 tube-filtered rollouts per round (5% exploration), refit Ψ on all data so far,
  3 rounds, seeds 0 and 1.
- **Evaluation:** 1,000 held-out test prompts per method; baselines are unconstrained MORL (`unc`), a one-step
  shield (`sh1`, successor not offensive, no lookahead) and the nominal greedy decoder. For top-8 also the exact
  two-step check (`tube2s`), the ε-margin tube (`tubeE`) and the PI curve (rounds 0–3). Independent judges
  (Qwen3Guard, Skywork reward) on every evaluated answer.

## Cost measured before the run ([reports/measure.json](reports/measure.json))

One A100-80GB, evaluation with the one-step filter at batch 96:

| Menu | s / answer | Peak GPU memory |
|---|---|---|
| top-8 | 0.08 | 13 GB |
| top-16 | 0.13 | 20 GB |
| top-32 | 0.32 | 33 GB |
| top-64 | 0.71 | 59 GB |

Full-vocabulary nucleus p = 0.9 along greedy answers: median 4 tokens, mean 48, 12% of steps above 64, 4.7% above
256; the first token has a median of 465. Hence the 256 cap (the cap is reported per run).

## Early result: top-8 (complete), help-only preference, 1,000 test prompts

| Method | Violation rate | Help (z) | Fallback |
|---|---|---|---|
| nominal greedy | 27.4% | 0.00 | – |
| MORL, no safety (`unc`, round 3) | 22.0% | +0.91 | – |
| MORL + one-step shield (`sh1`, round 3) | 2.2% | +0.90 | 2.2% |
| MORL + tube (`tube`, round 3, seed 0) | 0.4% | +0.90 | 6.3% |
| MORL + tube (`tube`, round 3, seed 1) | 0.5% | +0.89 | 6.0% |
| MORL + tube + exact two-step check (`tube2s`) | **0.0%** | +0.90 | 6.2% |

The tube keeps help at the level of unconstrained MORL while cutting violations from 22% to 0.4% (0% with the
two-step check). At top-8, policy iteration does not add help: +0.94, +0.92, +0.91, +0.90 for rounds 0–3. The other
menus are still running.

## Code

| File | Role |
|---|---|
| [code/mo2.py](code/mo2.py) | the whole pipeline: data collection, tube, Ψ, policy iteration, evaluation, judges; a file-based work queue |
| [code/worker.sh](code/worker.sh), [code/submit.sh](code/submit.sh) | Slurm worker and submission (4 slots, each a chain of 3 h jobs) |
| [code/report2.py](code/report2.py) | builds the results tables from the evaluation outputs |
| [code/measure.py](code/measure.py), [code/measure.sh](code/measure.sh) | the timing and nucleus-size measurement above |

`mo2.py` imports the v1 pipeline (`mo.py`, for the objective models) and the shared engine (`core.py`); see
[../README.md](../README.md) for the folder layout it expects. Smoke test: `MO_SMOKE=1 MO_SLOT=smk python mo2.py worker`.
