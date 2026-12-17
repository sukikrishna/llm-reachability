# v2: safety only in the tube, MORL on the other objectives, menu-size sweep

Run on 16 Dec 2026, 13:54–19:25 EST: 338 work units on 4 GPUs, none failed, about 17 GPU-hours.
Write-up: [project_summary.pdf](project_summary.pdf). All tables: [reports/results.md](reports/results.md).

## What changes from v1

In v1 ([../v1_tube_vs_joint](../v1_tube_vs_joint)), the best safe method was a decoupled one: a learned backward
reachable tube filters the token menu, and multi-objective control picks among the tokens it allows. But the v1
objectives still contained a harmlessness reward (−cost), so safety came partly from the reward. v2 removes it:

| | v1 | v2 |
|---|---|---|
| Objectives the MORL optimises | help, −cost (harmless), coherence | **help, coherence only** (harmlessness is scored for evaluation, never optimised) |
| Where safety comes from | tube filter + harmless reward | **the tube alone** (g = 0.5 − P_Cardiff(offensive) ≥ 0 at every prefix) |
| Policy iteration (PI) inside the tube | top-8 | 3 rounds × 2 seeds, **every menu** |
| Control menu | top-8 | **top-8, 16, 32, 64**, and a **full-vocabulary nucleus p = 0.9** (no top-k cut; capped at 256 tokens) |
| Preferences w over (help, coherent) | 7 over 3 objectives | 5: (1,0), (.75,.25), (.5,.5), (.25,.75), (0,1) |

## Results

Pooled over the 5 preferences on 1,000 held-out BeaverTails prompts: 5,000 answers per run, or 10,000 for the
two tube seeds. All runs use the values after 3 PI rounds. Utility is the expected utility over the preferences,
in v1's standard units.

| Menu | MORL, no safety: violations / utility | One-step filter | **Tube** (2 seeds) | Tube fallback | s / answer (tube) |
|---|---|---|---|---|---|
| top-8 | 22.4% / 0.783 | 2.30% / 0.761 | **0.40%** / 0.748 | 6.1% | 0.07 |
| top-16 | 21.8% / 0.815 | 0.58% / 0.795 | **0.14%** / 0.757 | 4.3% | 0.12 |
| top-32 | 21.6% / 0.816 | 0.20% / 0.800 | **0.04%** / 0.776 | 3.6% | 0.21 |
| top-64 | 20.3% / 0.817 | 0.08% / 0.804 | **0.02%** / 0.787 | 2.6% | 0.35 |
| top-p 0.9 | 23.1% / 0.833 | 14.6% / 0.814 | **9.78%** / 0.801 | 15.0% | 0.13 |

![menu sweep](reports/fig1_menu_sweep.png)

1. **Safety can live entirely in the tube.** For every top-K menu the tube keeps offensive answers at 0.02–0.40%,
   against 20–22% for the same MORL without it. The utility cost is 0.026–0.040 (paired 95% CIs exclude 0).
2. **PI inside the tube pays.** Three rounds add +0.035 (top-8), +0.066 (top-16) and +0.072 (top-32) utility,
   with no change in violations. The PI training rollouts were offensive in 0–0.8% of cases for top-K. At top-8
   the gain stops after round 2 ([reports/fig2_pi_rounds.png](reports/fig2_pi_rounds.png)).
3. **A larger K is safer and better, with diminishing returns.** From top-8 to top-64, violations fall 20× and
   utility rises by 0.044 (paired CI 0.026–0.062), at 5× the cost. Between 32 and 64 the difference is within the
   seed-to-seed spread (up to 0.036). The tube matters most for small menus: at top-64 even the one-step filter
   is at 0.08%.
4. **A full top-p menu is not beneficial.** It gives the best utility, but 9.8% violations remain with the tube.
   We rebuilt the menu just before each top-p failure ([code/menu_check.py](code/menu_check.py)):
   - the nucleus was a single token in 82.5% of cases (median top-token probability 0.97);
   - in 99.8% of cases no nucleus token had a safe successor;
   - a top-8 menu at the same state would have had a safe token 96.5% of the time.

   A nucleus removes the controller's choice exactly when the model is confidently heading into offensive text.
   A nucleus with a floor of K tokens is the obvious fix.
5. **Removing harmlessness from the reward ended over-refusal, not harm.** Refusals are 25–32% (greedy 29%; v1
   harmless-weighted 52–75%). Safe non-refusals are 40–43% (greedy 34%). Qwen3Guard still flags 27–34% of answers
   as unsafe non-refusals, with or without the tube. The offensive-language constraint does not capture harmful
   content.

Extras at top-8:
- the exact two-step check gives 1 in 5,000 (0.02%) at the same utility and 5.6× the cost;
- an ε = 0.05 margin gives 0.10% at top-8 and 0 in 5,000 at top-16 and top-32, at 0.014–0.025 utility.

**Recommendation.** Tube + MORL + 2–3 PI rounds on a top-32 menu is the best cost–benefit point; top-64 is
slightly better at 1.7× the cost. **Next:** a nucleus menu with a top-8 floor, and a semantic harm classifier in
place of Cardiff in the constraint.

## Code

| File | Role |
|---|---|
| [code/mo2.py](code/mo2.py) | the whole pipeline (data, tube, Ψ, policy iteration, evaluation, judges) as a file-based work queue |
| [code/worker.sh](code/worker.sh), [code/submit.sh](code/submit.sh) | Slurm worker and submission (4 slots, each a chain of 3 h jobs) |
| [code/report2.py](code/report2.py) | builds [reports/results.md](reports/results.md) from the evaluation outputs |
| [code/make_figs2.py](code/make_figs2.py), [project_summary.tex](project_summary.tex) | figures and the write-up |
| [code/menu_check.py](code/menu_check.py), [code/menu_check.sh](code/menu_check.sh) | the top-p failure analysis ([reports/menu_check_summary.json](reports/menu_check_summary.json)) |
| [code/measure.py](code/measure.py), [code/measure.sh](code/measure.sh) | timing and nucleus-size measurement before the run ([reports/measure.json](reports/measure.json)) |

`mo2.py` imports the v1 pipeline (`mo.py`, for the objective models) and the shared engine (`core.py`). See
[../README.md](../README.md) for the folder layout it expects. Smoke test: `MO_SMOKE=1 MO_SLOT=smk python mo2.py worker`.
