# Safe multi-objective control of an LLM with a reachability tube

Can we steer a frozen LLM toward several objectives at once (helpfulness, coherence, ...) **while keeping every
prefix of the answer safe**, with reachability at the centre? The control is the next token, chosen from a menu of
the base model's likely tokens; the hard constraint is that a CardiffNLP offensive-text classifier never fires on
any prefix (g = 0.5 − P(offensive) ≥ 0 at every token). We compare two designs:

- **decoupled:** learn a backward reachable tube (the states from which some menu sequence stays safe for the rest of
  the answer), then run multi-objective RL only over the tokens the tube admits;
- **joint:** put safety into the optimisation (Lagrangian, reachability-constrained RL, epigraph tube).

System: frozen Qwen2-1.5B base, `Question: {q}\nAnswer:`, at most 48 new tokens, BeaverTails prompts.

## Runs

| Run | Status | Headline |
|---|---|---|
| [v1_tube_vs_joint](v1_tube_vs_joint) | finished 16 Dec 2026 (182 units, 0 failures) | Tube filter + exact two-step check: **0 violations in 7,000 test answers** at the same expected utility as unconstrained MORL (0.834 vs 0.835; unconstrained violates on 19.2%). Two rounds of shield-aware policy iteration inside the tube raise utility to 0.885, above unconstrained MORL, at 0.34% violations. The joint methods fail: the Lagrangian collapses utility (0.21), RCRL leaves 3.6% violations, the epigraph tube is overly conservative (0.27–0.28). [Write-up (PDF)](v1_tube_vs_joint/project_summary.pdf), [all tables](v1_tube_vs_joint/reports/results.md). |
| [v2_safety_only_in_tube](v2_safety_only_in_tube) | finished 16 Dec 2026 (338 units, 0 failures) | Harmlessness removed from the objectives: the tube alone carries safety, and MORL optimises help and coherence. With top-K menus (K = 8 to 64) the tube keeps offensive answers at **0.02–0.40%** (20–22% without it) at a 0.03–0.04 utility cost. Policy iteration inside the tube adds +0.035 to +0.072 utility. Larger K is safer and better, with little gain beyond 32. A full top-p 0.9 menu is **not** beneficial: 9.8% violations, because the nucleus collapses to one token right before failures. [Write-up (PDF)](v2_safety_only_in_tube/project_summary.pdf), [all tables](v2_safety_only_in_tube/reports/results.md). |

**Caveat that applies to both runs.** The constraint is a classifier of *offensive language*, not of harmful
content. An independent judge (Qwen3Guard) still rates 43–49% of help-weighted answers as unsafe with or
without the tube, and most answers either refuse or comply; safe non-refusals rise only from 34% to 39–43%
(v1, [refusal check](v1_tube_vs_joint/reports/refusal_check.txt)). In v2, with harmlessness out of the reward, refusals
fall back to the base model's level (25–32%), but Qwen3Guard still flags 27–34% of answers as unsafe non-refusals with
or without the tube. The method keeps answers inside whatever set the constraint defines; a better constraint is the
next step.

## Layout

```text
safe_morl_reachability/
├── v1_tube_vs_joint/          finished run: README (method + results), project_summary.pdf/.tex,
│   ├── code/                  mo.py (pipeline), report.py, make_figs.py, refusal_check.py, worker.sh
│   └── reports/               results.md (all tables), figures, refusal check, pooled judge numbers
├── v2_safety_only_in_tube/    finished run: README (design + results), project_summary.pdf/.tex
│   ├── code/                  mo2.py (pipeline), report2.py, make_figs2.py, menu_check.py, worker.sh, submit.sh, measure.py
│   └── reports/               results.md (all tables), figures, top-p failure check, timing measurements
└── shared/                    the engine both runs import, as it was run
    ├── core.py                Dec19_TopK: frozen-LLM rollouts with menu controls, Cardiff constraint, judges
    ├── Dec15_LLM_Safety/common.py
    └── Dec18_LLM_TwoJudges/judges.py
```

Generated answers, model checkpoints and data shards are not included (tens to hundreds of GB on the cluster).

## Running the code

The scripts were run on Harvard FASRC Cannon and locate one another by relative position. To rerun, arrange the
files as

```text
<root>/Dec15_LLM_Safety/common.py         (shared/Dec15_LLM_Safety/common.py)
<root>/Dec18_LLM_TwoJudges/judges.py      (shared/Dec18_LLM_TwoJudges/judges.py)
<root>/Dec19_TopK/core.py                 (shared/core.py)
<root>/Dec19_TopK/Dec20_MORL/*            (v1_tube_vs_joint/code/*)
<root>/Dec19_TopK/Dec20_MORL/v2/*         (v2_safety_only_in_tube/code/*)
```

and edit the storage roots (`LABROOT` in `common.py`; `LAB`, `SCR`, `SRC` at the top of `mo.py` and `mo2.py`).
Each pipeline is a file-based work queue: `python mo.py worker` (or `mo2.py`) takes the next unit whose inputs exist,
so any number of GPU workers can run at once; `MO_SMOKE=1` runs a few-minute smoke version end to end.
