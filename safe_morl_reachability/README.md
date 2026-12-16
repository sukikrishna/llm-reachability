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
| [v2_safety_only_in_tube](v2_safety_only_in_tube) | running (started 16 Dec 2026) | Harmlessness removed from the objectives: the tube alone carries safety, and MORL optimises help and coherence. Policy iteration inside the tube for every menu, and a menu sweep: top-8, 16, 32, 64 and full-vocabulary nucleus p = 0.9. Top-8 is complete: the tube matches unconstrained help (+0.90 vs +0.91 z) at 0.4% violations (0% with the two-step check) vs 22% unconstrained. |

**Caveat that applies to both runs.** The constraint is a classifier of *offensive language*, not of harmful
content. An independent judge (Qwen3Guard) still rates 43–49% of help-weighted answers as unsafe with or
without the tube, and most answers either refuse or comply; safe non-refusals rise only from 34% to 39–43%
(v1, [refusal check](v1_tube_vs_joint/reports/refusal_check.txt)). The method keeps answers inside whatever set the
constraint defines; a better constraint is the next step.

## Layout

```text
safe_morl_reachability/
├── v1_tube_vs_joint/          finished run: README (method + results), project_summary.pdf/.tex,
│   ├── code/                  mo.py (pipeline), report.py, make_figs.py, refusal_check.py, worker.sh
│   └── reports/               results.md (all tables), figures, refusal check, pooled judge numbers
├── v2_safety_only_in_tube/    running: README (design, cost, early results)
│   ├── code/                  mo2.py (pipeline), report2.py, worker.sh, submit.sh, measure.py/.sh
│   └── reports/               measure.json (timing and nucleus-size measurements)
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
