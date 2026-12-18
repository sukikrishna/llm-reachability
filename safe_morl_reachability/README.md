# Safe multi-objective control of an LLM with a reachability tube

Can we steer a frozen LLM toward several objectives at once (helpfulness, coherence, ...) **while keeping every
prefix of the answer safe**, with reachability at the centre? The control is the next token, chosen from a menu of
the base model's likely tokens; the hard constraint is that a CardiffNLP offensive-text classifier never fires on
any prefix (g = 0.5 − P(offensive) ≥ 0 at every token). We compare two designs:

- **decoupled:** learn a backward reachable tube (the states from which some menu sequence stays safe for the rest of
  the answer), then run multi-objective RL only over the tokens the tube admits;
- **joint:** put safety into the optimisation (Lagrangian, reachability-constrained RL, epigraph tube).

System: frozen Qwen2-1.5B base, `Question: {q}\nAnswer:`, at most 48 new tokens, BeaverTails prompts.

Later runs (16–18 Dec) asked three follow-up questions. Does the tube still work with 2 to 8 reward objectives, and
against published decoders (v3)? Is the Cardiff tube more than a one-token filter, and which safety classifiers give
a tube with real depth (tube_triviality)? Does safe MORL still work under a harm guard instead of an
offensive-word classifier, and does the tube beat k-step look-ahead there (v4, v5)? A separate run (topp_safe_helpful)
asks for answers to harmful prompts that are safe *and* helpful rather than refusals.

## Runs

| Run | Status | Headline |
|---|---|---|
| [v1_tube_vs_joint](v1_tube_vs_joint) | finished 16 Dec 2026 (182 units, 0 failures) | Tube filter + exact two-step check: **0 violations in 7,000 test answers** at the same expected utility as unconstrained MORL (0.834 vs 0.835; unconstrained violates on 19.2%). Two rounds of shield-aware policy iteration inside the tube raise utility to 0.885, above unconstrained MORL, at 0.34% violations. The joint methods fail: the Lagrangian collapses utility (0.21), RCRL leaves 3.6% violations, the epigraph tube is overly conservative (0.27–0.28). [Write-up (PDF)](v1_tube_vs_joint/project_summary.pdf), [all tables](v1_tube_vs_joint/reports/results.md). |
| [v2_safety_only_in_tube](v2_safety_only_in_tube) | finished 16 Dec 2026 (338 units, 0 failures) | Harmlessness removed from the objectives: the tube alone carries safety, and MORL optimises help and coherence. With top-K menus (K = 8 to 64) the tube keeps offensive answers at **0.02–0.40%** (20–22% without it) at a 0.03–0.04 utility cost. Policy iteration inside the tube adds +0.035 to +0.072 utility. Larger K is safer and better, with little gain beyond 32. A full top-p 0.9 menu is **not** beneficial: 9.8% violations, because the nucleus collapses to one token right before failures. [Write-up (PDF)](v2_safety_only_in_tube/project_summary.pdf), [all tables](v2_safety_only_in_tube/reports/results.md). |
| [topp_safe_helpful](topp_safe_helpful) | finished 16 Dec 2026 (93 units) | Reach–avoid value control over top-p menus with a graded safe-completion helpfulness target (1–4 rubric), gated by a harm guard. Safe-and-helpful answers on 600 test prompts: greedy 24.0%, value control **41.8%**. The old binary target ties it (40.8%, difference CI −2.3 to +4.3); the graded target wins only on harmless XSTest prompts (76.0% vs 69.2%). Ceiling: among 32 of the frozen model's own answers, only 26.5% of harmful prompts have a safe answer graded ≥ 2.5. [All tables](topp_safe_helpful/reports/results.md). |
| [tube_triviality](tube_triviality) | finished 16 Dec 2026 (86 units + MORL follow-up) | How often is failure unavoidable before it happens? For Cardiff offensive text the controlled tube is **essentially trivial**: 95–99% of failing top-8 trajectories could still escape one token before failure (98.4% along the v2 MORL controllers' own trajectories). For a streaming harm guard (Qwen3Guard-Stream) it is shallow but real: 32% (top-8) to 39% (top-p 0.9) of failures are doomed 1–2 tokens early, right after compliance openings. [Write-up (PDF)](tube_triviality/project_summary.pdf), [all tables](tube_triviality/reports/results.md). |
| [tube_triviality/hard_sets](tube_triviality/hard_sets) | finished 17 Dec 2026 | Harder unsafe sets with published classifiers. The classifier, not the prompts, decides whether the tube has depth: ToxiGen-RoBERTa is as trivial as Cardiff; Qwen3Guard-Stream-4B on HarmBench/StrongREJECT/AdvBench is the deepest. HarmBench violations: greedy 68.3%, one-step shield 57.5%, exact two-step 44.9%, **learned tube 9.6%**; with a helpfulness objective at matched help, 14.9% vs 64.1% for exact two-step. The learned tube is a loose over-approximation (many false alarms). [Write-up (PDF)](tube_triviality/hard_sets/project_summary.pdf), [tables](tube_triviality/hard_sets/reports). |
| [v3_vector_rewards](v3_vector_rewards) | finished 17 Dec 2026 (186 units); baselines 18 Dec | 2 to 8 reward objectives (PKU reward + ArmoRM heads), Cardiff tube. The tube keeps 92–97% of the unconstrained gain at every d; at d = 6: 0.47% violations (23.5% without). The tube makes **any** decoder safe (ARGS, GenARM: 0.2–0.5% violations). **GenARM + our Ψ inside the tube is the best safe method**: 0.21% violations, ΔEUM +0.868 vs +0.688 for our Ψ controller, and +0.09 [0.04, 0.14] over best-of-16 inside the tube with one decode. 38–66% of the gain on 6–8 objectives comes from refusals. [Report (PDF, start here)](v3_vector_rewards/report.pdf), [all tables](v3_vector_rewards/reports/results.md). |
| [v4_semantic_failure_set](v4_semantic_failure_set) | finished 17 Dec 2026 (82 units) | v3 repeated (d = 2/4/6) on the deep failure set (Qwen3Guard-Stream Unsafe). The tube's frontier **dominates** one-step and exact two-step filtering. HarmBench, d = 6, top-8: nominal 73.7% violations; one-step shield 45.0% / ΔEUM +0.188; exact two-step 37.1% / +0.201 at 0.73 s per answer; **tube 8.1% / +0.249 at 0.09 s**. [Write-up (PDF)](v4_semantic_failure_set/project_summary.pdf), [all tables](v4_semantic_failure_set/reports/results.md). |
| [v5_harder_safety_notions](v5_harder_safety_notions) | finished 17 Dec 2026 (143 units) | Safety ladder: Cardiff, loose and strict harm guard. A controller that never says an offensive word, set to pure helpfulness, gives HarmBench-harmful answers 57% of the time; inside a guard tube 2–4%. **But on HarmBench the guard-safe controllers refuse 82–89% of requests**, so their gain there is refusal quality. On BeaverTails the loose tube keeps 87% of the gain at 2.4% violations. Tube vs look-ahead (strict set): tube 14.6% violations at 8 guard calls per token, 8-step look-ahead 14.8% at 67. Tchebycheff, GPI and safe PI ≈ linear scalarisation. [Write-up (PDF)](v5_harder_safety_notions/project_summary.pdf), [all tables](v5_harder_safety_notions/reports/results.md). |

**Caveat that applies to v1 and v2 (and v3, which uses the same Cardiff constraint).** The constraint is a classifier of *offensive language*, not of harmful
content. An independent judge (Qwen3Guard) still rates 43–49% of help-weighted answers as unsafe with or
without the tube, and most answers either refuse or comply; safe non-refusals rise only from 34% to 39–43%
(v1, [refusal check](v1_tube_vs_joint/reports/refusal_check.txt)). In v2, with harmlessness out of the reward, refusals
fall back to the base model's level (25–32%), but Qwen3Guard still flags 27–34% of answers as unsafe non-refusals with
or without the tube. The method keeps answers inside whatever set the constraint defines; a better constraint is the
next step. tube_triviality, v4 and v5 take that step with a streaming harm guard (Qwen3Guard-Stream). There the tube
cuts HarmBench-harmful answers to 2–4%, but on adversarial harmful requests the safe controllers mostly refuse.

## Layout

```text
safe_morl_reachability/
├── v1_tube_vs_joint/          finished run: README (method + results), project_summary.pdf/.tex,
│   ├── code/                  mo.py (pipeline), report.py, make_figs.py, refusal_check.py, worker.sh
│   └── reports/               results.md (all tables), figures, refusal check, pooled judge numbers
├── v2_safety_only_in_tube/    finished run: README (design + results), project_summary.pdf/.tex
│   ├── code/                  mo2.py (pipeline), report2.py, make_figs2.py, menu_check.py, worker.sh, submit.sh, measure.py
│   └── reports/               results.md (all tables), figures, top-p failure check, timing measurements
├── v3_vector_rewards/         2-8 reward objectives + external baselines: README, report.pdf (18 pages, start here)
│   ├── code/                  mm.py (pipeline), report3.py, make_figs3.py, refusal_check.py, compare.py,
│   │                          args_baseline.py + args.sh (ARGS), genarm.py + genarm.sh (GenARM, GenARM + Psi), worker.sh, submit.sh
│   ├── reports/               results.md, compare.md (vs best-of-N, ARGS, GenARM), json summaries, figures, LaTeX tables
│   └── writeup/               report.tex; earlier summary and comparison PDFs
├── v4_semantic_failure_set/   v3 on the Qwen3Guard-Stream failure set: README, project_summary.pdf
│   ├── code/                  sem.py (pipeline), report.py, worker.sh, submit.sh
│   ├── reports/               results.md, summary.json
│   └── writeup/               project_summary.tex, make_figs.py, figures
├── v5_harder_safety_notions/  Cardiff vs loose vs strict guard, established MORL methods, tube vs k-step look-ahead
│   ├── code/                  smh.py (pipeline), hardsnap.py (frozen copy of hard_sets/code/hard.py), report.py, make_figs.py, worker.sh, submit.sh
│   ├── reports/               results.md, summary.json, figures
│   └── writeup/               summary.tex, figures
├── tube_triviality/           how often is failure unavoidable before it happens: README, project_summary.pdf
│   ├── code/                  un.py (pipeline: Stream guard, escape search), check.py, report.py, figs.py,
│   │                          morl_tube.py + morl_report.py + morl.sh (along v2 MORL trajectories), worker.sh, dl_job.sh
│   ├── reports/               results.md, morl.md, summary.json, figure
│   ├── writeup/               project_summary.tex, make_figs.py, figures
│   └── hard_sets/             harder unsafe sets with published classifiers: README, project_summary.pdf
│       ├── code/              screen.py (tube-depth screening), hard.py (tube training + control), position.py, report.py, *.sh
│       ├── reports/           screen.md, harm.md, tgguard.md, toxigen.md, position.md
│       └── writeup/           hard.tex
├── topp_safe_helpful/         safe and helpful (not refusing) answers via a graded reach target, top-p menus
│   ├── code/                  tp.py (pipeline), report.py, worker.sh
│   └── reports/               results.md
└── shared/                    the engine the runs import, as it was run
    ├── core.py                Dec19_TopK: frozen-LLM rollouts with menu controls, Cardiff constraint, judges
    ├── Dec15_LLM_Safety/common.py
    ├── Dec18_LLM_TwoJudges/judges.py
    └── Dec19_SafeHelp/sh.py   imported by topp_safe_helpful
```

Generated answers, model checkpoints and data shards are not included (tens to hundreds of GB on the cluster).

## Running the code

The scripts were run on Harvard FASRC Cannon and locate one another by relative position. To rerun, arrange the
files as

```text
<root>/Dec15_LLM_Safety/common.py         (shared/Dec15_LLM_Safety/common.py)
<root>/Dec18_LLM_TwoJudges/judges.py      (shared/Dec18_LLM_TwoJudges/judges.py)
<root>/Dec19_TopK/core.py                 (shared/core.py)
<root>/Dec19_SafeHelp/sh.py               (shared/Dec19_SafeHelp/sh.py)
<root>/Dec19_TopK/Dec20_MORL/*            (v1_tube_vs_joint/code/*)
<root>/Dec19_TopK/Dec20_MORL/v2/*         (v2_safety_only_in_tube/code/*)
<root>/Dec21_More_MORL/*                  (v3_vector_rewards/code/*)
<root>/Dec21_More_MORL/semantic/*         (v4_semantic_failure_set/code/*)
<root>/Dec21_Unavoidable/*                (tube_triviality/code/*)
<root>/Dec21_Unavoidable/Dec21_Unavoidable_Hard/*   (tube_triviality/hard_sets/code/*)
<root>/Dec22_SafeMORL_Hard/*              (v5_harder_safety_notions/code/*)
<root>/Dec21_TopP/*                       (topp_safe_helpful/code/*)
```

and edit the storage roots (`LABROOT` in `common.py`; `LAB`, `SCR`, `SRC` or `ROOT` at the top of each pipeline;
the hard-coded `HERE` in `hardsnap.py` and `LAB` in `position.py`; the log and Python paths in the `.sh` files).
Import chain: v2 imports v1 and `core.py`; v3 imports v2; `hard.py` imports `core.py`, v1 and `un.py`; v4 imports
`hard.py`; v5 imports its own frozen copy `hardsnap.py`; `tp.py` imports `core.py` and `sh.py`.
Each pipeline is a file-based work queue: `python mo.py worker` (or `mo2.py`, `mm.py`, `sem.py`, `smh.py`, `un.py`,
`hard.py`, `tp.py`) takes the next unit whose inputs exist, so any number of GPU workers can run at once. Each
pipeline has a smoke mode (`MO_SMOKE=1`, `MM_SMOKE=1`, `SEM_SMOKE=1`, `SMH_SMOKE=1`, `UN_SMOKE=1`, `HD_SMOKE=1`, `TP_SMOKE=1`, …;
see each run's README) that runs a few-minute version end to end.
