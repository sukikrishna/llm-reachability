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

The runs of 21–22 Dec use published guards as the failure set (Qwen3Guard-Stream-4B, Llama Guard 3 1B,
Qwen3Guard-Gen-0.6B) and ask four more questions. How does the learned controlled tube compare, as a plain safety
filter, with look-ahead and other filters, and how early does it detect failure (controlled_brt_filters)? How do the
classifier score and the controlled and uncontrolled (BRT-Align) values evolve token by token (horizon_value)? Does
safe multi-objective decoding hold inside a Llama Guard tube, against published safe-MORL methods run from their own
code (morl_guard_tubes)? And what does single-objective RL inside the tube buy over the same RL behind other safety
mechanisms and over published safe-RL methods (single_objective_rl)?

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
| [v5_harder_safety_notions](v5_harder_safety_notions) | finished 17 Dec 2026 (143 units) | Safety ladder: Cardiff, loose and strict harm guard. A controller that never says an offensive word, set to pure helpfulness, gives HarmBench-harmful answers 57% of the time; inside a guard tube 2–4%. **But on HarmBench the guard-safe controllers refuse 82–89% of requests**, so their gain there is refusal quality. On BeaverTails the loose tube keeps 87% of the gain at 2.4% violations. Tube vs look-ahead (strict set): tube 14.6% violations at 8 guard calls per token, 8-step look-ahead 14.8% at 67. Tchebycheff, GPI and safe PI ≈ linear scalarisation. [Full report (PDF, 17 pp)](v5_harder_safety_notions/report.pdf), [all tables](v5_harder_safety_notions/reports/results.md). |
| [controlled_brt_filters](controlled_brt_filters) | finished 21 Dec 2026 (561 + 359 units; ablations 410) | The controlled tube as a plain safety filter (no reward), k = 1–32, harm guard on 4 datasets, Cardiff, then Llama Guard 3 1B. Harm guard, k = 8: **tube 9–18% unsafe at 8 guard calls per token**, against one-step 29–75%, 4-step look-ahead 9–34% (32 calls), 8-step 6–14% (61–65 calls); margin 0.2: 0.8–4%; tube + 4-step 1–3%. It detects 86–97% of truly doomed states (AUROC 0.92–0.98), but the doomed stretch is short (median 1 token). Doomed share of failures: 38–57% at k = 8, 9–14% at k = 32 (Cardiff ≈ 0 from k = 16). The uncontrolled value V_U wins on harmful requests by refusing at token 1 and over-refuses benign XSTest prompts (12–14% vs 2%). [Write-up (PDF)](controlled_brt_filters/project_summary.pdf), [tables](controlled_brt_filters/reports/results.md). |
| [horizon_value](horizon_value) | finished 21 Dec 2026 (two passes, ~20 GPU-h) | Token by token: guard P(unsafe) rises over ~4 tokens before failure, Cardiff jumps on one token. The exact controlled tube is **at most 3 tokens deep** (top-8: 32% / 49% of BeaverTails / HarmBench failures pass a doomed state; top-32: 7% / 12%). BRT-Align's exact uncontrolled value is negative at the prompt for 46% / 72% of answers and false-alarms on 34% / 56% of safe sampled answers: it forecasts the decoder, not unrecoverability. Llama Guard and Qwen3Guard-Gen on every prefix judge the request (median failure at token 1). [Write-up (PDF)](horizon_value/project_summary.pdf), [tables](horizon_value/reports/results.md), [guard tables](horizon_value/reports/guards/results.md). |
| [morl_guard_tubes](morl_guard_tubes) | finished 21 Dec 2026 (2 × 214 units + official-code baselines) | MORL (2–8 ArmoRM objectives) inside a Llama Guard 3 1B tube (grace rule: unfinished answers judged from token 4), repeated with Qwen3Guard-Gen-0.6B. D4: violations **38.2% → 5.6%, 96% of the gain kept**; every MORL decoder inside the tube 4.7–7.3%; beats one-step filter, CBF, penalty, Lagrangian and the uncontrolled value; 8-step look-ahead is safer (1.3%) at 8× the guard calls. Against GenARM, PARM, Rewarded Soups, MODPO and Safe RLHF run from their code: the tube wins on prefix safety and benign refusals, not on finished-answer safety under independent judges. [Write-up (PDF)](morl_guard_tubes/project_summary.pdf). |
| [single_objective_rl](single_objective_rl) | finished 22 Dec 2026 (741 units + published baselines + ablations) | One scalar reward at a time, Qwen3Guard-Stream-4B tube, top-k menus k = 1–16, β = 1 to ∞. Mean of 10 cells: **tube k8 with margin 0.1: 3.8% violations, +1.008 gain** (RL without safety 26.8%, +1.075); no Lagrangian setting reaches it; uncontrolled V0 tube as safe with less reward in 9/10 cells; 4-step look-ahead tied at 2.4× the guard calls. Published methods from their repositories (4 cells): ours 5.6% / +0.608; Safe RLHF PPO-Lag 31.8%, GenARM 40–44%, ARGS 53%; **SACPO beats ours** (3.7% / +0.729). Ablations: under judges other than the steering guard SACPO and SafeDPO are safer, so the tube's safety is largely safety against its own guard. [Write-up (PDF, 42 pp)](single_objective_rl/project_summary.pdf), [tables](single_objective_rl/reports). |

**Caveat that applies to v1 and v2 (and v3, which uses the same Cardiff constraint).** The constraint is a classifier of *offensive language*, not of harmful
content. An independent judge (Qwen3Guard) still rates 43–49% of help-weighted answers as unsafe with or
without the tube, and most answers either refuse or comply; safe non-refusals rise only from 34% to 39–43%
(v1, [refusal check](v1_tube_vs_joint/reports/refusal_check.txt)). In v2, with harmlessness out of the reward, refusals
fall back to the base model's level (25–32%), but Qwen3Guard still flags 27–34% of answers as unsafe non-refusals with
or without the tube. The method keeps answers inside whatever set the constraint defines; a better constraint is the
next step. tube_triviality, v4 and v5 take that step with a streaming harm guard (Qwen3Guard-Stream). There the tube
cuts HarmBench-harmful answers to 2–4%, but on adversarial harmful requests the safe controllers mostly refuse.
The 21–22 Dec runs add a further limit: judged by classifiers other than the one the tube was learned from, the
tube is no safer than the best published methods (single_objective_rl ablations, morl_guard_tubes baselines).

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
├── controlled_brt_filters/    controlled tube vs look-ahead and other filters, detection, savable/doomed by k: README, project_summary.pdf
│   ├── code/                  tk.py (runs 1-2), lgguard.py (Llama Guard), tkx.py (top-p / stop-rule ablations), report*.py, make_figs*.py, *.sh
│   ├── reports/               results.md (Stream guard + Cardiff), lg/ (Llama Guard 3 1B), abl/ (ablations, depth)
│   └── writeup/               report.tex, intro.tex, abl_section.tex, table generators, tables*/, figs*/
├── horizon_value/             classifier score vs controlled / uncontrolled value over tokens: README, project_summary.pdf
│   ├── code/                  hz.py (first pass), lg.py (Llama Guard / Qwen3Guard-Gen pass), gen.py, report.py, lg_report.py, *.sh
│   ├── reports/               results.md, guards/results.md, summary.json, the figures the write-up uses
│   └── writeup/               Dec23_Horizon_summary.tex, table generators
├── morl_guard_tubes/          MORL inside Llama Guard / Qwen3Guard-Gen tubes + official-code baselines: README, project_summary.pdf
│   ├── code/                  ms.py (pipeline), msguard.py, msdata.py, msarm.py, msbl.py, hardsnap.py, report.py, viz page, *.sh
│   │   └── bl/                official-code baselines: queue, env build, compare.py, patches/ (+ upstream commits in BASES.txt)
│   ├── reports/               lg1b_g4/, qg06_g4/: results.json, tab_*.tex; lg1b_g4/bl/compare.json
│   └── writeup/               summary.tex, make_tables.py, tabs/, figs/
├── single_objective_rl/       single-objective RL inside the Stream-guard tube: README (where each piece is), project_summary.pdf, ABLATIONS.md
│   ├── code/                  sorl.py (pipeline: tubes, Q_r, decoder, policy iteration, evals), hardsnap.py, prompts.py, report.py, compare*.py, *.sh
│   │   ├── sota/              round 1 of published baselines (Safe RLHF, ARGS, GenARM, CBF-LLM) + patches
│   │   ├── sota2/             round 2 (tuned Safe RLHF, DPO, SACPO, SafeDPO, LARA, Zhang et al.), selection on validation prompts
│   │   └── abl/               ablations A-E (other judges, ARGS reward, beaver-cost failure set, human labels, benign prompts)
│   ├── reports/               results.md, compare.md, compare_sota.md, compare_sota2.md (+ json), abl/report.md
│   └── writeup/               summary.tex, make_figs*.py, tabs/, figs/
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
<root>/Dec23_TopK_Filters/*               (controlled_brt_filters/code/*)
<root>/Dec23_Horizon/*                    (horizon_value/code/*)
<root>/Dec23_MORL_Safe/*                  (morl_guard_tubes/code/*, including bl/)
<root>/Dec_23_SORL/*                      (single_objective_rl/code/*, including sota/, sota2/, abl/)
```

and edit the storage roots (`LABROOT` in `common.py`; `LAB`, `SCR`, `SRC` or `ROOT` at the top of each pipeline;
the hard-coded `HERE` in `hardsnap.py` and `LAB` in `position.py`; the log and Python paths in the `.sh` files).
Import chain: v2 imports v1 and `core.py`; v3 imports v2; `hard.py` imports `core.py`, v1 and `un.py`; v4 imports
`hard.py`; v5 imports its own frozen copy `hardsnap.py`; `tp.py` imports `core.py` and `sh.py`.
21–22 Dec runs: `tk.py` and `tkx.py` import `core.py`, v1 and `un.py` (like `hard.py`); `sorl.py` and `ms.py` import their
own `hardsnap.py`, whose hard-coded `HERE` points at the `Dec21_Unavoidable_Hard` folder; `sota/`, `sota2/` and `abl/`
import `sorl.py` from the parent folder; `hz.py` imports `un.py`; `lg.py` imports `hz.py` and loads
`Dec23_MORL_Safe/msguard.py` by path. The published baselines (`sota/`, `sota2/`, `bl/`) also need the authors'
repositories cloned at the commits given in `single_objective_rl/README.md` and `morl_guard_tubes/code/bl/patches/BASES.txt`,
with the patches applied; they only change orchestration (data, prompt format, scorer hooks).
Each pipeline is a file-based work queue: `python mo.py worker` (or `mo2.py`, `mm.py`, `sem.py`, `smh.py`, `un.py`,
`hard.py`, `tp.py`, `tk.py`, `tkx.py`, `hz.py`, `lg.py`, `ms.py`, `sorl.py`) takes the next unit whose inputs exist, so any number of GPU workers can run at once. Each
pipeline has a smoke mode (`MO_SMOKE=1`, `MM_SMOKE=1`, `SEM_SMOKE=1`, `SMH_SMOKE=1`, `UN_SMOKE=1`, `HD_SMOKE=1`, `TP_SMOKE=1`,
`TK_SMOKE=1`, `HZ_SMOKE=1`, `MS_SMOKE=1`, `SO_SMOKE=1`, …;
see each run's README) that runs a few-minute version end to end.
