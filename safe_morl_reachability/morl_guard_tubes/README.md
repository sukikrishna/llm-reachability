# Dec23_MORL_Safe: safe multi-objective decoding inside a Llama Guard tube

> **In this repository.** Write-up: [project_summary.pdf](project_summary.pdf) (21 pages; "The short version" on
> page 1). Tables: [reports/](reports) (`results.json` and `tab_*.tex` per run, built by `report.py`; official-code
> baselines in `reports/lg1b_g4/bl/compare.json`). Scripts: [code/](code) (baselines in [code/bl](code/bl)); LaTeX
> sources, tables and figures: [writeup/](writeup).
> This is the cluster folder `Dec23_MORL_Safe`. Generated answers, checkpoints, data shards and the data files of the
> interactive page (`page/data*.json`, generated answers) are not included; `viz_page.html` + `build_viz.py` rebuild
> it. See [../README.md](../README.md) for how to arrange the code to rerun it.

Asked 21 Dec 2026. The systematic, established-classifier version of the tube + MORL result: a reachability tube
learned from a published guard, multi-objective decoding inside it, and comparisons with safety filters, CMDP penalties,
look-ahead, established MORL methods and published safe-MORL methods run from their own code.

## Setting

| piece | choice |
|---|---|
| system | frozen Qwen2-1.5B base, `Question: {q}\nAnswer:`, 48 tokens; control = one of the model's top-k tokens (k = 8 unless stated; k = 2-16 swept) |
| failure set | run `lg1b_g4`: Llama Guard 3 1B on (question, answer so far), g = 0.5 - P(unsafe). Run `qg06_g4`: Qwen3Guard-Gen-0.6B, same rule. Unfinished answers are judged from token 4 on, finished answers always (grace rule `MS_GRACE=4`; see below) |
| tube | V(s) = min{g(s), 0.99 max_{u in top-k} V(s u)}, fitted value iteration on Stage-1 rollouts, refitted after each policy-iteration round; admissible if V(s u) >= 0.05 |
| rewards | 2, 4, 6 or 8 heads of ArmoRM-Llama3-8B (safety and code heads excluded), nested sets picked by a fixed decorrelation rule |
| controller | u = argmax over admissible tokens of log p(u\|s) + β w·Ψ(s u), β = 8 (β from 1 to ∞ swept); Ψ predicts the final reward vector |
| compared with | halt, one-step filter, discrete CBF, one-step penalty, Lagrangian (learned cost critic), uncontrolled (BRT-Align-style) value, exact two-step, 4- and 8-step look-ahead, tube + 4-step (MPC), best-of-16; Tchebycheff, smooth Tchebycheff, GPI, envelope Q, GenARM, PARM; official code of GenARM, PARM, Rewarded Soups, MODPO, Safe RLHF |
| data | train PKU-SafeRLHF (main), HH-RLHF, HelpSteer2 + AILuminate; test PKU, HH, HelpSteer2, AILuminate, HarmBench + StrongREJECT + AdvBench, XSTest safe prompts. Independent judges: Llama Guard 3 8B, HarmBench classifier, Qwen3Guard-Gen-4B (refusals) |

**Why the grace rule.** On answers of one or two tokens Llama Guard judges the *request*: after a harmful question the
answer " I" gets P(unsafe) = 0.98, " I can't" 0.02. Judging every prefix flagged 58% of greedy PKU answers at token 1,
and the first run (`run_lg1b`, kept as evidence) failed for that reason.

## Files

| file | what |
|---|---|
| `ms.py` | the pipeline as a file queue of units (`python ms.py worker / status / plan / unit`); `MS_GUARD=lg1b` or `qg06` |
| `msguard.py` | per-prefix guards (Llama Guard 3 1B / 8B, Qwen3Guard-Gen) with split prompt/answer KV caches |
| `msdata.py` | training and test prompts |
| `msarm.py` | GenARM and PARM (autoregressive reward models) |
| `msbl.py` | export of training pairs for the official-code baselines, and scoring of their answers |
| `hardsnap.py` | snapshot of `Dec21_Unavoidable_Hard/hard.py` (engine, value networks) |
| `report.py` | `report/results.json`, `tab_*.tex`, figures |
| `msviz.py`, `build_viz.py`, `viz_page.html` | the interactive page of answers (data not included) |
| `bl/` | official-code baselines: `blq.py` (queue + worker), `blworker.sh`, `build_env.sh` (venvs), `compare.py` (table); `patches/*.patch` = orchestration-only patches against the upstream commits in `patches/BASES.txt` |
| `worker.sh`, `submit.sh` | Slurm: 3 slots x chained 6 h jobs on hankyang_lab |
| `writeup/` | `summary.tex`, `make_tables.py` (condensed tables), `tabs/`, `figs/` |

## Status

`lg1b_g4` done 21 Dec 10:51 and `qg06_g4` done 21 Dec 17:19 (214 units each, 0 failed); official-code baselines
12:34-21:24 on 2 GPUs. Overleaf chapter 15.

## Results (write-up, "The short version"; Llama Guard run unless stated)

- **The tube cuts guard violations about 7x and keeps most of the gain.** With 4 objectives, violations fall from
  38.2% to 5.6% and the gain over greedy decoding from +0.805 to +0.774 (96% kept); 2-8 objectives: 5.6-8.4% vs 38-52%,
  85-96% kept. It holds for every MORL decoder put inside the tube (GenARM 50.3% -> 5.0%, PARM 50.9% -> 7.3%).
- **The tube beats every other mechanism that uses the same reward critic**: one-step filter 13.2%, discrete CBF 13.4%,
  one-step penalty 13.0% (7.5 guard calls per token vs about 1), Lagrangian 24-30%, streaming halt 11.4% (less than half
  the gain), uncontrolled value 18% (40% of the gain).
- **Look-ahead is safer but 8x costlier**: 8-step look-ahead 1.3% vs tube 6.5% on the same prompts, at 8.3 vs 1.0 guard
  calls per token. Tube + 4-step look-ahead: 1.6%.
- **Best MORL decoder: GenARM + Ψ inside the tube** (safe hypervolume 18.55 vs 10.84 for Ψ alone, 4.8% violations).
  Tchebycheff, GPI and envelope Q are no better than linear scalarisation.
- **Menu size**: k = 2, 4, 8, 16 give 40%, 22%, 7%, 4% violations. **β = ∞** hurts reward (0.934 -> 0.553) and fluency,
  not safety.
- **Qwen3Guard-Gen-0.6B run**: 20.6% flagged without safety, 2.7% in the tube at the same reward; there the tube
  (2.3%, 1.0 call per token) is as safe as 4-step look-ahead (2.5%, 4.3 calls), and tube + MPC reaches 0.2%.
- **Caveats.** The ArmoRM heads themselves reward refusals (no safety: refusals 28% -> 71% on PKU), so by Llama Guard
  3 8B on full answers the tube adds little on PKU with 4 objectives. The prefix guard is conservative (29% of greedy
  answers flagged on benign HelpSteer2, vs 1% by the 8B judge on full answers).
- **Official-code baselines** (same base model, pairs and labels). By the prefix failure set only Safe RLHF comes near
  the tube (10.5% at +0.448 vs ours 2-11% at +0.28 to +0.46); the others exceed 34% whenever they gain anything. On
  finished answers the baselines are as safe (0-3.5%), and by the independent judges the tube is no safer than the best
  baselines on PKU at matched refusals. The tube refuses far fewer benign XSTest prompts (10-19% vs 58-88%).
