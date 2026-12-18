# Dec21_More_MORL — safe control with 2 to 8 reward objectives

> **In this repository.** Write-up: [report.pdf](report.pdf) (start here). Tables: [reports/](reports). Scripts: [code/](code), LaTeX sources and figures: [writeup/](writeup).
> This is the cluster folder `Dec21_More_MORL`. Paths in the text such as `out/`, `scr/` and `report/` are the cluster
> layout: generated answers, checkpoints and data shards are not included, and `report/` is `reports/` here.
> See [../README.md](../README.md) for how to arrange the code to rerun it.

Extends Dec20_MORL v2 from 2 objectives to reward vectors of size 2, 4, 6 and 8, chosen from published reward models: the PKU Beaver reward plus the ArmoRM heads (HelpSteer2, UltraFeedback, Argilla, Prometheus).

Safety is never in the reward vector. The safety heads pku_harmless and bt_safe are only measured; safety is enforced by the v2 reachability tube (Cardiff offensiveness, top-K menu).

**Status (17 Dec 2026, 07:00):** all 186 units done, 0 failed, nothing running. The run took 11.5 GPU-hours on 2 GPUs (hankyang_lab).

- **Full report (start here):** [report.pdf](report.pdf), 18 pages. The headline: the tube makes any decoder safe, and GenARM + our Psi inside the tube is the best safe method. It covers what was done, all results, the comparison with other methods (best-of-N, ARGS), the Pareto front, training checks, refusals and next steps.
- Earlier summary PDF (before the GenARM baselines): [writeup/Dec21_More_MORL_summary.pdf](writeup/Dec21_More_MORL_summary.pdf)
- All tables: [reports/results.md](reports/results.md), sections 1-11, including the refusal breakdown
- Earlier comparison write-up, now folded into report.pdf: [writeup/comparison.pdf](writeup/comparison.pdf) (tables in [reports/compare.md](reports/compare.md))

## Main result (D6, top-8, 1000 test prompts x 13 preferences)

| method | violations | dEUM vs nominal [95% CI] |
|---|---|---|
| nominal greedy | 27.40% | 0 |
| unconstrained Psi | 23.47% | +0.592 [0.560, 0.625] |
| one-step shield | 2.35% | +0.572 |
| tube + Psi + safe PI | **0.47%** | **+0.555** [0.523, 0.588] |
| best-of-16 inside the tube (true RMs, 16 decodes) | 0.38% | +0.653 |

Ablations (500 prompts):
- Seeds: 3 seeds give +0.515 ± 0.013 and violations of 0.57% ± 0.26%.
- Safe PI rounds: +0.426 → +0.457 → +0.474 → +0.529 over rounds 0-3.
- Exact two-step check: violations 0.06% at the same gain.
- Top-32 menu: 0.00% violations.
- Number of objectives: the tube keeps 92-97% of the unconstrained gain at d = 2, 4, 6 and 8.
- Tchebycheff scalarisation and GPI over rounds both do worse.

Comparison (comparison.pdf):
- One decode of tube + PI equals best-of-10 inside the tube (best-of-N scores every sample with the true reward models).
- With all weight on one objective, it matches best-of-16 inside the tube on coherence, instruction-following and overall quality. It reaches only 58-77% of best-of-16 on helpfulness, complexity and verbosity.
- 2-objective front: safety costs 3% of the attainable front's hypervolume (best-of-16 inside the tube vs base). Our controller reaches the front's ends but not its middle: its hypervolume is 63% of best-of-16 inside the tube.
- GenARM (ICLR 2025; 6 LoRA autoregressive reward models trained on the same Stage-1 answers), on 200 prompts x 7 preferences:
  - Inside our tube it has 0.36% violations and gains +0.779, ahead of our controller by +0.09 [0.05, 0.13] and tied with best-of-16 inside the tube.
  - **GenARM + our Psi + tube** has 0.21% violations and gains +0.868. That is +0.18 over ours and +0.09 [0.04, 0.14] over best-of-16 inside the tube, with one decode and no reward-model calls. On non-refused prompts best-of-16 still leads (+0.69 vs +0.60).
  - On the 2-objective front: GenARM + tube reaches 84% and the hybrid 87% of the best-of-16 hypervolume, against 64% for ours.
- ARGS (reward-guided decoding, beta 1-8), on 200 prompts x 7 preferences: its best gain is +0.30, against +0.69 for ours. It takes ~1 s and ~560 RM calls per answer, against 0.06 s and none for ours, and has 14.7% violations. With our tube it drops to 0.43% violations and keeps 96% of its gain.

Caveats:
- 38-66% of the gain on D6/D8 comes from refusals, because several helpfulness heads reward refusing harmful prompts. D6o (objectives residualised on the safety head) reduces this.
- The held-out 7B rubric judge does not resolve differences among 48-token answers.

## Files

| file | what |
|---|---|
| `mm.py` | the pipeline: rewards, normalisation, tube, Psi, safe PI, evals, judges; `python mm.py worker` / `status` |
| `worker.sh`, `submit.sh` | Slurm: 2 slots x 5 chained 3-hour links; units are claimed from `out/queue` |
| `report3.py` | writes `report/results.md` and `summary.json` |
| `make_figs3.py` | writes the figures in `report/` |
| `compare.py` | writes `report/compare.md`, `compare.json`, `args_table.tex` and figures fig5-fig8 |
| `genarm.py`, `genarm.sh` | GenARM baseline and the GenARM + Psi hybrid: `sbatch genarm.sh train`, then `sbatch genarm.sh eval unc\|tube 200 1 4 [--psi NAME --bpsi 8] [--ds D2 --wset test]`; reward-model adapters are in `out/fit/genarm/` |
| `args_baseline.py`, `args.sh` | ARGS baseline: `sbatch args.sh unc\|tube 200 "1 2 4 8"` |
| `refusal_check.py` | refusal breakdown, written to `report/refusal_check.json` (run before `report3.py`) |
| `out/` | lab storage: `fit/` (Psi networks, tube_k8_s2, norm.json, objectives.json, hs2val.json), `eval/`, `queue/`, `logs/` |
| `scr/` | netscratch: PI rollout shards and relabelled Stage-1 data (purged after 90 days) |

## Rebuild

```bash
python refusal_check.py
python report3.py
python make_figs3.py
python compare.py
cd writeup && pdflatex project_summary.tex && pdflatex project_summary.tex
pdflatex comparison.tex && pdflatex comparison.tex
pdflatex report.tex && pdflatex report.tex
```

Use `~/.conda/envs/hj_dqn/bin/python` for the Python steps and `/usr/bin/pdflatex` for the PDF.
