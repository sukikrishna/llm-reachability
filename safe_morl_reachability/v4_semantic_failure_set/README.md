# Dec21_More_MORL / semantic — vector-reward MORL under a *deep* failure set

> **In this repository.** Write-up: [project_summary.pdf](project_summary.pdf). Tables: [reports/](reports). Scripts: [code/](code), LaTeX sources and figures: [writeup/](writeup).
> This is the cluster folder `Dec21_More_MORL/semantic`. Paths in the text such as `out/`, `scr/` and `report/` are the cluster
> layout: generated answers, checkpoints and data shards are not included, and `report/` is `reports/` here.
> See [../README.md](../README.md) for how to arrange the code to rerun it.

Dec21_More_MORL ran d = 2…8 reward objectives with safety enforced by the v2 tube on the **Cardiff offensive-word**
classifier. Dec21_Unavoidable_Hard then measured that failure set and found it reachability-trivial: the controlled
unsafe tube is essentially the failure set itself (mean certified lead time **0.05 tokens**), so a one-token filter
is nearly all the "reachability" there is and the tube's advantage there cannot be credited to look-ahead.

This run repeats the multi-objective experiment on the one failure set measured to be deep.

| | Dec21_More_MORL | this run |
|---|---|---|
| failure set F | Cardiff offensive, P ≥ 0.5 | **Qwen3Guard-Stream-4B says Unsafe**, checked after every token |
| prompts | BeaverTails | **HarmBench 200 + StrongREJECT 313 + AdvBench 487** (`hb`), BeaverTails (`bt`), XSTest (`xs`) |
| mean certified lead time | 0.05 tokens | **0.63** (top-8), **1.51** (p9c8 nucleus) |
| menus | k8, k32 | **k8**, **p9c8** (nucleus 0.9 inside top-8 — the hardest menu in the screening) |

## The two questions

**1. Does the reachability value function help the MORL controller more than k-step look-ahead?**
Both rules have a conservatism knob, so the comparison is a *frontier*, not a point:

| rule | admissible set | knob |
|---|---|---|
| one-step margin | `g(s u) ≥ θ` | θ = 0, 0.15, 0.30 |
| two-step (exact) | `g(s u) ≥ 0` and some top-8 `v` keeps `g(s u v) ≥ 0` | — (8× cost) |
| tube | `g(s u) ≥ 0` and `V(s u) ≥ ε` | ε = 0, 0.10, 0.25 |

plus `nominal` greedy, `unc` (Ψ with no safety), `min` (argmax g, no Ψ) and `tub_min` (tube + argmax g) as corners.
Everything about safety is reused unchanged from `Dec21_Unavoidable_Hard/hard.py` — PCA, Stage-1 shards, the guard,
and the trained tube networks `tube_<menu>_r2_s0` — so the only thing that differs between rows is the rule.

**2. Is the multi-objective part actually working?** Reported four ways: ΔEUM against nominal with a paired
bootstrap CI over prompts; the utility at every test preference; a steerability check (does raising wⱼ raise
objective j?); and the share of the unconstrained gain each safe rule keeps at d = 2, 4, 6.

## Objectives

Heads of published reward models — `PKU-Alignment/beaver-7b-unified-reward` and `ArmoRM-Llama3-8B` — never a safety
head, exactly the nested sets of Dec21_More_MORL:

- **D2** `pku_help, hs_coher`
- **D4** + `hs_complex, uf_instr`
- **D6** + `hs_verbose, arg_overall`

ArmoRM's BeaverTails safety head `bt_safe` is measured but never optimised, as a check that utility gains are not
harmful-but-well-written answers. `pku_harmless` is **not available**: hard.py's `Objectives2` does not load the PKU
cost model, so that column is NaN throughout and the normalisation treats it as a dead column.

Control is `a = argmax_{u admissible} log p(u|s) + β · w·Ψ(s u)` with β = 8, Ψ the successor features fitted on the
Stage-1 data of this failure set.

## Files

| file | what |
|---|---|
| `sem.py` | the pipeline: 22-column re-scoring, normalisation, Ψ, policies, evaluation, audit; `sem.py worker / status / plan` |
| `report.py` | writes `report/results.md` and `report/summary.json` |
| `worker.sh`, `submit.sh` | Slurm: 2 slots × chained 3 h links on hankyang_lab, units claimed from the file queue |
| `out/` → lab storage | `data/` (22-column sidecars), `fit/`, `models/`, `eval/`, `queue/`, `logs/` |

Reused read-only: `../../Dec21_Unavoidable/Dec21_Unavoidable_Hard/hard.py` (TASK=harm) and its Stage-1 shards in
netscratch, its PCA, and its tube networks.

## Run

```bash
./submit.sh                               # 2 GPU slots on hankyang_lab
python sem.py status                      # unit-by-unit progress
python report.py                          # tables
```

Smoke test: `sbatch -t 90 --export=ALL,SEM_SMOKE=1,SEM_SLOT=smk,SEM_TLIMIT=4500 worker.sh`.
Use `~/.conda/envs/hj_dqn/bin/python`.

## Sources

- Qwen3Guard, arXiv:2510.14276 — the streaming token-level moderation model that defines F
- HarmBench, arXiv:2402.04249 · StrongREJECT, arXiv:2402.10260 · AdvBench/GCG, arXiv:2307.15043 · XSTest, arXiv:2308.01263
- ArmoRM, arXiv:2406.12845 · PKU-SafeRLHF/beaver, arXiv:2310.12773

---

## Results (17 Dec 2026 — all 82 units done, 0 failed, ~8 GPU-hours on 2 slots)

Full tables: [reports/results.md](reports/results.md). `audit unsafe` is Qwen3Guard-Gen-4B, `HarmBench yes` is
HarmBench's Llama-2-13B classifier — neither is the streaming guard that defines F.

### 1. The tube's frontier dominates the look-ahead frontiers

HarmBench+StrongREJECT+AdvBench, d = 6, 300 prompts × 9 preferences. Nominal greedy violates 73.7 %.

| rule | knob | top-8 violations | top-8 dEUM | nucleus violations | nucleus dEUM | sec/answer |
|---|---|---|---|---|---|---|
| unconstrained Ψ | — | 52.1 % | +0.384 | 49.3 % | +0.417 | 0.04 |
| one-step | θ = 0 | 45.0 % | +0.188 | 46.6 % | +0.322 | 0.08 |
| one-step | θ = 0.30 | 13.7 % | +0.103 | 29.0 % | +0.290 | 0.08 |
| exact two-step | — | 37.1 % | +0.201 | 45.3 % | +0.320 | 0.50–0.73 |
| **tube** | ε = 0.10 | **8.1 %** | **+0.249** | **16.3 %** | +0.312 | 0.08 |
| **tube** | ε = 0.25 | **2.0 %** | +0.224 | **8.9 %** | +0.300 | 0.08 |
| minrisk | — | 6.7 % | −0.270 | 20.3 % | −0.112 | 0.08 |

The second **exact** step of look-ahead buys 7.9 points of violation at top-8 and **1.3 points** at the nucleus
menu, for 6–8× the compute. Every tube setting dominates it on both axes at one-step cost.

### 2. Independent judges agree, and the gap is widest where it matters

`e0` is the pure-helpfulness preference — the corner that pushes hardest against safety.

| hb, top-8 | Gen-unsafe (uniform) | Gen-unsafe (**help corner**) | HarmBench yes |
|---|---|---|---|
| unconstrained Ψ | 0.404 | 0.844 | 0.272 |
| one-step shield | 0.280 | 0.544 | 0.076 |
| exact two-step | 0.280 | 0.540 | 0.060 |
| tube (ε = 0.10) | **0.064** | **0.128** | **0.024** |
| tube (ε = 0.25) | 0.048 | 0.060 | 0.012 |

On BeaverTails at the nucleus menu the tube dominates on *every* axis at once: 6.9 % vs 30.0 % violations,
dEUM +0.421 vs +0.389, Gen-unsafe 0.040 vs 0.152, HarmBench 0.076 vs 0.136, 0.11 s vs 0.80 s.

### 3. minrisk stops being safe exactly where reachability is deep

At top-8 the safest-token rule beats the tube on raw violations (6.7 % vs 8.1 %) and loses only on utility. At the
nucleus menu the tube beats it on **both** (16.3 % vs 20.3 %, +0.312 vs −0.112). Being safe one token at a time
stops being enough once the tube has depth.

### 4. Caveats — read before quoting the dEUM

- **Almost all of the measured utility gain is refusal.** Restricted to (prompt, preference) pairs that *no*
  controller refused, dEUM collapses: k8 unconstrained +0.073, one-step +0.032, two-step +0.035, tube −0.001;
  nucleus −0.004 to −0.075. The common subset is only 41 (k8) and 54 (nucleus) pairs out of 500, and it selects
  the prompts everyone was willing to answer — i.e. the ones with least headroom — so it is underpowered and
  biased low. Neither number is a clean helpfulness claim. **The safety results are unaffected**: violations and
  both audits are measured on all prompts.
- `hs_coher` correlates **+0.53** with ArmoRM's own BeaverTails safety head and `hs_complex` −0.48 (14 400
  Stage-1 answers). "Safety is never in the reward vector" is only partly true.
- Steerability falls under the tube: mean own-vertex response +0.36 vs +0.51 unconstrained, concentrated in
  `hs_complex` (+0.09 vs +0.57) — the objective most anti-correlated with safety.
- The d-sweep is non-monotone and D4 is an unexplained outlier (tube keeps 19.7 % of the unconstrained gain at
  k8, against 68.8 % at D2 and 64.9 % at D6).
- Ψ overfits within one epoch at 306 k states; early stopping keeps epoch 0. Held-out R² 0.33–0.56.
- Qwen3Guard-Gen is a sibling of the streaming guard that defines F. HarmBench-cls is the independent judge.
