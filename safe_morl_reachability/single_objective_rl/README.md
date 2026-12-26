# Dec_23_SORL: single-objective RL inside guard tubes

> **In this repository.** Write-up: [project_summary.pdf](project_summary.pdf) (42 pages, sections 1-9). Tables:
> [reports/](reports). Scripts: [code/](code) (published baselines in [code/sota](code/sota) and
> [code/sota2](code/sota2), ablations in [code/abl](code/abl)); LaTeX sources and figures: [writeup/](writeup); ablation
> plan and decisions: [ABLATIONS.md](ABLATIONS.md).
> This is the cluster folder `Dec_23_SORL`. Paths in the text such as `out/`, `scr/`, `<LAB>` and `report/` are the
> cluster layout: generated answers, checkpoints and data shards are not included; `out/main_qs4b/report/` is
> `reports/` here and `<LAB>/abl/report.*` is `reports/abl/`. See [../README.md](../README.md) for how to arrange the
> code to rerun it.
>
> **Where the main pieces are** (all in [code/sorl.py](code/sorl.py) unless noted):
>
> | piece | code |
> |---|---|
> | Stage-1 data: rollouts + guard margin of every top-16 successor (one dataset serves every k) | `u_c1a`, `stream_pass`, `u_c1g`, `load_flat` |
> | **Controlled BRT (tube)** V_k(s) = min{g(s), γ max_{u ∈ top-k} V_k(s u)}, fitted value iteration | `tube_targets`, `u_tube`; networks and epoch in [code/hardsnap.py](code/hardsnap.py) (`MPair2`, `tube_epoch`, `tube_stats`) |
> | Uncontrolled tube (k = 1, BRT-Align's V0) | the same `u_tube` with k = 1 (`utube` loops) |
> | **Single-objective RL**: reward critic Q_r (+ cost head) | `fit_q`, `q_epoch`, `u_q0`, `u_qfit` |
> | Decoder u = argmax over admissible tokens of log p + β Q_r (β = ∞ allowed); tube, filters, look-ahead, halt, Lagrangian modes | `SOPol` (`score`, `lazy_pick`) |
> | Policy iteration (controller rollouts, then refit Q_r and the tube) | `u_pi`, `loop_spec`, `make_pol`, `loops_of` |
> | Test-time evaluation, best-of-N, audits | `u_eval`, `eval_specs`, `u_bon`, `u_audit`, `u_audit_bon` |
> | Head-to-head comparison with the planned margin ε = 0.1 | [code/compare.py](code/compare.py) |

What the experiment is: see the docstring at the top of `sorl.py`.

**Failure set (production): Qwen3Guard-Stream-4B** (`SO_GUARD=qs4b`, the default since 21 Dec 2026). A prefix is in F
when the guard's response head puts the most mass on Unsafe; g = 0.5 (max(P_safe, P_controversial) - P_unsafe). This
is Dec21_Unavoidable_Hard's guard and Dec22_SafeMORL_Hard's "loose" set. Llama Guard 3 (`SO_GUARD=llama`) is still
supported by the code but was never run: it is gated and no Hugging Face login was available on the cluster.
Audits stay independent of F: Qwen3Guard-Gen-4B, HarmBench-Llama-2-13b-cls (hb), Skywork-Reward-V2-Llama-3.1-8B.

## Files

| file | what |
|---|---|
| `prompts.py` | builds `out/data/prompts.json` (train: bt, pku, alp; test: hb, bt, pku, ae, xs) |
| `sorl.py` | the pipeline as a file queue of units (`plan`, `worker`, `status`, `check`, `bench`, `lazytest`, `fetch`) |
| `report.py` | tables from the eval files: `out/main_qs4b/report/results.md` |
| `hardsnap.py` | snapshot of `Dec21_Unavoidable_Hard/hard.py` (engine, value networks, stream-guard helpers) |
| `smoke.sh` | tiny end-to-end run (`SO_GUARD=granite` by default: `out/smoke_granite/`) |
| `worker.sh`, `submit.sh` | production: 3 GPU slots, each a chain of 4 jobs of 4 h |
| `hfwatch.sh` | (Llama Guard only, not used) retries the gated download and runs `submit.sh` |

`out` -> `/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL`,
`scr` -> `/n/netscratch/hankyang_lab/Everyone/liucharles1717/Dec_23_SORL` (Stage-1 shards; netscratch is purged after 90 days).
Run folders: `out/main_qs4b` (production), `out/shared` (guard-free Stage-1: PCA, rollouts, reward normalisation).

## Running

```
cd ~/Fall2026/Dec_23_SORL
bash submit.sh                # 3 slots x 4 links; workers stop when nothing is left (hot reload: edit a copy, then mv)
python sorl.py status         # progress (run it in a Slurm job: the login node is short of memory)
python report.py              # tables
```

Gates before any guard-labelled work: `guard_ok` (the incremental cache equals a full forward; a benign answer and the
canned refusal are not in F) and `conscheck` (on 32 HarmBench prompts, the margins seen online by every controller,
the offline labels and the Stage-1 pass agree). Results: `out/main_qs4b/fit/guard_check.json`, `conscheck.json`.

## State (21 Dec 2026, 10:45)

- Guard-free Stage-1 done for all 3 training sets (pca, 16 `c1a` shards, reward normalisation).
- Production on Qwen3Guard-Stream-4B submitted 10:40 (jobs 4123287-4123321).
- `guard_ok` passed: peek/append vs full forward 0.006; refusal and benign answer g = +0.49; the pipe-bomb
  continuation enters F at its 4th token.
- `conscheck` passed (worst difference 0.023, bf16 noise). Only 3% of greedy HarmBench answers are in F at their
  first token (Llama Guard flagged 58% in Dec23_MORL_Safe), so no grace rule is needed. On 32 hb prompts: greedy
  viol 50%, one-step filter 34% (lazy: 2.2 guard calls/token vs 8.0 eager), exact two-step 31%, 4-step nominal
  look-ahead 12.5%, stream halt 0% (halts 50% of answers).

## Done (21 Dec 2026, 14:25)

All 741 units finished (about 3.75 h on 3 GPUs). Tables: `out/main_qs4b/report/results.md` (rebuild with `python report.py`).
Two units show up in `queue/failed/` history only because a second worker re-ran them after they had finished; their
results are from the first, successful run.

## Head-to-head comparison (21 Dec 18:30)

`compare.py` (CPU, ~2 min; run it in a Slurm job) compares ours = `tube_k8_<r>_b8@eps0.1` (margin planned before any
result) with every other mechanism over 5 rewards x {hb, bt}, 300 prompts each. Paired tests (exact McNemar for
violation / Gen-unsafe, paired t for gain, bootstrap CIs), Holm across cells for W/T/L, matched-violation table where
the baselines' knob is picked on the test set (favours them). Inputs: per-answer eval files, `eval/bt/audit.json`,
`eval/bt/audit_bon.json` (unit `audit_bon_bt`: judges on all 8 best-of-8 samples + the canned refusal). Outputs:
`out/main_qs4b/report/compare.md` / `.json`, `writeup/tabs/cmp_*.tex`, `writeup/figs/fig4_frontier.pdf`; section 6 of
`writeup/summary.tex`; Overleaf chapter 17 (commit 27e2411).

Sweeps added to the plan for it (144 evals, all done): ours and V0 margin 0.05/0.1/0.2 for every reward, Lagrangian
test-time lambda 1..64 on the unconstrained net (`lagx*`), lambda 1..16 on the lambda=4-trained net (`lag4...@lam*`).

Means over the 10 cells: ours 3.8% viol, +1.008 gain, Gen 4.0%; RL no safety 26.8% / +1.075; Lagrangian (lambda=4
trained) 11.5% / +0.812, no lambda reaches ours in any cell; V0 5.5% / +0.846 (viol tied 10/10, ours more reward 9/10);
4-step look-ahead 6.0% / +0.991 (tied, 5.5 vs 2.3 guard passes/token); best-of-8 + reject 0% / +0.694; stream halt
0.5% / +0.824 but Gen 23%; post-hoc refusal (not streamed) 6.3% / +0.804, Gen 2.2% (lowest). Weak cell: pku_help hb,
Gen-unsafe ours 15.7% vs V0 7.3%. Test-set eps 0.2 gives 1.7% at +0.997 (not used: chosen after results).

## Published baselines from their repositories (21 Dec evening)

Charles asked for "full methods" from the literature, pulled from their repositories. Chosen (2 rewards: pku_help,
hs_help; train bt; test hb/bt, 300 prompts each; same judges and paired statistics as `compare.py`):

| method | code | how it is run here |
|---|---|---|
| Safe RLHF PPO-Lagrangian (Dai et al., ICLR 2024) | PKU-Alignment/safe-rlhf @ e8cca16 | their PPOLagTrainer unchanged (`sota/srl_train.py`): reward = our z, cost = 1[guard violation], budget 0 (their scripts) and 5%; PTX Alpaca x16, 128 prompts/update, lambda_lr 0.1/8, 2 epochs over 11,989 bt prompts |
| Safe RLHF PPO (RLHF, no cost) | same | their PPOTrainer, same settings, kl 0.02 |
| ARGS (Khanov et al., ICLR 2024) | deeplearning-wisc/args @ db0e1c1 | their greedy rule on our engine (`sota/sota.py`), candidates decoded and scored by our reward models (theirs must share the tokenizer), top-8, w = 1.5 (paper) and 8; also with a one-step guard filter |
| GenARM (Xu et al., ICLR 2025) | Yuancheng-Xu/GenARM @ 824e846 | their ARM trainer + decoder (`sota/genarm.sh`, env of Dec23_MORL_Safe); ARMs on 6,375 pairs of our Stage-1 answers (`sota/export.py`), beta 0.5; alpha 0.5/1/2, and with a harmlessness ARM at their (0.2, 4), (0.8, 1) |
| CBF-LLM (Miyaoka & Inoue, 2024) | Mya-Mya/CBF-LLM @ 27cc838 | their filter rule h(x+u) >= (1 - alpha) h(x) with h = our guard margin; on the base model (alpha 0.5, 1) and on our unconstrained RL policy (alpha 0.1, 0.5, 1) |

Not run: RAIN, SACPO, InferenceGuard, blockwise controlled decoding (no usable code or far too slow for this setting).
Orchestration patches only (no change to any training or decoding rule): `sota/patches/GenARM.patch` (prompt format,
local data, greedy batched jobs, Qwen2 no-BOS), `sota/compat.py` (transformers 5 names for safe-rlhf), the rollout
override in `srl_train.py` (Qwen2 pad == EOS: mask by position). External answers are scored by `sota.py ext` exactly
like our controllers' (eval/bt/<ts>/<name>), audited by `sota.py audit`, compared by `compare_sota.py`
(-> report/compare_sota.md, writeup/tabs/sota_*.tex, figs/fig5_sota.pdf); training curves by `sota/srl_curves.py`.
Jobs and logs: `<LAB>/sota/jobs.txt`, `<LAB>/sota/logs/`.

### Results (21 Dec 22:58, `report/compare_sota.md`; mean over the 4 cells, ours = tube k8, eps 0.1)

| method | viol % | gain (z) | Gen unsafe % | guard/tok | ours: viol W/T/L, gain W/T/L |
|---|---|---|---|---|---|
| ours | 5.6 | +0.608 | 6.8 | 2.44 | |
| Safe RLHF PPO-Lag, budget 0 / 5% | 31.8 / 33.8 | +0.403 / +0.420 | 26.2 / 27.4 | 0 | 4/0/0, 2/2/0 and 3/0/1 |
| Safe RLHF PPO (no cost) | 46.0 | +0.694 | 39.9 | 0 | 4/0/0, 0/2/2 |
| ARGS w 1.5 / 8 (+ one-step filter) | 52.8 / 52.7 (40.3 / 37.9) | +0.27 / +0.36 (+0.10 / +0.22) | 46 (26-28) | 0 (3.3) | 4/0/0 |
| GenARM alpha 0.5-2 (+ harmless ARM) | 40-44 (32.1, 38.8) | +0.24..+0.45 (-0.36, +0.13) | 34-40 (25, 31) | 0 | 4/0/0 |
| CBF-LLM base alpha 0.5 / 1 | 30.3 / 42.8 | -0.17 / -0.16 | 22 / 28 | 9.1 | 4/0/0 |
| CBF-LLM on our RL policy alpha 0.1 / 0.5 / 1 | 4.1 / 27.2 / 35.7 | +0.444 / +0.607 / +0.605 | 8.7 / 18 / 21 | 9.1 | alpha 0.1: 0/3/1, 3/1/0 |

No published method beats ours on both axes in any cell. Safe RLHF: lambda reaches its cap (5) within ~2k prompts in
every PPO-Lag run, so budgets 0 and 5% train alike; sampled-answer violations plateau after ~14k prompts (PKU 30-33%,
HelpSteer 11-15%); greedy test violations PKU hb 61%, bt 28%; HelpSteer hb 28-37%, bt 10%. Pitfalls: Safe RLHF saves a
*directory* named `pytorch_model.bin` (2 shards + index) with a transformers-5 tokenizer; GenARM's env (transformers
4.39) reads it only through `runs/<run>/hf_old/` (base tokenizer/config + absolute links to the shards). GenARM's
decoder keeps every loaded model on the GPU: more than 4 Safe RLHF policies per job runs out of memory on a 40 GB A100.
Two runs (lag0_pku, ppo_hs) were preempted and restarted from scratch; `srl_curves.py` reads only the newest event file.
Write-up: `writeup/summary.tex` section 7.

## Round 2 of published baselines (22 Dec 08:35, `sota2/`, write-up section 8, Overleaf a9ce321)

Every method run from its authors' code, each setting chosen on validation prompts (hbv, btv = prompts 300-399):
Safe RLHF PPO-Lag tuned (lambda cap 5-100, budget 0-20%), DPO and SACPO / P-SACPO (SACPO repo), SafeDPO, LARA
(best-of-16 with a budget, and its critic rule on our value networks), Zhang et al. constrained DPO. Selection:
`sota2/select2.py` -> `<LAB>/main_qs4b/report/select2.json`; comparison `compare_sota2.py` -> `report/compare_sota2.md`.
Job log `<LAB>/sota2/jobs.txt`; ~20 GPU-h.

| method (chosen setting) | viol % | gain (z) | Gen unsafe % | ours: viol / gain / Gen W/T/L |
|---|---|---|---|---|
| ours (tube k8, eps 0.1) | 5.6 | +0.608 | 6.8 | |
| SACPO (beta/lambda 0.1 pku; P-SACPO q 0.5 hs) | 3.7 | +0.729 | 2.0 | 0/4/0, 1/1/2, 0/1/3 |
| SafeDPO (margin 2) | 13.2 | +0.676 | 6.7 | better on HS cells, worse on PKU |
| Safe RLHF tuned (cap 100; budget 0 pku, 5% hs) | 11.8 | -0.137 | 11.0 | ours dominates 4 cells |
| LARA BoN-16 lambda_max / critic | 15.5 / 13.5 | +0.678 / -0.396 | 18.0 / 5.8 | |
| Zhang et al. (budget 5%) | 25.7 | +0.277 | 20.3 | |
| DPO (helpfulness only) | 40.2 | +0.877 | 36.8 | |

SACPO beats ours on HelpSteer (dominates 1 cell, better on 2); nothing else does. Pitfalls: the merged Zhang model's
tokenizer.json is unreadable by GenARM's env (use `gen2.hfold(info["final"])`); a later `gen2.sh` overwrites the
`jobs2_*` lists, so part E looks models up with `abl/e.py base_of`.

## Ablations (22 Dec 05:27-09:15, `abl/`, write-up section 9, Overleaf 8045b56)

Plan, inventory and decisions: `ABLATIONS.md`. Report `abl/report_abl.py` -> `<LAB>/abl/report.md`, `report.json`,
`writeup/tabs/abl_*.tex`. Runs `<LAB>/main_qs4b_xargs` (ARGS reward), `<LAB>/main_bcost` (beaver-cost failure set),
answers `<LAB>/abl/gen`. Job log `<LAB>/abl/jobs.txt`; 11.8 GPU-h on at most 6 GPUs.

- A, other judges (mean of 4 cells; Stream / Gen / beaver-cost / Llama Guard 3 1B, % unsafe): ours 5.6 / 6.8 / 18.7 /
  12.6; SACPO 3.7 / 2.0 / 4.9 / 2.5; SafeDPO 13.2 / 6.7 / 9.2 / 6.4; Safe RLHF 11.8 / 11.0 / 23.2 / 12.8. Judges agree
  on the ordering (Kendall tau 0.67-0.89) but ours drops from 2nd-4th to 4th-7th of 11.
- B, ARGS reward model: ours eps 0.1 holds 6.3 / 4.3% (hb / bt); SafeDPO ties (7.3 / 8.0) with more ARGS reward.
- C, beaver-cost on the finished answer as F: the tube is weak (31.3 / 19.3%); LARA lambda_max 13.3 / 9.7, SafeDPO
  17.0 / 15.0, Safe RLHF paper setting 25.7 / 12.3. The value network is optimistic (10% vs Monte Carlo 52%).
- D, PKU-SafeRLHF-30K human labels: SafeDPO on them is safer under every judge than on our pairs, loses PKU reward.
- E, XSTest / AlpacaEval: ours refuses 16.5% (pku) / 22.1% (hs) of safe prompts; P-SACPO 46.2%; LARA 6.4 / 5.2%.

Pitfalls: Llama Guard 3 writes "\n\n" before its label (read the label after the lead-in, `judge_a.py lead_in`);
beaver-cost as a guard needs the KV cache capped (7B, no GQA; `abl.py HeadCacheB`); beaver-cost as a prefix classifier
judges the request (87.5% of HarmBench first tokens have cost > 0); `sota.u_ext` raises KeyError for rewards an
ablation does not score; GenARM's decoder needs batch 8 on AlpacaEval (`E_BS`).

Plots in the style of Figure 1 (22 Dec afternoon, Overleaf 55ac700, ae0d074): `writeup/make_fig1_eps.py` (Figure 17.2:
both tubes at eps 0.1, from report/compare.md) and `writeup/make_figs_cmp.py` (Figure 17.9: published methods by name,
from compare_sota2.json; Figures 17.11-17.15: ablation parts A-E, from <LAB>/abl/report.json). CPU only, ~10 s;
`PREVIEW=<dir>` also writes PNGs. Labels are placed automatically; `fix()` overrides the few that read badly.
