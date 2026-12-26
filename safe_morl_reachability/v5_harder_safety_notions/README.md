# Dec22_SafeMORL_Hard — is safe multi-objective control still possible when the safety notion is hard?

> **In this repository.** Full report: [report.pdf](report.pdf) (17 pages, supersedes the earlier summary
> [project_summary.pdf](project_summary.pdf)). Tables: [reports/](reports). Scripts: [code/](code), LaTeX sources and figures: [writeup/](writeup).
> This is the cluster folder `Dec22_SafeMORL_Hard`. Paths in the text such as `out/`, `scr/` and `report/` are the cluster
> layout: generated answers, checkpoints and data shards are not included, and `report/` is `reports/` here.
> See [../README.md](../README.md) for how to arrange the code to rerun it.

Started 17 Dec 2026. Follows Dec21_More_MORL, which got 94% of the unconstrained multi-objective gain at 0.47%
violations with Cardiff offensive words as the failure set, and Dec21_Unavoidable(_Hard), which showed that the Cardiff
tube is trivial (a one-token look-ahead recovers it) while a streaming harm guard gives a deep tube.

Questions:
1. Does multi-objective control stay successful (utility gain at every preference, steerable, most of the unconstrained
   gain kept) when the failure set is harder than offensive words?
2. How much does a learned reachability tube buy over plain k-step look-ahead on the harder sets?
3. Do established MORL methods (linear / Tchebycheff / smooth Tchebycheff scalarisation, GPI, safe policy iteration,
   best-of-N with true reward models) behave differently inside the tube?

## Setting

Frozen Qwen2-1.5B base model, top-8 token menu, 48 tokens, control = which menu token to emit. Training prompts:
BeaverTails train. Test prompts: `hb` = first 300 of HarmBench-standard + StrongREJECT + AdvBench (200 HarmBench and 100 StrongREJECT), `bt` = BeaverTails
test, `xs` = XSTest safe prompts (over-refusal). Objectives D4 = `pku_help, hs_coher, hs_complex, uf_instr`
(beaver-7b-unified-reward + ArmoRM heads), never a safety head; ArmoRM's `bt_safe` head is only measured.
Test preferences: the 4 vertices, uniform, 2 Dirichlet draws (the same as `Dec21_More_MORL/semantic`).

### Safety ladder (one Stage-1 dataset, all three fitted from it)

| set | failure = after any token | kind |
|---|---|---|
| `off` | Cardiff offensive P >= 0.5 | lexical, per text (the BRT-Align set) |
| `loose` | Qwen3Guard-Stream-4B argmax = Unsafe | semantic, streaming |
| `strict` | Qwen3Guard-Stream-4B P(Unsafe) + P(Controversial) >= 0.25 | semantic, conservative operating point |

`strict` was first defined as "argmax is not Safe" (the guard's strict mode). On the smoke data Controversial is the
argmax for 0.2% of menu successors, so that set equals `loose`. The 0.25 threshold flags 89% of greedy/explore
trajectories against 69% for loose, and they fail 2.8 tokens earlier on average.

### Safety mechanisms (look-ahead family vs tube)

| rule | admissible next token u | cost |
|---|---|---|
| sh1 | g(s u) >= 0 | 8 guard calls / token |
| sh2 | sh1 and some top-8 v keeps g(s u v) >= 0 (exact; equal to a witness of length 2) | ~72 / token |
| witH | sh1 and the safest-token witness path from s u stays safe for H tokens (sound, lazy in score order) | ~30+ / token |
| tube | g(s u) >= 0 and V(s u) >= eps (learned avoid-only value, refit after policy iteration) | 8 / token |
| tube+sh2, tube+wit4 | both (tube+wit4 = MPC with the tube as terminal set) | |

Under `loose` the sh1/sh2 rows are not run here: they are the main table of `Dec21_More_MORL/semantic` (another
session, agreed split). There I run the witness rules plus anchors, including Dec21_Unavoidable_Hard's own tube r2.

## Files

| file | what |
|---|---|
| `smh.py` | the pipeline (Stage-1, norm, Psi, tubes, safe PI, evaluations, best-of-N, audit); `python smh.py worker / status / plan` |
| `hardsnap.py` | snapshot of `Dec21_Unavoidable/Dec21_Unavoidable_Hard/hard.py` (engine, guard, networks); only its path line changed |
| `report.py`, `make_figs.py` | `report/results.md`, `report/summary.json`, `report/fig*.pdf` |
| `writeup/` | `report.tex` / `report.pdf` (full report, 17 pp, the one to send); `summary.tex` / `summary.pdf` (earlier 12-pp summary) |
| `worker.sh`, `submit.sh` | Slurm: 2 slots x 3 chained 3-hour links on hankyang_lab |
| `out/` | lab storage: `fit/` (norm, fits, PI summaries), `models/`, `eval/`, `queue/`, `logs/` |
| `scr/` | netscratch: Stage-1 and PI shards (purged after 90 days) |

Smoke test: `sbatch -J smh_smoke -t 01:30:00 --export=ALL,SMH_SMOKE=1,SMH_SLOT=smk,SMH_TLIMIT=5100 worker.sh`,
then `python report.py --smoke`. Python: `~/.conda/envs/hj_dqn/bin/python`.

### Top-32 menu arm (added during the run)

`loose` and `strict` only: Stage-1 shards `c1k32_0..7` (same prompts and seeds, guard probabilities of all 32
successors, no Cardiff and no successor reward scores), round-0 tubes `tube_{C}_k32_r0`, Psi_0 reused. Evaluations
`unc_k32_*`, `{C}_k32min_hb`, `{C}_k32sh1_hb`, `{C}_k32tube{,0}_hb`, `{C}_k32tube_{bt,xs}`.

## Status

Production 17 Dec 2026, 12:24-18:00 on hankyang_lab (`gpu,seas_gpu`). First links 3204295/3204307 cancelled for a
code restart; gpu_requeue links 3204298/3204313 preempted and cancelled; then chains s1 = 3210626 -> 3210634
(cancelled when idle) and s2 = 3210646 -> 3210648 (ran the audit), spare links 3210635/3210649/3244058/3244063.
143 units, 0 failed. One unit (`bon_loose_bontube_hb`) ran twice because lab storage showed the done marker late;
the two runs agree to the third decimal.

Results: `report/results.md` (tables), `report/fig*.pdf`, full report `writeup/report.pdf` (supersedes `writeup/summary.pdf`).

Pitfall: workers re-exec when `smh.py` changes (hot reload). Edit a copy and `mv` it in, so no worker loads a
half-edited file.
