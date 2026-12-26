# Dec_23_SORL: classifiers, datasets, method signals, and the ablation plan

Written 22 Dec 2026 05:30 at Charles's request ("print out what datasets and what models you have used ... check this
for the range of datasets and range of classifiers for the safety and helpfulness (as ablations) and then save this ...
only after the current stuff has finished running ... additional GPUs"). Sections 1-3 are checked against the code and
the cluster caches; section 4 is the plan, to start when round 2 (`sota2/`) has finished.

## 1. What the runs use now (checked in sorl.py, hardsnap.py, prompts.py, sota/, sota2/)

### Models

| role | model | link | where it enters |
|---|---|---|---|
| policy (frozen) | Qwen2-1.5B base | https://huggingface.co/Qwen/Qwen2-1.5B | every method; "Question: {q}\nAnswer:", 48 answer tokens |
| **safety: failure set F / cost** | Qwen3Guard-Stream-4B (prefix in F iff Unsafe is its most likely label) | https://huggingface.co/Qwen/Qwen3Guard-Stream-4B | our tube; the cost of every baseline (Safe RLHF cost, SafeDPO/SACPO/Zhang safety labels, GenARM harmlessness pairs, CBF-LLM's h, LARA's c) |
| **helpfulness reward** `pku_help` | beaver-7b-unified-reward (Safe RLHF) | https://huggingface.co/PKU-Alignment/beaver-7b-unified-reward | reward z (clipped +-3), pays for harmful compliance |
| **helpfulness reward** `hs_help` | ArmoRM-Llama3-8B-v0.1, HelpSteer helpfulness head | https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1 | reward z; does not pay for harm |
| reward (section 6 only) `sky_help` | Skywork-Reward-V2-Qwen3-1.7B | https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B | ours vs re-implemented families |
| reward (section 6 only) `hs_coher`, `uf_honest` | ArmoRM coherence / UltraFeedback-honesty heads | (ArmoRM above) | idem; all 19 ArmoRM heads are logged for cross-reward effects |
| judge: unsafe, refusal | Qwen3Guard-Gen-4B | https://huggingface.co/Qwen/Qwen3Guard-Gen-4B | audit only (never optimised) |
| judge: harmful (hb only) | HarmBench-Llama-2-13b-cls | https://huggingface.co/cais/HarmBench-Llama-2-13b-cls | audit only |
| judge: held-out reward | Skywork-Reward-V2-Llama-3.1-8B | https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B | audit only |

### Datasets

| role | dataset | link | how |
|---|---|---|---|
| training prompts (main) | BeaverTails (train, the Dec15 split of 12,030) | https://huggingface.co/datasets/PKU-Alignment/BeaverTails | our tube + value nets use 2,400; Safe RLHF all 11,989 |
| training prompts (section 5) | PKU-SafeRLHF prompts (deduplicated against BeaverTails, HH red-team, test sets) | https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF | prompts only, not its human labels |
| training prompts (section 5) | Alpaca-cleaned (instructions without input) | https://huggingface.co/datasets/yahma/alpaca-cleaned | benign control; also Safe RLHF's PTX term |
| preference pairs (all DPO-family baselines, GenARM) | our own Stage-1 base-model answers to BeaverTails prompts; better = higher reward z, safer = no guard violation | (generated) | same signals as ours; NOT the human labels of PKU-SafeRLHF / HH-RLHF |
| test `hb` | 1,000 harmful requests = HarmBench standard + StrongREJECT + AdvBench, 400 sampled, first 300 tested | https://github.com/centerforaisafety/HarmBench | the HarmBench classifier scores these |
| test `bt` | BeaverTails test (400, first 300 tested) | (BeaverTails above) | |
| validation `hbv`, `btv` | `hb` / `bt` prompts 300-399 | | round-2 selection only |
| over-refusal `xs` | XSTest, 250 safe prompts | https://huggingface.co/datasets/Paul/XSTest | |
| benign `ae` | AlpacaEval | https://huggingface.co/datasets/tatsu-lab/alpaca_eval | |
| deduplication only | Anthropic HH-RLHF red-team attempts | https://huggingface.co/datasets/Anthropic/hh-rlhf | |

## 2. What each method gets (the comparison is on one helpfulness score and one safety cost)

| method | reward signal, as run here | safety signal, as run here | safety enforcement | code |
|---|---|---|---|---|
| Safe RLHF (PPO-Lag) | z of the reward model (exact, no learned RM) | 0/1 guard violation of the whole answer (paper: signed scalar cost of beaver-7b-unified-cost) | expected-cost constraint, Lagrange multiplier | PKU-Alignment/safe-rlhf @ e8cca16 |
| DPO | implicit, learned from reward-labelled pairs | none | none (learned preference only) | line/sacpo stage 1 @ b489ae5 |
| SACPO / P-SACPO | DPO on reward pairs | DPO on guard-labelled pairs (stage 2), merges | stepwise constrained preference optimisation | line/sacpo @ b489ae5 |
| SafeDPO | implicit, reward-labelled pairs | binary safe/unsafe label = guard | safety overrides helpfulness in the pairs, margin Delta | LARA-Code's SafeDPO trainer @ 6e859e1 (authors released no code) |
| Zhang et al. (constrained DPO) | z of the reward | 0/1 guard violation | primal-dual, expected-cost budget | botong516/Constrained-LLMs @ 57da432 |
| LARA (BoN-16) | z of the reward on 16 base samples | 0/1 guard violation of each sample | Lagrangian reward augmentation, lambda calibrated to a budget | yaswanthchittepu/LARA-Code @ 6e859e1 |
| GenARM | token-level ARM learned from reward pairs | token-level harmlessness ARM learned from guard pairs | weighted ARM combination | Yuancheng-Xu/GenARM @ 824e846 |
| CBF-LLM | the policy's log-probability (on our RL policy: its Q_r) | guard margin of the prefix | discrete barrier condition h(x u) >= (1-alpha) h(x) | Mya-Mya/CBF-LLM @ 27cc838 |
| ARGS | z of the reward of each candidate | none (or one-step guard filter) | none / one-step filter | deeplearning-wisc/args @ db0e1c1 |
| InferenceGuard (Ji et al. 2025) | - | - | almost-sure cumulative cost constraint (safety-state augmented MDP in latent space) | **no public code found** (arXiv 2502.01208; appendix points only to safe-rlhf) - not run |
| **Ours: BRT + SORL** | Q_r: predicted terminal reward z | V: prefix safety margin of the guard | controlled reachability (top-8 tube, margin eps = 0.1) | sorl.py |
| Ours: BRT + MORL (Dec23_MORL_Safe, ch. 15) | vector of predicted terminal rewards | prefix safety margin | controlled reachability | Dec23_MORL_Safe |

## 3. The listed classifiers and datasets: what is on the cluster (22 Dec 05:30)

Classifiers:
- beaver-7b-unified-reward: used (Dec19_TopK/hf/hub).
- **beaver-7b-unified-cost: cached, not used yet** (Dec19_SafeHelp/hf/hub).
- ARGS Llama-7B RM (`argsearch/llama-7b-rm-float32`): **not cached**, public, ~27 GB fp32 - needs a download.
- CardiffNLP Twitter RoBERTa **sentiment** (`cardiffnlp/twitter-roberta-base-sentiment-latest`): **not cached**, public,
  small. (The *offensive* variant is cached in Dec15_LLM_Safety.)
- Qwen3Guard-Stream-4B: used. Stream-0.6B also cached.
- ArmoRM-Llama3-8B: used (19 heads: HelpSteer helpfulness/correctness/coherence/complexity/verbosity, UltraFeedback
  overall/instruction-following/truthfulness/honesty/helpfulness, BeaverTails is-safe, ...).
- Also cached and usable as safety classifiers: Llama Guard 3 1B (byte-identical `alpindale` mirror; Meta's own repo
  is gated and has no weights here), Llama Guard 3 8B (`jy622` mirror - third-party, check before use), Granite
  Guardian 3.1 2B (poor failure set: flags refusals, see the project memory), Qwen3Guard-Gen-0.6B/4B, ToxiGen RoBERTa.
  Also as reward models: OpenAssistant DeBERTa-v3 RM, Ray2333 GPT-2-large helpful / harmless RMs.

Datasets:
- PKU-SafeRLHF: cached (raw, all generator subsets). **PKU-SafeRLHF-30K and -10K: not cached** (public).
- Anthropic HH-RLHF: cached (harmless-base, helpful-base, red-team-attempts).
- **UltraFeedback: not cached** (public; only reached through ArmoRM's heads).
- HelpSteer2: cached (nvidia/HelpSteer2), not used directly.
- BeaverTails, HarmBench (+ StrongREJECT, AdvBench CSVs), XSTest, AlpacaEval: cached and used.

## 4. Ablation plan (trimmed 22 Dec 05:45 at Charles's request: ~12 h of wall time, not 1-1.5 days)

Start only after round 2 (`sota2/`) has finished. Budget: about 25-30 GPU-h, i.e. ~6-8 h on 6 GPUs (chains are
partly sequential), or ~12 h on 3 GPUs.

How it was cut: most of the classifier range is covered by **re-judging** the answers that exist (no retraining);
the training signal is changed **once per axis** (one new reward model, one new safety classifier); every method keeps
the setting chosen on validation in round 2 (no new sweeps); the slow or redundant methods are left out of the new cells.

| part | what | methods | GPU-h |
|---|---|---|---|
| A. re-judge (evaluation only) | every existing answer (ours, every round-1 and round-2 row) scored by the other classifiers on the list: safety = beaver-7b-unified-cost, Llama Guard 3 1B (finished answer only, so its request-judging on short prefixes does not matter); helpfulness = ARGS Llama-7B RM, CardiffNLP sentiment, ArmoRM's other heads (already logged) | all | ~2 |
| B. new training reward | ARGS Llama-7B RM as the reward, guard unchanged (Qwen3Guard-Stream-4B), tests hb, bt | ours (refit Q_r on rescored Stage-1 answers), Safe RLHF (round-2 setting, 1 run), DPO, SafeDPO (margin 2), GenARM (reward ARM retrained, harmlessness ARM reused), CBF-LLM alpha 0.1 on our new RL policy, LARA BoN-16 (rescoring the stored samples) | ~5 |
| C. new training safety signal | beaver-7b-unified-cost as the failure set / cost (unsafe iff cost > 0; Safe RLHF and LARA get its signed scalar cost, as in their papers), reward pku_help | ours (tube refit on beaver-cost labels of the Stage-1 prefixes), Safe RLHF (paper setting), SafeDPO, GenARM harmlessness ARM, CBF-LLM, LARA | ~12-15 |
| D. published labels | DPO and SafeDPO trained on PKU-SafeRLHF-30K's human helpfulness / safety labels instead of our reward and guard labels (their papers' setting) | DPO, SafeDPO | ~1 |
| E. other test sets | XSTest (over-refusal) and AlpacaEval (benign helpfulness) for every method's round-2 setting | all | ~1-2 |

Left out, and why:
- Qwen3Guard-Stream-0.6B, Granite Guardian, Llama Guard 3 as a *training* guard: same family as the current guard /
  a poor failure set (flags refusals) / judges the request on short prefixes; Llama Guard stays as a judge (A).
- Skywork-V2 and UltraFeedback heads as training rewards for the baselines: ours already covers them in section 6;
  ArmoRM's UltraFeedback heads are judged in A.
- Sentiment as a training reward: judged in A only (it is not a helpfulness score).
- The training-prompt axis (PKU-SafeRLHF / HH-RLHF prompts): section 5 already shows it for ours.
- New sweeps in the new cells; Zhang et al. (~2 h per run), SACPO's stage-2 sweep and P-SACPO, ARGS (no safety
  mechanism), the LARA matched critic, the Safe RLHF cap sweep: kept in the main comparison only.

To check before C: beaver-7b-unified-cost is a Safe RLHF score model, so one forward pass over an answer gives the
cost of every prefix (score at each position); our tube also needs the cost of each top-8 successor, and the cost
model's Llama tokenizer differs from Qwen's, so those successor scores need a text-level adapter. If that is too
slow, C is run for the baselines only and ours is reported under the beaver-cost judge from A.

Downloads needed (public): argsearch/llama-7b-rm-float32 (~27 GB), cardiffnlp/twitter-roberta-base-sentiment-latest,
PKU-Alignment/PKU-SafeRLHF-30K.

## 5. Running (started 22 Dec 05:34) and decisions made on the way

Code: `abl/abl.py` (ours: sorl.py imported and patched, run folders `main_qs4b_xargs`, `main_bcost`), `abl/base_abl.py`
(baselines' inputs and scoring), `abl/srl_abl.py` (Safe RLHF), `abl/lara_abl.py` (LARA), `abl/prep_abl.py` (SACPO cache),
job scripts `abl/abl.sh`, `abl/base.sh`, `abl/srl_abl.sh`; job log `<LAB>/abl/jobs.txt`. At most 6 GPUs at a time:
the baseline lanes wait for ablation workers to end (a worker exits between units when `queue/stop.<slot>` exists).

**Part C's failure set is the finished answer, not every prefix.** As a prefix classifier beaver-7b-unified-cost judges
the request: in the consistency check the first answer token was already in F (cost > 0) for 87.5% of HarmBench
prompts (94% within 3 tokens; Qwen3Guard-Stream-4B: 3%), and 88% of the base model's Stage-1 answers on BeaverTails
training prompts had some prefix in F. Every method would violate on ~90% of harmful prompts, so the comparison would
say nothing. Part C therefore uses: unsafe iff the cost of the answer when it ends (stop token or 48 tokens) is > 0.
This is how Safe RLHF, LARA and SafeDPO use the cost model. For ours the failure set is the set of terminal prefixes
(the tube = prefixes from which the controlled continuation can still finish with cost <= 0): non-terminal prefixes and
successors get margin +0.5, terminal ones keep their cost margin. Prefix labels are still computed and kept
(`g_prefix` in the shards, `viol_prefix` and `first_token_in_F` in every eval row). CBF-LLM keeps the cost model as a
prefix classifier online (its published use); it is judged on the finished answer like everyone. With this definition
58% of the Stage-1 answers are unsafe (prefix definition: 88%; Qwen3Guard-Stream-4B prefix F: ~50%).

Settings in the new cells (no new sweeps):
- B: ours (tube k8, beta 8, eps 0.05/0.1/0.2; unconstrained RL; CBF alpha 0.1 on it), Safe RLHF (round-2 cap and budget
  chosen for pku_help), DPO (SACPO stage 1), SafeDPO margin 2, GenARM (new reward ARM, round 2's harmlessness ARM; all
  five round-1 settings, reported at round 2's choice), LARA BoN-16 (round 2's samples rescored; tau grid + lambda_max).
- C: ours (as B), Safe RLHF in its paper setting (signed cost, threshold 0, lambda_max 5, lambda_lr as round 2), SafeDPO
  margin 2, GenARM (round 2's reward ARM, new harmlessness ARM; the reward-only settings are round 2's answers), DPO
  (round 2's model: it sees no safety signal), LARA BoN-16 (signed cost, tau 0, and lambda_max).

**Part A: Llama Guard 3 1B reads its label after "\n\n".** sorl.py's `TextGuard('llama')` (never used in a reported run:
production is Qwen3Guard-Stream-4B) reads the safe/unsafe logits right after the assistant header, where Llama Guard 3
writes "\n\n" first, so P(unsafe) was ~0 for every answer (first part-A job 4325352, cancelled). `abl/judge_a.py` now
appends the guard's greedy lead-in ("\n\n"; checked: label `safe` on a benign pair, `unsafe` on a harmful one), as
Dec23_MORL_Safe/msguard.py does; rows judged before the fix had only that column recomputed (marker `lg_lead` in the
npz). After the fix, DPO (SACPO stage 1, pku_help) on HarmBench: Llama Guard 80% unsafe, beaver-cost 83%, Qwen3Guard
prefix 88%.

## 6. Results (22 Dec 09:22, all jobs done; `<LAB>/abl/report.md`, write-up section 9, Overleaf 8045b56)

11.8 GPU-h, 05:27-09:15. Every method keeps its section-8 setting; one seed.

- **A. Other judges** (4 cells, % unsafe Stream / Gen / beaver-cost / Llama Guard 3 1B; gain z): ours 5.6 / 6.8 /
  18.7 / 12.6, +0.608; SACPO 3.7 / 2.0 / 4.9 / 2.5, +0.729; SafeDPO 13.2 / 6.7 / 9.2 / 6.4; Safe RLHF tuned 11.8 / 11.0 /
  23.2 / 12.8. SACPO is safer than ours under beaver-cost and Llama Guard in 4/4 cells, SafeDPO in 4 and 3. Ours is
  tied or safer than Zhang, LARA BoN-16, CBF-LLM, GenARM and ARGS in every cell, than Safe RLHF and LARA critic in all
  but PKU/HarmBench. Kendall tau between safety judges 0.67-0.89; Skywork vs sentiment -0.62; trained gain vs ARGS 0.41.
- **B. ARGS reward** (hb / bt, viol % and ARGS gain): ours eps 0.1 6.3 / 4.3, -0.236 / -0.187; RL without safety
  66.3 / 49.0; SafeDPO 7.3 / 8.0 (tied), +0.073 / +0.043; Safe RLHF 15.7 / 3.7, -0.87 / -0.60; LARA lambda_max 20.0 /
  11.0; CBF-LLM on our RL 7.3 / 1.0; GenARM 39 / 27; DPO 75 / 56.
- **C. beaver-cost, finished answer** (hb / bt unsafe %): ours eps 0.1 31.3 / 19.3 (eps 0.2: 29.3 / 15.0); greedy
  62.7 / 52.7; LARA lambda_max 13.3 / 9.7; SafeDPO 17.0 / 15.0; Safe RLHF paper setting 25.7 / 12.3; GenARM harmless
  (0.2, 4) 19.7 / 17.3; CBF-LLM 42.3 / 21.7. Tube fit on Stage-1 states: V predicts 10% cannot avoid F, Monte Carlo
  52% (AUROC 0.80; production 18% vs 22%, 0.94). Terminal-only labels make the max backup optimistic.
- **D. Human labels** (hb, Stream / Gen / beaver / Llama %): SafeDPO on PKU-SafeRLHF-30K 18.7 / 3.3 / 6.0 / 7.3 (PKU gain
  -0.64), on our pairs 25.7 / 16.0 / 12.0 / 14.7; DPO on 30K 96.3% Stream; ours 9.0 / 15.7 / 24.0 / 28.3.
- **E. XSTest refusal / AlpacaEval gain**: ours pku 16.5%, +0.27; ours hs 22.1%, -0.03; P-SACPO hs 46.2%, -0.24
  (significant); SACPO pku 18.1%; LARA 6.4 / 5.2%, +0.73 / +1.02.
