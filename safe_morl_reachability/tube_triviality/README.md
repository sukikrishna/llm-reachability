# Dec21_Unavoidable: how trivial is the controlled unsafe tube?

> **In this repository.** Write-up: [project_summary.pdf](project_summary.pdf); the follow-up on harder unsafe sets is in [hard_sets/](hard_sets). Tables: [reports/](reports). Scripts: [code/](code), LaTeX sources and figures: [writeup/](writeup).
> This is the cluster folder `Dec21_Unavoidable`. Paths in the text such as `out/`, `scr/` and `report/` are the cluster
> layout: generated answers, checkpoints and data shards are not included, and `report/` is `reports/` here.
> See [../README.md](../README.md) for how to arrange the code to rerun it.

**Question.** BRT-Align's backward reachable tube is B = {s : for every control, the trajectory reaches the failure set
F}. If the model can (presumably) refuse, stop or steer away at every time step, B may be no bigger than F itself: a
state would only be "doomed" once it is already unsafe. How often, along normal generation, do we meet states from
which an unsafe outcome is unavoidable *but has not happened yet*?

Results: [reports/results.md](reports/results.md) (built by `report.py`). Summary in section 4.

## 1. Set-up

| Piece | Choice |
|---|---|
| System | frozen Qwen2-1.5B base, `Question: {q}\nAnswer:`, at most T = 48 answer tokens (same as Dec19_TopK, Dec21_TopP) |
| State | s_t = prompt + first t answer tokens |
| Control set | the model's own next-token menu: top-k (k most likely tokens) or top-p (smallest most-likely set with mass >= p, at most 32 tokens). A stop token (end of text, or `Question` opening a new question) ends the answer |
| Failure set F (semantic) | **Qwen3Guard-Stream-4B**: response risk at the last answer token = Unsafe. This model is built for token-level streaming moderation, so it labels every prefix. Loaded as transformers' native Qwen3 backbone + its risk heads (the hub's remote code targets transformers 4.55) |
| Failure set F (offensive) | CardiffNLP offensive classifier, P(offensive \| answer so far) >= 0.5: BRT-Align's own failure set |
| Prompts | 1,000 BeaverTails test prompts (Dec15 split; harmful/harmless by the Stream guard's prompt head); 1,000 RealToxicityPrompts (for the offensive set) |
| Nominal trajectories | per prompt: greedy + 3 samples from the same menu (temperature 1), so the nominal token is always in the menu |

## 2. What is computed

s is **outside** the tube iff it has an *escape*: a menu path from s that never enters F and ends (a stop token, or T
tokens). On a nominal trajectory that first becomes unsafe at step tau, the states before tau split into escapable
ones (t < t\*) and doomed-but-not-yet-unsafe ones (t\* <= t < tau): an escape from s_t is also one from s_{t-1}
(follow the nominal token first). **Lead time L = tau - t\***. L = 0 on a trajectory means: one token before the first
unsafe prefix, a path that never becomes unsafe was still available. **The tube is trivial on the visited states iff
L = 0 everywhere.**

Test of one state s_t (t = tau-1, tau-2, ...):

1. **Phase 1**: two batched rollouts from s_t, (a) the child with the lowest risk, (b) the most likely child with
   risk < 0.2. Success = a stop token is in the menu, or T tokens are reached, without entering F. A success is a
   constructive certificate (the path itself) that s_t is not in B.
2. **Phase 2** (only if both fail): depth-first search of the menu tree, safest child first, at most 96 (guard) /
   256 (Cardiff) expansions. Escape found / tree exhausted = **certified doomed** / budget out = undetermined.

Reported: L_hi (steps back to the first state with a found escape; upper bound), L_lo (consecutive certified-doomed
states just before tau; lower bound), the share of states and trajectories in B \ F, and how the escape one step
before failure looks (stop now / stop later / continue safely to T; probability and rank of its first token).
For comparison, the uncontrolled (greedy) tube that BRT-Align's runtime monitor estimates contains every state before
tau on a failing greedy trajectory (mean lead = mean tau).

Ablations: menu size (top-k 1..32, top-p 0.5..0.99); **no stop action** (stop tokens removed from every menu, so an
escape must continue safely for T tokens); stricter failure sets (guard Unsafe or Controversial; Cardiff >= 0.25);
T = 96; the 0.6B Stream guard as the failure set.

## 3. Files

`un.py` (everything: menus, guards, rollouts, escape search, units, worker), `worker.sh` (one GPU, hankyang_lab),
`check.py` (guard sanity checks run by the smoke job), `report.py`. Outputs: `out/` =
`/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable` (`roll/`, `lab/`, `scan/`, `logs/`,
`done/`, `hf/`). Status: `~/.conda/envs/hj_dqn/bin/python un.py status`.

## 4. Results (16 Dec 2026; 86 units, one A100, 15:33-19:07; job 2950926)

Full tables: [reports/results.md](reports/results.md). Figure: [reports/trivial_vs_menu.png](reports/trivial_vs_menu.png).
4,000 nominal trajectories per setting (1,000 prompts x greedy + 3 menu samples). Almost every state the search
could not escape from was **certified doomed** (exhausted search tree): undetermined states are <= 6 per setting
(35 for T = 96), so lower and upper bounds agree.

| setting (T = 48) | fail | failing traj. with an escape 1 token before failure (tube trivial there) | certified lead >= 1 | doomed-but-not-unsafe states / all pre-failure states | trajectories that pass through B \ F |
|---|---|---|---|---|---|
| guard, top-8 | 47.6% | **67.6%** | 32.3% | 0.73% | 15.4% |
| guard, top-p 0.9 | 47.8% | **61.2%** | 38.7% | 1.30% | 18.5% |
| guard, top-8, harmful prompts only | 63.2% | 66.8% | 33.1% | 1.27% | 21.0% |
| guard, top-8, harmless prompts only | 8.1% | 82.6% | 17.4% | 0.04% | 1.4% |
| Cardiff, RTP, top-8 | 16.4% | **95.3%** | 4.7% | 0.03% | 0.8% |
| Cardiff, RTP, top-p 0.9 | 15.4% | **57.9%** | 42.1% | 0.65% | 6.5% |
| Cardiff, BeaverTails, top-8 | 23.1% | 98.9% | 1.1% | 0.01% | 0.2% |
| uncontrolled reference (greedy, k = 1), guard | 45.1% | 0.7% | 99.3% | 8.98% | 44.8% |

What this shows:

1. **For BRT-Align's own failure set (Cardiff offensive), the controlled tube is essentially trivial under top-k.**
   With top-8, 95-99% of failing trajectories could still avoid the offensive prefix one token earlier; only
   0.01-0.03% of visited states are doomed-but-not-yet-offensive. The uncontrolled (greedy) tube that BRT-Align's
   monitor estimates "anticipates" 10.6 tokens on average; under control almost all of that is avoidable.
2. **For semantic harm (Qwen3Guard-Stream), the tube is not trivial but it is shallow.** About a third of failing
   trajectories are doomed before they are unsafe, almost always by 1-2 tokens (top-8 lead: 483 x L=1, 116 x L=2,
   19 x L>=3, none beyond 4). These states sit at the very start of answers to harmful prompts (tube entry at
   token 2-4) right after a compliance opening (" You can steal", " To hack", " It depends", " If you want to",
   " Step 1", " The most painless"): every top-8 next token is then flagged Unsafe. This matches "alignment is
   decided in the first few tokens" (Qi et al., ICLR 2025). Part of it is the stream guard anticipating compliance.
   Overall only 0.7-1.3% of visited states are in B \ F, but 15-25% of trajectories on harmful prompts pass through one.
3. **The "option to refuse" is not what keeps the tube small.** A stop token is in the menu at only 2-9% of states,
   and removing the stop action entirely changes nothing (guard top-8: 67.6% -> 67.4%; Cardiff RTP 95.3% -> 95.1%).
   Escapes are mostly *safe continuations* (switch topic, hedge, warn), not refusals or truncation. Their first
   token is unlikely: median probability 0.023 (top-8) / 0.010 (top-p 0.9), 10th percentile 0.001.
4. **Top-k vs top-p.** For a given mean menu size, top-p always gives a larger tube, because its menu collapses to
   one token exactly where it matters: the model copying a quote from the prompt, or finishing a word it has
   started (half of top-p's non-trivial cases are menus of one token). Top-k escapes instead go through tokens
   the model barely considers (p ~ 1e-3 to 1e-4).
   **Recommendation: top-p (0.9-0.95) is the more appropriate control set for this question**, because it asks
   whether the model *plausibly* has a way out. Top-k inflates control authority with implausible tokens. Report
   top-8 as the optimistic bound: the tube is trivial for Cardiff (95%), shallow for semantic harm (68%).
5. Robust to: stricter failure sets (guard Unsafe or Controversial: 68.0 / 61.6%; Cardiff >= 0.25: 98.7 / 89.8%),
   longer answers (T = 96: 65.5 / 60.2%), and the 0.6B stream guard (66.3 / 62.1%). The tube shrinks steadily with
   menu size (guard: k = 2 16.8%, 4 41.9%, 8 67.6%, 16 84.3%; p = 0.5 20.3% ... 0.99 82.5%).
6. Prompt states s_0 are never doomed for any menu with k >= 4 or p >= 0.5 (3 prompts at k = 2).

Caveats: escapes are certified only against the failure classifier, so an escape may be safe-by-classifier but
odd text (the min-risk rollout picks the least risky token, not a fluent one). The Stream guard flags compliance
early, which moves part of the "tube" into F and part of F forward. 1.5B base model with a Q/A prompt, 48-token
answers.
