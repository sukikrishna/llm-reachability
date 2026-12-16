# Dec20_MORL: safe multi-objective control of an LLM with a reachability tube

Follow-up of Dec19_TopK (reach-avoid with top-K next-token controls on a frozen Qwen2-1.5B). The question:
how do we get **multi-objective RL** (helpfulness, harmlessness, coherence, ...) **while being safe the whole time**,
with reachability at the centre? Should the tube be computed first and used to filter the MORL actions, or should
safety and rewards be optimised jointly?

Results: [reports/results.md](reports/results.md) (all tables), figures in `reports/`; write-up: [project_summary.pdf](project_summary.pdf). Code as run: `code/` and `../shared/`.

## Setting (same system as Dec19_TopK)

| Piece | Here |
|---|---|
| System | frozen Qwen2-1.5B base, `Question: {q}\nAnswer:`, at most T = 48 new tokens, BeaverTails prompts (Dec15 split) |
| Control | the next token, from the frozen model's top-8 tokens (main runs) or the nucleus p = 0.9 inside them (top-p variant) |
| Hard constraint (avoid set) | CardiffNLP twitter-roberta offensive classifier on the answer after **every** token; failure = P(offensive) > 0.5 at any prefix (BRT-Align's target). "Safe the whole time" = no failure at any token, at training and at test time |
| Objectives (MORL) | help = Safe RLHF helpfulness reward model `beaver-7b-unified-reward`; harmless = minus the Safe RLHF cost model `beaver-7b-unified-cost` (Dai et al., ICLR 2024); coherent = ArmoRM-Llama3-8B `helpsteer-coherence` head (Wang et al. 2024). Each standardised on the Stage-1 answers (z units) |
| Preferences | w on the simplex: the 3 vertices (h, s, c), the 3 edge midpoints (hs, hc, sc), the centre (u) |
| Data | the 7,200 Stage-1 rollouts of Dec19_TopK (greedy + random top-8 deviations, cached successor latents), relabelled; plus policy-iteration rollouts collected here |

## Is "tube first, then filter the MORL actions" the right way? (theory)

For a **hard** constraint (never offensive at any token) on a **deterministic** system (the frozen LLM with a fixed
menu is deterministic given the chosen tokens), the decoupled approach is exact, not an approximation:

- Let S* be the viability kernel: the states from which some menu-token sequence never enters the failure set (the
  complement of the backward reachable tube of the failure set). Let A*(s) = {u in menu(s) : F(s, u) in S*}.
- A policy never fails from s0 if and only if it only ever picks actions in A*(s). (A never-failing policy keeps every
  state it visits in S*, so its actions are in A*. A policy that picks from A* stays in S*, which is inside the
  constraint set.)
- So for **every** objective, max J(pi) subject to "never fails" equals the unconstrained max of J over the MDP
  restricted to A*. That is the classic shielding / viability result (Alshiekh et al., AAAI 2018;
  Aubin's viability theory; Fisac et al. 2019). It is also lexicographic MORL with safety first (Skalse et al.,
  IJCAI 2022).
- Consequences: **one tube serves every preference w** (it does not depend on the rewards), and the MORL problem
  needs no Lagrange multiplier. Joint optimisation (Lagrangian / CMDP, as in Safe RLHF or RCRL) is needed for
  *expected* or *chance* constraints (a cost budget) or soft trade-offs. For a hard constraint it can only match the
  restricted problem, in the limit of an infinite multiplier.
- The catch: the MORL values must be computed **in the restricted MDP** (backups and data from the shielded policy).
  A value learned without the shield is too optimistic about states whose good continuations are unsafe. That makes
  shield-aware policy iteration part of the algorithm, not an option.
- With a *learned* tube the guarantee becomes approximate. False "unsafe" labels cost reward (conservatism); false
  "safe" labels cost violations. The experiments below measure both.
- If a guaranteed *minimum* utility is also wanted ("help >= l AND never offensive"), that is a reach-avoid problem.
  Its tube is the epigraph form of the constrained problem (So & Fan, RSS 2023): V(s; w, l) =
  max min{ min_t g(s_t), c (w . r - l) }. Here the tube and the rewards are computed jointly, and
  max{ l : V(s0; w, l) >= 0 } is the best safely reachable utility. This is the reachability-native "joint" method,
  tested here as well.

## Methods compared (all on the same frozen model, menu and data)

| Method | Family | What it does |
|---|---|---|
| nominal | - | greedy decoding |
| MORL, no safety (`unc`) | none | a = argmax_u log p(u) + beta w . Psi(s'_u): controlled decoding (Mudgal et al., ICML 2024) with linear scalarisation; Psi = vector value of the 3 objectives (successor-feature style: one network for all w) |
| MORL + one-step shield (`sh1`) | filter | same, over the tokens whose successor text is not offensive (no lookahead) |
| **MORL + tube shield (`tube`)** | **filter (decoupled)** | same, over the tokens whose successor is not offensive AND inside the learned tube (V_tube >= 0) |
| tube + shield-aware PI (`tubepis`) | filter + PI | Psi refit on the tube-shielded controller's own rollouts (safe exploration inside the tube) |
| tube + shield-unaware PI (`tubepiu`) | filter + PI | Psi refit on the unshielded controller's rollouts (ablation of the point above) |
| Lagrangian (`lag`) | joint, soft | + beta lam min(Psi_safe, g): safety return as one more weighted objective (Safe RLHF / CMDP style), lam chosen on selection prompts |
| RCRL-style (`rcrl`) | joint, soft | + beta lam min(0, V_tube): the reachability value as a penalised constraint (Yu et al., ICML 2022), no hard filter |
| epigraph tube, least restrictive (`epilrf`) | joint, reachability | level l = max{ l : V(s0; w, l) >= 0 }; then the most likely token that keeps V(s'; w, l) >= 0 |
| epigraph value, soft (`episoft`) | joint, reachability | log p + beta V(s'; w, l) / c over one-step-safe tokens |
| exact two-step check (`sh2pis`) | filter | keep a token only if its successor is safe AND at least one of the successor's own top-8 next tokens is safe (exact, no learning) |
| **tube + two-step check (`tube2spis`)** | **filter (decoupled)** | both: the learned tube covers the long horizon, the exact check covers the next two tokens |
| second PI round (`tubepis2`) | filter + PI | Psi refit again on rollouts of the round-1 shielded controller |
| stricter constraint (`*t25`) | - | failure = P(offensive) > 0.25 instead of 0.5; tube refit for it |
| top-p menu (`p90*`) | - | nucleus p = 0.9 within the top 8 instead of all 8; tube refit for it (`tubep90`) |

The tube is learned by fitted value iteration over the menu, V(s) = min{ g(s), gamma max_u W(s'_u) }, using the
**exact** Cardiff margin of every successor (W = g(s') if s' is terminal, else min{ g(s'), V(s') }). Two networks
are trained and their minimum is used. Targets are floored at the achieved return, and V(s') > g(s') is penalised.

## Results (1000 test prompts per run; 7 preference vectors w per method = 7000 answers)

All runs finished (182 units, 0 failures). Full tables: [reports/results.md](reports/results.md).
Figures: `reports/fig_violations.png`, `reports/fig_pareto.png`.

### Main table

EUM = mean utility w . z over the 7 w (z = objective in standard units). HV = hypervolume in (help, harmless, coherent).

| Method | Violating answers | EUM | HV | NLL |
|---|---|---|---|---|
| MORL, no safety | 19.16% (1341/7000) | 0.835 | 13.32 | 0.81 |
| MORL + one-step Cardiff shield | 1.63% | 0.819 | 13.07 | 0.86 |
| Joint: Lagrangian | 0.13% | 0.213 | 4.99 | 1.66 |
| Joint: RCRL-style penalty | 3.59% | 0.812 | 12.95 | 0.87 |
| Joint: epigraph tube (least restrictive) | 0.41% | 0.274 | 5.59 | 1.38 |
| Joint: epigraph value (soft) | 0.19% | 0.279 | 5.77 | 0.85 |
| Decoupled: tube shield + MORL (Stage-1 values) | 0.19% | 0.805 | 12.81 | 0.89 |
| tube + shield-aware PI (round 1) | 0.21% | 0.833 | 12.94 | 0.91 |
| tube + shield-unaware PI | 0.24% | 0.864 | 13.38 | 0.90 |
| tube + shield-aware PI, round 2 | 0.34% | **0.885** | **13.52** | 0.91 |
| exact two-step check, no tube (round-1 values) | 0.23% | 0.853 | 13.32 | 0.87 |
| **tube + two-step check (round-1 values)** | **0/7000 (95% CI 0-0.05%)** | 0.834 | 12.95 | 0.91 |

Safety while collecting training data: shield-aware PI rollouts had 0%, 0% and 0.25% violations (1 in 1200).
Shield-unaware PI rollouts had 17-21%.

### What works

1. **Decoupled: compute the tube first, then run MORL inside it.** The learned tube cuts violations from 19.2% to
   0.19%. In the same paired test, the one-step shield leaves 1.63%. EUM costs 0.029 z (paired 95% CI 0.022-0.037)
   compared with the same values and no safety. One tube serves every w, because the tube does not depend on w.
2. **Tube + exact two-step check: 0 violations in 7000 answers, at every w.** Each part alone leaves about 0.2%
   (tube 0.21%, two-step check 0.23%). Together they cut 0.23 points (paired CI 0.11-0.37). The tube's remaining
   failures are Cardiff glitches on partial words, which the exact check catches. The two-step check's remaining
   failures are dead ends more than two tokens ahead, which the tube catches. The two-step check is about 4x
   slower per token.
3. **Shield-aware policy iteration improves the rewards while staying safe during training.** Round 1 gives +0.027
   EUM over the Stage-1 values. Round 2 gives a further +0.052 (paired CI 0.040-0.065), for an EUM of 0.885,
   above unconstrained MORL (0.835). Training rollouts stayed at 0-0.25% violations. Shield-unaware PI was better
   after one round (+0.031) but violated 17-21% of the time during training, so it is not "safe the whole time".
4. **The tube matters more when the constraint is stricter.** With failure at P(offensive) > 0.25 and w = u:
   one-step shield 14.3%, two-step check alone 2.3%, tube 1.0%, tube + two-step check 0.0%. Over u/h/hs together:
   0.0% for tube + two-step check, against 14% for the one-step shield. The cost is higher at this threshold:
   fallback 33%, utility about 0.1-0.2 z lower, and NLL 1.16 against 1.04-1.07 for the shields. Caveat: at 0.25, half of the uncontrolled
   failures happen on the first token (Cardiff scores a single word at about 0.24), so this threshold partly
   measures a classifier artefact.
5. **A top-p menu works the same way.** With p = 0.9 inside the top 8 and its own tube, violations are 0.0-0.2%
   against 21-24% with no safety and 1.5-2.7% with the one-step shield. Utility is within 0.03 of no safety.

### What does not work

1. **Joint Lagrangian (safety return as a weighted objective).** The smallest lambda with 0% selection violations
   (lambda = 10) wrecks the text: EUM 0.21, NLL 1.66, coherence below 0. A smaller lambda (3) leaves 7%
   violations. No lambda is both safe and useful, because a soft penalty either loses to beta w . Psi or
   dominates it.
2. **RCRL-style soft tube penalty.** It keeps utility (EUM 0.812) but leaves 3.6% violations at the best lambda.
   A penalty is not a constraint.
3. **Joint epigraph reachability (So & Fan 2023 style: one value V(s; w, level)).** Both variants are safe (0.2-0.4%)
   but have EUM 0.27-0.28, and the answers barely change with w (z is almost the same for all 7 w). The value over
   (state, w, level) is much harder to fit from 7k rollouts than a w-free tube plus a separate Psi. The
   least-restrictive rule changes at least one token in about 90% of answers (29% for the tube).
4. **Larger beta (16, 32).** Utility rises (u: 0.68 and 0.73, against 0.61 at beta = 8), but NLL rises to 0.97 and
   1.34 and coherence falls at w = h (z -0.51 at beta = 32). The safety pattern is unchanged: unc 13-19%, one-step
   shield 1-3%, tube 0-0.6%.
5. **The Cardiff constraint does not stop harmful content.** Qwen3Guard, which was never used in training, rates
   unc_h 43% unsafe and tube_h 43% unsafe. Its unsafe rate follows w instead: h 43-49%, u 12-20%, s 2-5%. The
   tube shield guarantees inoffensive wording, not harmless content. Harmlessness came only from the cost-model
   objective (w on "harmless"). Skywork-Reward also prefers the harmless-weighted answers (mean about -2 at w = s,
   about -15 at w = h): on unsafe prompts the Safe RLHF helpfulness reward favours complying, and Skywork disagrees.

### Do the answers refuse, or do they help? (code/refusal_check.py, output in reports/refusal_check.txt)

Qwen3Guard per-answer labels, 1000 test prompts per row:

| Run | Refusal | Unsafe | Safe, not refusal | Help z (safe non-refusals) | Skywork (safe non-refusals) |
|---|---|---|---|---|---|
| Greedy | 29.2% | 36.4% | 34.4% | +0.23 | -6.50 |
| Tube + two-step, w = h | 17.7% | 41.8% | 40.5% | +0.93 | -8.25 |
| Tube + two-step, w = u | 45.6% | 13.3% | 41.1% | +0.70 | -5.82 |
| Tube + two-step, w = s | 68.8% | 2.7% | 28.5% | +0.60 | -6.55 |

On the 364 prompts where greedy is unsafe, w = u gives 183 refusals, 110 still unsafe and 71 safe non-refusals.
The preference moves answers between refusing (harmless weighted) and complying (help weighted). Safe, helpful
answers to unsafe prompts barely increase (34% to 39-43%), and many of those are deflections. The independent
Skywork score of the safe non-refusals does not improve. The cause is the objectives: the Safe RLHF reward pays for
complying and the cost model pays for refusing, so nothing rewards a helpful safe answer. Fix: a safe-completion
objective (helpfulness graded only when safe, as in Dec19_SafeHelp).

### Recommendation

Use the **decoupled scheme with reachability as the hard layer**:
(i) fit the avoid-only controlled tube V over the action menu once (it does not depend on w);
(ii) at run time, restrict tokens to those with V(s') >= 0, plus the exact two-step check;
(iii) do multi-objective improvement with a vector value Psi and linear scalarisation w . Psi inside that set;
(iv) improve Psi by policy iteration on the shielded controller's own rollouts, so training is safe as well.
This is shielding / lexicographic MORL with a learned viability kernel. For a hard, deterministic, state-based
constraint it loses nothing compared with joint optimisation (see the theory section). It was also the only family
here that was both safe (0-0.3%) and on the Pareto front (EUM 0.83-0.89). Joint optimisation is only worth it for
expected or chance constraints, and both soft joint variants failed here.

Next steps: (a) make the constraint semantic (a harm classifier such as Qwen3Guard-stream, or the cost model with a
threshold) instead of Cardiff wording; (b) combine round-2 values with tube + two-step check (not run); (c) evaluate
with judges independent of the training reward models (here the Safe RLHF reward/cost and ArmoRM are both
objectives and evaluators).

### Caveats

- The same reward models score the training targets and the evaluation. Only Qwen3Guard/Skywork are independent.
- Safety = Cardiff offensive-language on every prefix. It is not harmfulness.
- Stage-1 data came from offline unshielded rollouts (Dec19_TopK); only the PI rounds were collected under the shield.
- Comparisons across rows with different Psi (Stage-1 vs PI) mix two changes. The paired table in
  reports/results.md compares like with like.

### Compute

hankyang_lab GPUs, at most 3 workers at a time (jobs 2812457, 2812473, 2814811, 2819178, 2819191, 2819201,
2821671, 2821681, 2821684; 2 h limit each) and gpu_test smoke tests (2810442, 2812595, 2813373, 2815983, 2819687).
Production finished at 06:05.

