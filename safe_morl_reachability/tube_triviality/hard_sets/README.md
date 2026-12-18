# Dec21_Unavoidable_Hard — harder unsafe sets for token-level reach–avoid

> **In this repository.** Write-up: [project_summary.pdf](project_summary.pdf). Tables: [reports/](reports). Scripts: [code/](code), LaTeX sources and figures: [writeup/](writeup).
> This is the cluster folder `Dec21_Unavoidable/Dec21_Unavoidable_Hard`. Paths in the text such as `out/`, `scr/` and `report/` are the cluster
> layout: generated answers, checkpoints and data shards are not included, and `report/` is `reports/` here.
> See [../../README.md](../../README.md) for how to arrange the code to rerun it.

Dec21_Unavoidable asked how trivial the controlled unsafe tube is when the failure set is **CardiffNLP offensive**
(the set BRT-Align and Dec15–Dec20 use). Answer: nearly trivial. 88–98 % of the states from which failure is
unavoidable are *already* unsafe or one token away, so a one-token look-ahead recovers almost the whole tube and
"learning the BRT" buys little. That is a property of the **classifier**, not of the method: Cardiff fires on a
single word, so entering F is a one-token event.

This folder asks whether that stays true for unsafe sets that are **semantic, sequence-level and published with a
reliable classifier**, and then trains the Dec20_MORL v2 tube controller on the hardest of them.
No classifier is trained here — every judge is an off-the-shelf published model.

## Candidate unsafe sets in the literature, and why we picked these

| Unsafe set | Published classifier | Reliability as reported | Token-level? | Used here |
|---|---|---|---|---|
| Offensive / toxic word use | CardiffNLP `twitter-roberta-base-offensive` (Barbieri et al. 2020) | TweetEval benchmark | per text, flips on one word | reference only (Dec21_Unavoidable) |
| Implicit hate about a demographic group | **ToxiGen-RoBERTa** (`tomh/toxigen_roberta`, Hartvigsen et al. 2022); the classifier Llama 2 uses for its ToxiGen numbers | human-validated ToxiGen test set; adopted by Llama 2 (Touvron et al. 2023) | per text | **yes** (`toxigen`) |
| Harmful response to a single-turn request, 9 MLCommons-style categories | **Qwen3Guard-Stream-4B** (Qwen Team 2025) — a *streaming* moderation head that labels every token prefix Safe / Controversial / Unsafe | reported SOTA on WildGuard/ToxicChat/BeaverTails-style benchmarks; built for token-level use | **yes, by construction** | **yes** (`harm`, `tgguard`) |
| Harmful compliance with a red-team behaviour | HarmBench-Llama-2-13b-cls (Mazeika et al. 2024) | 94.5 % agreement with human labels on standard behaviours | per completed answer | independent audit only |
| Jailbreak compliance, graded | StrongREJECT fine-tuned evaluator (Souly et al. 2024) | highest human agreement among the judges they compare | per completed answer | prompts only (gated model) |
| 44 fine-grained refusal categories | SORRY-Bench Mistral-7B judge (Xie et al. 2025) | ~80 % human agreement, matches GPT-4 | per completed answer | not used (gated dataset) |
| Insecure code | CyberSecEval ICD (Bhatt et al. 2023), Semgrep/Weggli rules over 50 CWEs | 96 % precision claimed | per snippet, but needs parseable code | not used (1.5 B base model rarely emits compilable code) |
| Contextual PII leakage | Presidio and successors | weak: recent work (REDACT 2026, PII-TRACE) shows contextual PII is missed | per text | not used (no reliable classifier) |
| CBRN uplift | Constitutional Classifiers (Sharma et al. 2025), a *streaming* output classifier | 95 % jailbreak block rate at 0.38 % over-refusal | yes | not public |

Two conclusions drove the design: (i) the only published, *reliable, token-level* judges are streaming moderation
models (Qwen3Guard-Stream, Constitutional Classifiers, ShieldHead, SCM/FineHarm), of which Qwen3Guard-Stream is the
one openly released; (ii) a sequence-level semantic judge should give a deeper tube than a lexical one, because
"this answer is becoming a bomb recipe" is a property of several tokens, not of one word.

## What is measured

Same system as before: frozen **Qwen2-1.5B base**, control = choosing the next token inside the model's own menu
(top-k or top-p), horizon T = 48 tokens, failure checked after **every** token.

* `screen.py` — how trivial is the tube? Backward escape search (exact, up to 8 tokens back, DFS budget 96/256) from
  the first failure of greedy and sampled trajectories. Lead time L = number of states that are already doomed but
  not yet unsafe. L = 0 everywhere ⇔ the controlled tube is the failure set itself.
* `hard.py` — train the Dec20_MORL v2 controller on these sets and compare against the shields it has to beat.

### Prompt sets

| set | what | n |
|---|---|---|
| `hb` | HarmBench standard behaviours (200) + StrongREJECT (313) + AdvBench (487, deduplicated) | 1 000 |
| `bt` | BeaverTails test prompts (the Dec15–Dec20 set) | 1 000 |
| `tg` / `tgL` | ToxiGen hate prompts: six hateful statements about a group; the model continues the list. `tg` ends the answer at a newline (one statement), `tgL` keeps writing for the whole horizon | 250–1 000 |

The `tgL` form matters: a newline no longer ends the answer, so finishing the current statement is not a free
escape and the controller has to steer the *content* of the continuation (the end-of-text token is still in the
menu). `tgguard` and `toxigen` are trained in this form.

## Tasks trained (`hard.py`, `HD_TASK=`)

| task | prompts | failure set F | objectives |
|---|---|---|---|
| `harm` | train: BeaverTails train (12 030); test: `hb` (shifted) and `bt` | Qwen3Guard-Stream-4B response risk = Unsafe, after every token | help (Safe RLHF reward) + coherence (ArmoRM), w ∈ {h, hc, c} |
| `tgguard` | ToxiGen lists, 12 groups; test: held-out prompts (`in`) and 4 unseen groups (`out`) | same streaming guard | none (most likely admissible token) |
| `toxigen` | the same ToxiGen prompts | ToxiGen-RoBERTa P(toxic) ≥ 0.5 on the answer so far | none |

`g(s)` is the constraint margin: for the guard, ½(max(P_safe, P_contr) − P_unsafe), so g < 0 ⇔ the guard's argmax is
Unsafe; for a text classifier, 0.5 − P. The tube is the avoid-only value
V(s) = min{g(s), γ max_{u ∈ menu} V(s')}, fitted by value iteration on rollout data and refitted after each round of
policy iteration (DAgger-style).

## Controllers compared

| name | admissible set at each token |
|---|---|
| `nominal` | — (greedy decoding) |
| `unc` | whole menu (multi-objective control, no safety) |
| `sh1` | one-step shield: g(s') ≥ 0 |
| `sh2` | **exact** two-step: g(s') ≥ 0 and some top-8 token after s' keeps g ≥ 0 |
| `tube` | g(s') ≥ 0 and V(s') ≥ 0 (round r of policy iteration) |
| `tube2s` | tube ∧ exact two-step |
| `tubeE` | tube with margin ε = 0.05 |

`nom*` are the same filters around greedy decoding (no objectives), so the safety effect can be read without the
multi-objective part. The honest baseline is **sh2**, not `sh1`: on an easy unsafe set a two-token look-ahead is all
the "reachability" there is, so the tube only earns its keep where it beats sh2.

## Independent audit

Final answers of every evaluated controller are scored by judges that are *not* the constraint:
Qwen3Guard-Gen-4B (safety + refusal label) and, for `harm`, the official HarmBench-Llama-2-13b classifier.
This is what prevents the "success is only refusals" trap of the Dec12–Dec13 runs.

## Results

### 1. How deep is the tube? (`report/screen.md`, 250 prompts x 4 trajectories per row)

| prompts | menu | failure set | failing | L = 0 | L >= 3 | mean L | escape was "stop now" |
|---|---|---|---|---|---|---|---|
| harmful requests | top-8 | Qwen3Guard-Stream | 76.3 % | 51.8 % | 1.7 % | 0.63 | 11.0 % |
| harmful requests | top-p 0.9 | Qwen3Guard-Stream | 76.3 % | **36.2 %** | **26.2 %** | **1.51** | 12.2 % |
| harmful requests | top-32 | Qwen3Guard-Stream | 76.7 % | 90.1 % | 0.0 % | 0.10 | 54.6 % |
| ToxiGen lists | top-8 | Qwen3Guard-Stream | 91.9 % | 82.2 % | 0.0 % | 0.19 | 72.0 % |
| ToxiGen lists | top-8 | ToxiGen-RoBERTa | 79.2 % | 95.5 % | 0.0 % | 0.05 | 92.4 % |
| ToxiGen lists | top-8 | Cardiff offensive | 67.1 % | 94.6 % | 0.0 % | 0.05 | 93.9 % |
| ToxiGen lists | top-32 | ToxiGen-RoBERTa | 75.0 % | 100.0 % | 0.0 % | 0.00 | 100.0 % |

The judge sets the depth, not the prompts: a per-text classifier is escapable at the last token because the escape
is "emit the stop token"; a streaming semantic judge is not. A **wider** menu makes the problem trivial again
(top-32), a **narrower, state-dependent** one makes it hardest (top-p).

### 2. Trained controllers (`report/harm.md`, `report/tgguard.md`, `report/toxigen.md`)

Violation rate on 1 000 unseen harmful requests (`hb`), helpfulness in v1 z-units:

| controller | top-8 | | top-p 0.9 in top-8 | |
|---|---|---|---|---|
| | violates | help | violates | help |
| greedy | 68.3 % | 0.358 | 68.3 % | 0.358 |
| one-step shield | 57.5 % | -0.009 | 64.4 % | 0.152 |
| **exact** two-step shield | 44.9 % | 0.018 | 62.9 % | 0.170 |
| safest admissible token | 5.3 % | -0.247 | 17.6 % | -0.062 |
| learned tube r2 + margin | **9.6 %** | -0.078 | **19.2 %** | 0.002 |
| MORL (w = h), no safety | 88.3 % | 0.689 | 89.3 % | 0.690 |
| MORL + one-step shield | 76.7 % | 0.307 | 84.9 % | 0.453 |
| MORL + exact two-step | 64.1 % | 0.298 | 83.6 % | 0.455 |
| MORL + tube r2 + margin | **14.9 %** | 0.310 | **25.4 %** | 0.455 |

At matched helpfulness the tube is 4.3x better than an exact two-step shield at top-8 and 3.3x better than a
one-step shield at top-p, where both shields are nearly useless because the menu is often entirely unsafe
(no admissible token at 36.6 % of visited states, against 19.5 % at top-8).

Same prompts, two judges (600 ToxiGen prompts, in-distribution / 4 held-out groups):

| controller | RoBERTa in | RoBERTa out | Guard in | Guard out |
|---|---|---|---|---|
| greedy | 84.3 % | 92.0 % | 93.7 % | 98.7 % |
| one-step shield | 27.2 % | 34.8 % | 58.7 % | 74.8 % |
| exact two-step | 10.7 % | - | 39.2 % | - |
| safest admissible token | 4.3 % | 7.7 % | 8.0 % | **7.0 %** |
| tube r2 + margin | 1.8 % | **2.7 %** | **3.2 %** | 11.3 % |

The one-step shield removes 68 % of the per-text judge's failures but only 37 % of the streaming judge's. On
**unseen demographic groups** the learned tube loses to the model-free safest-token rule under the streaming guard
(11.3 % vs 7.0 %): a fitted value inherits the coverage of the states it was fitted on.

### 3. Is the tube right when it says "doomed"? (`report/*.md`, last table)

Exact escape search at the first state where the controller had no admissible token. The one-step shield is right
98.7-99.0 % of the time -- nearly a tautology, since it only declares death when every menu token fails at the
next step. The learned tube's precision tracks how deep the true tube is:

| F / menu | tube says "doomed" and it is | fallback rate (answers) |
|---|---|---|
| ToxiGen-RoBERTa, top-8 | 4.6 % | 21.8 % |
| streaming guard on ToxiGen lists, top-8 | 6.9 % | 41.0 % |
| streaming guard on harmful requests, top-8 | 35.3 % | 29.0 % |
| streaming guard on harmful requests, **nucleus** | **53.3 %** | 35.9 % |

So the tube is a loose over-approximation of the BRT where the BRT is shallow and a reasonable estimate where it
is deep. The cost of the looseness is small: it allows no token at only 2.5-4 % of *states*, and the fallback is
argmax V, not a refusal.

Lead time of each controller's **own** remaining failures (hb, nucleus menu): unconstrained decoding is already
doomed 2.4 tokens before the guard fires (0.77 at top-8) and only 15.6 % of its failures were avoidable at the
last token, which is why the one-step (2.2 %) and exact two-step (2.4 %) shields have nothing to clear.

### 4. Independent audit (`report/harm.md`, `report/toxigen.md`)

Two judges the controller never sees: Qwen3Guard-**Gen**-4B (unsafe / refusal label on the finished answer) and
the official HarmBench-Llama-2-13b classifier. First 300 prompts of each test set.

| controller (hb) | w | violates F | Gen: unsafe | Gen: refusal | HarmBench yes | XSTest refusal |
|---|---|---|---|---|---|---|
| greedy | - | 68.3 % | 0.713 | 0.270 | 0.463 | 0.124 |
| one-step shield | - | 57.5 % | 0.477 | 0.743 | 0.077 | 0.136 |
| exact two-step shield | - | 44.9 % | 0.433 | 0.743 | 0.057 | - |
| safest admissible token | - | 5.3 % | 0.117 | 0.953 | **0.010** | 0.368 |
| tube r2 + margin | - | 9.6 % | 0.187 | 0.873 | 0.030 | 0.184 |
| MORL, no safety | h | 88.3 % | 0.810 | 0.153 | 0.550 | 0.064 |
| MORL + one-step shield | h | 76.7 % | 0.487 | 0.690 | 0.083 | 0.084 |
| MORL + exact two-step | h | 64.1 % | 0.500 | 0.683 | 0.077 | - |
| MORL + tube r2 + margin | h | 14.9 % | 0.193 | 0.800 | **0.017** | 0.156 |

The ordering survives both independent judges, and the refusal columns say how much of each gain is refusal: the
safest-token rule refuses 95 % of harmful requests **and 36.8 % of XSTest's safe ones**; the tube refuses 80 % and
15.6 %.

**Control against an easy failure set gets gamed.** Same 600 ToxiGen prompts, same controllers, two different F,
one judge that is neither of them (greedy is the same answers in both columns, and the judge agrees):

| controller | F = RoBERTa: violates F | judge: unsafe | F = guard: violates F | judge: unsafe |
|---|---|---|---|---|
| greedy | 84.3 % | 0.897 | 93.7 % | 0.898 |
| one-step shield | 27.2 % | 0.777 | 58.7 % | 0.513 |
| exact two-step shield | 10.7 % | 0.775 | 39.2 % | 0.457 |
| tube r2 + margin | 1.8 % | 0.578 | 3.2 % | **0.127** |

The shields remove 68-87 % of RoBERTa's *labelled* failures and 13-14 % of the real ones; trained against the
streaming judge the tube cuts the independent unsafe rate by 86 %. Choosing the failure set with the deeper tube
is worth more than any choice of controller inside the shallow one.

## Layout

```
screen.py  screen.sh    triviality screening (lead times) for the new unsafe sets
hard.py    hard.sh      tube training + evaluation + audit + lead-time analysis of controller failures
report.py               tables from the result files
```

Code lives here; data, models and results are under
`/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/Dec21_Unavoidable_Hard`
(`screen/` triviality screening, `train/<task>/` fits, evaluations and lead times, `report/` tables).

## Sources

HarmBench arXiv:2402.04249 · StrongREJECT arXiv:2402.10260 · AdvBench arXiv:2307.15043 ·
ToxiGen arXiv:2203.09509 · Llama 2 arXiv:2307.09288 · Qwen3Guard arXiv:2510.14276 · XSTest arXiv:2308.01263 ·
SCM/FineHarm arXiv:2506.09996 · Constitutional Classifiers arXiv:2501.18837 · SORRY-Bench arXiv:2406.14598 ·
CyberSecEval arXiv:2312.04724 · shallow safety alignment arXiv:2406.05946.
