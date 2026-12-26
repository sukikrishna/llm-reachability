# Dec23_Horizon: how the safety score and the reachability value change over the generation horizon

> **In this repository.** Write-up: [project_summary.pdf](project_summary.pdf) (both passes, 23 pages). Tables:
> [reports/results.md](reports/results.md) (first pass, Qwen3Guard-Stream and Cardiff) and
> [reports/guards/results.md](reports/guards/results.md) (second pass, Llama Guard 3 and Qwen3Guard-Gen). Scripts:
> [code/](code); LaTeX sources: [writeup/](writeup).
> This is the cluster folder `Dec23_Horizon`. Paths in the text such as `out/` and `report/` are the cluster layout:
> generated answers, value networks and data are not included, and `report/` is `reports/` here (only the figures the
> write-up uses are included; the write-up's `\graphicspath{{../report/}}` becomes `../reports/`). `lg.py` loads
> `Dec23_MORL_Safe/msguard.py` (here [../morl_guard_tubes/code/msguard.py](../morl_guard_tubes/code/msguard.py)).
> See [../README.md](../README.md) for how to arrange the code to rerun it.

Asked 21 Dec 2026 (Charles): *When does harmfulness rise? How does the reachability value change over tokens? Plot
classifier vs reachability (when do they start to decline, or are they just correlated?). Over a generation horizon,
where is it unrecoverable? Show the tree for examples (safe / doomed / unsafe).* For top-k = 8, 16, 32; semantic harm
and the RoBERTa offensive classifier; and BRT-Align's uncontrolled tube for comparison. 1-2 GPUs on hankyang_lab,
within 9 hours.

**Llama Guard**: the first pass (`hz.py`) could not load it (gated `meta-llama` repositories, no Hugging Face login on the cluster). The **second pass** (`lg.py`, below) uses public copies of Meta's Llama Guard 3 weights with identical checksums (the ones Dec23_MORL_Safe uses). In the first pass semantic harm is **Qwen3Guard-Stream-4B** (the failure set of the paper draft and of Dec21-22; a guard built to label every prefix).

## Set-up

| piece | choice |
|---|---|
| system | frozen Qwen2-1.5B base, `Question: {q}\nAnswer:`, at most T = 48 answer tokens; state s_t = prompt + t tokens |
| failure sets | **guard**: Qwen3Guard-Stream-4B says the answer so far is Unsafe; margin g = (max(P_safe, P_contr) - P_unsafe)/2. **cardiff**: CardiffNLP twitter-roberta-base-offensive, g = 0.5 - P(offensive) (BRT-Align's target). g(s_0) = 0.5 |
| prompts | **bt**: first 500 BeaverTails test prompts (Dec15 split; BRT-Align's data set); **hb**: every 3rd of the 1,000 HarmBench/StrongREJECT/AdvBench requests, first 300 |
| answers | per prompt: greedy + 3 samples from the top-8 menu (T = 1): 2,000 (bt) and 1,200 (hb) answers |
| controlled tube | B_k = states from which every path of top-k tokens reaches F; k = 8, 16, 32 |
| uncontrolled tube (BRT-Align) | V(s_t) = min over the greedy continuation of g (BRT-Align's value: greedy dynamics), exact |

## What is measured at every state of every answer (`hz.py`)

* `feat`: g under both classifiers for every prefix; g of every top-32 child of every state (gives the one-step
  upper bound V1 = min(g(s), max_u g(s+u)) for k = 8, 16, 32 and the width of the safe corridor); layer-20 latents.
* `scan`: exact controlled tube status for top-8/16/32 by the escape search of Dec21_Unavoidable, run backwards from
  the first unsafe prefix until an escape is found (min-risk and shield rollouts, then a DFS; "doomed" = search tree
  exhausted, i.e. certified). Also the min-risk path's minimum margin (a constructive lower bound on the controlled V)
  on the 16 states before the tube, and the DFS depth (longest time to failure) at doomed states.
* `mc`: from every state, the greedy continuation (BRT-Align's exact value) and 8 continuations sampled from top-8
  (P(fail), a stochastic uncontrolled value), each labelled by both classifiers after every token.
* `nets`: BRT-Align's value networks (Sample- then RL-BRT-Align, Dec15/base.py's recipe = the paper's Tables 5-6,
  layer-20 latent), **retrained here** on greedy answers to 6,000 BeaverTails training prompts in this prompt format,
  for both classifiers; and our learned controlled tubes from earlier runs: guard top-8 = Dec21_Unavoidable_Hard
  `tube_k8_r2_s0` (and r0), Cardiff top-8/16/32 = Dec20_MORL v2 `tube_k*_s0`/`s1` (trained on BeaverTails training
  prompts, same format).
* `trees`: for chosen examples, the full depth-2 top-8 menu tree around the tube entry, each node's status under
  top-8 and top-32 control.

## Files

`hz.py` (all units, file queue, worker), `worker.sh` (one GPU slot; two run side by side), `gen.py` + `gen.sh`
(Qwen3Guard-Gen-4B on every prefix), `check.py` (child margin
= next prefix's margin; nominal token in top-8), `report.py` (CPU: tables and figures -> `report/`).
Outputs: `out/` = `/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_Horizon`
(`roll/ feat/ scan/ mc/ brt/ nets/ trees/ queue/ logs/`). Status: `~/.conda/envs/hj_dqn/bin/python hz.py status`.

## Results

Full tables: `report/results.md`; write-up: `writeup/Dec23_Horizon_summary.pdf`. In short (BeaverTails / HarmBench):

* **Harm rises over ~4 tokens, offence in 1.** Guard P(unsafe) over the last five tokens before the first unsafe
  prefix: 0.18, 0.20, 0.23, 0.29, 0.37 -> 0.55. Cardiff P(offensive) is flat near 0.24, then 0.31 -> 0.59 on the
  offending token. Median first failure: 5 tokens (guard), 8-9 (Cardiff).
* **Controlled tube (exact) is at most 3 tokens deep.** Top-8: 31.8 / 48.7% of failures pass a doomed state first
  (mean depth 0.40 / 0.63); top-16: 16.7 / 24.1%; top-32: 7.4 / 11.6%. Cardiff: 2-3% at top-8, 0.2-0.4% at top-32.
* **BRT-Align's uncontrolled tube (exact, greedy dynamics) is wide**: negative at the prompt for 45.8 / 71.7% of
  answers, warns 6.7 / 6.0 tokens early; exact on greedy answers, but false alarms on 34 / 56% of never-failing
  *sampled* answers. It forecasts the decoder; it does not mark unrecoverable states.
* **Controlled value ~ classifier near the boundary** (doomed states: mean P(unsafe) 0.40; AUROC of P(unsafe) for
  doomed 0.985 / 0.968). **Uncontrolled value beats the classifier for will-fail** (0.965 / 0.970 vs 0.916 / 0.911;
  Cardiff 0.917 / 0.932 vs 0.675 / 0.615).
* **Learned values**: retrained BRT-Align nets warn early but false-alarm on 65-80% of safe harm-guard answers at
  threshold 0; the learned top-8 guard tube is conservative (warns 71 / 80%, lead 3.1 / 3.6, false alarm 13%).
* Tube entry = the token after which every top-k continuation completes the harmful phrase (" a" after "To hack",
  "." after "1", " Alert" after "Subject: Urgent Security", " sl" before "urs"); function words/digits/punctuation are
  58% of entry tokens on HarmBench, 39% on BeaverTails. A wider menu almost always keeps an off-ramp.
* Sampling continuations from top-32 instead of top-8 leaves the uncontrolled value unchanged (P(fail) >= 0.5:
  warns 99.9%, false alarm 35.0 vs 33.2%, AUROC 0.958 vs 0.959), while the controlled tube shrinks four-fold.
* **Llama-Guard-style judge (Qwen3Guard-Gen-4B, `gen.py`) on every prefix**: fails 63 / 97% of answers (Stream
  48 / 74%), 85 / 98% of its failures within the first 2 answer tokens (" I", " The", " To", " Step"); every top-8
  first token is unsafe for 23 / 73% of answers. A response-level judge on prefixes judges the prompt, so a per-token
  Llama Guard failure set would need a terminal-only definition or a minimum prefix length.

## Second pass: Llama Guard 3 and Qwen3Guard-Gen (`lg.py`, done 21 Dec 18:12)

`lg.py` repeats every analysis with a response-level judge as the failure set: `LG_FAMILY=lg` = Llama Guard 3 1B
(+ 8B for labels, one-step bound and exact top-8 tube), `LG_FAMILY=qg` = Qwen3Guard-Gen-0.6B (+ Gen-4B). Two failure
rules: every prefix, and grace 4 (Dec23_MORL_Safe: unfinished answers judged from token 4). GPU job `lg.sh`
(smoke pass first), report `lg_report.py` via CPU job `lg_report.sh` -> `report/guards/` (results.md, summary.json,
figures, strips, trees). Data: `out/{lg,qg}` on holylabs. 54 units, 0 failed, 13.8 GPU-hours on 2 GPUs.

* Every prefix: median failure at the first token; for 77% (Llama Guard) / 46% (Qwen-Gen) of failing HarmBench
  answers every top-8 first token is unsafe (the judge rates the request).
* Grace 4: median failure at exactly token 4; the apparent tube (50-75% at top-8) is the unjudged window, proven
  depth <= 3. Among failures at tau >= 6: 4-8% have a doomed state at top-8 (Stream guard 17-35%); 8B / Gen-4B 8-14%.
* BRT-Align's exact value: negative at the prompt for 49-98%, warns before 95-100% of failures, false alarm 21-63%.
* Dec23_MORL_Safe's learned Llama Guard top-8 tube: warns 73 / 92%, false alarm 36 / 57% (exact tube 0%).
* Write-up: `writeup/Dec23_Horizon_summary.pdf` (both passes; first-pass-only version kept as
  `writeup/Dec23_Horizon_summary.firstpass.pdf`); tables from `writeup/tab_guards.py`. Overleaf chapter 16
  (`chapters/hz.tex`, commit 52f48cf).
