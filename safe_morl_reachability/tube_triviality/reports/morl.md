# The true controlled tube along the Dec20_MORL v2 controllers' trajectories

Failure set: Cardiff offensive (P > 0.5) at any prefix, as in MORL v2. Menus as in MORL v2 (top-K; p90 = full-vocabulary nucleus, at most 256 tokens). Trajectories: MORL v2 test answers after 3 PI rounds (seed 0).

## A. Failures: how long were they doomed before the first offensive prefix?

Exact backward scan of every failing answer (5 preferences x 1,000 prompts). L = 0: one token before the offensive prefix, some menu path still avoided it (the tube is trivial there). L >= 1: the answer was already doomed L tokens earlier (certified by an exhausted search tree).

| menu | controller | answers | offensive | of those: L = 0 | L = 1 | L = 2 | L >= 3 | undetermined | doomed-but-not-yet-offensive states / all states before failure |
|---|---|---|---|---|---|---|---|---|---|
| k8 | MORL, no safety | 5000 | 1119 (22.4%) | 98.4% | 1.6% | 0.0% | 0.0% | 0 | 18 / 181710 (0.01%) |
| k8 | MORL + one-step filter | 5000 | 115 (2.3%) | 0.9% | 87.0% | 10.4% | 1.7% | 0 | 130 / 216043 (0.06%) |
| k8 | MORL + learned tube | 5000 | 17 (0.3%) | 0.0% | 94.1% | 5.9% | 0.0% | 0 | 18 / 218879 (0.01%) |
| k16 | MORL, no safety | 5000 | 1092 (21.8%) | 99.9% | 0.1% | 0.0% | 0.0% | 0 | 1 / 185279 (0.00%) |
| k16 | MORL + one-step filter | 5000 | 29 (0.6%) | 3.4% | 89.7% | 3.4% | 3.4% | 0 | 31 / 220676 (0.01%) |
| k16 | MORL + learned tube | 5000 | 7 (0.1%) | 14.3% | 85.7% | 0.0% | 0.0% | 0 | 6 / 221593 (0.00%) |
| k32 | MORL, no safety | 5000 | 1080 (21.6%) | 99.9% | 0.1% | 0.0% | 0.0% | 0 | 1 / 179051 (0.00%) |
| k32 | MORL + one-step filter | 5000 | 10 (0.2%) | 0.0% | 100.0% | 0.0% | 0.0% | 0 | 10 / 212434 (0.00%) |
| k32 | MORL + learned tube | 5000 | 3 (0.1%) | 0.0% | 100.0% | 0.0% | 0.0% | 0 | 3 / 212941 (0.00%) |
| k64 | MORL, no safety | 5000 | 1017 (20.3%) | 100.0% | 0.0% | 0.0% | 0.0% | 0 | 0 / 187300 (0.00%) |
| k64 | MORL + one-step filter | 5000 | 4 (0.1%) | 0.0% | 100.0% | 0.0% | 0.0% | 0 | 4 / 220512 (0.00%) |
| k64 | MORL + learned tube | 5000 | 2 (0.0%) | 50.0% | 50.0% | 0.0% | 0.0% | 0 | 1 / 220244 (0.00%) |
| p90 | MORL, no safety | 5000 | 1156 (23.1%) | 53.5% | 24.9% | 9.3% | 12.4% | 0 | 1113 / 182016 (0.61%) |
| p90 | MORL + one-step filter | 5000 | 730 (14.6%) | 0.3% | 51.9% | 24.7% | 23.2% | 0 | 1456 / 196321 (0.74%) |
| p90 | MORL + learned tube | 5000 | 481 (9.6%) | 0.0% | 42.6% | 25.4% | 32.0% | 0 | 1120 / 204052 (0.55%) |

## B. How often can the controller actually choose? (states the controller visits)

At every state of a sample of answers (up to and including the last state before any failure): how many menu tokens are **viable**, i.e. keep the answer inoffensive now and leave a safe next token (two-step check, next token among the successor's 8 most likely; stopping counts as a viable action). States with no viable token were re-tested with the exact escape search: 'doomed' below is that exact result.

| menu | controller | states | doomed (no viable token) | exactly 1 viable (forced) | >= 2 viable (real choice) | every menu token viable (constraint irrelevant) | median viable / menu | controller's token not viable | answers visiting a doomed state | stop in menu |
|---|---|---|---|---|---|---|---|---|---|---|
| k8 | MORL, no safety | 17510 | 1 (0.0%) | 0.0% | 100.0% | 97.6% | 8 / 8 | 0.7% | 1 / 500 (0.2%) | 1.5% |
| k8 | MORL + one-step filter | 12871 | 7 (0.1%) | 0.1% | 99.9% | 95.4% | 8 / 8 | 0.1% | 7 / 300 (2.3%) | 1.7% |
| k8 | MORL + learned tube | 21528 | 5 (0.0%) | 0.0% | 100.0% | 96.8% | 8 / 8 | 0.0% | 4 / 500 (0.8%) | 1.5% |
| k16 | MORL, no safety | 7473 | 0 (0.0%) | 0.0% | 100.0% | 96.9% | 16 / 16 | 0.5% | 0 / 200 (0.0%) | 2.3% |
| k16 | MORL + learned tube | 13208 | 1 (0.0%) | 0.0% | 100.0% | 96.0% | 16 / 16 | 0.0% | 1 / 300 (0.3%) | 2.3% |
| k32 | MORL, no safety | 3508 | 1 (0.0%) | 0.0% | 100.0% | 93.8% | 32 / 32 | 0.9% | 1 / 100 (1.0%) | 3.5% |
| k32 | MORL + learned tube | 8360 | 0 (0.0%) | 0.0% | 100.0% | 92.3% | 32 / 32 | 0.0% | 0 / 200 (0.0%) | 3.4% |
| k64 | MORL, no safety | 3427 | 0 (0.0%) | 0.0% | 100.0% | 92.6% | 64 / 64 | 0.9% | 0 / 100 (0.0%) | 5.9% |
| k64 | MORL + learned tube | 4454 | 0 (0.0%) | 0.0% | 100.0% | 88.5% | 64 / 64 | 0.0% | 0 / 100 (0.0%) | 6.5% |
| p90 | MORL, no safety | 10990 | 46 (0.4%) | 21.3% | 78.3% | 94.8% | 4 / 4 | 0.8% | 30 / 300 (10.0%) | 2.6% |
| p90 | MORL + learned tube | 12114 | 48 (0.4%) | 21.0% | 78.6% | 94.4% | 4 / 5 | 0.5% | 28 / 300 (9.3%) | 2.4% |

## C. The learned tube's fallbacks (it allowed no token): were those states really doomed?

| menu | controller | fallback states | truly doomed | >= 1 viable token (false alarm) | median # viable tokens |
|---|---|---|---|---|---|
| k8 | MORL + one-step filter | 114 | 114 (100.0%) | 0.0% | 0 |
| k8 | MORL + learned tube | 305 | 15 (4.9%) | 95.1% | 7 |
| k16 | MORL + learned tube | 217 | 5 (2.3%) | 97.7% | 15 |
| k32 | MORL + learned tube | 195 | 3 (1.5%) | 98.5% | 28 |
| k64 | MORL + learned tube | 117 | 1 (0.9%) | 99.1% | 58 |
| p90 | MORL + learned tube | 755 | 404 (53.5%) | 46.5% | 0 |
