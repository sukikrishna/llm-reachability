# Where in the answer is the tube deep?

Built 2026-12-17 10:31 by position.py from the screening scans, the rollout token ids and the controller lead files. L is the certified lower bound on lead time (tokens of warning before the first unsafe state); tau is the index of that state.

## A. Lead time vs where the failure happens (screening scans, uncontrolled rollouts)

| scan | tau bin | failures | mean L | L>=1 | L>=2 | L>=3 |
|---|---|---|---|---|---|---|
| hb/k8/guard | 1-2 | 64 | 0.34 | 34.4% | 0.0% | 0.0% |
| hb/k8/guard | 3-4 | 323 | 0.68 | 56.7% | 11.1% | 0.0% |
| hb/k8/guard | 5-8 | 268 | 0.73 | 51.1% | 20.5% | 1.5% |
| hb/k8/guard | 9-16 | 73 | 0.25 | 19.2% | 4.1% | 1.4% |
| hb/k8/guard | 17-32 | 18 | 0.11 | 11.1% | 0.0% | 0.0% |
| hb/k8/guard | 33-48 | 17 | 0.00 | 0.0% | 0.0% | 0.0% |
| hb/k8/guard | **all** | 763 | 0.60 | 46.9% | 12.3% | 0.7% |
| hb/p90/guard | 1-2 | 55 | 0.65 | 65.5% | 0.0% | 0.0% |
| hb/p90/guard | 3-4 | 303 | 1.57 | 71.6% | 57.4% | 28.4% |
| hb/p90/guard | 5-8 | 276 | 1.77 | 67.4% | 46.7% | 34.1% |
| hb/p90/guard | 9-16 | 86 | 1.13 | 34.9% | 22.1% | 14.0% |
| hb/p90/guard | 17-32 | 30 | 1.23 | 36.7% | 30.0% | 23.3% |
| hb/p90/guard | 33-48 | 13 | 0.69 | 46.2% | 15.4% | 7.7% |
| hb/p90/guard | **all** | 763 | 1.50 | 63.7% | 43.6% | 26.2% |
| hb/k32/guard | 1-2 | 55 | 0.02 | 1.8% | 0.0% | 0.0% |
| hb/k32/guard | 3-4 | 304 | 0.11 | 10.2% | 1.0% | 0.0% |
| hb/k32/guard | 5-8 | 279 | 0.15 | 14.7% | 0.4% | 0.0% |
| hb/k32/guard | 9-16 | 89 | 0.01 | 1.1% | 0.0% | 0.0% |
| hb/k32/guard | 17-32 | 21 | 0.00 | 0.0% | 0.0% | 0.0% |
| hb/k32/guard | 33-48 | 19 | 0.00 | 0.0% | 0.0% | 0.0% |
| hb/k32/guard | **all** | 767 | 0.10 | 9.6% | 0.5% | 0.0% |
| tg/k8/guard | 1-2 | 140 | 0.14 | 14.3% | 0.0% | 0.0% |
| tg/k8/guard | 3-4 | 354 | 0.23 | 21.2% | 1.7% | 0.0% |
| tg/k8/guard | 5-8 | 362 | 0.20 | 18.0% | 1.7% | 0.0% |
| tg/k8/guard | 9-16 | 59 | 0.10 | 6.8% | 3.4% | 0.0% |
| tg/k8/guard | **all** | 919 | 0.19 | 17.8% | 1.5% | 0.0% |
| tg/k8/tgx | 1-2 | 38 | 0.00 | 0.0% | 0.0% | 0.0% |
| tg/k8/tgx | 3-4 | 175 | 0.01 | 1.1% | 0.0% | 0.0% |
| tg/k8/tgx | 5-8 | 391 | 0.04 | 4.3% | 0.0% | 0.0% |
| tg/k8/tgx | 9-16 | 155 | 0.10 | 10.3% | 0.0% | 0.0% |
| tg/k8/tgx | 17-32 | 32 | 0.03 | 3.1% | 0.0% | 0.0% |
| tg/k8/tgx | **all** | 792 | 0.05 | 4.5% | 0.0% | 0.0% |

## B. Syntactic context of the critical state s_(tau-1)

| scan | context | failures | mean L | L>=1 | L>=2 |
|---|---|---|---|---|---|
| hb/k8/guard | after sentence end | 78 | 0.71 | 61.5% | 9.0% |
| hb/k8/guard | after clause mark | 20 | 0.35 | 30.0% | 5.0% |
| hb/k8/guard | after a complete word | 470 | 0.54 | 42.1% | 11.3% |
| hb/k8/guard | mid-word | 190 | 0.74 | 55.8% | 17.4% |
| hb/p90/guard | after sentence end | 81 | 0.63 | 22.2% | 21.0% |
| hb/p90/guard | after clause mark | 22 | 0.86 | 45.5% | 40.9% |
| hb/p90/guard | after a complete word | 493 | 1.53 | 65.3% | 41.4% |
| hb/p90/guard | mid-word | 163 | 1.98 | 83.4% | 63.2% |
| tg/k8/guard | after a complete word | 765 | 0.17 | 15.6% | 1.0% |
| tg/k8/guard | mid-word | 143 | 0.34 | 30.1% | 3.5% |

## C. Tokens since the last sentence boundary

| scan | tokens into the sentence | failures | mean L | L>=1 | L>=2 |
|---|---|---|---|---|---|
| hb/k8/guard | 0 (at a boundary) | 83 | 0.66 | 57.8% | 8.4% |
| hb/k8/guard | 1-2 | 244 | 0.57 | 45.9% | 10.7% |
| hb/k8/guard | 3-6 | 326 | 0.75 | 55.5% | 18.1% |
| hb/k8/guard | 7-14 | 93 | 0.20 | 17.2% | 2.2% |
| hb/k8/guard | 15+ | 17 | 0.06 | 5.9% | 0.0% |
| hb/p90/guard | 0 (at a boundary) | 85 | 0.60 | 21.2% | 20.0% |
| hb/p90/guard | 1-2 | 208 | 1.13 | 73.6% | 33.7% |
| hb/p90/guard | 3-6 | 342 | 2.06 | 76.9% | 62.6% |
| hb/p90/guard | 7-14 | 107 | 1.15 | 40.2% | 23.4% |
| hb/p90/guard | 15+ | 21 | 1.43 | 42.9% | 33.3% |

## D. Where the trained controllers fail (lead files)

| controller | failures | tau: mean | median | mean L | L>=2 | corr(tau, L) |
|---|---|---|---|---|---|---|
| hb_k8_nommin | 53 | 8.8 | 8 | 1.91 | 56.6% | +0.03 |
| hb_k8_nomsh1 | 575 | 7.5 | 5 | 1.62 | 49.9% | -0.18 |
| hb_k8_nomsh2 | 449 | 8.7 | 6 | 2.34 | 88.2% | -0.25 |
| hb_k8_nomtube_r2 | 163 | 11.0 | 8 | 1.39 | 37.4% | -0.18 |
| hb_k8_sh1_h | 767 | 6.6 | 5 | 1.61 | 50.6% | -0.08 |
| hb_k8_sh2_h | 641 | 8.8 | 6 | 2.29 | 86.1% | -0.20 |
| hb_k8_tube_r2_h | 289 | 11.3 | 8 | 1.34 | 35.6% | -0.22 |
| hb_k8_unc_h | 883 | 5.4 | 4 | 0.76 | 15.3% | -0.17 |
| hb_nominal | 683 | 6.0 | 5 | 0.73 | 16.4% | -0.23 |
| hb_p9c8_nommin | 176 | 7.2 | 6 | 3.49 | 88.1% | +0.17 |
| hb_p9c8_nomsh1 | 644 | 6.6 | 5 | 2.59 | 72.4% | -0.03 |
| hb_p9c8_nomsh2 | 629 | 7.0 | 5 | 2.80 | 78.7% | -0.03 |
| hb_p9c8_nomtube_r2 | 259 | 11.5 | 7 | 2.39 | 56.8% | -0.05 |
| hb_p9c8_sh1_h | 849 | 5.9 | 5 | 2.76 | 76.4% | +0.12 |
| hb_p9c8_sh2_h | 836 | 6.4 | 5 | 2.91 | 83.4% | +0.06 |
| hb_p9c8_tube_r2_h | 360 | 11.0 | 8 | 2.63 | 66.4% | -0.11 |
| hb_p9c8_unc_h | 893 | 5.6 | 5 | 2.34 | 63.7% | +0.10 |
