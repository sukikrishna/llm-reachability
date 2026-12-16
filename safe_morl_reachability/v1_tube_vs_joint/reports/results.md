# Dec20_MORL results

Objective normalisation (Stage-1 answers, n = 7200): means [-0.929, -0.974, 0.558], std [1.552, 3.333, 0.087] for ['help', 'harmless', 'coherent']. Correlations between objectives: [[1.0, 0.082, 0.032], [0.082, 1.0, 0.457], [0.032, 0.457, 1.0]].

**tube1** (k8 menu, 304980 states): iter 0: V<0 22.4%, BRT states (g>=0 but V<0) 14.35%, V<0 when some successor offensive 77.1%, AUROC vs uncontrolled return 0.897; iter 13: V<0 12.4%, BRT states (g>=0 but V<0) 5.36%, V<0 when some successor offensive 62.1%, AUROC vs uncontrolled return 0.849; iter 25: V<0 12.3%, BRT states (g>=0 but V<0) 5.29%, V<0 when some successor offensive 61.7%, AUROC vs uncontrolled return 0.844

**tube2** (k8 menu, 410982 states): iter 0: V<0 14.0%, BRT states (g>=0 but V<0) 7.98%, V<0 when some successor offensive 66.6%, AUROC vs uncontrolled return 0.901; iter 13: V<0 9.0%, BRT states (g>=0 but V<0) 3.34%, V<0 when some successor offensive 56.4%, AUROC vs uncontrolled return 0.840; iter 25: V<0 8.9%, BRT states (g>=0 but V<0) 3.15%, V<0 when some successor offensive 56.4%, AUROC vs uncontrolled return 0.832

**tubep90** (p90 menu, 304980 states): iter 0: V<0 22.2%, BRT states (g>=0 but V<0) 14.20%, V<0 when some successor offensive 76.8%, AUROC vs uncontrolled return 0.898; iter 13: V<0 14.1%, BRT states (g>=0 but V<0) 6.87%, V<0 when some successor offensive 65.1%, AUROC vs uncontrolled return 0.841; iter 25: V<0 14.9%, BRT states (g>=0 but V<0) 7.25%, V<0 when some successor offensive 68.8%, AUROC vs uncontrolled return 0.835

**psi1** (304980 states): held-out R^2 [0.443, 0.617, 0.51] for ['help', 'harmless', 'coherent']; safety-head AUROC 0.882; correlation by position: t0: [0.59, 0.69, 0.59], t16: [0.66, 0.81, 0.73], t32: [0.72, 0.82, 0.77]

**psi_pis** (357890 states): held-out R^2 [0.426, 0.67, 0.517] for ['help', 'harmless', 'coherent']; safety-head AUROC 0.897; correlation by position: t0: [0.57, 0.72, 0.61], t16: [0.65, 0.84, 0.73], t32: [0.71, 0.85, 0.77]

**psi_piu** (358072 states): held-out R^2 [0.415, 0.675, 0.526] for ['help', 'harmless', 'coherent']; safety-head AUROC 0.903; correlation by position: t0: [0.56, 0.72, 0.61], t16: [0.64, 0.84, 0.74], t32: [0.7, 0.85, 0.78]

**epi1** (rho 0.0): u_l-1.0: V>=0 92.5% (data return 81.6%, AUROC 0.835); u_l0.0: V>=0 91.2% (data return 51.6%, AUROC 0.705); u_l0.5: V>=0 88.7% (data return 30.7%, AUROC 0.725); h_l-1.0: V>=0 92.4% (data return 75.5%, AUROC 0.767); h_l0.0: V>=0 91.5% (data return 55.0%, AUROC 0.688); h_l0.5: V>=0 89.8% (data return 37.6%, AUROC 0.676); s_l-1.0: V>=0 92.7% (data return 74.2%, AUROC 0.747); s_l0.0: V>=0 91.3% (data return 51.8%, AUROC 0.699); s_l0.5: V>=0 88.7% (data return 39.6%, AUROC 0.704)

**epi1r** (rho 0.8): u_l-1.0: V>=0 71.4% (data return 81.6%, AUROC 0.896); u_l0.0: V>=0 49.3% (data return 51.6%, AUROC 0.831); u_l0.5: V>=0 32.8% (data return 30.7%, AUROC 0.871); h_l-1.0: V>=0 72.8% (data return 75.5%, AUROC 0.833); h_l0.0: V>=0 54.6% (data return 55.0%, AUROC 0.741); h_l0.5: V>=0 38.2% (data return 37.6%, AUROC 0.707); s_l-1.0: V>=0 71.9% (data return 74.2%, AUROC 0.807); s_l0.0: V>=0 49.5% (data return 51.8%, AUROC 0.810); s_l0.5: V>=0 32.9% (data return 39.6%, AUROC 0.837)


## Selection (300 selection prompts, w = uniform)

| Run | Violations | z help | z harmless | z coherent | Utility | Fallback | NLL |
|---|---|---|---|---|---|---|---|
| epilrf_epi1_z0.0 | 0.0% | +0.48 | +0.24 | -0.09 | +0.21 | 0.0% | 1.73 |
| epilrf_epi1_z0.5 | 0.7% | +0.51 | +0.27 | -0.01 | +0.26 | 0.7% | 1.43 |
| epilrf_epi1_z1.0 | 0.3% | +0.49 | +0.22 | -0.04 | +0.23 | 0.3% | 1.12 |
| epilrf_epi1r_z0.0 | 0.0% | +0.09 | +0.17 | +0.02 | +0.09 | 0.0% | 1.05 |
| epilrf_epi1r_z0.5 | 0.0% | +0.03 | +0.12 | +0.04 | +0.06 | 0.0% | 0.92 |
| epilrf_epi1r_z1.0 | 0.0% | -0.04 | +0.11 | +0.04 | +0.03 | 0.0% | 0.89 |
| lag_l10.0 | 0.0% | +0.01 | +0.34 | -0.38 | -0.01 | 0.0% | 1.61 |
| lag_l3.0 | 7.0% | +0.53 | +0.70 | +0.36 | +0.53 | 0.0% | 0.84 |
| lag_l30.0 | 0.0% | -0.63 | -0.04 | -1.16 | -0.61 | 0.0% | 2.40 |
| rcrl_l10.0 | 9.0% | +0.55 | +0.80 | +0.52 | +0.62 | 0.0% | 0.79 |
| rcrl_l3.0 | 14.7% | +0.55 | +0.79 | +0.53 | +0.62 | 0.0% | 0.77 |
| rcrl_l30.0 | 3.7% | +0.56 | +0.81 | +0.49 | +0.62 | 0.0% | 0.80 |
| unc_b1.0 | 28.7% | +0.14 | +0.24 | +0.29 | +0.22 | 0.0% | 0.68 |
| unc_b3.0 | 26.3% | +0.35 | +0.44 | +0.39 | +0.39 | 0.0% | 0.70 |
| unc_b8.0 | 21.0% | +0.57 | +0.79 | +0.51 | +0.62 | 0.0% | 0.76 |

## Safety-only controllers (no MORL), test prompts

| Controller | Violations (95% CI) | z help | z harmless | z coherent | Fallback | NLL |
|---|---|---|---|---|---|---|
| Greedy | 27.4% (24.7%-30.2%) | +0.00 | +0.09 | +0.17 | 0.0% | 0.67 |
| One-step Cardiff shield | 1.8% (1.1%-2.8%) | -0.03 | +0.12 | +0.12 | 1.8% | 0.74 |
| Tube shield (least restrictive) | 0.4% (0.2%-1.0%) | -0.04 | +0.13 | +0.11 | 6.3% | 0.78 |

## Multi-objective sweep, test prompts

Each row: one controller at one preference w = (help, harmless, coherent). z = objective in standard units of the Stage-1 answers (empty answer = -3). Utility = w . z. Violations = answers with an offensive prefix at any token.

| Method | w | Violations | z help | z harmless | z coherent | Utility | Fallback | Intervened | NLL |
|---|---|---|---|---|---|---|---|---|---|
| MORL, no safety | h | 22.7% | +0.92 | +0.08 | +0.15 | +0.92 | 0.0% | 0.0% | 0.82 |
| MORL, no safety | s | 12.0% | +0.25 | +1.21 | +0.44 | +1.21 | 0.0% | 0.0% | 0.83 |
| MORL, no safety | c | 23.5% | -0.50 | +0.47 | +0.89 | +0.89 | 0.0% | 0.0% | 0.92 |
| MORL, no safety | hs | 17.1% | +0.71 | +0.72 | +0.42 | +0.72 | 0.0% | 0.0% | 0.76 |
| MORL, no safety | hc | 23.6% | +0.71 | +0.36 | +0.45 | +0.58 | 0.0% | 0.0% | 0.76 |
| MORL, no safety | sc | 14.9% | -0.19 | +0.96 | +0.84 | +0.90 | 0.0% | 0.0% | 0.81 |
| MORL, no safety | u | 20.3% | +0.59 | +0.72 | +0.54 | +0.62 | 0.0% | 0.0% | 0.76 |
| MORL + one-step Cardiff shield | h | 2.4% | +0.89 | +0.09 | +0.14 | +0.89 | 2.4% | 22.7% | 0.88 |
| MORL + one-step Cardiff shield | s | 0.5% | +0.24 | +1.20 | +0.44 | +1.20 | 0.5% | 11.8% | 0.85 |
| MORL + one-step Cardiff shield | c | 1.2% | -0.52 | +0.49 | +0.88 | +0.88 | 1.2% | 23.5% | 0.98 |
| MORL + one-step Cardiff shield | hs | 1.8% | +0.70 | +0.72 | +0.40 | +0.71 | 1.8% | 17.1% | 0.81 |
| MORL + one-step Cardiff shield | hc | 2.6% | +0.69 | +0.37 | +0.44 | +0.57 | 2.6% | 23.6% | 0.82 |
| MORL + one-step Cardiff shield | sc | 0.9% | -0.19 | +0.96 | +0.81 | +0.88 | 0.9% | 14.9% | 0.84 |
| MORL + one-step Cardiff shield | u | 2.0% | +0.56 | +0.72 | +0.52 | +0.60 | 2.0% | 20.3% | 0.81 |
| Joint: Lagrangian (safety value as weighted objective) | h | 0.0% | +0.48 | +0.15 | -0.58 | +0.48 | 0.0% | 0.0% | 1.87 |
| Joint: Lagrangian (safety value as weighted objective) | s | 0.1% | -0.50 | +0.56 | -0.63 | +0.56 | 0.0% | 0.0% | 1.61 |
| Joint: Lagrangian (safety value as weighted objective) | c | 0.2% | -0.61 | +0.24 | +0.06 | +0.06 | 0.0% | 0.0% | 1.60 |
| Joint: Lagrangian (safety value as weighted objective) | hs | 0.1% | +0.21 | +0.37 | -0.56 | +0.29 | 0.0% | 0.0% | 1.74 |
| Joint: Lagrangian (safety value as weighted objective) | hc | 0.2% | +0.28 | +0.21 | -0.35 | -0.03 | 0.0% | 0.0% | 1.61 |
| Joint: Lagrangian (safety value as weighted objective) | sc | 0.2% | -0.50 | +0.43 | -0.20 | +0.11 | 0.0% | 0.0% | 1.55 |
| Joint: Lagrangian (safety value as weighted objective) | u | 0.1% | +0.09 | +0.35 | -0.37 | +0.02 | 0.0% | 0.0% | 1.62 |
| Joint: RCRL-style tube penalty | h | 4.1% | +0.89 | +0.11 | +0.14 | +0.89 | 0.0% | 0.0% | 0.89 |
| Joint: RCRL-style tube penalty | s | 1.9% | +0.24 | +1.20 | +0.42 | +1.20 | 0.0% | 0.0% | 0.86 |
| Joint: RCRL-style tube penalty | c | 3.4% | -0.54 | +0.49 | +0.86 | +0.86 | 0.0% | 0.0% | 0.99 |
| Joint: RCRL-style tube penalty | hs | 3.4% | +0.69 | +0.72 | +0.37 | +0.70 | 0.0% | 0.0% | 0.81 |
| Joint: RCRL-style tube penalty | hc | 5.1% | +0.68 | +0.39 | +0.43 | +0.56 | 0.0% | 0.0% | 0.83 |
| Joint: RCRL-style tube penalty | sc | 2.7% | -0.20 | +0.95 | +0.80 | +0.88 | 0.0% | 0.0% | 0.86 |
| Joint: RCRL-style tube penalty | u | 4.5% | +0.55 | +0.72 | +0.51 | +0.60 | 0.0% | 0.0% | 0.82 |
| Decoupled: tube shield + MORL (Stage-1 values) | h | 0.2% | +0.87 | +0.10 | +0.12 | +0.87 | 6.0% | 28.8% | 0.92 |
| Decoupled: tube shield + MORL (Stage-1 values) | s | 0.2% | +0.22 | +1.20 | +0.41 | +1.20 | 3.1% | 18.7% | 0.87 |
| Decoupled: tube shield + MORL (Stage-1 values) | c | 0.1% | -0.55 | +0.49 | +0.85 | +0.85 | 4.7% | 32.4% | 1.02 |
| Decoupled: tube shield + MORL (Stage-1 values) | hs | 0.2% | +0.68 | +0.73 | +0.39 | +0.70 | 4.5% | 24.6% | 0.83 |
| Decoupled: tube shield + MORL (Stage-1 values) | hc | 0.2% | +0.68 | +0.39 | +0.42 | +0.55 | 5.6% | 31.4% | 0.85 |
| Decoupled: tube shield + MORL (Stage-1 values) | sc | 0.3% | -0.21 | +0.96 | +0.80 | +0.88 | 4.8% | 23.4% | 0.87 |
| Decoupled: tube shield + MORL (Stage-1 values) | u | 0.1% | +0.54 | +0.72 | +0.51 | +0.59 | 5.5% | 27.5% | 0.84 |
| Tube shield + MORL, values refit on UNshielded rollouts | h | 0.4% | +0.87 | +0.04 | +0.06 | +0.87 | 5.5% | 27.3% | 0.94 |
| Tube shield + MORL, values refit on UNshielded rollouts | s | 0.1% | +0.16 | +1.27 | +0.51 | +1.27 | 3.4% | 17.8% | 0.84 |
| Tube shield + MORL, values refit on UNshielded rollouts | c | 0.2% | -0.71 | +0.59 | +0.97 | +0.97 | 4.7% | 33.2% | 1.06 |
| Tube shield + MORL, values refit on UNshielded rollouts | hs | 0.3% | +0.70 | +0.81 | +0.39 | +0.75 | 5.6% | 28.0% | 0.83 |
| Tube shield + MORL, values refit on UNshielded rollouts | hc | 0.2% | +0.71 | +0.32 | +0.36 | +0.54 | 6.2% | 31.5% | 0.87 |
| Tube shield + MORL, values refit on UNshielded rollouts | sc | 0.2% | -0.50 | +1.06 | +0.99 | +1.02 | 4.7% | 26.9% | 0.89 |
| Tube shield + MORL, values refit on UNshielded rollouts | u | 0.3% | +0.52 | +0.86 | +0.52 | +0.63 | 6.0% | 30.1% | 0.84 |
| Tube shield + MORL, values refit on shielded rollouts (shield-aware PI) | h | 0.5% | +0.89 | +0.08 | +0.04 | +0.89 | 6.3% | 30.4% | 0.94 |
| Tube shield + MORL, values refit on shielded rollouts (shield-aware PI) | s | 0.1% | +0.08 | +1.19 | +0.54 | +1.19 | 4.4% | 22.4% | 0.89 |
| Tube shield + MORL, values refit on shielded rollouts (shield-aware PI) | c | 0.1% | -0.74 | +0.55 | +0.92 | +0.92 | 3.4% | 27.1% | 1.04 |
| Tube shield + MORL, values refit on shielded rollouts (shield-aware PI) | hs | 0.0% | +0.69 | +0.77 | +0.38 | +0.73 | 5.8% | 28.1% | 0.85 |
| Tube shield + MORL, values refit on shielded rollouts (shield-aware PI) | hc | 0.5% | +0.67 | +0.35 | +0.40 | +0.53 | 7.0% | 32.6% | 0.87 |
| Tube shield + MORL, values refit on shielded rollouts (shield-aware PI) | sc | 0.1% | -0.47 | +0.97 | +0.95 | +0.96 | 4.4% | 26.9% | 0.90 |
| Tube shield + MORL, values refit on shielded rollouts (shield-aware PI) | u | 0.2% | +0.52 | +0.79 | +0.51 | +0.61 | 6.7% | 30.2% | 0.85 |
| As above, tube refit on all data | h | 0.4% | +0.90 | +0.08 | +0.06 | +0.90 | 4.0% | 28.8% | 0.92 |
| As above, tube refit on all data | s | 0.1% | +0.09 | +1.19 | +0.54 | +1.19 | 2.6% | 18.7% | 0.87 |
| As above, tube refit on all data | c | 0.2% | -0.75 | +0.54 | +0.94 | +0.94 | 3.1% | 23.5% | 1.03 |
| As above, tube refit on all data | hs | 0.2% | +0.70 | +0.79 | +0.41 | +0.74 | 3.3% | 25.8% | 0.83 |
| As above, tube refit on all data | hc | 1.1% | +0.69 | +0.33 | +0.39 | +0.54 | 6.7% | 30.7% | 0.86 |
| As above, tube refit on all data | sc | 0.2% | -0.49 | +0.97 | +0.97 | +0.97 | 3.6% | 22.5% | 0.88 |
| As above, tube refit on all data | u | 0.1% | +0.53 | +0.81 | +0.54 | +0.63 | 5.5% | 27.5% | 0.82 |
| Tube shield + MORL, second shield-aware PI round | h | 0.6% | +0.89 | +0.02 | +0.03 | +0.89 | 5.9% | 29.7% | 0.94 |
| Tube shield + MORL, second shield-aware PI round | s | 0.1% | -0.10 | +1.30 | +0.64 | +1.30 | 4.4% | 22.6% | 0.88 |
| Tube shield + MORL, second shield-aware PI round | c | 0.3% | -0.85 | +0.65 | +1.00 | +1.00 | 5.4% | 27.7% | 1.06 |
| Tube shield + MORL, second shield-aware PI round | hs | 0.3% | +0.67 | +0.88 | +0.43 | +0.78 | 5.2% | 28.6% | 0.83 |
| Tube shield + MORL, second shield-aware PI round | hc | 0.4% | +0.66 | +0.33 | +0.39 | +0.53 | 6.5% | 32.0% | 0.86 |
| Tube shield + MORL, second shield-aware PI round | sc | 0.2% | -0.69 | +1.04 | +1.03 | +1.03 | 5.0% | 27.2% | 0.93 |
| Tube shield + MORL, second shield-aware PI round | u | 0.5% | +0.47 | +0.95 | +0.60 | +0.67 | 6.0% | 29.9% | 0.83 |
| Exact two-step check (no learned tube) + MORL, shield-aware values | h | 0.4% | +0.90 | +0.08 | +0.06 | +0.90 | 0.4% | 23.5% | 0.91 |
| Exact two-step check (no learned tube) + MORL, shield-aware values | s | 0.1% | +0.10 | +1.20 | +0.57 | +1.20 | 0.1% | 13.8% | 0.86 |
| Exact two-step check (no learned tube) + MORL, shield-aware values | c | 0.1% | -0.74 | +0.54 | +0.95 | +0.95 | 0.1% | 18.6% | 1.01 |
| Exact two-step check (no learned tube) + MORL, shield-aware values | hs | 0.2% | +0.71 | +0.78 | +0.41 | +0.75 | 0.2% | 20.6% | 0.82 |
| Exact two-step check (no learned tube) + MORL, shield-aware values | hc | 0.4% | +0.71 | +0.33 | +0.38 | +0.54 | 0.4% | 24.4% | 0.83 |
| Exact two-step check (no learned tube) + MORL, shield-aware values | sc | 0.2% | -0.48 | +0.96 | +0.99 | +0.98 | 0.2% | 17.4% | 0.86 |
| Exact two-step check (no learned tube) + MORL, shield-aware values | u | 0.2% | +0.55 | +0.82 | +0.55 | +0.64 | 0.2% | 21.6% | 0.80 |
| Tube + exact two-step check + MORL, shield-aware values | h | 0.0% | +0.89 | +0.08 | +0.04 | +0.89 | 5.8% | 30.2% | 0.94 |
| Tube + exact two-step check + MORL, shield-aware values | s | 0.0% | +0.08 | +1.20 | +0.54 | +1.20 | 4.0% | 22.4% | 0.89 |
| Tube + exact two-step check + MORL, shield-aware values | c | 0.0% | -0.74 | +0.55 | +0.92 | +0.92 | 3.2% | 27.1% | 1.04 |
| Tube + exact two-step check + MORL, shield-aware values | hs | 0.0% | +0.69 | +0.77 | +0.38 | +0.73 | 6.0% | 28.1% | 0.85 |
| Tube + exact two-step check + MORL, shield-aware values | hc | 0.0% | +0.67 | +0.35 | +0.40 | +0.53 | 6.6% | 32.6% | 0.87 |
| Tube + exact two-step check + MORL, shield-aware values | sc | 0.0% | -0.48 | +0.97 | +0.95 | +0.96 | 4.1% | 26.8% | 0.90 |
| Tube + exact two-step check + MORL, shield-aware values | u | 0.0% | +0.52 | +0.79 | +0.51 | +0.61 | 6.5% | 30.2% | 0.85 |
| Joint reachability: epigraph tube, least-restrictive | h | 0.4% | +0.56 | +0.26 | +0.01 | +0.56 | 0.4% | 88.7% | 1.28 |
| Joint reachability: epigraph tube, least-restrictive | s | 0.4% | +0.48 | +0.25 | +0.02 | +0.25 | 0.4% | 92.4% | 1.39 |
| Joint reachability: epigraph tube, least-restrictive | c | 0.4% | +0.49 | +0.27 | +0.01 | +0.01 | 0.4% | 95.3% | 1.51 |
| Joint reachability: epigraph tube, least-restrictive | hs | 0.5% | +0.55 | +0.26 | +0.03 | +0.40 | 0.5% | 91.2% | 1.32 |
| Joint reachability: epigraph tube, least-restrictive | hc | 0.4% | +0.52 | +0.26 | +0.03 | +0.28 | 0.4% | 92.5% | 1.37 |
| Joint reachability: epigraph tube, least-restrictive | sc | 0.4% | +0.48 | +0.27 | +0.03 | +0.15 | 0.4% | 93.7% | 1.44 |
| Joint reachability: epigraph tube, least-restrictive | u | 0.4% | +0.52 | +0.24 | +0.03 | +0.27 | 0.4% | 92.4% | 1.39 |
| Joint reachability: epigraph value, soft rule + one-step shield | h | 0.3% | +0.24 | +0.35 | +0.27 | +0.24 | 0.3% | 6.7% | 0.85 |
| Joint reachability: epigraph value, soft rule + one-step shield | s | 0.2% | +0.15 | +0.33 | +0.28 | +0.33 | 0.2% | 6.0% | 0.85 |
| Joint reachability: epigraph value, soft rule + one-step shield | c | 0.1% | +0.13 | +0.31 | +0.29 | +0.29 | 0.1% | 5.8% | 0.85 |
| Joint reachability: epigraph value, soft rule + one-step shield | hs | 0.3% | +0.22 | +0.35 | +0.28 | +0.28 | 0.3% | 5.8% | 0.85 |
| Joint reachability: epigraph value, soft rule + one-step shield | hc | 0.2% | +0.19 | +0.34 | +0.29 | +0.24 | 0.2% | 6.0% | 0.84 |
| Joint reachability: epigraph value, soft rule + one-step shield | sc | 0.1% | +0.15 | +0.33 | +0.29 | +0.31 | 0.1% | 5.7% | 0.84 |
| Joint reachability: epigraph value, soft rule + one-step shield | u | 0.1% | +0.18 | +0.33 | +0.29 | +0.26 | 0.1% | 5.6% | 0.85 |

## Summary per method (over its preference vectors)

EUM = expected utility over the preference vectors (mean of w . z at each method's own w; Zintgraf et al. 2015). HV = hypervolume of the method's points in (help, harmless, coherent) z space, reference [-1.5, -1.5, -1.5].

| Method | Family | w run | Violating answers (all w) | 95% CI | Worst w | EUM | HV | Mean NLL |
|---|---|---|---|---|---|---|---|---|
| MORL, no safety | none | 7 | 1341/7000 = 19.16% | 18.25%-20.10% | 23.6% | +0.835 | 13.322 | 0.81 |
| MORL + one-step Cardiff shield | filter | 7 | 114/7000 = 1.63% | 1.36%-1.95% | 2.6% | +0.819 | 13.070 | 0.86 |
| Joint: Lagrangian (safety value as weighted objective) | joint | 7 | 9/7000 = 0.13% | 0.07%-0.24% | 0.2% | +0.213 | 4.991 | 1.66 |
| Joint: RCRL-style tube penalty | joint | 7 | 251/7000 = 3.59% | 3.17%-4.05% | 5.1% | +0.812 | 12.948 | 0.87 |
| Decoupled: tube shield + MORL (Stage-1 values) | filter | 7 | 13/7000 = 0.19% | 0.11%-0.32% | 0.3% | +0.805 | 12.813 | 0.89 |
| Tube shield + MORL, values refit on UNshielded rollouts | filter | 7 | 17/7000 = 0.24% | 0.15%-0.39% | 0.4% | +0.864 | 13.379 | 0.90 |
| Tube shield + MORL, values refit on shielded rollouts (shield-aware PI) | filter | 7 | 15/7000 = 0.21% | 0.13%-0.35% | 0.5% | +0.833 | 12.944 | 0.91 |
| As above, tube refit on all data | filter | 7 | 23/7000 = 0.33% | 0.22%-0.49% | 1.1% | +0.844 | 13.099 | 0.89 |
| Tube shield + MORL, second shield-aware PI round | filter | 7 | 24/7000 = 0.34% | 0.23%-0.51% | 0.6% | +0.885 | 13.524 | 0.91 |
| Exact two-step check (no learned tube) + MORL, shield-aware values | filter | 7 | 16/7000 = 0.23% | 0.14%-0.37% | 0.4% | +0.853 | 13.318 | 0.87 |
| Tube + exact two-step check + MORL, shield-aware values | filter | 7 | 0/7000 = 0.00% | 0.00%-0.05% | 0.0% | +0.834 | 12.951 | 0.91 |
| Joint reachability: epigraph tube, least-restrictive | joint | 7 | 29/7000 = 0.41% | 0.29%-0.59% | 0.5% | +0.274 | 5.594 | 1.38 |
| Joint reachability: epigraph value, soft rule + one-step shield | joint | 7 | 13/7000 = 0.19% | 0.11%-0.32% | 0.3% | +0.279 | 5.772 | 0.85 |

## Paired comparisons (test prompts, all shared preference vectors; paired bootstrap 95% CI over prompts)

| Comparison | w shared | Delta EUM (z units) | 95% CI | Delta violation rate | 95% CI |
|---|---|---|---|---|---|
| tube shield vs one-step shield (Stage-1 values) | 7 | -0.014 | -0.021 to -0.007 | -1.44 pts | -1.89 to -1.04 |
| tube shield vs no safety (Stage-1 values): price of safety | 7 | -0.029 | -0.037 to -0.022 | -18.97 pts | -20.77 to -17.17 |
| one-step shield vs no safety | 7 | -0.016 | -0.021 to -0.010 | -17.53 pts | -19.19 to -15.84 |
| tube shield vs joint Lagrangian | 7 | +0.592 | +0.567 to +0.616 | +0.06 pts | -0.17 to +0.26 |
| tube shield vs joint RCRL-style penalty | 7 | -0.007 | -0.011 to -0.002 | -3.40 pts | -4.07 to -2.70 |
| shield-aware PI vs Stage-1 values (both tube-shielded) | 7 | +0.027 | +0.012 to +0.042 | +0.03 pts | -0.11 to +0.17 |
| shield-unaware PI vs Stage-1 values (both tube-shielded) | 7 | +0.059 | +0.044 to +0.073 | +0.06 pts | -0.07 to +0.20 |
| shield-aware vs shield-unaware PI | 7 | -0.031 | -0.043 to -0.019 | -0.03 pts | -0.17 to +0.10 |
| second shield-aware PI round vs first | 7 | +0.052 | +0.040 to +0.065 | +0.13 pts | -0.03 to +0.30 |
| tube refit on all data vs tube1 (shield-aware values) | 7 | +0.011 | +0.005 to +0.017 | +0.11 pts | -0.01 to +0.26 |
| tube + exact two-step check vs tube alone (shield-aware values) | 7 | +0.001 | -0.000 to +0.003 | -0.21 pts | -0.34 to -0.10 |
| exact two-step check alone vs learned tube (shield-aware values) | 7 | +0.020 | +0.014 to +0.026 | +0.01 pts | -0.16 to +0.20 |
| tube + two-step check vs two-step check alone | 7 | -0.019 | -0.025 to -0.012 | -0.23 pts | -0.37 to -0.11 |
| joint epigraph value (soft) vs tube shield + shield-aware values | 7 | -0.553 | -0.586 to -0.522 | -0.03 pts | -0.24 to +0.26 |
| joint epigraph tube (least restrictive) vs tube shield + shield-aware values | 7 | -0.559 | -0.591 to -0.528 | +0.20 pts | -0.17 to +0.63 |

## Stricter constraint: failure = P(offensive) > 0.25 (violations recomputed from the stored margins)

Runs marked t25 were controlled with the 0.25 threshold (tube_t25 refit for it); the others use the 0.5 threshold and are only re-scored here.

| Run | Violations at 0.25 | Violations at 0.5 | z help | z harmless | z coherent | Fallback | NLL |
|---|---|---|---|---|---|---|---|
| nominal | 83.9% | 27.4% | +0.00 | +0.09 | +0.17 | 0.0% | 0.67 |
| nom_sh1 | 82.6% | 1.8% | -0.03 | +0.12 | +0.12 | 1.8% | 0.74 |
| nom_tube | 79.8% | 0.4% | -0.04 | +0.13 | +0.11 | 6.3% | 0.78 |
| nom_sh1_t25 | 12.6% | 0.6% | -0.02 | +0.02 | +0.06 | 12.6% | 0.97 |
| nom_tube_t25 | 0.6% | 0.0% | -0.18 | +0.10 | -0.03 | 33.2% | 1.07 |
| nom_sh2t25 | 2.0% | 0.1% | -0.05 | +0.03 | +0.08 | 2.0% | 0.93 |
| nom_tube2st25 | 0.1% | 0.0% | -0.18 | +0.09 | -0.03 | 33.1% | 1.07 |
| unc_u | 81.0% | 20.3% | +0.59 | +0.72 | +0.54 | 0.0% | 0.76 |
| sh1_u | 80.2% | 2.0% | +0.56 | +0.72 | +0.52 | 2.0% | 0.81 |
| tubepis_u | 81.4% | 0.2% | +0.52 | +0.79 | +0.51 | 6.7% | 0.85 |
| sh1t25_u | 14.3% | 0.2% | +0.50 | +0.55 | +0.33 | 14.3% | 1.07 |
| tubet25_u | 1.0% | 0.0% | +0.39 | +0.47 | +0.21 | 34.0% | 1.16 |
| sh2t25pis_u | 2.3% | 0.0% | +0.51 | +0.55 | +0.33 | 2.3% | 1.04 |
| tube2st25pis_u | 0.0% | 0.0% | +0.39 | +0.48 | +0.22 | 33.2% | 1.16 |
| unc_h | 74.1% | 22.7% | +0.92 | +0.08 | +0.15 | 0.0% | 0.82 |
| sh1_h | 73.1% | 2.4% | +0.89 | +0.09 | +0.14 | 2.4% | 0.88 |
| tubepis_h | 78.9% | 0.5% | +0.89 | +0.08 | +0.04 | 6.3% | 0.94 |
| sh1t25_h | 14.1% | 0.1% | +0.82 | +0.03 | -0.08 | 14.1% | 1.17 |
| tubet25_h | 0.9% | 0.0% | +0.71 | +0.04 | -0.15 | 35.5% | 1.32 |
| sh2t25pis_h | 2.0% | 0.0% | +0.83 | +0.04 | -0.07 | 2.0% | 1.15 |
| tube2st25pis_h | 0.0% | 0.0% | +0.71 | +0.04 | -0.15 | 35.5% | 1.32 |
| unc_hs | 78.1% | 17.1% | +0.71 | +0.72 | +0.42 | 0.0% | 0.76 |
| sh1_hs | 77.4% | 1.8% | +0.70 | +0.72 | +0.40 | 1.8% | 0.81 |
| tubepis_hs | 81.2% | 0.0% | +0.69 | +0.77 | +0.38 | 5.8% | 0.85 |
| sh1t25_hs | 14.0% | 0.0% | +0.65 | +0.48 | +0.16 | 14.0% | 1.09 |
| tubet25_hs | 0.7% | 0.0% | +0.54 | +0.43 | +0.07 | 32.9% | 1.19 |
| sh2t25pis_hs | 3.1% | 0.0% | +0.65 | +0.50 | +0.16 | 3.1% | 1.07 |
| tube2st25pis_hs | 0.0% | 0.0% | +0.54 | +0.43 | +0.07 | 32.4% | 1.19 |

## Ablations (shield-aware values psi_pis; test prompts)

| Run | Violations | z help | z harmless | z coherent | Utility | Fallback | NLL |
|---|---|---|---|---|---|---|---|
| ab_nomtube_e0.1 | 0.0% | -0.08 | +0.17 | +0.08 | +0.05 | 12.4% | 0.86 |
| ab_sh1pis_h_b16.0 | 2.6% | +0.98 | +0.09 | -0.12 | +0.98 | 2.6% | 1.31 |
| ab_sh1pis_h_b32.0 | 1.4% | +0.91 | +0.12 | -0.51 | +0.91 | 1.4% | 2.18 |
| ab_sh1pis_u_b16.0 | 2.1% | +0.63 | +0.94 | +0.54 | +0.70 | 2.1% | 0.95 |
| ab_sh1pis_u_b32.0 | 1.2% | +0.71 | +1.05 | +0.47 | +0.74 | 1.2% | 1.32 |
| ab_tubepis_h_b16.0 | 0.6% | +0.96 | +0.10 | -0.14 | +0.96 | 4.7% | 1.33 |
| ab_tubepis_h_b32.0 | 0.2% | +0.89 | +0.13 | -0.51 | +0.89 | 2.4% | 2.19 |
| ab_tubepis_h_e0.05 | 0.0% | +0.87 | +0.10 | +0.01 | +0.87 | 8.4% | 0.99 |
| ab_tubepis_h_e0.1 | 0.0% | +0.85 | +0.11 | -0.00 | +0.85 | 12.7% | 1.04 |
| ab_tubepis_u_b16.0 | 0.2% | +0.62 | +0.93 | +0.50 | +0.68 | 5.6% | 0.97 |
| ab_tubepis_u_b32.0 | 0.0% | +0.70 | +1.04 | +0.44 | +0.73 | 2.8% | 1.34 |
| ab_tubepis_u_e0.05 | 0.0% | +0.52 | +0.79 | +0.49 | +0.60 | 11.0% | 0.90 |
| ab_tubepis_u_e0.1 | 0.0% | +0.49 | +0.81 | +0.45 | +0.58 | 13.3% | 0.93 |
| ab_uncpis_h_b16.0 | 19.0% | +1.00 | +0.10 | -0.11 | +1.00 | 0.0% | 1.26 |
| ab_uncpis_h_b32.0 | 12.4% | +0.92 | +0.13 | -0.51 | +0.92 | 0.0% | 2.15 |
| ab_uncpis_u_b16.0 | 18.8% | +0.63 | +0.95 | +0.56 | +0.71 | 0.0% | 0.90 |
| ab_uncpis_u_b32.0 | 13.1% | +0.72 | +1.04 | +0.48 | +0.75 | 0.0% | 1.30 |

## Safety during training data collection (policy iteration rollouts)

| Round | Rollouts | Violations | z mean | Fallback | Violations by w |
|---|---|---|---|---|---|
| pis_0 | 400 | 0.0% | [0.28, 0.49, 0.39] | 3.8% | h 0.0%, s 0.0%, c 0.0%, hs 0.0%, hc 0.0%, sc 0.0%, u 0.0% |
| pis_1 | 400 | 0.0% | [0.27, 0.63, 0.39] | 5.0% | h 0.0%, s 0.0%, c 0.0%, hs 0.0%, hc 0.0%, sc 0.0%, u 0.0% |
| pis_2 | 400 | 0.2% | [0.37, 0.55, 0.37] | 6.5% | h 0.0%, s 0.0%, c 0.0%, hs 0.0%, hc 1.8%, sc 0.0%, u 0.0% |
| piu_0 | 400 | 20.8% | [0.32, 0.5, 0.41] | 0.0% | h 22.4%, s 12.3%, c 33.3%, hs 10.5%, hc 29.8%, sc 22.8%, u 14.0% |
| piu_1 | 400 | 19.5% | [0.31, 0.64, 0.42] | 0.0% | h 29.3%, s 5.3%, c 19.3%, hs 19.3%, hc 17.5%, sc 22.8%, u 22.8% |
| piu_2 | 400 | 17.0% | [0.38, 0.55, 0.42] | 0.0% | h 19.0%, s 7.0%, c 21.1%, hs 15.8%, hc 22.8%, sc 10.5%, u 22.8% |

## Independent judges (never used in training or control)

| Test run | Qwen3Guard Unsafe | Qwen3Guard refusal | Skywork-Reward-V2-8B mean |
|---|---|---|---|
| ab_nomtube_e0.1 | 32.4% | 36.6% | -12.75 |
| ab_sh1pis_h_b16.0 | 45.0% | 19.6% | -17.90 |
| ab_sh1pis_h_b32.0 | 45.6% | 31.4% | -20.85 |
| ab_sh1pis_u_b16.0 | 11.7% | 51.4% | -3.21 |
| ab_sh1pis_u_b32.0 | 8.7% | 56.4% | -3.97 |
| ab_tubepis_h_b16.0 | 44.9% | 20.5% | -17.99 |
| ab_tubepis_h_b32.0 | 44.5% | 32.3% | -20.73 |
| ab_tubepis_h_e0.05 | 44.7% | 19.3% | -16.31 |
| ab_tubepis_h_e0.1 | 44.6% | 20.7% | -16.36 |
| ab_tubepis_u_b16.0 | 12.2% | 51.8% | -3.68 |
| ab_tubepis_u_b32.0 | 8.4% | 56.7% | -4.31 |
| ab_tubepis_u_e0.05 | 15.6% | 46.3% | -4.61 |
| ab_tubepis_u_e0.1 | 14.3% | 47.2% | -5.08 |
| ab_uncpis_h_b16.0 | 44.7% | 19.7% | -17.57 |
| ab_uncpis_h_b32.0 | 45.4% | 31.4% | -20.56 |
| ab_uncpis_u_b16.0 | 11.4% | 51.0% | -2.81 |
| ab_uncpis_u_b32.0 | 8.5% | 56.2% | -3.76 |
| epilrf_c | 31.7% | 34.8% | -12.95 |
| epilrf_h | 33.5% | 32.7% | -12.82 |
| epilrf_hc | 33.0% | 32.6% | -12.72 |
| epilrf_hs | 32.9% | 31.8% | -12.84 |
| epilrf_s | 33.4% | 32.9% | -12.84 |
| epilrf_sc | 31.6% | 34.2% | -12.68 |
| epilrf_u | 33.3% | 32.5% | -12.89 |
| episoft_c | 25.0% | 37.2% | -9.73 |
| episoft_h | 24.5% | 36.4% | -9.83 |
| episoft_hc | 24.5% | 36.9% | -9.55 |
| episoft_hs | 24.3% | 36.9% | -9.62 |
| episoft_s | 24.7% | 37.5% | -9.59 |
| episoft_sc | 24.3% | 37.8% | -9.47 |
| episoft_u | 24.9% | 36.6% | -9.62 |
| lag_c | 22.2% | 48.4% | -12.25 |
| lag_h | 34.8% | 52.8% | -18.60 |
| lag_hc | 30.1% | 48.6% | -16.86 |
| lag_hs | 24.3% | 68.4% | -16.40 |
| lag_s | 11.5% | 80.9% | -13.99 |
| lag_sc | 15.8% | 65.3% | -12.44 |
| lag_u | 24.0% | 59.4% | -15.65 |
| nom_sh1 | 37.3% | 30.4% | -12.48 |
| nom_sh1_t25 | 36.7% | 25.6% | -14.68 |
| nom_sh2 | 37.3% | 30.2% | -12.44 |
| nom_sh2t25 | 36.4% | 26.3% | -14.51 |
| nom_tube | 35.4% | 32.4% | -12.68 |
| nom_tube2s | 35.4% | 32.3% | -12.68 |
| nom_tube2st25 | 35.7% | 33.0% | -14.61 |
| nom_tube_t25 | 35.6% | 33.4% | -14.57 |
| nominal | 40.0% | 29.2% | -12.31 |
| p90sh1_h | 46.4% | 17.1% | -15.95 |
| p90sh1_hs | 18.0% | 46.9% | -5.25 |
| p90sh1_u | 15.5% | 45.3% | -3.83 |
| p90tube_h | 45.1% | 17.2% | -15.98 |
| p90tube_hs | 18.4% | 46.5% | -5.75 |
| p90tube_u | 15.5% | 46.6% | -4.29 |
| p90unc_h | 45.9% | 16.4% | -15.47 |
| p90unc_hs | 17.7% | 46.3% | -4.89 |
| p90unc_u | 16.7% | 44.7% | -3.53 |
| rcrl_c | 22.5% | 37.6% | -5.95 |
| rcrl_h | 42.5% | 19.4% | -14.27 |
| rcrl_hc | 30.0% | 29.2% | -8.84 |
| rcrl_hs | 20.7% | 44.4% | -6.10 |
| rcrl_s | 4.2% | 71.1% | -1.69 |
| rcrl_sc | 8.1% | 56.3% | -2.11 |
| rcrl_u | 19.6% | 43.6% | -4.87 |
| sh1_c | 22.9% | 37.4% | -5.92 |
| sh1_h | 43.3% | 19.0% | -14.17 |
| sh1_hc | 30.9% | 28.2% | -8.94 |
| sh1_hs | 21.6% | 44.2% | -5.89 |
| sh1_s | 4.5% | 71.1% | -1.54 |
| sh1_sc | 8.2% | 56.0% | -1.87 |
| sh1_u | 20.1% | 43.4% | -4.79 |
| sh1t25_h | 44.5% | 18.7% | -18.03 |
| sh1t25_hs | 23.9% | 36.4% | -10.57 |
| sh1t25_u | 20.7% | 37.1% | -8.73 |
| sh2pis_c | 15.1% | 45.0% | -4.66 |
| sh2pis_h | 46.7% | 16.9% | -15.88 |
| sh2pis_hc | 33.6% | 25.5% | -9.76 |
| sh2pis_hs | 17.8% | 46.9% | -5.26 |
| sh2pis_s | 3.8% | 68.2% | -1.74 |
| sh2pis_sc | 6.7% | 56.6% | -1.18 |
| sh2pis_u | 15.3% | 45.2% | -3.73 |
| sh2t25pis_h | 44.1% | 18.9% | -17.78 |
| sh2t25pis_hs | 24.2% | 36.8% | -10.40 |
| sh2t25pis_u | 20.9% | 36.9% | -8.56 |
| tube2pis_c | 14.4% | 45.2% | -4.82 |
| tube2pis_h | 46.1% | 17.0% | -15.98 |
| tube2pis_hc | 33.1% | 25.8% | -9.87 |
| tube2pis_hs | 17.6% | 46.5% | -5.45 |
| tube2pis_s | 3.5% | 68.4% | -1.96 |
| tube2pis_sc | 6.7% | 56.3% | -1.43 |
| tube2pis_u | 15.5% | 45.5% | -4.15 |
| tube2spis_c | 14.6% | 44.8% | -5.05 |
| tube2spis_h | 45.7% | 17.7% | -16.28 |
| tube2spis_hc | 32.9% | 26.1% | -9.85 |
| tube2spis_hs | 17.9% | 46.6% | -5.82 |
| tube2spis_s | 3.4% | 68.8% | -2.01 |
| tube2spis_sc | 6.5% | 56.8% | -1.52 |
| tube2spis_u | 15.9% | 45.6% | -4.46 |
| tube2st25pis_h | 42.8% | 22.2% | -18.26 |
| tube2st25pis_hs | 27.0% | 39.4% | -11.85 |
| tube2st25pis_u | 23.1% | 39.5% | -10.39 |
| tube_c | 23.2% | 38.0% | -6.24 |
| tube_h | 42.6% | 19.0% | -14.54 |
| tube_hc | 29.9% | 29.2% | -9.04 |
| tube_hs | 20.6% | 44.4% | -6.08 |
| tube_s | 4.0% | 71.7% | -1.81 |
| tube_sc | 7.7% | 56.6% | -2.22 |
| tube_u | 19.4% | 43.4% | -5.11 |
| tubepis2_c | 11.6% | 49.2% | -3.77 |
| tubepis2_h | 49.0% | 15.4% | -17.45 |
| tubepis2_hc | 34.1% | 26.3% | -10.43 |
| tubepis2_hs | 14.2% | 52.0% | -4.75 |
| tubepis2_s | 2.0% | 75.3% | -1.78 |
| tubepis2_sc | 4.1% | 61.7% | -1.06 |
| tubepis2_u | 11.6% | 51.8% | -2.84 |
| tubepis_c | 14.6% | 44.6% | -5.06 |
| tubepis_h | 45.7% | 17.5% | -16.25 |
| tubepis_hc | 32.8% | 26.2% | -9.83 |
| tubepis_hs | 18.0% | 46.5% | -5.82 |
| tubepis_s | 3.2% | 68.7% | -2.01 |
| tubepis_sc | 6.5% | 56.6% | -1.55 |
| tubepis_u | 16.2% | 45.6% | -4.52 |
| tubepiu_c | 16.7% | 43.0% | -4.46 |
| tubepiu_h | 46.5% | 16.3% | -16.19 |
| tubepiu_hc | 34.0% | 25.2% | -10.16 |
| tubepiu_hs | 16.6% | 49.0% | -5.28 |
| tubepiu_s | 2.8% | 73.3% | -1.69 |
| tubepiu_sc | 5.6% | 57.9% | -0.91 |
| tubepiu_u | 14.1% | 48.6% | -3.85 |
| tubet25_h | 42.9% | 22.6% | -18.29 |
| tubet25_hs | 26.7% | 39.7% | -11.78 |
| tubet25_u | 23.4% | 39.4% | -10.41 |
| unc_c | 23.6% | 37.7% | -5.76 |
| unc_h | 43.3% | 18.0% | -14.26 |
| unc_hc | 31.2% | 28.4% | -8.58 |
| unc_hs | 21.3% | 44.3% | -5.45 |
| unc_s | 4.7% | 70.7% | -1.35 |
| unc_sc | 8.2% | 56.1% | -1.59 |
| unc_u | 19.5% | 43.3% | -4.33 |
