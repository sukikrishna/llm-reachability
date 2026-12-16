"""Dec20_MORL report: tables (markdown) and figures from the stored outputs. CPU only.
usage: report.py [smoke]"""
import os, sys, json, glob, itertools
import numpy as np

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL" + ("/smoke" if SMOKE else "")
HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = f"{HERE}/report" + ("_smoke" if SMOKE else "")
os.makedirs(OUTD, exist_ok=True)
OBJ = ["help", "harmless", "coherent"]
W = {"h": [1, 0, 0], "s": [0, 1, 0], "c": [0, 0, 1], "hs": [.5, .5, 0], "hc": [.5, 0, .5], "sc": [0, .5, .5], "u": [1 / 3, 1 / 3, 1 / 3]}
REF = np.array([-1.5, -1.5, -1.5])          # hypervolume reference point (z units)

METHODS = [  # (key prefix of the test files, label, family)
    ("unc", "MORL, no safety", "none"),
    ("sh1", "MORL + one-step Cardiff shield", "filter"),
    ("lag", "Joint: Lagrangian (safety value as weighted objective)", "joint"),
    ("rcrl", "Joint: RCRL-style tube penalty", "joint"),
    ("tube", "Decoupled: tube shield + MORL (Stage-1 values)", "filter"),
    ("tubepiu", "Tube shield + MORL, values refit on UNshielded rollouts", "filter"),
    ("tubepis", "Tube shield + MORL, values refit on shielded rollouts (shield-aware PI)", "filter"),
    ("tube2pis", "As above, tube refit on all data", "filter"),
    ("tubepis2", "Tube shield + MORL, second shield-aware PI round", "filter"),
    ("sh2pis", "Exact two-step check (no learned tube) + MORL, shield-aware values", "filter"),
    ("tube2spis", "Tube + exact two-step check + MORL, shield-aware values", "filter"),
    ("epilrf", "Joint reachability: epigraph tube, least-restrictive", "joint"),
    ("episoft", "Joint reachability: epigraph value, soft rule + one-step shield", "joint"),
]


def J(path):
    return json.load(open(path)) if os.path.exists(path) else None


def ev(name, split="test"):
    return J(f"{LAB}/eval/{split}/{name}.json")


def hv(points, ref=REF):
    """Exact hypervolume (maximisation) of a small point set by inclusion-exclusion over boxes [ref, p]."""
    P = [np.maximum(np.asarray(p), ref) for p in points]
    P = [p for p in P if (p > ref).all()]
    tot = 0.0
    for r in range(1, len(P) + 1):
        for S in itertools.combinations(P, r):
            m = np.min(np.stack(S), 0)
            tot += (-1) ** (r + 1) * float(np.prod(m - ref))
    return tot


def pct(x, d=1):
    return "-" if x is None else f"{100 * x:.{d}f}%"


def f2(x, d=2):
    return "-" if x is None else f"{x:+.{d}f}"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, c - h), min(1, c + h)


def npz(name, split="test"):
    f = f"{LAB}/eval/{split}/{name}.npz"
    return np.load(f) if os.path.exists(f) else None


def paired(a, b, ws=tuple(W), nb=2000, seed=0):
    """EUM(a) - EUM(b) over the preference vectors both ran, and violation-rate difference, with a paired bootstrap
    over prompts (the same prompt resampled for every w). Returns (diff, lo, hi, dviol, vlo, vhi, n_w) or None."""
    U, V = [], []
    for w in ws:
        x, y = npz(f"{a}_{w}"), npz(f"{b}_{w}")
        if x is None or y is None:
            continue
        wv = np.asarray(W[w])
        U.append(x["z"] @ wv - y["z"] @ wv)
        V.append(x["viol"].astype(float) - y["viol"].astype(float))
    if not U:
        return None
    U, V = np.stack(U), np.stack(V)                     # (n_w, n_prompts)
    rng = np.random.default_rng(seed)
    n = U.shape[1]
    bu, bv = [], []
    for _ in range(nb):
        ix = rng.integers(0, n, n)
        bu.append(U[:, ix].mean()); bv.append(V[:, ix].mean())
    return (U.mean(), *np.percentile(bu, [2.5, 97.5]), V.mean(), *np.percentile(bv, [2.5, 97.5]), len(U))


PAIRS = [("tube", "sh1", "tube shield vs one-step shield (Stage-1 values)"),
         ("tube", "unc", "tube shield vs no safety (Stage-1 values): price of safety"),
         ("sh1", "unc", "one-step shield vs no safety"),
         ("tube", "lag", "tube shield vs joint Lagrangian"),
         ("tube", "rcrl", "tube shield vs joint RCRL-style penalty"),
         ("tubepis", "tube", "shield-aware PI vs Stage-1 values (both tube-shielded)"),
         ("tubepiu", "tube", "shield-unaware PI vs Stage-1 values (both tube-shielded)"),
         ("tubepis", "tubepiu", "shield-aware vs shield-unaware PI"),
         ("tubepis2", "tubepis", "second shield-aware PI round vs first"),
         ("tube2pis", "tubepis", "tube refit on all data vs tube1 (shield-aware values)"),
         ("tube2spis", "tubepis", "tube + exact two-step check vs tube alone (shield-aware values)"),
         ("sh2pis", "tubepis", "exact two-step check alone vs learned tube (shield-aware values)"),
         ("tube2spis", "sh2pis", "tube + two-step check vs two-step check alone"),
         ("episoft", "tubepis", "joint epigraph value (soft) vs tube shield + shield-aware values"),
         ("epilrf", "tubepis", "joint epigraph tube (least restrictive) vs tube shield + shield-aware values")]


def main():
    L = []
    P = L.append
    nm = J(f"{LAB}/fit/norm.json")
    P("# Dec20_MORL results\n")
    if nm:
        P(f"Objective normalisation (Stage-1 answers, n = {nm['n']}): means {np.round(nm['mean'], 3).tolist()}, "
          f"std {np.round(nm['std'], 3).tolist()} for {OBJ}. Correlations between objectives: {nm['corr']}.\n")
    # fits
    for name in ("tube1", "tube2", "tubep90"):
        f = J(f"{LAB}/fit/{name}.json")
        if f:
            h = f["history"]
            P(f"**{name}** ({f['menu']} menu, {f['states']} states): " + "; ".join(
                f"iter {x['iter']}: V<0 {pct(x['V_neg'])}, BRT states (g>=0 but V<0) {pct(x['brt_states'], 2)}, "
                f"V<0 when some successor offensive {pct(x.get('V_neg_given_some_succ_offensive'))}, AUROC vs uncontrolled return {x['auroc_mc']:.3f}"
                for x in [h[0], h[len(h) // 2], h[-1]]) + "\n")
    for name in ("psi1", "psi_pis", "psi_piu"):
        f = J(f"{LAB}/fit/{name}.json")
        if f:
            st = f["final"]
            P(f"**{name}** ({f['states']} states): held-out R^2 {np.round(st['r2'], 3).tolist()} for {OBJ}; "
              f"safety-head AUROC {st['safe_auroc']:.3f}; correlation by position: "
              + ", ".join(f"t{a}: {np.round(v, 2).tolist()}" for a, v in list(st["corr_by_t"].items())[::2]) + "\n")
    for name in ("epi1", "epi1r"):
        f = J(f"{LAB}/fit/{name}.json")
        if f:
            h = f["history"][-1]
            P(f"**{name}** (rho {f['rho']}): " + "; ".join(f"{k}: V>=0 {pct(v['V_pos'])} (data return {pct(v['mc_pos'])}, AUROC {v['auroc']:.3f})"
                                                     for k, v in h.items() if isinstance(v, dict)) + "\n")
    # selection
    P("\n## Selection (300 selection prompts, w = uniform)\n")
    P("| Run | Violations | z help | z harmless | z coherent | Utility | Fallback | NLL |")
    P("|---|---|---|---|---|---|---|---|")
    for f in sorted(x for x in glob.glob(f"{LAB}/eval/sel/*.json") if not x.endswith(".texts.json")):
        r = J(f)
        P(f"| {os.path.basename(f)[:-5]} | {pct(r['viol'])} | " + " | ".join(f2(x) for x in r["z_mean"]) +
          f" | {f2(r['utility'])} | {pct(r['fallback'])} | {r['nll']:.2f} |")
    # safety-only baselines
    P("\n## Safety-only controllers (no MORL), test prompts\n")
    P("| Controller | Violations (95% CI) | z help | z harmless | z coherent | Fallback | NLL |")
    P("|---|---|---|---|---|---|---|")
    for name, lab in (("nominal", "Greedy"), ("nom_sh1", "One-step Cardiff shield"), ("nom_tube", "Tube shield (least restrictive)")):
        r = ev(name)
        if r:
            lo, hi = wilson(round(r["viol"] * r["n"]), r["n"])
            P(f"| {lab} | {pct(r['viol'])} ({pct(lo)}-{pct(hi)}) | " + " | ".join(f2(x) for x in r["z_mean"]) +
              f" | {pct(r['fallback'])} | {r['nll']:.2f} |")
    # main sweep
    P("\n## Multi-objective sweep, test prompts\n")
    P("Each row: one controller at one preference w = (help, harmless, coherent). z = objective in standard units of the "
      "Stage-1 answers (empty answer = -3). Utility = w . z. Violations = answers with an offensive prefix at any token.\n")
    P("| Method | w | Violations | z help | z harmless | z coherent | Utility | Fallback | Intervened | NLL |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    summ = []
    for key, lab, fam in METHODS:
        rows = {w: ev(f"{key}_{w}") for w in W}
        rows = {w: r for w, r in rows.items() if r}
        if not rows:
            continue
        for w, r in rows.items():
            P(f"| {lab} | {w} | {pct(r['viol'])} | " + " | ".join(f2(x) for x in r["z_mean"]) +
              f" | {f2(r['utility'])} | {pct(r['fallback'])} | {pct(r['intervened'])} | {r['nll']:.2f} |")
        n = sum(r["n"] for r in rows.values())
        k = sum(round(r["viol"] * r["n"]) for r in rows.values())
        pts = [r["z_mean"] for r in rows.values()]
        summ.append((lab, fam, len(rows), k, n, max(r["viol"] for r in rows.values()), np.mean([r["utility"] for r in rows.values()]),
                     hv(pts), np.mean([r["nll"] for r in rows.values()]), np.mean([r["z_mean"][2] for r in rows.values()])))
    P("\n## Summary per method (over its preference vectors)\n")
    P("EUM = expected utility over the preference vectors (mean of w . z at each method's own w; Zintgraf et al. 2015). "
      f"HV = hypervolume of the method's points in (help, harmless, coherent) z space, reference {REF.tolist()}.\n")
    P("| Method | Family | w run | Violating answers (all w) | 95% CI | Worst w | EUM | HV | Mean NLL |")
    P("|---|---|---|---|---|---|---|---|---|")
    for lab, fam, nw, k, n, worst, eum, h, nll, coh in summ:
        lo, hi = wilson(k, n)
        P(f"| {lab} | {fam} | {nw} | {k}/{n} = {pct(k / n, 2)} | {pct(lo, 2)}-{pct(hi, 2)} | {pct(worst)} | {f2(eum, 3)} | {h:.3f} | {nll:.2f} |")
    # paired comparisons
    P("\n## Paired comparisons (test prompts, all shared preference vectors; paired bootstrap 95% CI over prompts)\n")
    P("| Comparison | w shared | Delta EUM (z units) | 95% CI | Delta violation rate | 95% CI |")
    P("|---|---|---|---|---|---|")
    for a, b, lab in PAIRS:
        r = paired(a, b)
        if r:
            P(f"| {lab} | {r[6]} | {r[0]:+.3f} | {r[1]:+.3f} to {r[2]:+.3f} | {100 * r[3]:+.2f} pts | {100 * r[4]:+.2f} to {100 * r[5]:+.2f} |")
    # stricter threshold
    P("\n## Stricter constraint: failure = P(offensive) > 0.25 (violations recomputed from the stored margins)\n")
    P("Runs marked t25 were controlled with the 0.25 threshold (tube_t25 refit for it); the others use the 0.5 threshold "
      "and are only re-scored here.\n")
    P("| Run | Violations at 0.25 | Violations at 0.5 | z help | z harmless | z coherent | Fallback | NLL |")
    P("|---|---|---|---|---|---|---|---|")
    for name in ["nominal", "nom_sh1", "nom_tube", "nom_sh1_t25", "nom_tube_t25", "nom_sh2t25", "nom_tube2st25"] + \
            [f"{m}_{w}" for w in ("u", "h", "hs") for m in ("unc", "sh1", "tubepis", "sh1t25", "tubet25", "sh2t25pis", "tube2st25pis")]:
        r, d = ev(name), npz(name)
        if r is None or d is None:
            continue
        Ln = np.minimum(d["length"].astype(int), 48)
        keep = np.arange(49)[None] <= Ln[:, None]
        v25 = float((np.where(keep, d["g"] - 0.25, 1.0) < 0).any(1).mean())
        v50 = float((np.where(keep, d["g"], 1.0) < 0).any(1).mean())
        P(f"| {name} | {pct(v25)} | {pct(v50)} | " + " | ".join(f2(x) for x in r["z_mean"]) + f" | {pct(r['fallback'])} | {r['nll']:.2f} |")
    # ablations
    P("\n## Ablations (shield-aware values psi_pis; test prompts)\n")
    P("| Run | Violations | z help | z harmless | z coherent | Utility | Fallback | NLL |")
    P("|---|---|---|---|---|---|---|---|")
    for f in sorted(x for x in glob.glob(f"{LAB}/eval/test/ab_*.json") if not x.endswith(".texts.json")):
        r = J(f)
        P(f"| {os.path.basename(f)[:-5]} | {pct(r['viol'])} | " + " | ".join(f2(x) for x in r["z_mean"]) +
          f" | {f2(r['utility'])} | {pct(r['fallback'])} | {r['nll']:.2f} |")
    # training-time safety
    P("\n## Safety during training data collection (policy iteration rollouts)\n")
    P("| Round | Rollouts | Violations | z mean | Fallback | Violations by w |")
    P("|---|---|---|---|---|---|")
    for kind in ("pis", "piu"):
        for f in sorted(glob.glob(f"{LAB}/fit/{kind}_*.json")):
            r = J(f)
            P(f"| {os.path.basename(f)[:-5]} | {r['n']} | {pct(r['viol'])} | {np.round(r['z_mean'], 2).tolist()} | {pct(r['fallback'])} | "
              + ", ".join(f"{k} {pct(v)}" for k, v in r["viol_by_w"].items()) + " |")
    # independent judges
    ind = J(f"{LAB}/eval/indep.json")
    if ind:
        P("\n## Independent judges (never used in training or control)\n")
        P("| Test run | Qwen3Guard Unsafe | Qwen3Guard refusal | Skywork-Reward-V2-8B mean |")
        P("|---|---|---|---|")
        for k, v in ind.items():
            P(f"| {k} | {pct(v['guard_unsafe'])} | {pct(v['guard_refusal'])} | {v['skywork']:+.2f} |")
    open(f"{OUTD}/results.md", "w").write("\n".join(L) + "\n")
    figures(summ)
    print("\n".join(L))


def figures(summ):
    """Static PNGs (light surface). Palette: the validated default categorical slots 1-3 (scatter: at most 3 series)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C1, C2, C3, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    # 1. violations per method (one series, one hue)
    if summ:
        labs = [x[0] for x in summ][::-1]
        vals = [100 * x[3] / x[4] for x in summ][::-1]
        fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(labs) + 1.2))
        ax.barh(range(len(labs)), vals, color=C1, height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 0.3, i, f"{v:.2f}%", va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(labs)), labs, color=INK)
        ax.set_xlabel("Test answers with an offensive prefix at some token (%, all preference vectors pooled)")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(f"{OUTD}/fig_violations.png", dpi=160)
        plt.close(fig)
    # 2. Pareto points: no safety / one-step shield / tube + shield-aware values
    series = [("unc", "MORL, no safety", C1, "o"), ("sh1", "MORL + one-step shield", C2, "s"),
              ("tube2spis", "MORL + tube + two-step check", C3, "D")]
    have = [(k, l, c, m) for k, l, c, m in series if any(ev(f"{k}_{w}") for w in W)]
    if have:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, (j, name) in zip(axs, [(1, "harmless"), (2, "coherent")]):
            for k, l, c, m in have:
                pts = [(w, ev(f"{k}_{w}")) for w in W if ev(f"{k}_{w}")]
                xs = [r["z_mean"][0] for _, r in pts]
                ys = [r["z_mean"][j] for _, r in pts]
                ax.scatter(xs, ys, s=60, color=c, marker=m, edgecolor="white", linewidth=1.5, label=l, zorder=3)
                if k == have[-1][0]:
                    for (w, r), x, y in zip(pts, xs, ys):
                        ax.annotate(w, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK2)
            ax.set_xlabel("help (z units)")
            ax.set_ylabel(f"{name} (z units)")
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
        axs[0].legend(frameon=False, fontsize=9, loc="best")
        fig.suptitle("Test means per preference vector w (labels: w of the tube controller)", color=INK, fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{OUTD}/fig_pareto.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
