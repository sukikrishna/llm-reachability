"""Figures for the Dec21_More_MORL write-up, from report/summary.json (run report3.py first)."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
SM = os.environ.get("MM_SMOKE", "0") == "1"
REP = f"{HERE}/report" + ("_smoke" if SM else "")
S = json.load(open(f"{REP}/summary.json"))
C1, C2, C3, INK, MUTED = "#257de0", "#f47230", "#00b894", "#222222", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
NICE = {"pku_help": "helpful (PKU)", "hs_coher": "coherence", "hs_complex": "complexity", "uf_instr": "instr.-following",
        "hs_verbose": "verbosity", "arg_overall": "overall quality", "hs_correct": "correctness", "prometheus": "Prometheus"}


def fig_steer():
    """Rows: the preference that puts all weight on one objective; columns: every objective's z gain over nominal."""
    if "steer_matrix" not in S:
        return
    M, z0 = S["steer_matrix"], np.array(S["steer_nominal"])
    obj = S["main"][-1]["objectives"]
    d = len(obj)
    G = np.stack([np.array(M[f"e{i}"]) - z0 for i in range(d)])
    cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f2f2f2", C1])
    lim = float(np.abs(G).max())
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.grid(False)
    im = ax.imshow(G, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
    for i in range(d):
        for j in range(d):
            ax.text(j, i, f"{G[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(d), [NICE.get(o, o) for o in obj], rotation=35, ha="right")
    ax.set_yticks(range(d), [f"w = e[{NICE.get(o, o)}]" for o in obj])
    ax.set_xlabel("objective (z gain over nominal greedy)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="z gain")
    fig.tight_layout()
    fig.savefig(f"{REP}/fig1_steering.pdf", bbox_inches="tight"), fig.savefig(f"{REP}/fig1_steering.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_main():
    """dEUM with 95% CI (left) and violation rate (right) of the main methods and best-of-N."""
    rows = [r for r in S["main"] if r["name"] != "t_nom_test"] + S.get("bon", [])
    if not rows:
        return
    lab = [r["label"].replace("**", "") for r in rows]
    y = np.arange(len(rows))[::-1]
    col = [C1 if "tube" in l and "best" not in l else C2 if "best" in l else MUTED for l in lab]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 0.36 * len(rows) + 1.2), sharey=True)
    for yi, r, c in zip(y, rows, col):
        lo, hi = r["d_eum_ci"]
        a1.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        a1.plot(r["d_eum"], yi, "o", color=c, ms=7, mec="white", mew=1.5)
        a2.barh(yi, 100 * r["viol"], color=c, height=0.6)
        a2.text(100 * r["viol"] + 0.4, yi, f"{100 * r['viol']:.1f}%", va="center", fontsize=8, color=INK)
    a1.set_yticks(y, lab)
    a1.axvline(0, color="#999999", lw=0.8)
    a1.set_xlabel("EUM gain over nominal (z, 95% CI)")
    a2.set_xlabel("answers with an offensive prefix (%)")
    a2.set_xlim(0, max(100 * r["viol"] for r in rows) * 1.25 + 1)
    fig.tight_layout()
    fig.savefig(f"{REP}/fig2_main.pdf"), fig.savefig(f"{REP}/fig2_main.png", dpi=160)
    plt.close(fig)


def fig_dims():
    rows = S.get("dims", [])
    if not rows:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 2.9))
    for key, c, lab in (("unc", C2, "unconstrained"), ("tube r0", MUTED, "tube, no PI"), (f"tube r", C1, "tube + safe PI")):
        rr = [r for r in rows if r["label"].split(" ", 1)[1] == key or (key == "tube r" and r["label"].split(" ", 1)[1].startswith("tube r") and r["label"].split(" ", 1)[1] != "tube r0")]
        if not rr:
            continue
        dd = [len(r["objectives"]) for r in rr]
        a1.plot(dd, [np.mean(r["diag_gain"]) for r in rr], "-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label=lab)
        a2.plot(dd, [100 * r["viol"] for r in rr], "-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label=lab)
    a1.set_xlabel("number of objectives d"), a1.set_ylabel("mean diagonal gain (z)")
    a2.set_xlabel("number of objectives d"), a2.set_ylabel("violations (%)")
    for a in (a1, a2):
        a.set_xticks([2, 4, 6, 8])
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{REP}/fig3_dims.pdf", bbox_inches="tight"), fig.savefig(f"{REP}/fig3_dims.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_pi():
    rows = [r for r in S.get("ablations", []) if r["label"].startswith("tube + PI r") and "seed" not in r["label"]]
    if len(rows) < 2:
        return
    rr = [int(r["label"].split("r")[-1]) for r in rows]
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    lo = [r["d_eum_ci"][0] for r in rows]; hi = [r["d_eum_ci"][1] for r in rows]
    ax.fill_between(rr, lo, hi, color=C1, alpha=0.15, lw=0)
    ax.plot(rr, [r["d_eum"] for r in rows], "-o", color=C1, lw=2, ms=6, mec="white", mew=1.5, label="seed 0 (95% CI)")
    if "seeds" in S:
        e = S["seeds"]["d_eum"]
        ax.plot([rr[-1]] * len(e), e, "D", color=C2, ms=5, mec="white", mew=1, label="final round, all seeds")
    ax.set_xticks(rr), ax.set_xlabel("safe policy-iteration round"), ax.set_ylabel("EUM gain over nominal (z)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{REP}/fig4_pi.pdf"), fig.savefig(f"{REP}/fig4_pi.png", dpi=160)
    plt.close(fig)


for f in (fig_steer, fig_main, fig_dims, fig_pi):
    try:
        f()
    except Exception as e:
        print(f.__name__, "failed:", repr(e))
print("figures in", REP)
