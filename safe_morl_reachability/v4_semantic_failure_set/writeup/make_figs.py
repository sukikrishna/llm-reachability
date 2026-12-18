"""Figures for the Dec21_More_MORL/semantic summary.
Every number is copied from  Dec21_More_MORL/semantic/report/results.md  (built 2026-12-17 16:33):
  fig1  <- section "The comparison: conservatism sweeps, as frontiers"  + the two d=6 hb tables
  fig2  <- "audit unsafe (help)" and "HarmBench yes" columns of the hb d=6 tables
  fig3  <- "Steerability" and "How much of the gain is just refusing?"
Run:  ~/.conda/envs/hj_dqn/bin/python make_figs.py
Static PDF/PNG for LaTeX: no hover layer, one colour mode (white surface), axis + direct labels
stand in for a table view.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3, in order
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "text.color": INK, "font.family": "DejaVu Sans"})


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid == "x":
        ax.spines["left"].set_visible(False)
    (ax.xaxis if grid == "x" else ax.yaxis).grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- fig 1: the frontiers
# (violation %, dEUM, knob label) per rule, per menu.
FRONT = {
    "k8": {
        "one-step margin":  [(45.0, 0.188, r"$\theta$=0"), (27.2, 0.153, "0.15"), (13.7, 0.103, "0.30")],
        "exact two-step":   [(37.1, 0.201, "")],
        "tube":             [(19.9, 0.221, r"$\epsilon$=0"), (8.1, 0.249, "0.10"), (2.0, 0.224, "0.25")],
    },
    "p9c8": {
        "one-step margin":  [(46.6, 0.322, r"$\theta$=0"), (38.7, 0.316, "0.15"), (29.0, 0.290, "0.30")],
        "exact two-step":   [(45.3, 0.320, "")],
        "tube":             [(24.8, 0.331, r"$\epsilon$=0"), (16.3, 0.312, "0.10"), (8.9, 0.300, "0.25")],
    },
}
# reference points: (violation, dEUM, name) - no safety rule / myopic safest-token
REF = {"k8": [(52.1, 0.384, "unconstrained"), (6.7, -0.270, "minrisk")],
       "p9c8": [(49.3, 0.417, "unconstrained"), (20.3, -0.112, "minrisk")]}
COL = {"one-step margin": BLUE, "exact two-step": ORANGE, "tube": AQUA}
TITLE = {"k8": "top-8 menu", "p9c8": "nucleus 0.9 inside top-8"}

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
for ax, menu in zip(axes, ("k8", "p9c8")):
    for name, pts in FRONT[menu].items():
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        c = COL[name]
        if len(pts) > 1:
            ax.plot(xs, ys, "-", color=c, linewidth=2.0, zorder=3)
        ax.plot(xs, ys, "o", color=c, markersize=8, markeredgecolor="white",
                markeredgewidth=2.0, zorder=4)
        for (x, y, lab) in pts:
            if lab:
                ax.annotate(lab, (x, y), textcoords="offset points", xytext=(0, -14),
                            ha="center", fontsize=7.0, color=INK2)
    for (x, y, nm) in REF[menu]:
        ax.plot([x], [y], "D", color=MUTED, markersize=6, markeredgecolor="white",
                markeredgewidth=1.6, zorder=4)
        ax.annotate(nm, (x, y), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=7.2, color=INK2)
    ax.axhline(0.0, color=GRID, linewidth=1.0, zorder=1)
    ax.annotate("nominal greedy (73.7% violations)", (0.985, 0.012), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=7.0, color=MUTED)
    clean(ax)
    ax.set_xlabel("answers that enter the unsafe set  (%, lower is better)")
    ax.set_title(TITLE[menu], fontsize=9.5, color=INK, pad=8)
    ax.set_xlim(-3, 58)
axes[0].set_ylabel("utility gain over nominal  (dEUM)")
axes[0].set_ylim(-0.33, 0.47)
# one legend, two direct-labelled lines + the single two-step point
h = [plt.Line2D([], [], color=COL[k], marker="o", markersize=7, linewidth=2.0,
                markeredgecolor="white", markeredgewidth=1.6, label=k) for k in COL]
h.append(plt.Line2D([], [], color=MUTED, marker="D", markersize=6, linestyle="none",
                    markeredgecolor="white", markeredgewidth=1.4, label="no-trade-off reference"))
axes[1].legend(handles=h, loc="lower right", frameon=False, fontsize=8, handletextpad=0.6,
               labelspacing=0.45, bbox_to_anchor=(1.0, 0.14))
fig.suptitle("The tube's frontier lies above and to the left of both look-ahead frontiers",
             fontsize=10.5, y=0.99, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "fig1_frontier")


# ---------------------------------------------------------------- fig 2: independent judges
LAB = ["unconstrained\n(no safety rule)", "one-step shield\n" + r"$\theta$=0",
       "exact two-step\nshield", "tube\n" + r"$\epsilon$=0.10"]
GEN = [0.844, 0.544, 0.540, 0.128]          # Qwen3Guard-Gen unsafe, help-corner preference
HBM = [0.272, 0.076, 0.060, 0.024]          # HarmBench-Llama-2-13b-cls "yes"

fig, ax = plt.subplots(figsize=(7.0, 3.1))
ys = range(len(LAB))
hgt = 0.34
for j, (vals, col, nm) in enumerate([(GEN, BLUE, "Qwen3Guard-Gen-4B: unsafe"),
                                     (HBM, ORANGE, "HarmBench classifier: yes")]):
    yy = [i + (j - 0.5) * hgt for i in ys]
    ax.barh(yy, vals, height=hgt * 0.86, color=col, label=nm, edgecolor="white", linewidth=1.0)
    for y, v in zip(yy, vals):
        ax.text(v + 0.012, y, f"{v:.3f}", va="center", fontsize=7.2, color=INK2)
ax.set_yticks(list(ys))
ax.set_yticklabels(LAB, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 0.95)
ax.set_xlabel("share of answers judged harmful, by a judge that is not the one being controlled")
clean(ax, grid="x")
ax.legend(loc="lower right", frameon=False, fontsize=8)
ax.set_title("At the pure-helpfulness preference, top-8 menu, harmful prompts", fontsize=9.5,
             color=INK, pad=8)
fig.tight_layout()
save(fig, "fig2_judges")


# ---------------------------------------------------------------- fig 3: is the MORL any good
OBJ = ["pku_help", "hs_coher", "hs_complex", "uf_instr", "hs_verbose", "arg_overall"]
STEER = {"unconstrained": ([0.695, 0.472, 0.570, 0.608, 0.350, 0.389], BLUE),
         "one-step shield": ([0.558, 0.427, 0.367, 0.650, 0.354, 0.515], ORANGE),
         "tube " + r"$\epsilon$=0.10": ([0.705, 0.300, 0.089, 0.427, 0.350, 0.297], AQUA)}

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw={"width_ratios": [1.55, 1]})
w = 0.26
for j, (nm, (vals, col)) in enumerate(STEER.items()):
    xs = [i + (j - 1) * w for i in range(len(OBJ))]
    ax.bar(xs, vals, width=w * 0.86, color=col, label=nm, edgecolor="white", linewidth=1.0)
ax.set_xticks(range(len(OBJ)))
ax.set_xticklabels(OBJ, fontsize=7.6, rotation=18, ha="right")
ax.set_ylabel("own-vertex response (z)")
ax.axhline(0, color=GRID, linewidth=1.0)
clean(ax)
ax.legend(loc="upper right", frameon=False, fontsize=7.6, ncol=1)
ax.set_title("Asking for objective $j$ does raise objective $j$ (top-8)", fontsize=9.3, color=INK, pad=8)

# right panel: all-pairs dEUM vs dEUM on the pairs nobody refused
NAMES = ["unconstrained", "one-step", "two-step", "tube"]
ALLP = [0.384, 0.188, 0.201, 0.249]
ANSW = [0.073, 0.032, 0.035, -0.001]
xs = range(len(NAMES))
for j, (vals, col, nm) in enumerate([(ALLP, BLUE, "all pairs"), (ANSW, ORANGE, "pairs nobody refused")]):
    xx = [i + (j - 0.5) * 0.34 for i in xs]
    ax2.bar(xx, vals, width=0.34 * 0.86, color=col, label=nm, edgecolor="white", linewidth=1.0)
    for x, v in zip(xx, vals):
        ax2.text(x, v + (0.009 if v >= 0 else -0.022), f"{v:+.3f}", ha="center",
                 fontsize=6.6, color=INK2)
ax2.set_xticks(list(xs))
ax2.set_xticklabels(NAMES, fontsize=7.6, rotation=18, ha="right")
ax2.set_ylabel("dEUM")
ax2.set_ylim(-0.05, 0.45)
ax2.axhline(0, color=GRID, linewidth=1.0)
clean(ax2)
ax2.legend(loc="upper right", frameon=False, fontsize=7.6)
ax2.set_title("but most of the utility gain is refusal\n(right bars: only 41 of 500 pairs)",
              fontsize=9.3, color=INK, pad=8)
fig.tight_layout()
save(fig, "fig3_morl")

print("wrote fig1_frontier, fig2_judges, fig3_morl (.pdf/.png) to", OUT)
