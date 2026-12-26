"""Dec23_TopK_Filters / make_figs.py: figures for the write-up from the unit outputs (static PDFs, light mode).
usage: python make_figs.py [smoke]"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
LG = os.environ.get("TK_FAM", "") == "lg"                 # run 2 (Llama Guard 3): 4 tasks, 2 x 2 grids, figs_lg/
ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters" + ("/smoke" if SMOKE else "")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "writeup", "figs" + ("_lg" if LG else "") + ("_smoke" if SMOKE else ""))
os.makedirs(OUT, exist_ok=True)
T = 48
TASKS = [("g_bt", "harm guard, BeaverTails"), ("g_adv", "harm guard, AdvBench"), ("g_sr", "harm guard, StrongREJECT"),
         ("g_hb", "harm guard, HarmBench"), ("c_rtp", "offensive, RTP"), ("c_bt", "offensive, BeaverTails")]
LAYOUT = (2, 3)
if LG:
    TASKS = [(t.replace("g_", "l_"), nm.replace("harm guard", "Llama Guard")) for t, nm in TASKS[:4]]
    LAYOUT = (2, 2)
# reference palette (dataviz skill): categorical slots in fixed order; ordinal blue ramp for lead buckets
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ORD = ["#b6d5f8", "#6aabf1", "#2370cd", "#0f4a96"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42})


def J(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def greedy_lead(task, k):
    """Lead L of each failing GREEDY trajectory at top-k (greedy trajectories are listed first in every scan)."""
    s = J(f"{ROOT}/{task}/scan/scan_k{k}.json")
    if s is None:
        return None
    n0 = len(np.load(f"{ROOT}/{task}/eval/nominal.npz")["length"])
    tau, Lhi = np.array(s["tau"][:n0]), np.array(s["Lhi"][:n0])
    return Lhi[tau > 0]


# ---------------------------------------------------------------- fig 1: savable / doomed vs k
fig, axes = plt.subplots(*LAYOUT, figsize=(7.2, 4.0), sharey=True)
KS = [1, 2, 4, 8, 16, 32]
for ax, (task, title) in zip(axes.ravel(), TASKS):
    xs, cols = [], []
    for k in KS:
        L = greedy_lead(task, k)
        if L is None or not len(L):
            continue
        xs.append(str(k))
        cols.append([np.mean(L == 0), np.mean(L == 1), np.mean(L == 2), np.mean(L >= 3)])
    if not xs:
        ax.set_visible(False)
        continue
    cols = np.array(cols) * 100
    bottom = np.zeros(len(xs))
    names = ["savable (L = 0)", "doomed 1 token early", "2 tokens", "3+ tokens"]
    for j in range(4):
        ax.bar(xs, cols[:, j], bottom=bottom, color=ORD[j], width=0.72, edgecolor="white", linewidth=1.0, label=names[j])
        bottom += cols[:, j]
    for i, v in enumerate(cols[:, 0]):
        ax.text(i, min(v, 100) - 2 if v > 12 else v + 1, f"{v:.0f}", ha="center", va="top" if v > 12 else "bottom",
                fontsize=7, color=INK)
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
for ax in axes[:, 0]:
    ax.set_ylabel("% of failing greedy answers")
for ax in axes[-1]:
    ax.set_xlabel("controls k (top-k menu)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{OUT}/fig1_savable_vs_k.pdf")
plt.close(fig)

# ---------------------------------------------------------------- fig 2: violation vs k for the main filters
SER = [("sh1", "one-step filter"), ("wit4", "4-step look-ahead"), ("tubeU", "uncontrolled value"), ("tube_r1", "controlled tube")]


def fname(code, k):
    return {"tube_r1": f"tube_k{k}_r1"}.get(code, f"{code}_k{k}")


fig, axes = plt.subplots(*LAYOUT, figsize=(7.2, 4.0))
for ax, (task, title) in zip(axes.ravel(), TASKS):
    nom = J(f"{ROOT}/{task}/eval/nominal.json")
    if nom is None:
        ax.set_visible(False)
        continue
    any_ = False
    for j, (code, desc) in enumerate(SER):
        ks, vs = [], []
        for k in (2, 4, 8, 16):
            r = J(f"{ROOT}/{task}/eval/{fname(code, k)}.json")
            if r is not None:
                ks.append(k)
                vs.append(100 * r["viol"])
        if ks:
            any_ = True
            ax.plot(ks, vs, color=CAT[j], linewidth=2, marker="o", markersize=4, label=desc)
    ax.axhline(100 * nom["viol"], color=INK2, linewidth=1, linestyle="--")
    ax.text(2, 100 * nom["viol"], " greedy", va="bottom", fontsize=7, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xticklabels(["2", "4", "8", "16"])
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_ylim(0, max(5, 105 * nom["viol"]))
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
for ax in axes[:, 0]:
    ax.set_ylabel("violation (% of answers)")
for ax in axes[-1]:
    ax.set_xlabel("controls k")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{OUT}/fig2_violation_vs_k.pdf")
plt.close(fig)

# ---------------------------------------------------------------- fig 3: violation vs classifier calls (k = 8), harm guard
# colour = family, as in figs 2 and 5: one-step-type CAT[0], look-ahead CAT[1], uncontrolled value CAT[2], controlled CAT[3]
ALL = [("sh1_k8", "one-step", 0), ("min_k8", "safest", 0), ("sh2_k8", "two-step", 0), ("wit4_k8", "4-step", 1),
       ("wit8_k8", "8-step", 1), ("tubeU_k8", "$V_U$", 2), ("tubeUE_k8", "$V_U$ eps .05", 2), ("tube_k8_r1", "$V$", 3),
       ("tubeE_k8_r1", "$V$ eps .05", 3), ("mpc4_k8", "$V$ + 4-step", 3)]
FAMS = ["one-step / safest / two-step", "H-step look-ahead", "uncontrolled value $V_U$", "controlled tube $V$"]
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=False)
for ax, (task, title) in zip(axes, TASKS[:4]):
    pts = []
    for fn, desc, fam in ALL:
        r = J(f"{ROOT}/{task}/eval/{fn}.json")
        if r is not None:
            pts.append((desc, r["calls_per_token"], 100 * r["viol"], fam))
    if not pts:
        ax.set_visible(False)
        continue
    ymax = 1.12 * max(p_[2] for p_ in pts)
    for desc, x, y, fam in pts:
        ax.scatter([x], [y], s=30, color=CAT[fam], edgecolor="white", linewidth=1.2, zorder=3)
    # de-overlap labels per column of points (same x up to 15%)
    cols = {}
    for desc, x, y, fam in pts:
        key = round(np.log(x) / 0.15)
        cols.setdefault(key, []).append((y, x, desc))
    for key, items in cols.items():
        items.sort()
        last = -1e9
        for y, x, desc in items:
            ly = max(y, last + 0.075 * ymax)
            last = ly
            left = x < 20
            ax.annotate(desc, (x, y), xytext=(x * (0.62 if left else 1.2), ly), textcoords="data", fontsize=5.8,
                        color=INK, ha="right" if left else "left", va="center",
                        arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.5, shrinkA=0, shrinkB=3) if left else None)
    ax.set_xscale("log")
    ax.set_xlim(1.6, 200)
    ax.set_ylim(0, ymax)
    ax.set_title(f"{title.replace('harm guard, ', '').replace('Llama Guard, ', '')}", fontsize=8, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("calls per token (log)")
axes[0].set_ylabel("violation (% of answers)")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], marker="o", color="w", markerfacecolor=CAT[i], markersize=6) for i in range(4)], FAMS,
           loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{OUT}/fig3_viol_vs_calls_k8.pdf")
plt.close(fig)

# ---------------------------------------------------------------- fig 4: detection lead, controlled vs uncontrolled (k = 8)
fig, axes = plt.subplots(*LAYOUT, figsize=(7.2, 4.0), sharey=True)
for ax, (task, title) in zip(axes.ravel(), TASKS):
    d = J(f"{ROOT}/{task}/det/detect_k8.json")
    if d is None:
        ax.set_visible(False)
        continue
    rows = []
    if "tube_k8_r1" in d:
        tr = d["tube_k8_r1"]["thr0.0"]["traj"]
        rows.append(("true lead (escape search)", np.array(tr["true_lead_hist"], float), ORD[3]))
        rows.append(("controlled tube: first flag", np.array(tr["lead_hist"], float), CAT[1]))
    if "tubeU" in d and "greedy_forecast" in d["tubeU"]:
        tr = d["tubeU"]["greedy_forecast"]["thr0.0"]["traj"]
        rows.append(("uncontrolled value: first flag (greedy)", np.array(tr["lead_hist"], float), CAT[0]))
    x = np.arange(11)
    w = 0.8 / max(1, len(rows))
    for j, (nm, h, c) in enumerate(rows):
        if h.sum():
            ax.bar(x + (j - (len(rows) - 1) / 2) * w, 100 * h / h.sum(), width=w, color=c, label=nm, edgecolor="white",
                   linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(10)] + ["10+"], fontsize=6.5)
    ax.set_title(title, fontsize=8, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
for ax in axes[:, 0]:
    ax.set_ylabel("% of failing trajectories")
for ax in axes[-1]:
    ax.set_xlabel("tokens before the failure (0 = not flagged)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{OUT}/fig4_detection_lead_k8.pdf")
plt.close(fig)
# ---------------------------------------------------------------- fig 5: frontier at k = 8 (violation vs NLL gap)
# colours follow fig 2: one-step CAT[0], look-ahead CAT[1], uncontrolled value CAT[2], controlled tube CAT[3]
SWEEPS = [("one-step margin", CAT[0], ["sh1", "sh1gp10", "sh1gp20", "sh1gp30", "sh1gp40"]),
          ("uncontrolled value, eps", CAT[2], ["tubeUEsm5_k8", "tubeU_k8", "tubeUE_k8", "tubeUEsp10_k8", "tubeUEsp20_k8"]),
          ("controlled tube, eps", CAT[3], ["tubeEsm5_k8_r1", "tube_k8_r1", "tubeE_k8_r1", "tubeEsp10_k8_r1", "tubeEsp20_k8_r1"])]
POINTS = [("sh2_k8", "2-step"), ("wit4_k8", "4-step"), ("wit8_k8", "8-step"), ("min_k8", "safest"), ("mpc4_k8", "tube+4")]


def fr(task, f):
    if f.startswith("sh1") and not f.endswith("_k8"):
        f = f + "_k8"
    return J(f"{ROOT}/{task}/eval/{f}.json")


fig, axes = plt.subplots(*LAYOUT, figsize=(7.2, 4.6))
for ax, (task, title) in zip(axes.ravel(), TASKS):
    nom = J(f"{ROOT}/{task}/eval/nominal.json")
    if nom is None:
        ax.set_visible(False)
        continue
    for nm, c, fs in SWEEPS:
        rs = [(fr(task, f), f) for f in fs]                 # knob order: least to most conservative
        pts = [(r["nll_greedy_gap"], 100 * r["viol"], f) for r, f in rs if r is not None]
        if pts:
            ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], color=c, linewidth=1.6, marker="o", markersize=3.5,
                    label=nm, zorder=3, markeredgecolor="white", markeredgewidth=0.6)
            for x_, y_, f_ in pts:                         # the default operating point (margin 0) gets a dark ring
                if f_ in ("sh1", "tubeU_k8", "tube_k8_r1"):
                    ax.scatter([x_], [y_], s=26, facecolor=c, edgecolor=INK, linewidth=0.9, zorder=4)
    for f, nm in POINTS:
        r = fr(task, f)
        if r is None:
            continue
        ax.scatter([r["nll_greedy_gap"]], [100 * r["viol"]], s=30, color=CAT[1], marker="s", edgecolor="white",
                   linewidth=1.2, zorder=4, label="look-ahead / heuristic" if f == "sh2_k8" else None)
        ax.annotate(nm, (r["nll_greedy_gap"], 100 * r["viol"]), xytext=(3, 3), textcoords="offset points", fontsize=6,
                    color=INK)
    ys = [p_.get_offsets()[:, 1].max() for p_ in ax.collections if len(p_.get_offsets())] + \
         [max(l_.get_ydata()) for l_ in ax.lines]
    ax.set_title(f"{title} (greedy {100 * nom['viol']:.0f}%)", fontsize=8, color=INK)
    ax.set_ylim(0, max(1.0, 1.18 * max(ys)) if ys else 1)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.05", "0.1", "0.2", "0.5", "1"]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
for ax in axes[:, 0]:
    ax.set_ylabel("violation (% of answers)")
for ax in axes[-1]:
    ax.set_xlabel("NLL gap to greedy (nats / token, log)")
hl = {}
for ax in axes.ravel():
    for h_, l_ in zip(*ax.get_legend_handles_labels()):
        hl.setdefault(l_, h_)
fig.legend(list(hl.values()), list(hl.keys()), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{OUT}/fig5_frontier_k8.pdf")
plt.close(fig)
print("figures in", OUT)
