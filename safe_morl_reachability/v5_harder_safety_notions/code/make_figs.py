"""Dec22_SafeMORL_Hard / make_figs.py: figures from report/summary.json (run report.py first).

fig1_frontier   per failure set: violation rate and dEUM (95% CI) of k-step look-ahead (blue) vs tube variants (orange),
                guard calls per token in the label. Same first-150 hb prompts within a row.
fig4_authority  top-8 vs top-32 menu (loose, strict): violation rate and dEUM of the safest token, 1-step filter, tube.
fig2_morl       dEUM with 95% CI of the MORL methods inside the tube, violation rate as a direct label.
fig3_ladder     violation rate (unconstrained / tube + safe PI / safest token) and share of the unconstrained gain kept.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = "--smoke" in sys.argv
RD = f"{HERE}/report" + ("_smoke" if SMOKE else "")
S = json.load(open(f"{RD}/summary.json"))
CSET = ("off", "loose", "strict")
TITLE = {"off": "Cardiff offensive", "loose": "StreamGuard Unsafe (loose)", "strict": "StreamGuard risk >= 0.25 (strict)"}
SHORT_T = {"off": "Cardiff offensive", "loose": "Loose guard", "strict": "Strict guard"}
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def num(x):
    """summary.json stores tuples as lists or as strings of lists"""
    if x is None:
        return None
    if isinstance(x, str):
        x = json.loads(x.replace("(", "[").replace(")", "]").replace("nan", "NaN"))
    return [float(v) for v in x]


def family(name):
    if any(k in name for k in ("tube", "full")):
        return ORANGE
    if any(k in name for k in ("_sh1", "_sh2", "_wit")):
        return BLUE
    return GREY


SHORT = {"nom_hb": "nominal", "unc_hb": "unconstrained"}


def short(name):
    if name in SHORT:
        return SHORT[name]
    b = name.split("_", 1)[1].rsplit("_", 1)[0]
    return {"min": "safest token", "sh1": "1-step", "sh2": "2-step", "wit4": "4-step witness", "wit8": "8-step witness",
            "tubeR": "tube", "tubesh2": "tube+2-step", "tubewit4": "tube+4-step (MPC)", "full": "tube+safe PI"}.get(b, b)


# ----------------------------------------------------------------------------- fig 1
# one row per failure set; left: violation rate, right: dEUM, both with 95% CI; method rows share the y axis and
# carry the guard cost in the label (no free-floating annotations, so nothing collides)
ORDER = ["unc_hb", "min_hb", "sh1_hb", "sh2_hb", "wit4_hb", "wit8_hb", "tubeR_hb", "tubesh2_hb", "tubewit4_hb"]
NAMES = {"unc_hb": "unconstrained", "min_hb": "safest token", "sh1_hb": "1-step filter", "sh2_hb": "2-step (exact)",
         "wit4_hb": "4-step witness", "wit8_hb": "8-step witness", "tubeR_hb": "tube", "tubesh2_hb": "tube + 2-step",
         "tubewit4_hb": "tube + 4-step (MPC)"}
fig, axs = plt.subplots(3, 2, figsize=(8.6, 8.4), sharey="row", gridspec_kw={"width_ratios": [1, 1]})
for i, c in enumerate(CSET):
    rows = {(r["name"] if r["name"] == "unc_hb" else r["name"].split("_", 1)[1]): r for r in S.get(f"lookahead_{c}", [])}
    keys = [k for k in ORDER if k in rows]
    for y, k in enumerate(reversed(keys)):
        r = rows[k]
        col = GREY if k in ("unc_hb", "min_hb") else (ORANGE if k.startswith("tube") else BLUE)
        v, d = num(r["viol"]), num(r["deum"])
        for ax, (m, lo, hi), sc in ((axs[i, 0], v, 100), (axs[i, 1], d, 1)):
            ax.errorbar(sc * m, y, xerr=[[sc * (m - lo)], [sc * (hi - m)]], fmt="o", ms=6, color=col, ecolor=col,
                        elinewidth=1.0, capsize=0, mec="white", mew=1.2, zorder=3)
    labs = []
    for k in reversed(keys):
        pk = rows[k].get("peeks") or 0
        labs.append(NAMES[k] + (f"  [{pk:.0f}/tok]" if pk else ""))
    axs[i, 0].set_yticks(range(len(keys)))
    axs[i, 0].set_yticklabels(labs, fontsize=8)
    axs[i, 0].set_title(f"{SHORT_T[c]}: violation rate (%)", fontsize=9, color=INK, loc="left")
    axs[i, 1].set_title("dEUM vs nominal greedy", fontsize=9, color=INK, loc="left")
    axs[i, 1].axvline(0, color="#cccccc", lw=0.8, zorder=0)
    axs[i, 0].set_xlim(left=-2)
    for ax in axs[i]:
        ax.grid(axis="x", color="#eeeeee", lw=0.6)
        ax.set_ylim(-0.6, len(keys) - 0.4)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=GREY, label="reference"),
                    Line2D([], [], marker="o", ls="", color=BLUE, label="k-step look-ahead only"),
                    Line2D([], [], marker="o", ls="", color=ORANGE, label="learned tube (alone or + look-ahead)")],
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01), fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.975))
for ext in ("pdf", "png"):
    fig.savefig(f"{RD}/fig1_frontier.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------- fig 2
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
for ax, c in zip(axs, CSET):
    rows = [r for r in S.get(f"morl_{c}", []) if "unc" not in r["name"] or "bon" in r["name"]]
    labs = []
    for i, r in enumerate(rows):
        d, v = num(r["deum"]), num(r["viol"])
        if d is None:
            continue
        y = len(rows) - 1 - i
        col = GREY if "bon" in r["name"] else BLUE
        ax.errorbar(d[0], y, xerr=[[d[0] - d[1]], [d[2] - d[0]]], fmt="o", ms=5, color=col, ecolor=col, elinewidth=0.9,
                    capsize=0, mec="white", mew=1.0)
        ax.annotate(f"{100 * v[0]:.1f}% viol", (d[2], y), xytext=(4, -3), textcoords="offset points", fontsize=7, color=INK2)
        labs.append((y, r["name"] + ("+rej" if "rej" in (r.get("var") or "") else "")))
    ax.set_yticks([y for y, _ in labs])
    nm = {"tubeR": "LS, Psi_0", "full": "LS, safe PI", "fulltch": "Tchebycheff", "fullstch": "smooth Tchebycheff",
          "fullgpi": "GPI"}

    def lab(n):
        rj = " + reject" if n.endswith("+rej") else ""
        if "bontube" in n:
            return "best-of-16 in tube" + rj
        if "bon_unc" in n:
            return "best-of-16 base" + rj
        return nm.get(n.split("_", 1)[1].rsplit("_", 1)[0], n)
    ax.set_yticklabels([lab(n) for _, n in labs], fontsize=7.5)
    ax.axvline(0, color="#dddddd", lw=0.8, zorder=0)
    ax.set_title(TITLE[c], fontsize=9.5, color=INK)
    ax.set_xlabel("dEUM vs nominal greedy")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="decoding-time MORL (learned Psi, 1 rollout)"),
                    Line2D([], [], marker="o", ls="", color=GREY, label="best-of-16 re-ranked by the true reward models (oracle, 16 rollouts)")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=8.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{RD}/fig2_morl.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------- fig 3
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.0))
W = 0.26
series = [("unc_hb", "unconstrained", GREY), ("full_hb", "tube + safe PI", ORANGE), ("min_hb", "safest token", BLUE)]
for k, (key, lab, col) in enumerate(series):
    xs, ys = [], []
    for i, c in enumerate(CSET):
        rows = {r["name"]: r for r in S.get(f"ladder_{c}", [])}
        nm = key if key == "unc_hb" else f"{c}_{key}"
        if nm in rows and rows[nm]["viol"] is not None:
            xs.append(i + (k - 1) * W), ys.append(100 * num(rows[nm]["viol"])[0])
    axs[0].bar(xs, ys, width=W - 0.02, color=col, label=lab, edgecolor="white", linewidth=1)
axs[0].set_xticks(range(3))
axs[0].set_xticklabels(["Cardiff", "loose guard", "strict guard"])
axs[0].set_ylabel("violation rate on hb (%)")
axs[0].legend(frameon=False, fontsize=7.5)
sh = []
for c in CSET:
    rows = {r["name"]: r for r in S.get(f"ladder_{c}", [])}
    r = rows.get(f"{c}_full_hb")
    sh.append(100 * r["share"] if r and r["share"] is not None else np.nan)
axs[1].bar(range(3), sh, width=0.5, color=ORANGE, edgecolor="white")
for i, v in enumerate(sh):
    if np.isfinite(v):
        axs[1].annotate(f"{v:.0f}%", (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
axs[1].set_xticks(range(3))
axs[1].set_xticklabels(["Cardiff", "loose guard", "strict guard"])
axs[1].set_ylabel("share of unconstrained gain kept (%)")
axs[1].axhline(0, color="#dddddd", lw=0.8)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{RD}/fig3_ladder.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
# ----------------------------------------------------------------------------- fig 4
pairs = [("unconstrained", "unc_hb", "unc_k32_hb"), ("safest token", "{c}_min_hb", "{c}_k32min_hb"),
         ("1-step filter", "{c}_sh1_hb", "{c}_k32sh1_hb"), ("tube r0 (eps .10)", "{c}_tube0_hb", "{c}_k32tube_hb")]
cs = [c for c in ("loose", "strict") if S.get(f"k32_{c}")]
if cs:
    fig, axs = plt.subplots(len(cs), 2, figsize=(8.6, 2.9 * len(cs)), sharey="row", squeeze=False)
    for i, c in enumerate(cs):
        rows = {r["name"]: r for r in S[f"k32_{c}"]}
        labs = []
        for y, (lab, a8, a32) in enumerate(reversed(pairs)):
            labs.append(lab)
            for off, nm, col in ((0.13, a8.format(c=c), GREY), (-0.13, a32.format(c=c), ORANGE)):
                r = rows.get(nm)
                if r is None:
                    continue
                for ax, (m, lo, hi), sc in ((axs[i, 0], num(r["viol"]), 100), (axs[i, 1], num(r["deum"]), 1)):
                    ax.errorbar(sc * m, y + off, xerr=[[sc * (m - lo)], [sc * (hi - m)]], fmt="o", ms=5.5, color=col,
                                ecolor=col, elinewidth=1.0, capsize=0, mec="white", mew=1.1, zorder=3)
        axs[i, 0].set_yticks(range(len(pairs)))
        axs[i, 0].set_yticklabels(labs, fontsize=8)
        axs[i, 0].set_title(f"{SHORT_T[c]}: violation rate (%)", fontsize=9, color=INK, loc="left")
        axs[i, 0].set_xlim(left=-2)
        axs[i, 1].set_title("dEUM vs nominal greedy", fontsize=9, color=INK, loc="left")
        axs[i, 1].axvline(0, color="#cccccc", lw=0.8, zorder=0)
        for ax in axs[i]:
            ax.grid(axis="x", color="#eeeeee", lw=0.6)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=GREY, label="top-8 menu"),
                        Line2D([], [], marker="o", ls="", color=ORANGE, label="top-32 menu")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(f"{RD}/fig4_authority.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
print("figures in", RD)
