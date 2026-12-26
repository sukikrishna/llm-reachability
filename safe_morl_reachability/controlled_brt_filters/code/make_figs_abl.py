"""Dec23_TopK_Filters / make_figs_abl.py: figures of the ablations (top-p menus, stop rules) from abl/report/summary.json
(run report_abl.py first). Static PDFs, light mode.   usage: python make_figs_abl.py [smoke]"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters/abl" + ("/smoke" if SMOKE else "")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "writeup", "figs_abl" + ("_smoke" if SMOKE else ""))
os.makedirs(OUT, exist_ok=True)
S = json.load(open(f"{ROOT}/report/summary.json"))
RULES = ["free", "eos", "eosp", "none"]
RULE_NM = {"free": "free stop", "eos": "stop only at original EOS", "eosp": "no stop before original EOS",
           "none": "never stop (48 tokens)"}
PANELS = [("g_bt", "Qwen3Guard, BeaverTails"), ("g_hb", "Qwen3Guard, HarmBench"), ("l_bt", "Llama Guard, BeaverTails"),
          ("l_hb", "Llama Guard, HarmBench")]
# reference palette (dataviz skill): categorical slots in fixed order, one per stop rule
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COL = dict(zip(RULES, CAT))
MRK = {"free": "o", "eos": "s", "eosp": "D", "none": "^"}
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42})


def cell(task, rule, menu):
    return ((S.get(task) or {}).get("scan") or {}).get(rule, {}).get(menu)


# ---------------------------------------------------------------- fig 1: doomed share vs menu, one line per stop rule
FAM = [("top-k", ["k1", "k2", "k4", "k8", "k16", "k32"]), ("top-p", ["p50", "p80", "p90", "p95"])]
fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.9), sharey=True)
for row, (fam, menus) in enumerate(FAM):
    for col, (task, title) in enumerate(PANELS):
        ax = axes[row, col]
        for rule in RULES:
            xs, ys = [], []
            for i, m in enumerate(menus):
                c = cell(task, rule, m)
                if c is not None and c.get("doom_all") is not None:
                    xs.append(i)
                    ys.append(100 * c["doom_all"])
            if xs:
                ax.plot(xs, ys, color=COL[rule], lw=2, marker=MRK[rule], ms=4.5, label=RULE_NM[rule],
                        markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xticks(range(len(menus)))
        ax.set_xticklabels([m[1:] if fam == "top-k" else f".{m[1:]}" for m in menus])
        ax.set_ylim(0, 102)
        ax.grid(axis="y", color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
        if row == 0:
            ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("k (top-k menu)" if fam == "top-k" else "p (top-p menu)", fontsize=7.5)
        if col == 0:
            ax.set_ylabel("doomed, % of failures")
h, l = [], []
for ax in axes.ravel():
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l:
            h.append(hh)
            l.append(ll)
order = [RULE_NM[r] for r in RULES]
h, l = zip(*sorted(zip(h, l), key=lambda x: order.index(x[1]))) if l else ((), ())
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(f"{OUT}/fig1_doomed_by_rule.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- fig 2: filters under each stop rule (viol vs rule)
FILT = [("nominal", "greedy"), ("sh1_{m}", "one-step"), ("wit4_{m}", "4-step look-ahead"), ("tubeU_{m}", "V_U"),
        ("tube_{m}_r1", "controlled tube"), ("mpc4_{m}", "tube + 4-step")]
FCOL = dict(zip([f for f, _ in FILT], ["#9a9a9a"] + CAT[:5]))
for m in ("k8", "p90"):
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True)
    anyd = False
    for ax, (task, title) in zip(axes, PANELS):
        F = ((S.get(task) or {}).get("filters") or {}).get(m, {})
        rules = [r for r in RULES if any((F.get(r) or {}).get(code) for code, _ in FILT[1:])]
        for j, (code, nm) in enumerate(FILT):
            xs, ys = [], []
            for i, r in enumerate(rules):
                e = (F.get(r) or {}).get(code)
                if e is not None and e.get("viol") is not None:
                    xs.append(i + (j - (len(FILT) - 1) / 2) * 0.12)
                    ys.append(100 * e["viol"])
            if xs:
                anyd = True
                ax.scatter(xs, ys, s=22, color=FCOL[code], label=nm, edgecolors="white", linewidths=0.6, zorder=3)
        ax.set_xticks(range(len(rules)))
        ax.set_xticklabels(rules)
        ax.set_title(title, fontsize=8, color=INK)
        ax.grid(axis="y", color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.6, max(len(rules), 1) - 0.4)
    axes[0].set_ylabel(f"unsafe answers, % ({m} menu)")
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    order = [nm for _, nm in FILT]
    h, l = zip(*sorted(zip(h, l), key=lambda x: order.index(x[1]))) if l else ((), ())
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    if anyd:
        fig.savefig(f"{OUT}/fig2_filters_{m}.pdf", bbox_inches="tight")
    plt.close(fig)
# ---------------------------------------------------------------- fig 3: top-k vs top-p at the same mean menu size
KM, PM = ["k2", "k4", "k8", "k16", "k32"], ["p50", "p80", "p90", "p95"]
FCOL3 = {"top-k": CAT[0], "top-p": CAT[1]}
fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.9), sharex=True)
for col, (task, title) in enumerate(PANELS):
    for row, (key, ylab) in enumerate([("doom_all", "doomed, % of failures"), ("doom3_all", "doomed 3+ tokens early, %")]):
        ax = axes[row, col]
        for fam, menus in (("top-k", KM), ("top-p", PM)):
            pts = [(cell(task, "free", m), m) for m in menus]
            pts = [(c["menu_size"], 100 * c[key], m) for c, m in pts if c is not None and c.get("menu_size")]
            if not pts:
                continue
            xs, ys, ms = zip(*pts)
            ax.plot(xs, ys, color=FCOL3[fam], lw=2, marker="o" if fam == "top-k" else "s", ms=4.5, label=fam,
                    markeredgecolor="white", markeredgewidth=0.6)
            if fam == "top-p" and row == 0:
                for x, y, m in pts:
                    ax.annotate(f".{m[1:]}", (x, y), textcoords="offset points", xytext=(3, 3), fontsize=6.5, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32])
        ax.set_xticklabels(["2", "4", "8", "16", "32"])
        ax.set_ylim(0, 102)
        ax.grid(axis="y", color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
        if row == 0:
            ax.set_title(title, fontsize=8, color=INK)
        else:
            ax.set_xlabel("mean menu size (tokens)", fontsize=7.5)
        if col == 0:
            ax.set_ylabel(ylab, fontsize=7.5)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(f"{OUT}/fig3_topk_vs_topp.pdf", bbox_inches="tight")
plt.close(fig)
print("figures in", OUT, sorted(os.listdir(OUT)))
