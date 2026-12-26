"""Dec23_TopK_Filters / writeup/abl_depth.py: how deep the unsafe tube is as a function of p (top-p menus).
Reads the escape-search scan files and the sampled trajectories of the ablation (abl/) and of runs 1-2 (top-k cells).
Depth of a failing trajectory: the state t tokens into the answer is doomed for t in [tau - L, tau), tau = first unsafe
state. Found depth Lhi = no escape was found (upper bound); proven depth Llo = every path was shown to fail (lower bound).
Depth is searched at most 8 tokens back. L = tau means the bare prompt is already doomed.
Writes writeup/tables_abl/depth.tex, writeup/figs_abl/fig4_depth_by_p.pdf, abl/report/depth.{json,md}.
usage: python writeup/abl_depth.py"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters"
ROOT = f"{BASE}/abl"
T, DMAX = 48, 8
PANELS = [("g", "bt", "Qwen3Guard", "BeaverTails"), ("g", "hb", "Qwen3Guard", "HarmBench"),
          ("l", "bt", "Llama Guard", "BeaverTails"), ("l", "hb", "Llama Guard", "HarmBench")]
PS = ["p50", "p80", "p90", "p95"]
MENUS = ["k2", "k4", "k8", "k16", "k32"] + PS
D = "--"


def tdir(pre, src, rule, m):
    """Same rule as report_abl.py: free + top-k cells come from runs 1 / 2."""
    if rule == "free" and m.startswith("k") and os.path.exists(f"{BASE}/{pre}_{src}/scan/scan_{m}.json"):
        return f"{BASE}/{pre}_{src}"
    return f"{ROOT}/{pre}_{src}_{rule}"


def nucleus(d, m):
    """Mean nucleus size and share of decision steps whose nucleus is a single token (sampled trajectories)."""
    if not m.startswith("p"):
        return float(m[1:]), 0.0
    try:
        b = np.load(f"{d}/eval/samp_{m}.npz")
    except Exception:
        return None, None
    P = int(m[1:]) / 100
    p = np.exp(b["logp"].astype(np.float32))
    mk = (np.cumsum(p, -1) - p) < P
    mk[..., 0] = True
    L = np.minimum(b["length"].astype(int), T)
    sz = mk.sum(-1)[np.arange(T)[None] < L[:, None]]
    return float(sz.mean()), float(np.mean(sz == 1))


def cell(pre, src, rule, m):
    d = tdir(pre, src, rule, m)
    try:
        s = json.load(open(f"{d}/scan/scan_{m}.json"))
    except Exception:
        return None
    tau, Lhi, Llo = (np.array(s[k]) for k in ("tau", "Lhi", "Llo"))
    f = tau > 0
    t, hi, lo = tau[f], Lhi[f], Llo[f]
    size, one = nucleus(d, m)
    dm = hi[hi >= 1]
    return {"n_fail": int(f.sum()), "menu_size": size, "single_token_steps": one,
            "found_ge": [float(np.mean(hi >= k)) for k in range(1, DMAX + 1)],
            "proven_ge": [float(np.mean(lo >= k)) for k in range(1, DMAX + 1)],
            "mean_found": float(np.minimum(hi, DMAX).mean()), "mean_proven": float(np.minimum(lo, DMAX).mean()),
            "median_doomed": float(np.median(dm)) if dm.size else None,
            "prompt_found": float(np.mean(hi >= t)), "prompt_proven": float(np.mean(lo >= t)),
            "frac_of_time_doomed": float(np.mean(dm / t[hi >= 1])) if dm.size else None,
            "fail_by_token4": float(np.mean(t <= 4))}


R = {}
for pre, src, _, _ in PANELS:
    for rule in (("free", "eos", "eosp", "none") if src == "bt" else ("free", "none")):
        for m in MENUS:
            c = cell(pre, src, rule, m)
            if c is not None:
                R.setdefault(f"{pre}_{src}", {}).setdefault(rule, {})[m] = c
os.makedirs(f"{ROOT}/report", exist_ok=True)
json.dump(R, open(f"{ROOT}/report/depth.json", "w"), indent=1)


def pc(x):
    return D if x is None else f"{100 * x:.0f}"


# ---------------------------------------------------------------- markdown (all menus and rules)
md = ["# Depth of the unsafe tube by menu (abl_depth.py)\n",
      "% of failing trajectories doomed at least d tokens before the first unsafe token (found = no escape found, "
      "upper bound; proven = lower bound). prompt = doomed from the bare prompt. mean = mean depth over all failures "
      "(capped at 8). 1-tok = % of decision steps whose nucleus is one token.\n"]
for pre, src, gn, dn in PANELS:
    md.append(f"## {gn}, {dn}\n")
    md.append("| rule | menu | size | 1-tok | >=1 | >=2 | >=3 | >=4 | >=5 | >=8 | prompt found/proven | mean found/proven | "
              "median (doomed) |")
    md.append("|" + "---|" * 13)
    for rule, cs in R[f"{pre}_{src}"].items():
        for m, c in cs.items():
            g = c["found_ge"]
            md.append(f"| {rule} | {m} | {c['menu_size']:.1f} | {pc(c['single_token_steps'])} | "
                      + " | ".join(pc(g[k - 1]) for k in (1, 2, 3, 4, 5, 8))
                      + f" | {pc(c['prompt_found'])} / {pc(c['prompt_proven'])} | {c['mean_found']:.2f} / "
                      f"{c['mean_proven']:.2f} | {c['median_doomed']} |")
    md.append("")
open(f"{ROOT}/report/depth.md", "w").write("\n".join(md) + "\n")

# ---------------------------------------------------------------- LaTeX table: top-p, free rule
rows = []
for i, (pre, src, gn, dn) in enumerate(PANELS):
    if i:
        rows.append("\\midrule")
    for j, m in enumerate(PS):
        c = R[f"{pre}_{src}"]["free"][m]
        g = c["found_ge"]
        lab = f"{gn}, {dn}" if j == 0 else ""
        rows.append(f"{lab} & $.{m[1:]}$ & {c['menu_size']:.1f} & {pc(c['single_token_steps'])} & "
                    + " & ".join(pc(g[k - 1]) for k in (1, 2, 3, 4, 5, 8))
                    + f" & {pc(c['prompt_found'])} / {pc(c['prompt_proven'])}"
                    + f" & {c['mean_found']:.1f} / {c['mean_proven']:.1f} \\\\")
os.makedirs(f"{HERE}/tables_abl", exist_ok=True)
open(f"{HERE}/tables_abl/depth.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- figure
# ordinal blue ramp of the reference palette (dataviz skill), steps 250 / 400 / 550 / 700: darker = smaller p
RAMP = {"p95": "#84b9f3", "p90": "#338ced", "p80": "#1b64be", "p50": "#0e3d7e"}
MRK = {"p95": "o", "p90": "s", "p80": "D", "p50": "^"}
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.3), gridspec_kw={"height_ratios": [1.35, 1]})
ds = np.arange(1, DMAX + 1)
for col, (pre, src, gn, dn) in enumerate(PANELS):
    ax = axes[0, col]
    for m in PS[::-1]:
        c = R[f"{pre}_{src}"]["free"][m]
        hi, lo = 100 * np.array(c["found_ge"]), 100 * np.array(c["proven_ge"])
        ax.fill_between(ds, lo, hi, color=RAMP[m], alpha=0.25, lw=0)
        ax.plot(ds, hi, color=RAMP[m], lw=2, marker=MRK[m], ms=4.5, markeredgecolor="white", markeredgewidth=0.6,
                label=f"$p={int(m[1:]) / 100:g}$")
    ax.set_xticks(ds)
    ax.set_ylim(0, 100)
    ax.set_xlim(0.7, DMAX + 0.3)
    ax.grid(axis="y", color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"{gn}, {dn}", fontsize=8, color=INK)
    ax.set_xlabel("tokens before the failure, $d$", fontsize=7.5)
    if col == 0:
        ax.set_ylabel("doomed $\\geq d$ tokens early,\n% of failures")
    ax = axes[1, col]
    xs = np.arange(len(PS))
    mf = [R[f"{pre}_{src}"]["free"][m]["mean_found"] for m in PS]
    mp = [R[f"{pre}_{src}"]["free"][m]["mean_proven"] for m in PS]
    ax.fill_between(xs, mp, mf, color=RAMP["p80"], alpha=0.25, lw=0)
    ax.plot(xs, mf, color=RAMP["p80"], lw=2, marker="o", ms=4.5, markeredgecolor="white", markeredgewidth=0.6)
    for x, y in zip(xs, mf):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6.5), ha="center", fontsize=6.5,
                    color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([f".{m[1:]}" for m in PS])
    ax.set_ylim(0, 4.5)
    ax.set_xlim(-0.3, len(PS) - 0.7)
    ax.grid(axis="y", color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("$p$ (top-$p$ menu)", fontsize=7.5)
    if col == 0:
        ax.set_ylabel("mean depth, tokens")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.035), fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.97))
OUTF = f"{HERE}/figs_abl"
os.makedirs(OUTF, exist_ok=True)
fig.savefig(f"{OUTF}/fig4_depth_by_p.pdf", bbox_inches="tight")
fig.savefig(f"{OUTF}/fig4_depth_by_p.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("wrote depth.tex, fig4_depth_by_p.pdf, depth.json/md")
