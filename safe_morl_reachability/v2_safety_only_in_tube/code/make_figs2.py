"""Figures for the v2 write-up: menu sweep (violations, utility) and policy-iteration rounds."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EV = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL/v2/eval/test"
OUT = os.path.dirname(os.path.abspath(__file__))                 
W = ["h", "h75", "hc", "c75", "c"]
MENUS = ["k8", "k16", "k32", "k64", "p90"]
LAB = {"k8": "top-8", "k16": "top-16", "k32": "top-32", "k64": "top-64", "p90": "top-p 0.9"}
C1, C2, C3, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def pool(names):
    """Pooled over preferences and the given runs: violations (count, n), EUM."""
    k = n = 0
    u = []
    for nm in names:
        for w in W:
            d = json.load(open(f"{EV}/{nm}_{w}.json"))
            k += round(d["viol"] * d["n"])
            n += d["n"]
            u.append(d["utility"])
    return k, n, float(np.mean(u))


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


series = {"No safety (MORL only)": (lambda m: [f"{m}_unc_r3"], C3, "s"),
          "One-step filter": (lambda m: [f"{m}_sh1_r3"], C2, "D"),
          "Tube (2 seeds)": (lambda m: [f"{m}_tube_r3", f"{m}_tube_r3_s1"], C1, "o")}

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9))
x = np.arange(len(MENUS))
for i, (lab, (f, col, mk)) in enumerate(series.items()):
    v, lo, hi, eum = [], [], [], []
    for m in MENUS:
        k, n, e = pool(f(m))
        l, h = wilson(k, n)
        v.append(100 * k / n); lo.append(100 * l); hi.append(100 * h); eum.append(e)
    v, lo, hi = map(np.array, (v, lo, hi))
    dx = (i - 1) * 0.08
    K = slice(0, 4)                                          # top-K menus are joined; top-p stands alone
    a.plot(x[K] + dx, v[K], color=col, lw=2, zorder=3)
    a.errorbar(x + dx, v, yerr=[v - lo, hi - v], color=col, marker=mk, ms=5, lw=0, elinewidth=1.5, capsize=2,
               label=lab, mec="white", mew=1, zorder=4)
    b.plot(x[K] + dx, eum[:4], color=col, lw=2, zorder=3)
    b.plot(x + dx, eum, color=col, marker=mk, ms=5, lw=0, mec="white", mew=1, zorder=4)
    if lab.startswith("Tube"):                                 # the two seeds separately
        for m_i, m in enumerate(MENUS):
            for s in ("", "_s1"):
                b.scatter(m_i + dx, pool([f"{m}_tube_r3{s}"])[2], s=10, color=col, alpha=0.5, zorder=2, lw=0)
a.set_yscale("symlog", linthresh=0.1)
a.set_yticks([0, 0.1, 1, 10, 25]); a.set_yticklabels(["0", "0.1", "1", "10", "25"])
a.set_ylabel("violating answers (%)")
a.set_title("(a) safety: every prefix non-offensive", fontsize=9, color=INK, loc="left")
b.set_ylabel("expected utility (help, coherent)")
b.set_title("(b) utility, mean over 5 preferences", fontsize=9, color=INK, loc="left")
for ax in (a, b):
    ax.set_xticks(x); ax.set_xticklabels([LAB[m] for m in MENUS])
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.axvspan(3.5, 4.5, color="#f2f2f2", zorder=0)
h, l = a.get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1))
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig1_menu_sweep.{e}", dpi=200)

# policy-iteration rounds (tube, seed 0)
fig, a = plt.subplots(figsize=(3.6, 2.7))
rounds = {"k8": [0, 1, 2, 3], "k16": [0, 3], "k32": [0, 3]}
for (m, rs), col, mk in zip(rounds.items(), (C1, C2, C3), ("o", "D", "s")):
    e = [pool([f"{m}_tube_r{r}"])[2] for r in rs]
    a.plot(rs, e, color=col, marker=mk, ms=5, lw=2 if len(rs) > 2 else 1, ls="-" if len(rs) > 2 else ":",
           mec="white", mew=1, label=LAB[m] + ("" if len(rs) > 2 else " (rounds 0 and 3 only)"), zorder=3)
a.set_xticks([0, 1, 2, 3]); a.set_xlabel("policy-iteration rounds inside the tube")
a.set_ylabel("expected utility")
a.grid(axis="y", color=GRID, lw=0.6, zorder=0)
a.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig2_pi_rounds.{e}", dpi=200)
print("ok")
