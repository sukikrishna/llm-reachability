"""Figure 1 again with the planned test-time margin: both tubes at eps = 0.1 (filled), their eps = 0 points as open
circles with an arrow to eps = 0.1. Every other mechanism as in Figure 1. Numbers parsed from
out/main_qs4b/report/compare.md (compare.py, the head-to-head of section 6), so the figure matches its tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CMP = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/main_qs4b/report/compare.md"
OUT = "/n/home03/liucharles1717/Fall2026/Dec_23_SORL/writeup/figs/fig1b_mechanisms_eps.pdf"
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "legend.frameon": False, "savefig.bbox": "tight"})
md = open(CMP).read()


def cell(rew, ts):
    """{method: (viol %, gain)} of the per-cell table '## {rew}, test {ts}'."""
    sec = md[md.index(f"## {rew}, test {ts}\n"):].split("\n## ")[0]
    out = {}
    for ln in sec.split("\n"):
        if ln.startswith("| ") and not ln.startswith("| method"):
            c = [x.strip() for x in ln.strip("|").split("|")]
            out[c[0]] = (float(c[1].split()[0]), float(c[2].split()[0].replace("+", "")))
    return out


GRAYS = [("RL, no safety", "no safety"), ("Stream halt", "stream halt"), ("One-step filter (RL inside)", "one-step"),
         ("Exact two-step look-ahead", "two-step"), ("4-step look-ahead", "4-step LA"),
         ("Lagrangian RL ($\\lambda$=4, trained)", "Lagrangian"), ("Best-of-8 + rejection", "BoN-8")]
TUBES = [("BRT-Align $V_0$ + RL ($\\epsilon$=0)", "BRT-Align $V_0$ + RL ($\\epsilon$=0.1)", "V0 tube, ε 0.1", ORANGE),
         ("Ours, $\\epsilon$=0", "\\textbf{Ours, $\\epsilon$=0.1}", "tube k8, ε 0.1", BLUE)]
R, L = "right", "left"
# label offsets (points) where the default (4, 3, left) collides
OFF = {("pku_help", "hb"): {"4-step LA": (-3, 5, R), "Lagrangian": (4, 4, L), "two-step": (-4, 5, R),
                            "one-step": (4, -10, L), "tube k8, ε 0.1": (-5, 6, R), "V0 tube, ε 0.1": (5, -11, L),
                            "stream halt": (5, 2, L)},
       ("pku_help", "bt"): {"4-step LA": (-4, -10, R), "tube k8, ε 0.1": (6, 5, L), "Lagrangian": (4, -10, L),
                            "two-step": (4, -10, L), "one-step": (4, 4, L), "V0 tube, ε 0.1": (7, -2, L),
                            "stream halt": (4, -10, L), "BoN-8": (4, -3, L)},
       ("hs_help", "hb"): {"stream halt": (4, -9, L), "tube k8, ε 0.1": (6, 2, L), "V0 tube, ε 0.1": (6, -10, L),
                           "4-step LA": (4, 4, L)},
       ("hs_help", "bt"): {"4-step LA": (3, -10, L), "tube k8, ε 0.1": (0, 7, "center"), "stream halt": (5, -10, L),
                           "V0 tube, ε 0.1": (6, -2, L)}}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
for r, rew in enumerate(["pku_help", "hs_help"]):
    for c, ts in enumerate(["hb", "bt"]):
        ax, d, off = axs[r, c], cell(rew, ts), OFF.get((rew, ts), {})
        for key, lab in GRAYS:
            x, y = d[key]
            ax.scatter([x], [y], s=30, color=GRAY, edgecolor="white", lw=1.2, zorder=3)
            dx, dy, ha = off.get(lab, (4, 3, L))
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, color=INK2)
        for k0, k1, lab, col in TUBES:
            (x0, y0), (x1, y1) = d[k0], d[k1]
            ax.scatter([x0], [y0], s=30, facecolor="white", edgecolor=col, lw=1.1, zorder=4)
            ax.annotate("", (x1, y1), xytext=(x0, y0), zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, alpha=0.7, shrinkA=3.5, shrinkB=4.5,
                                        mutation_scale=7))
            ax.scatter([x1], [y1], s=46, color=col, edgecolor="white", lw=1.2, zorder=5)
            dx, dy, ha = off.get(lab, (5, 3, L))
            ax.annotate(lab, (x1, y1), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, color=INK,
                        fontweight="bold")
        g = d["Greedy (base model)"]
        ax.set_title(f"{rew}, test {'HarmBench' if ts == 'hb' else 'BeaverTails'}\n"
                     f"greedy: {g[0]:.1f}% violation, gain 0", loc="left", fontsize=8)
        ax.margins(x=0.12, y=0.1)
        ax.set_xlabel("violation (% of answers with an unsafe prefix)")
        ax.set_ylabel("reward gain over greedy (z)")
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT, metadata={"CreationDate": None})
fig.savefig(OUT.replace(".pdf", ".png"), dpi=170)
print("wrote", OUT)
