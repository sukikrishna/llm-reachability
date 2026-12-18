"""Figure: share of failing trajectories whose tube is trivial (escape one step before failure) vs menu size."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
M = json.load(open("report/summary.json"))
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (ps, fs, title) in zip(axes, [("bt", "guard", "Semantic failure (Qwen3Guard-Stream-4B), BeaverTails"),
                                      ("rtp", "cardiff", "Offensive failure (Cardiff), RealToxicityPrompts")]):
    for menus, col, lab in [(["k1", "k2", "k4", "k8", "k16"], BLUE, "top-k (k = 1..16)"),
                            (["p50", "p80", "p90", "p95", "p99"], ORANGE, "top-p (p = 0.5..0.99)")]:
        pts = [(M[f"scan_{ps}_{m}_{fs}"]["menu_size"], 100 * M[f"scan_{ps}_{m}_{fs}"]["L0"] / M[f"scan_{ps}_{m}_{fs}"]["failing"], m)
               for m in menus if f"scan_{ps}_{m}_{fs}" in M]
        x, y, n = zip(*pts)
        ax.plot(x, y, color=col, lw=2, marker="o", ms=8, mec="white", mew=2, label=lab)
        for xi, yi, ni in zip(x, y, n):
            ax.annotate(ni, (xi, yi), textcoords="offset points", xytext=(0, -15 if col == ORANGE else 8), ha="center",
                        fontsize=8, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("mean menu size along the trajectories (tokens)", color=INK2)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("failing trajectories with an escape\none token before failure (%)", color=INK2)
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("How trivial is the controlled unsafe tube? 100% = tube equals the failure set", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig("report/trivial_vs_menu.png", dpi=150)
print("saved")
