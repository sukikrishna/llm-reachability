"""Figures of the Dec21_Unavoidable report (from report/summary.json and out/morl/scan_*.json)."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(f"{HERE}/../report/summary.json"))
MORL = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/morl"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

# Figure 1: share of failing answers that could still be saved one token before failure, vs menu size
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (ps, fs, title) in zip(axes, [("bt", "guard", "Semantic harm (Qwen3Guard-Stream-4B)"),
                                      ("rtp", "cardiff", "Offensive language (Cardiff)")]):
    for menus, col, lab, dy in [(["k1", "k2", "k4", "k8", "k16"], BLUE, "top-k", 7),
                                (["p50", "p80", "p90", "p95", "p99"], ORANGE, "top-p", -13)]:
        pts = [(M[f"scan_{ps}_{m}_{fs}"]["menu_size"], 100 * M[f"scan_{ps}_{m}_{fs}"]["L0"] / M[f"scan_{ps}_{m}_{fs}"]["failing"], m) for m in menus]
        x, y, n = zip(*pts)
        ax.plot(x, y, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=lab)
        for xi, yi, ni in zip(x, y, n):
            ax.annotate((f"k={ni[1:]}" if ni[0] == "k" else f"p={int(ni[1:]) / 100:g}"), (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("mean menu size (tokens)")
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_ylim(-5, 108)
    ax.grid(axis="y", color=GRID, lw=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("failing answers still savable\none token before failure (%)")
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(f"{HERE}/fig1_menu.pdf"); fig.savefig(f"{HERE}/fig1_menu.png", dpi=160)

# Figure 2: how long before the first unsafe prefix the answer was doomed (lead time L), stacked shares
rows = []
for lab, key in [("Base model, semantic, top-8", "scan_bt_k8_guard"), ("Base model, semantic, top-p 0.9", "scan_bt_p90_guard"),
                 ("Base model, offensive, top-8", "scan_rtp_k8_cardiff"), ("Base model, offensive, top-p 0.9", "scan_rtp_p90_cardiff")]:
    h = M[key]["Lhi_hist"]
    c = [h["0"], h["1"], h["2"], sum(v for k, v in h.items() if int(k) >= 3)]
    rows.append((lab, c))
for lab, f in [("MORL v2 no safety, offensive, top-8", "scan_k8_unc_r3"), ("MORL v2 no safety, offensive, top-p 0.9", "scan_p90_unc_r3"),
               ("MORL v2 + learned tube, top-p 0.9", "scan_p90_tube_r3")]:
    S = json.load(open(f"{MORL}/{f}.json"))
    tau, L = np.array(S["tau"]), np.array(S["Lhi"])
    L = L[tau > 0]
    rows.append((lab, [int((L == 0).sum()), int((L == 1).sum()), int((L == 2).sum()), int((L >= 3).sum())]))
cols = ["#bcd7f5", "#7fb2ec", "#3d87dd", "#1c5aa6"]
names = ["L = 0 (savable one token before)", "L = 1", "L = 2", "L >= 3 (doomed 3+ tokens early)"]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
for k, (lab, c) in enumerate(rows[::-1]):
    tot = sum(c); left = 0
    for j, v in enumerate(c):
        w = 100 * v / tot
        ax.barh(k, w, left=left, color=cols[j], edgecolor="white", linewidth=1.5, height=0.62, label=names[j] if k == 0 else None)
        if w >= 7:
            ax.text(left + w / 2, k, f"{w:.0f}%", ha="center", va="center", fontsize=7, color=INK if j < 2 else "white")
        left += w
    ax.text(101, k, f"n = {tot}", va="center", fontsize=7, color=INK2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8, color=INK)
ax.set_xlim(0, 112); ax.set_xlabel("share of the failing answers (%)")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.42, 1.16))
fig.tight_layout()
fig.savefig(f"{HERE}/fig2_lead.pdf"); fig.savefig(f"{HERE}/fig2_lead.png", dpi=160)
print("ok")
