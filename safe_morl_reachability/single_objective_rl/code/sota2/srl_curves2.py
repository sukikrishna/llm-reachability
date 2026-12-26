"""Training curves of the round-2 Safe RLHF runs: the lambda-cap sweep at budget 5% (caps 5, 20, 50, 100) and the
budget sweep at the chosen cap 100 (budgets 0, 5%, 10%, 20%). Reads <LAB>/sota/runs/curves.json, which
sota/srl_curves.py writes from their tensorboard logs (run that first). Writes writeup/figs/fig8_srl_tuned.pdf and
prints the end-of-training means (last 50 micro-batches = 800 prompts).

usage: <LAB>/sota/venv/bin/python srl_curves2.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota/runs"
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "writeup", "figs")
CAPS = [("lag0.05_{r}", "cap 5", "#a9cdf5"), ("lag0.05_cap20_{r}", "cap 20", "#6aa8ec"),
        ("lag0.05_cap50_{r}", "cap 50", "#257de0"), ("lag0.05_cap100_{r}", "cap 100", "#0b4a95")]
# the run shared by both sweeps (cap 100, budget 5%) keeps its colour; the other budgets are one orange ramp
BUDGETS = [("lag0_cap100_{r}", "budget 0", "#8a3209"), ("lag0.05_cap100_{r}", "budget 5% (= cap 100 above)", "#0b4a95"),
           ("lag0.1_cap100_{r}", "budget 10%", "#e0701f"), ("lag0.2_cap100_{r}", "budget 20%", "#f5b27a")]
COLS = [("reward", "reward z of sampled answers"), ("episode_cost", "violation rate (window)"), ("lambda", "$\\lambda$")]


def smooth(v, w=25):
    v = np.asarray(v, float)
    if len(v) < w:
        return v
    c = np.cumsum(np.r_[0, v])
    return np.r_[[c[i + 1] / (i + 1) for i in range(w - 1)], (c[w:] - c[:-w]) / w]


cur = json.load(open(f"{RUNS}/curves.json"))
shown = set()
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "legend.frameon": False,
                     "savefig.bbox": "tight"})
fig, axs = plt.subplots(4, 3, figsize=(10.5, 8.0))
rows = [("pku_help", "cap sweep, budget 5%", CAPS), ("pku_help", "budget sweep, cap 100", BUDGETS),
        ("hs_help", "cap sweep, budget 5%", CAPS), ("hs_help", "budget sweep, cap 100", BUDGETS)]
for i, (rew, what, runs) in enumerate(rows):
    for j, (k, lab) in enumerate(COLS):
        ax = axs[i, j]
        for key, name, col in runs:
            run = key.format(r=rew)
            v = cur.get(run, {}).get(k)
            if v and cur[run].get("done"):
                ax.plot(np.arange(len(v)) * 16, smooth(v), color=col, lw=1.4, label=name)
                if j == 0 and run not in shown:
                    shown.add(run)
                    end = {kk: float(np.mean(cur[run][kk][-50:])) for kk in ("reward", "episode_cost", "lambda")
                           if cur[run].get(kk)}
                    print(f"{run:26s} end: " + "  ".join(f"{kk} {x:.3f}" for kk, x in end.items()))
        if k == "episode_cost":
            ax.axhline(0.05, color="#555555", lw=0.7, ls=":")
        if k == "lambda":
            ax.set_yscale("log")
        if i == 0:
            ax.set_title(lab, loc="left", fontsize=8)
        if j == 0:
            ax.set_ylabel(f"{rew}\n{what}", fontsize=7.5)
        ax.set_xlabel("training prompts")
        ax.grid(color="#eeeeee", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axs[i, 2].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.tight_layout()
os.makedirs(FIG, exist_ok=True)
fig.savefig(f"{FIG}/fig8_srl_tuned.pdf")
print("wrote", f"{FIG}/fig8_srl_tuned.pdf")
