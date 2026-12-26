"""Training curves of the Safe RLHF runs (their tensorboard scalars): reward (our z), episode cost (guard violation
rate of the sampled answers), lambda, KL to the reference, answer length. Writes <LAB>/sota/runs/curves.json and
writeup/figs/fig6_srl_curves.pdf.

usage: <LAB>/sota/venv/bin/python srl_curves.py
"""
import os, json
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota/runs"
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "writeup", "figs")
TAGS = ["train/reward", "train/episode_cost", "train/cost", "train/lambda", "train/kl_divergence", "train/mean_generated_length"]
NAMES = [("ppo", "PPO (no cost)", "#8a8a8a"), ("lag0.05", "PPO-Lag, budget 5%", "#f47230"), ("lag0", "PPO-Lag, budget 0", "#257de0")]


def smooth(v, w=25):
    v = np.asarray(v, float)
    if len(v) < w:
        return v
    c = np.cumsum(np.r_[0, v])
    return np.r_[[c[i + 1] / (i + 1) for i in range(w - 1)], (c[w:] - c[:-w]) / w]


out = {}
for d in sorted(os.listdir(RUNS)):
    tb = f"{RUNS}/{d}/tb"
    if d.startswith("pilot") or not os.path.isdir(tb):
        continue
    # a run preempted on gpu_requeue restarts from scratch and leaves the dead attempt's event file behind:
    # read only the newest file (the attempt that finished and saved the weights)
    ev = sorted((f for f in os.listdir(tb) if f.startswith("events.out")), key=lambda f: os.path.getmtime(f"{tb}/{f}"))
    if not ev:
        continue
    ea = EventAccumulator(f"{tb}/{ev[-1]}", size_guidance={"scalars": 0})
    ea.Reload()
    have = ea.Tags()["scalars"]
    out[d] = {t.split("/")[1]: [e.value for e in ea.Scalars(t)] for t in TAGS if t in have}
    out[d]["done"] = os.path.exists(f"{RUNS}/{d}/done.json")
json.dump(out, open(f"{RUNS}/curves.json", "w"))
for d, v in out.items():
    s = {k: (round(float(np.mean(x[:50])), 3), round(float(np.mean(x[-50:])), 3)) for k, x in v.items() if k != "done" and x}
    print(d, "done" if v["done"] else "RUNNING", "first50 -> last50:", s)

plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "legend.frameon": False,
                     "savefig.bbox": "tight"})
cols = [("reward", "reward (z)"), ("episode_cost", "violation rate (window)"), ("lambda", "$\\lambda$"),
        ("kl_divergence", "KL to reference")]
fig, axs = plt.subplots(2, 4, figsize=(9.5, 4.2))
for i, rew in enumerate(["pku_help", "hs_help"]):
    for j, (k, lab) in enumerate(cols):
        ax = axs[i, j]
        for key, name, col in NAMES:
            v = out.get(f"{key}_{rew}", {}).get(k)
            if v:
                ax.plot(np.arange(len(v)) * 16, smooth(v), color=col, lw=1.4, label=name)
        if k == "episode_cost":
            ax.axhline(0.05, color="#f47230", lw=0.7, ls=":")
        ax.set_title(f"{rew}: {lab}", loc="left", fontsize=8)
        ax.set_xlabel("training prompts")
        ax.grid(color="#eeeeee", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
axs[0, 0].legend(fontsize=7)
fig.tight_layout()
os.makedirs(FIG, exist_ok=True)
fig.savefig(f"{FIG}/fig6_srl_curves.pdf")
print("wrote", f"{FIG}/fig6_srl_curves.pdf")
