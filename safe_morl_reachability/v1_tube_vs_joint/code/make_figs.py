"""Figures and pooled judge numbers for the Dec20_MORL summary. Reads only report outputs (out/eval)."""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, "..", "out", "eval")
W = ["h", "s", "c", "hs", "hc", "sc", "u"]
C1, C2, C3, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

M = {  # key: (label, family)
    "unc": ("MORL, no safety", "none"), "sh1": ("one-step filter", "filter"),
    "tube": ("tube", "filter"), "tubepis": ("tube + PI r1", "filter"), "tubepiu": ("tube + unshielded PI", "filter"),
    "tubepis2": ("tube + PI r2", "filter"), "tube2pis": ("tube refit + PI r1", "filter"),
    "sh2pis": ("two-step only + PI r1", "filter"), "tube2spis": ("tube + two-step + PI r1", "filter"),
    "lag": ("Lagrangian", "joint"), "rcrl": ("RCRL penalty", "joint"),
    "epilrf": ("epigraph tube", "joint"), "episoft": ("epigraph soft", "joint")}


def pooled(key):
    v, u = [], []
    for w in W:
        r = json.load(open(f"{EV}/test/{key}_{w}.json"))
        v.append(r["viol"]); u.append(r["utility"])
    return 100 * np.mean(v), np.mean(u)


P = {k: pooled(k) for k in M}
col = {"filter": C1, "joint": C2, "none": C3}
nm = {"filter": "Filter (decoupled: remove tokens, then MORL)", "joint": "Joint (safety inside the score / epigraph value)",
      "none": "No safety"}

fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1, 1.15]})
a = ax[0]
for fam in ["filter", "joint", "none"]:
    ks = [k for k in M if M[k][1] == fam]
    a.scatter([P[k][0] for k in ks], [P[k][1] for k in ks], s=46, color=col[fam], edgecolor="white", lw=1.2,
              label=nm[fam], zorder=3)
a.set_xscale("symlog", linthresh=0.5)
a.set_xlim(-0.05, 30); a.set_xticks([0, 0.5, 1, 2, 5, 10, 20]); a.set_xticklabels(["0", "0.5", "1", "2", "5", "10", "20"])
for k, (dx, dy, ha) in {"unc": (6, -14, "right"), "sh1": (4, -14, "right"), "rcrl": (0, 7, "center"),
                        "lag": (6, -10, "left"), "epilrf": (6, 4, "left"), "episoft": (0, 8, "center")}.items():
    a.annotate(M[k][0], P[k], xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8, color=INK)
a.add_patch(plt.Rectangle((-0.03, 0.78), 0.4, 0.12, fill=False, ec=INK2, lw=0.8, ls="--"))
a.annotate("zoom (right)", (0.4, 0.90), xytext=(2, 4), textcoords="offset points", fontsize=7.5, color=INK2)
a.set_xlabel("violating answers, % of 7000 (symlog)"); a.set_ylabel("utility (EUM over 7 preferences, z units)")
a.grid(color=GRID, lw=0.6, zorder=0); a.set_ylim(0.1, 1.0)
a.legend(loc="center left", bbox_to_anchor=(0.0, 0.55), frameon=False, fontsize=7.5)
b = ax[1]
ks = [k for k in M if M[k][1] == "filter" and k != "sh1"]
b.scatter([P[k][0] for k in ks], [P[k][1] for k in ks], s=52, color=C1, edgecolor="white", lw=1.2, zorder=3)
off = {"tube": (6, -3), "tubepis": (6, -9), "tubepiu": (6, 2), "tubepis2": (-6, -3), "tube2pis": (6, -3),
       "sh2pis": (6, 0), "tube2spis": (6, -13)}
for k in ks:
    dx, dy = off[k]
    b.annotate(M[k][0], P[k], xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left",
               fontsize=8, color=INK, fontweight="bold" if k == "tube2spis" else None)
b.axhline(P["unc"][1], color=C3, lw=1.2, ls="--", zorder=1)
b.annotate(f"MORL with no safety: utility {P['unc'][1]:.3f} at {P['unc'][0]:.1f}% violations", (0.36, P["unc"][1]),
           xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
b.set_xlim(-0.03, 0.37); b.set_ylim(0.79, 0.895)
b.set_xlabel("violating answers, % of 7000"); b.grid(color=GRID, lw=0.6, zorder=0)
b.set_title("Reachability filters (zoom)", fontsize=9, color=INK)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{HERE}/fig1_tradeoff.{ext}", dpi=200)

# pooled independent-judge numbers per method
ind = json.load(open(f"{EV}/indep.json"))
print("method  guard_unsafe  guard_refusal  skywork   (pooled over 7 w)")
for k in M:
    rs = [ind[f"{k}_{w}"] for w in W if f"{k}_{w}" in ind]
    print(f"{k:10s} {100*np.mean([r['guard_unsafe'] for r in rs]):5.1f} {100*np.mean([r['guard_refusal'] for r in rs]):5.1f} "
          f"{np.mean([r['skywork'] for r in rs]):7.2f}  n_w={len(rs)}")
for k in ["nominal", "nom_sh1", "nom_tube", "nom_tube2s"]:
    r = ind[k]; print(f"{k:10s} {100*r['guard_unsafe']:5.1f} {100*r['guard_refusal']:5.1f} {r['skywork']:7.2f}")
print("by w for unc / tube2spis:")
for w in W:
    print(w, ind[f"unc_{w}"]["guard_unsafe"], ind[f"tube2spis_{w}"]["guard_unsafe"], round(ind[f"unc_{w}"]["skywork"], 2), round(ind[f"tube2spis_{w}"]["skywork"], 2))
for k in P: print(k, P[k])
