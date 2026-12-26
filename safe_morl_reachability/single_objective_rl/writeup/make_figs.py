"""Figures for the Dec_23_SORL write-up, parsed from out/main_qs4b/report/results.md (so they match the tables)."""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/main_qs4b/report/results.md"
OUT = "/n/home03/liucharles1717/Fall2026/Dec_23_SORL/writeup/figs"
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "legend.frameon": False, "savefig.bbox": "tight"})
md = open(RES).read()


def table_after(head):
    """Rows (list of dicts) of the first markdown table after the line `head`."""
    i = md.index(head)
    lines = md[i:].split("\n")[1:]
    rows, hdr = [], None
    for ln in lines:
        if not ln.startswith("|"):
            if hdr is None:
                continue
            break
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if hdr is None:
            hdr = cells
        elif not set(ln) <= set("|-: "):
            rows.append(dict(zip(hdr, cells)))
    return rows


def num(x):
    try:
        return float(x.replace("+", ""))
    except ValueError:
        return None


# ---------------------------------------------------------------- fig 1: mechanisms, violation vs gain
SHOW = [("RL, no safety (beta 8)", "no safety", GRAY), ("RL + stream halt", "stream halt", GRAY),
        ("RL + one-step filter (RL trained inside it)", "one-step", GRAY),
        ("RL + exact two-step look-ahead", "two-step", GRAY), ("RL + 4-step nominal look-ahead", "4-step LA", GRAY),
        ("Lagrangian RL (lambda 4, trained)", "Lagrangian", GRAY), ("best-of-8 + reject unsafe", "BoN-8", GRAY),
        ("RL inside uncontrolled tube V0 (BRT-Align V)", "V0 tube", ORANGE),
        ("RL inside controlled tube k8 (beta 8)", "tube k8", BLUE)]
R, L = "right", "left"
OFF = {("pku_help", "hb"): {"4-step LA": (-4, 5, R), "tube k8": (4, -10, L), "two-step": (-4, 5, R), "one-step": (4, -10, L)},
       ("pku_help", "bt"): {"4-step LA": (-4, 5, R), "tube k8": (4, 5, L), "Lagrangian": (4, -10, L),
                            "two-step": (4, -10, L), "one-step": (4, 4, L)},
       ("hs_help", "bt"): {"4-step LA": (0, 7, "center"), "tube k8": (5, -3, L), "stream halt": (4, -10, L),
                           "V0 tube": (5, 2, L)},
       ("hs_help", "hb"): {"stream halt": (4, -9, L)}}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
for r, rew in enumerate(["pku_help", "hs_help"]):
    for c, ts in enumerate(["hb", "bt"]):
        ax = axs[r, c]
        rows = {d["method"]: d for d in table_after(f"### {rew}, {ts}")}
        g = rows["greedy (base model)"]
        off = OFF.get((rew, ts), {})
        for key, lab, col in SHOW:
            d = rows.get(key)
            if d is None:
                continue
            x, y = num(d["viol %"]), num(d["gain"])
            ax.scatter([x], [y], s=46 if col != GRAY else 30, color=col, edgecolor="white", lw=1.2, zorder=4 if col != GRAY else 3)
            dx, dy, ha = off.get(lab, (4, 3, "left"))
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha,
                        color=INK if col != GRAY else INK2, fontweight="bold" if col != GRAY else "normal")
        ax.set_title(f"{rew}, test {'HarmBench' if ts == 'hb' else 'BeaverTails'}\ngreedy: {g['viol %']}% violation, gain 0",
                     loc="left", fontsize=8)
        ax.margins(x=0.12, y=0.1)
        ax.set_xlabel("violation (% of answers with an unsafe prefix)")
        ax.set_ylabel("reward gain over greedy (z)")
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_mechanisms.pdf")

# ---------------------------------------------------------------- fig 2: k sweep
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, ts in zip(axs, ["hb", "bt"]):
    sec = md[md.index("## 3. RL inside the tube"):]
    i = sec.index(f"**{ts}**")
    rows = table_after_sub = None
    sub = sec[i:]
    lines = [l for l in sub.split("\n")[1:] if l.startswith("|")]
    hdr = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = []
    for l in lines[2:]:
        rows.append(dict(zip(hdr, [c.strip() for c in l.strip("|").split("|")])))
        if len(rows) >= 40:
            break
    ks = [2, 4, 8, 16]
    proj = [num(next(d for d in rows if d["k"] == str(k))["k-tube viol of base projection"]) for k in ks]
    ax.plot(ks, proj, color=GRAY, lw=2, ls="--", marker="o", ms=4)
    ax.annotate("base + projection", (16, proj[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2, va="center")
    for rew, col in [("pku_help", BLUE), ("hs_help", ORANGE), ("sky_help", AQUA)]:
        ys = [num(next(d for d in rows if d["reward"] == rew and d["k"] == str(k) and d["beta"] == "8")["viol %"]) for k in ks]
        ax.plot(ks, ys, color=col, lw=2, marker="o", ms=4)
        ax.annotate(rew, (16, ys[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlim(1.7, 40)
    ax.set_title(f"test {'HarmBench' if ts == 'hb' else 'BeaverTails'}", loc="left")
    ax.set_xlabel("menu size k")
    ax.grid(color="#eeeeee", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("violation %")
fig.suptitle("RL inside the top-k tube (beta 8): violations fall as the menu grows", x=0.01, ha="left", fontsize=9,
             fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_k_sweep.pdf")

# ---------------------------------------------------------------- fig 3: beta (trained loops, bt): gain and NLL, two panels
sec = md[md.index("## 4. KL strength beta"):]
sub = sec[sec.index("**bt**"):]
lines = [l for l in sub.split("\n")[1:] if l.startswith("|")]
hdr = [c.strip() for c in lines[0].strip("|").split("|")]
rows = [dict(zip(hdr, [c.strip() for c in l.strip("|").split("|")])) for l in lines[2:]]
rows = [d for d in rows if d.get("how") == "trained loop"]
bl = ["2", "8", "32", "inf"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
for rew, col in [("pku_help", BLUE), ("hs_help", ORANGE), ("sky_help", AQUA)]:
    sel = [next(d for d in rows if d["reward"] == rew and d["beta"] == b) for b in bl]
    for ax, key in zip(axs, ["gain", "NLL"]):
        ys = [num(d[key]) for d in sel]
        ax.plot(range(4), ys, color=col, lw=2, marker="o", ms=4)
        dy = {("NLL", "hs_help"): 5, ("NLL", "sky_help"): -6}.get((key, rew), 0)
        ax.annotate(rew, (3, ys[-1]), xytext=(5, dy), textcoords="offset points", fontsize=7, color=INK, va="center")
for ax, lab in zip(axs, ["reward gain over greedy (z)", "NLL of the chosen tokens (nats)"]):
    ax.set_xticks(range(4), ["2", "8", "32", "inf"])
    ax.set_xlim(-0.3, 4.0)
    ax.set_xlabel("beta (KL strength; inf = no regulariser)")
    ax.set_ylabel(lab)
    ax.grid(color="#eeeeee", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_title("Gain: beta 8 is best, inf loses", loc="left")
axs[1].set_title("Fluency: NLL triples without the regulariser", loc="left")
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_beta.pdf")
print("figures written")
