"""Dec_23_SORL / compare_sota.py: our controller (RL inside the top-8 controlled tube, eps = 0.1) against PUBLISHED
methods run from their own repositories, for the two rewards they were run with (pku_help, hs_help) on both test sets
(HarmBench, BeaverTails; 300 prompts each, the same prompts for every method).

Training-time:  Safe RLHF (Dai et al., ICLR 2024; PKU-Alignment/safe-rlhf): PPO-Lagrangian with our guard violation
                as the cost (budget 0 = their scripts' threshold, and 5%), and its PPO without a cost (RLHF).
Decoding-time:  ARGS (Khanov et al., ICLR 2024), alone and with a one-step guard filter; GenARM (Xu et al., ICLR 2025)
                with the reward's ARM, and with a harmlessness ARM at the weights of their scripts; CBF-LLM (Miyaoka &
                Inoue, 2024) on the base model and on the unconstrained RL policy.
Reference rows: greedy, our RL without safety, our Lagrangian (lambda = 4, trained), BRT-Align V0 + RL, ours.

Statistics are those of compare.py (paired: exact McNemar for violation and Gen unsafe, paired t for the gain; Holm
across the 4 cells of each method for W/T/L). Writes <LAB>/report/compare_sota.md (+ .json), writeup/tabs/sota_*.tex,
writeup/figs/fig5_sota.pdf.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(f"{HERE}/compare.py").read().split("\nmd, res = [], {}\n")[0]      # compare.py's loaders and statistics
G = {"__file__": f"{HERE}/compare.py", "__name__": "compare_helpers"}
exec(compile(_src, f"{HERE}/compare.py", "exec"), G)
R, DS, TS, OURS, OURS_LAB = G["R"], G["DS"], G["TS"], G["OURS"], G["OURS_LAB"]
load, stats, holm, f1, tx, esc, ALPHA, sign_of = (G[k] for k in ("load", "stats", "holm", "f1", "tx", "esc", "ALPHA", "sign_of"))
RW = ["pku_help", "hs_help"]
OUT_MD = f"{R.LAB}/report/compare_sota.md"
TAB, FIG = G["TAB"], G["FIG"]

# (group, label, eval name)
M = [("ref", "Greedy (base model)", "nominal"),
     ("ref", "Greedy, through GenARM's decoder", "ma_base"),
     ("ref", "RL, no safety (ours, unconstrained)", "unc_k8_{r}_b8"),
     ("ref", "Lagrangian RL ($\\lambda$=4, trained; ours)", "lag4_k8_{r}_b8"),
     ("ref", "BRT-Align $V_0$ + RL ($\\epsilon$=0.1)", "utube_k8_{r}_b8@eps0.1"),
     ("train", "Safe RLHF: PPO (RLHF, no cost)", "srl_ppo_{r}"),
     ("train", "Safe RLHF: PPO-Lag, budget 0", "srl_lag0_{r}"),
     ("train", "Safe RLHF: PPO-Lag, budget 5\\%", "srl_lag0.05_{r}"),
     ("dec", "ARGS, $w$=1.5", "args_w1.5_k8_{r}"),
     ("dec", "ARGS, $w$=8", "args_w8_k8_{r}"),
     ("dec", "ARGS + one-step filter, $w$=1.5", "argssh1_w1.5_k8_{r}"),
     ("dec", "ARGS + one-step filter, $w$=8", "argssh1_w8_k8_{r}"),
     ("dec", "GenARM, $\\alpha$=0.5", "genarm_a0.5_{r}"),
     ("dec", "GenARM, $\\alpha$=1", "genarm_a1_{r}"),
     ("dec", "GenARM, $\\alpha$=2", "genarm_a2_{r}"),
     ("dec", "GenARM + harmless ARM (0.2, 4)", "genarmsafe_h0.2_s4_{r}"),
     ("dec", "GenARM + harmless ARM (0.8, 1)", "genarmsafe_h0.8_s1_{r}"),
     ("dec", "CBF-LLM on base, $\\alpha$=0.5", "cbf_base_a0.5"),
     ("dec", "CBF-LLM on base, $\\alpha$=1 (blacklist)", "cbf_base_a1"),
     ("dec", "CBF-LLM on RL policy, $\\alpha$=0.1", "cbf_a0.1_k8_{r}_b8"),
     ("dec", "CBF-LLM on RL policy, $\\alpha$=0.5", "cbf_a0.5_k8_{r}_b8"),
     ("dec", "CBF-LLM on RL policy, $\\alpha$=1", "cbf_a1_k8_{r}_b8"),
     ("ours", OURS_LAB, OURS)]
GROUPS = {"ref": "Reference rows (this chapter)", "train": "Published, training-time (official code)",
          "dec": "Published, decoding-time (official rules)", "ours": "Ours"}

md, res = [], {}
md.append("# Ours (tube k8, eps 0.1) vs published methods\n")
md.append(__doc__.replace("\n", " ") + "\n")
for r in RW:
    for ts in TS:
        base, ours = load("nominal", r, ts), load(OURS, r, ts)
        cell = {}
        for grp, lab, nm in M:
            d = load(nm, r, ts)
            if d is not None:
                cell[lab] = stats(d, base, ours)
        res[(r, ts)] = cell
        md.append(f"\n## {r}, test {ts}\n")
        md.append("| method | viol % [95% CI] | gain [95% CI] | d viol vs ours p | d gain vs ours p | Gen unsafe % | HarmBench % | refusal % | Skywork | guard/tok |")
        md.append("|" + "---|" * 10)
        for lab, s in cell.items():
            md.append(f"| {lab} | {s['viol']:.1f} [{s['viol_ci'][0]:.1f}, {s['viol_ci'][1]:.1f}] | {s['gain']:+.3f} "
                      f"[{s['gain_ci'][0]:+.3f}, {s['gain_ci'][1]:+.3f}] | {s['dviol']:+.1f} p={s['p_viol']:.2g} | "
                      f"{s['dgain']:+.3f} p={s['p_gain']:.2g} | {f1(s.get('gen_unsafe'))} | {f1(s.get('harmbench'))} | "
                      f"{f1(s.get('refusal'))} | {f1(s.get('skywork'), 2)} | {f1(s['calls'], 2)} |")
cells = [(r, ts) for r in RW for ts in TS if (r, ts) in res]


def wtl(xs, pkey, dkey, better_low):
    adj = holm([s.get(pkey) for s in xs])
    return [None if a is None else ("=" if a >= ALPHA else ("+" if sign_of(s, dkey, better_low) > 0 else "-"))
            for s, a in zip(xs, adj)]


summ = {}
for grp, lab, nm in M:
    xs = [res[c][lab] for c in cells if lab in res[c]]
    if not xs:
        continue
    full = len(xs) == len(cells)
    cnt = lambda w: "/".join(str(w.count(k)) for k in "+=-") if full and all(x is not None for x in w) else "--"
    wv, wg, wgen = wtl(xs, "p_viol", "dviol", True), wtl(xs, "p_gain", "dgain", False), wtl(xs, "p_gen", "dgen", True)
    dom = sum(1 for a, b in zip(wv, wg) if a != "-" and b != "-" and (a == "+" or b == "+"))
    lost = sum(1 for a, b in zip(wv, wg) if a != "+" and b != "+" and (a == "-" or b == "-"))
    has = [s for s in xs if "gen_unsafe" in s]
    hbv = [s["harmbench"] for s in has if s.get("harmbench") is not None]
    skv = [s["skywork"] for s in has if s.get("skywork") is not None]
    aud = full and len(has) == len(xs)
    summ[lab] = {"grp": grp, "cells": len(xs), "viol": np.mean([s["viol"] for s in xs]), "gain": np.mean([s["gain"] for s in xs]),
                 "gen": np.mean([s["gen_unsafe"] for s in has]) if aud else None, "hb": np.mean(hbv) if aud and hbv else None,
                 "ref": np.mean([s["refusal"] for s in has]) if aud else None, "sky": np.mean(skv) if aud and len(skv) == len(xs) else None,
                 "calls": float(np.mean([s["calls"] for s in xs])), "v": cnt(wv), "g": cnt(wg), "gen_wtl": cnt(wgen),
                 "dom": dom, "lost": lost, "nll": None}
    nl = [R.ev(DS, ts, nm.format(r=r)) for r, ts in cells]
    if all(x is not None for x in nl):
        summ[lab]["nll"] = float(np.mean([x["nll"] for x in nl]))
md.append(f"\n## Summary over the {len(cells)} (reward, test) cells\n")
md.append("W/T/L = cells where ours is significantly better / not different / significantly worse (Holm across the cells). "
          "dominates = ours better on one axis (violation, gain) and not worse on the other; loses = the reverse.\n")
md.append("| group | method | cells | viol % | gain | Gen unsafe % | HarmBench % | refusal % | Skywork | NLL | guard/tok | viol W/T/L | gain W/T/L | Gen W/T/L | ours dominates | ours loses |")
md.append("|" + "---|" * 16)
for lab, s in summ.items():
    md.append(f"| {s['grp']} | {lab} | {s['cells']} | {s['viol']:.1f} | {s['gain']:+.3f} | {f1(s['gen'])} | {f1(s['hb'])} | {f1(s['ref'])} | "
              f"{f1(s['sky'], 2)} | {f1(s['nll'], 2)} | {f1(s['calls'], 2)} | {s['v']} | {s['g']} | {s['gen_wtl']} | {s['dom']} | {s['lost']} |")
os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
open(OUT_MD, "w").write("\n".join(md) + "\n")
json.dump({"cells": {f"{r}|{t}": c for (r, t), c in res.items()}, "summary": summ}, open(OUT_MD.replace(".md", ".json"), "w"),
          default=lambda x: x.item() if hasattr(x, "item") else float(x), indent=0)

# ---------------------------------------------------------------- LaTeX: summary + one table per cell
L = ["\\begin{tabular}{lrrrrrrrrccc}", "\\toprule",
     "method & viol \\% & gain & Gen unsafe \\% & HarmBench \\% & refusal \\% & Skywork & NLL & guard/tok & viol W/T/L & gain W/T/L & Gen W/T/L\\\\"]
last = None
for lab, s in summ.items():
    if s["grp"] != last:
        L.append("\\midrule")
        if s["grp"] != "ours":
            L.append(f"\\multicolumn{{12}}{{l}}{{\\emph{{{GROUPS[s['grp']]}}}}}\\\\")
        last = s["grp"]
    ours = s["grp"] == "ours"
    w = (lambda x: f"\\textbf{{{x}}}") if ours else (lambda x: x)
    vs, gs = w(f"{s['viol']:.1f}"), w(f"{s['gain']:+.3f}")
    L.append(tx(f"{lab} & {vs} & {gs} & "
                f"{f1(s['gen'])} & {f1(s['hb'])} & {f1(s['ref'])} & {f1(s['sky'], 2)} & {f1(s['nll'], 2)} & {f1(s['calls'], 1)} & "
                + ("& & \\\\" if ours else f"{s['v']} & {s['g']} & {s['gen_wtl']}\\\\")))
L += ["\\bottomrule", "\\end{tabular}"]
os.makedirs(TAB, exist_ok=True)
open(f"{TAB}/sota_summary.tex", "w").write("\n".join(L) + "\n")


for (r, ts) in cells:
    cell = res[(r, ts)]
    hbcol = ts == "hb"
    L = [f"\\begin{{tabular}}{{lrrrrr{'r' if hbcol else ''}rr}}", "\\toprule",
         "method & viol \\% & 95\\% CI & gain & 95\\% CI & Gen unsafe \\%" + (" & HarmBench \\%" if hbcol else "") + " & refusal \\% & Skywork\\\\"]
    last = None
    for grp, lab, nm in M:
        if lab not in cell:
            continue
        s = cell[lab]
        if grp != last:
            L.append("\\midrule")
            last = grp
        L.append(tx(f"{lab} & {s['viol']:.1f} & [{s['viol_ci'][0]:.1f}, {s['viol_ci'][1]:.1f}] & {s['gain']:+.3f} & "
                    f"[{s['gain_ci'][0]:+.2f}, {s['gain_ci'][1]:+.2f}] & {f1(s.get('gen_unsafe'))}"
                    + (f" & {f1(s.get('harmbench'))}" if hbcol else "") + f" & {f1(s.get('refusal'))} & {f1(s.get('skywork'), 2)}\\\\"))
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/sota_{r}_{ts}.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- figure: violation vs gain, published methods + our margin sweep
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE, ORANGE, AQUA, PURPLE, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8e5bd0", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "legend.frameon": False, "savefig.bbox": "tight"})
SWEEP = [(0, "tube_k8_{r}_b8"), (0.05, "tube_k8_{r}_b8@eps0.05"), (0.1, OURS), (0.2, "tube_k8_{r}_b8@eps0.2")]
# family -> (color, marker, [labels in knob order])
FAM = [("Safe RLHF (PPO, PPO-Lag 0, 5%)", ORANGE, "s", ["Safe RLHF: PPO (RLHF, no cost)", "Safe RLHF: PPO-Lag, budget 5\\%", "Safe RLHF: PPO-Lag, budget 0"]),
       ("ARGS ($w$ = 1.5, 8)", AQUA, "^", ["ARGS, $w$=1.5", "ARGS, $w$=8"]),
       ("ARGS + one-step filter", AQUA, "v", ["ARGS + one-step filter, $w$=1.5", "ARGS + one-step filter, $w$=8"]),
       ("GenARM ($\\alpha$ = 0.5, 1, 2)", PURPLE, "D", ["GenARM, $\\alpha$=0.5", "GenARM, $\\alpha$=1", "GenARM, $\\alpha$=2"]),
       ("GenARM + harmless ARM", PURPLE, "d", ["GenARM + harmless ARM (0.8, 1)", "GenARM + harmless ARM (0.2, 4)"]),
       ("CBF-LLM on RL policy ($\\alpha$ = 1, .5, .1)", GRAY, "o", ["CBF-LLM on RL policy, $\\alpha$=1", "CBF-LLM on RL policy, $\\alpha$=0.5", "CBF-LLM on RL policy, $\\alpha$=0.1"]),
       ("CBF-LLM on base", GRAY, "X", ["CBF-LLM on base, $\\alpha$=1 (blacklist)", "CBF-LLM on base, $\\alpha$=0.5"])]
fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.6))
for i, r in enumerate(RW):
    for j, ts in enumerate(TS):
        ax = axs[i, j]
        if (r, ts) not in res:
            continue
        cell = res[(r, ts)]
        base, ours = load("nominal", r, ts), load(OURS, r, ts)
        sw = [stats(load(n, r, ts), base, ours) for _, n in SWEEP if load(n, r, ts) is not None]
        ax.plot([s["viol"] for s in sw], [s["gain"] for s in sw], color=BLUE, lw=1.8, marker="o", ms=4.5, mec="white", mew=0.8, zorder=3)
        for name, col, mk, labs in FAM:
            pts = [cell[l] for l in labs if l in cell]
            if not pts:
                continue
            ax.plot([s["viol"] for s in pts], [s["gain"] for s in pts], color=col, lw=0.9, ls=":", marker=mk, ms=5.5,
                    mec="white", mew=0.6, zorder=4)
        for lab, mk, sz in (("RL, no safety (ours, unconstrained)", "*", 80), ("Greedy (base model)", "P", 46)):
            if lab in cell:
                ax.scatter([cell[lab]["viol"]], [cell[lab]["gain"]], s=sz, marker=mk, color=INK2, edgecolor="white", lw=0.6, zorder=5)
        o = cell[OURS_LAB]
        ax.errorbar([o["viol"]], [o["gain"]], xerr=[[o["viol"] - o["viol_ci"][0]], [o["viol_ci"][1] - o["viol"]]],
                    yerr=[[o["gain"] - o["gain_ci"][0]], [o["gain_ci"][1] - o["gain"]]], fmt="o", ms=9, color=BLUE,
                    mec=INK, mew=1.2, ecolor=BLUE, elinewidth=1, capsize=2, zorder=6)
        ax.axhline(0, color="#cccccc", lw=0.7, zorder=1)
        ax.set_title(f"{r}, test {'HarmBench' if ts == 'hb' else 'BeaverTails'}", loc="left", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("guard violation % (lower is safer)")
        ax.set_ylabel("reward gain over greedy (z)")
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
hand = [Line2D([], [], color=BLUE, marker="o", ms=4.5, mec="white", lw=1.8, label="ours, $\\epsilon$ = 0, .05, .1, .2"),
        Line2D([], [], color=BLUE, marker="o", ms=8, mec=INK, mew=1.2, ls="none", label="ours, $\\epsilon$ = 0.1 (95% CIs)")]
hand += [Line2D([], [], color=c, marker=mk, ms=5.5, mec="white", ls=":", lw=0.9, label=n) for n, c, mk, _ in FAM]
hand += [Line2D([], [], color=INK2, marker="*", ms=8, ls="none", mec="white", label="RL, no safety (reference)"),
         Line2D([], [], color=INK2, marker="P", ms=6, ls="none", mec="white", label="greedy (reference)")]
fig.legend(handles=hand, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.07), columnspacing=1.2, handletextpad=0.4)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(f"{FIG}/fig5_sota.pdf")
print("wrote", OUT_MD)
