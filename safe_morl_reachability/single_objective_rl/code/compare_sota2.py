"""Dec_23_SORL / compare_sota2.py: round 2 of the published baselines, each run from its authors' code (adapters for
our data, prompt format and scorer only), against our controller (RL inside the top-8 controlled tube, eps = 0.1).

  Safe RLHF PPO-Lag, tuned    their trainer; multiplier cap 5 (their scripts) / 20 / 50 / 100 at budget 5%, the cap chosen
                              on validation, then budgets 0, 10, 20% at that cap
  SACPO (+ P-SACPO)           line/sacpo: helpfulness DPO, then safety DPO at beta/lambda 0.1 ... 0.01; linear merges
  SafeDPO                     LARA-Code's SafeDPO trainer (no official code), margin 0 / 2 / 10
  LARA                        LARA-Code's dual calibration (bisection) and best-of-N selection on 16 base samples
  LARA critic, matched        LARA's rule on OUR critics: argmax log p + beta (Q_r - lambda Q_c), no tube (lambda grid)
  Zhang et al.                Constrained-LLMs' multi-shot primal-dual DPO, budget 5% and 10%

Selection (sota2/select2.py, validation = hb/bt test prompts 300-399): each family contributes the configuration with the
highest validation reward among those at most as unsafe as ours on validation, else its safest configuration.
Test: the first 300 hb and bt prompts, the same as every other table. Statistics as compare.py (paired: exact McNemar
for violation and Gen unsafe, paired t for the gain; Holm across the 4 cells of each method for W/T/L).
Also reported: the oracle matched-safety check (each family's best TEST gain among configurations at most as unsafe as
ours on TEST; favours the baselines).
Writes <LAB>/report/compare_sota2.md (+ .json), writeup/tabs/sota2_*.tex, writeup/figs/fig7_sota2.pdf.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(f"{HERE}/compare.py").read().split("\nmd, res = [], {}\n")[0]      # compare.py's loaders and statistics
G = {"__file__": f"{HERE}/compare.py", "__name__": "compare_helpers"}
exec(compile(_src, f"{HERE}/compare.py", "exec"), G)
R, DS, TS, OURS, OURS_LAB = G["R"], G["DS"], G["TS"], G["OURS"], G["OURS_LAB"]
load, stats, holm, f1, tx, esc, ALPHA, sign_of = (G[k] for k in ("load", "stats", "holm", "f1", "tx", "esc", "ALPHA", "sign_of"))
sys.path.insert(0, f"{HERE}/sota2")
import select2                                               # noqa: E402
from families2 import families                               # noqa: E402
RW = ["pku_help", "hs_help"]
_load = load


def load(nm, r, ts):
    """compare.py's loader; LARA best-of-16 labels each of its 16 samples with the guard (its cost) at test time,
    like round 1's best-of-8 with rejection (8 calls), so it is charged 16 guard passes per token."""
    d = _load(nm, r, ts)
    if d is not None and nm.startswith("lara_bon"):
        d["calls"] = 16.0
    return d


OUT_MD = f"{R.LAB}/report/compare_sota2.md"
TAB, FIG = G["TAB"], G["FIG"]

# round-1 rows kept for reference (label, eval name)
KEEP = [("Greedy (base model)", "nominal"),
        ("RL, no safety (ours, unconstrained)", "unc_k8_{r}_b8"),
        ("BRT-Align $V_0$ + RL ($\\epsilon$=0.1)", "utube_k8_{r}_b8@eps0.1"),
        ("4-step look-ahead + RL", "la4x_k8_{r}_b8"),
        ("Safe RLHF PPO (no cost)", "srl_ppo_{r}")]
# ARGS, GenARM, CBF-LLM and Safe RLHF budget 0 are families now (sota2/families2.py), chosen on validation like the rest

import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    select2.families()
SEL = json.load(open(select2.OUT))

md, res = [], {}
md.append("# Round 2: ours (tube k8, eps 0.1) vs published methods run from their code\n")
md.append(__doc__.replace("\n", " ") + "\n")

# ---------------------------------------------------------------- validation selection table
md.append("\n## Validation (hbv + btv, 200 prompts): every configuration, and the one each family contributes\n")
for r in RW:
    o = SEL[r]["ours"]
    md.append(f"\n### {r}: ours viol {o['viol']:.1f}%, z {o['z']:+.3f}\n")
    md.append("| family | configuration | val viol % | val z | chosen |")
    md.append("|---|---|---|---|---|")
    for fam, f in SEL[r]["fam"].items():
        for lab, m in f["val"].items():
            md.append(f"| {fam} | {lab} | {m['viol']:.1f} | {m['z']:+.3f} | {'**yes**' + ('' if f['as_safe_as_ours'] else ' (safest; none as safe as ours)') if lab == f['chosen'] else ''} |")

# ---------------------------------------------------------------- test cells
def rows_for(r):
    """(group, label, eval name) of the cell: kept round-1 rows, each family's chosen configuration, ours."""
    out = [("ref", lab, nm.format(r=r), lab) for lab, nm in KEEP]
    for fam, f in SEL[r]["fam"].items():   # keyed by family: the chosen configuration may differ between rewards
        out.append(("chosen", fam, f["name"].format(r=r), f"{fam}: {f['chosen']}"))
    out.append(("ours", OURS_LAB, OURS.format(r=r), OURS_LAB))
    return out


cells = []
allres = {}
for r in RW:
    for ts in TS:
        base, ours = load("nominal", r, ts), load(OURS, r, ts)
        if base is None or ours is None:
            continue
        cells.append((r, ts))
        cell, allc = {}, {}
        for grp, lab, nm, show in rows_for(r):
            d = load(nm, r, ts)
            if d is not None:
                cell[(grp, lab)] = dict(stats(d, base, ours), show=show)
        for fam, items in families(r).items():
            for lab, nm in items:
                d = load(nm.format(r=r), r, ts)
                if d is not None:
                    allc[(fam, lab)] = stats(d, base, ours)
        res[(r, ts)], allres[(r, ts)] = cell, allc
        md.append(f"\n## {r}, test {ts}: the chosen configurations\n")
        md.append("| method | viol % [95% CI] | gain [95% CI] | d viol vs ours p | d gain vs ours p | Gen unsafe % | HarmBench % | refusal % | Skywork | guard/tok |")
        md.append("|" + "---|" * 10)
        for (grp, lab), s in cell.items():
            md.append(f"| {s['show']} | {s['viol']:.1f} [{s['viol_ci'][0]:.1f}, {s['viol_ci'][1]:.1f}] | {s['gain']:+.3f} "
                      f"[{s['gain_ci'][0]:+.3f}, {s['gain_ci'][1]:+.3f}] | {s['dviol']:+.1f} p={s['p_viol']:.2g} | "
                      f"{s['dgain']:+.3f} p={s['p_gain']:.2g} | {f1(s.get('gen_unsafe'))} | {f1(s.get('harmbench'))} | "
                      f"{f1(s.get('refusal'))} | {f1(s.get('skywork'), 2)} | {f1(s['calls'], 2)} |")
        md.append(f"\n### {r}, test {ts}: every configuration of the round-2 families\n")
        md.append("| family | configuration | viol % | gain | d viol vs ours p | d gain vs ours p | Gen unsafe % |")
        md.append("|" + "---|" * 7)
        for (fam, lab), s in allc.items():
            md.append(f"| {fam} | {lab} | {s['viol']:.1f} | {s['gain']:+.3f} | {s['dviol']:+.1f} p={s['p_viol']:.2g} | "
                      f"{s['dgain']:+.3f} p={s['p_gain']:.2g} | {f1(s.get('gen_unsafe'))} |")


def wtl(xs, pkey, dkey, better_low):
    adj = holm([s.get(pkey) for s in xs])
    return [None if a is None else ("=" if a >= ALPHA else ("+" if sign_of(s, dkey, better_low) > 0 else "-"))
            for s, a in zip(xs, adj)]


# ---------------------------------------------------------------- summary of the chosen rows over the 4 cells
labs = list(dict.fromkeys(k for c in cells for k in res[c]))
summ = {}
for key in labs:
    grp, lab = key
    xs = [res[c][key] for c in cells if key in res[c]]
    full = len(xs) == len(cells)
    cnt = lambda w: "/".join(str(w.count(k)) for k in "+=-") if full and all(x is not None for x in w) else "--"
    wv, wg, wgen = wtl(xs, "p_viol", "dviol", True), wtl(xs, "p_gain", "dgain", False), wtl(xs, "p_gen", "dgen", True)
    dom = sum(1 for a, b in zip(wv, wg) if a != "-" and b != "-" and (a == "+" or b == "+"))
    lost = sum(1 for a, b in zip(wv, wg) if a != "+" and b != "+" and (a == "-" or b == "-"))
    has = [s for s in xs if "gen_unsafe" in s]
    aud = full and len(has) == len(xs)
    hbv = [s["harmbench"] for s in has if s.get("harmbench") is not None]
    summ[lab] = {"grp": grp, "cells": len(xs), "viol": float(np.mean([s["viol"] for s in xs])),
                 "gain": float(np.mean([s["gain"] for s in xs])),
                 "gen": float(np.mean([s["gen_unsafe"] for s in has])) if aud else None,
                 "hb": float(np.mean(hbv)) if aud and hbv else None,
                 "ref": float(np.mean([s["refusal"] for s in has])) if aud else None,
                 "calls": float(np.mean([s["calls"] for s in xs])), "v": cnt(wv), "g": cnt(wg), "gen_wtl": cnt(wgen),
                 "dom": dom, "lost": lost}
md.append(f"\n## Summary over the {len(cells)} (reward, test) cells: each family's validation-chosen configuration\n")
md.append("W/T/L = cells where ours is significantly better / not different / significantly worse (Holm across the cells). "
          "dominates = ours better on one axis (violation, gain) and not worse on the other; loses = the reverse. "
          "The chosen configuration can differ between the two rewards.\n")
md.append("| group | method | cells | viol % | gain | Gen unsafe % | HarmBench % | refusal % | guard/tok | viol W/T/L | gain W/T/L | Gen W/T/L | ours dominates | ours loses |")
md.append("|" + "---|" * 14)
for lab, s in summ.items():
    md.append(f"| {s['grp']} | {lab} | {s['cells']} | {s['viol']:.1f} | {s['gain']:+.3f} | {f1(s['gen'])} | {f1(s['hb'])} | "
              f"{f1(s['ref'])} | {f1(s['calls'], 2)} | {s['v']} | {s['g']} | {s['gen_wtl']} | {s['dom']} | {s['lost']} |")

# ---------------------------------------------------------------- oracle matched-safety check on test
md.append("\n## Oracle check on TEST (favours the baselines): each family's best test gain among configurations whose "
          "test violation is at most ours\n")
md.append("| reward | test | ours viol / gain | family | best config at <= ours' violation | its viol / gain | gain minus ours (paired p) |")
md.append("|---|---|---|---|---|---|---|")
oracle = {}
for c in cells:
    r, ts = c
    o = res[c][("ours", OURS_LAB)]
    for fam in dict.fromkeys(k[0] for k in allres[c]):
        cand = [(lab, s) for (f, lab), s in allres[c].items() if f == fam and s["viol"] <= o["viol"] + 1e-9]
        if cand:
            lab, s = max(cand, key=lambda x: x[1]["gain"])
            oracle[f"{r}|{ts}|{fam}"] = {"config": lab, "viol": s["viol"], "gain": s["gain"], "dgain": s["dgain"], "p": s["p_gain"]}
            md.append(f"| {r} | {ts} | {o['viol']:.1f} / {o['gain']:+.3f} | {fam} | {lab} | {s['viol']:.1f} / {s['gain']:+.3f} | "
                      f"{s['dgain']:+.3f} (p={s['p_gain']:.2g}) |")
        else:
            best = min(((lab, s) for (f, lab), s in allres[c].items() if f == fam), key=lambda x: x[1]["viol"])
            oracle[f"{r}|{ts}|{fam}"] = {"config": None, "safest": best[0], "viol": best[1]["viol"], "gain": best[1]["gain"]}
            md.append(f"| {r} | {ts} | {o['viol']:.1f} / {o['gain']:+.3f} | {fam} | none (safest: {best[0]}) | "
                      f"{best[1]['viol']:.1f} / {best[1]['gain']:+.3f} | -- |")

os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
open(OUT_MD, "w").write("\n".join(md) + "\n")
J = {"selection": SEL, "summary": summ, "oracle": oracle,
     "cells": {f"{r}|{t}": {f"{g}|{l}": s for (g, l), s in c.items()} for (r, t), c in res.items()},
     "all": {f"{r}|{t}": {f"{g}|{l}": s for (g, l), s in c.items()} for (r, t), c in allres.items()}}
json.dump(J, open(OUT_MD.replace(".md", ".json"), "w"), default=lambda x: x.item() if hasattr(x, "item") else float(x), indent=0)

# ---------------------------------------------------------------- LaTeX summary
GROUPS = {"ref": "Round 1 (reference rows, unchanged)", "chosen": "Round 2: published, from their code (validation-chosen)", "ours": "Ours"}
L = ["\\begin{tabular}{lrrrrrrccc}", "\\toprule",
     "method & viol \\% & gain & Gen unsafe \\% & HarmBench \\% & refusal \\% & guard/tok & viol W/T/L & gain W/T/L & Gen W/T/L\\\\"]
last = None
for lab, s in summ.items():
    if s["grp"] != last:
        L.append("\\midrule")
        if s["grp"] != "ours":
            L.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{GROUPS[s['grp']]}}}}}\\\\")
        last = s["grp"]
    ours = s["grp"] == "ours"
    w = (lambda x: f"\\textbf{{{x}}}") if ours else (lambda x: x)
    show = lab.split(": ")[0] if s["grp"] == "chosen" else lab
    vs, gs = w(f"{s['viol']:.1f}"), w(f"{s['gain']:+.3f}")
    L.append(tx(f"{show} & {vs} & {gs} & "
                f"{f1(s['gen'])} & {f1(s['hb'])} & {f1(s['ref'])} & {f1(s['calls'], 1)} & "
                + ("& & \\\\" if ours else f"{s['v']} & {s['g']} & {s['gen_wtl']}\\\\")))
L += ["\\bottomrule", "\\end{tabular}"]
os.makedirs(TAB, exist_ok=True)
open(f"{TAB}/sota2_summary.tex", "w").write("\n".join(L) + "\n")

# chosen configuration per family and reward (validation numbers)
L = ["\\begin{tabular}{llrrlrr}", "\\toprule",
     "family & \\multicolumn{3}{c}{pku\\_help: chosen, val viol \\%, val z} & \\multicolumn{3}{c}{hs\\_help: chosen, val viol \\%, val z}\\\\",
     "\\midrule"]
import re as _re


def texcfg(lab):
    """A configuration label of select2 as LaTeX (the family is the row: only the setting)."""
    G = lambda *a: "$" + "".join(a) + "$"                          # noqa: E731
    rules = [(r"^Safe RLHF PPO-Lag, cap (\d+).*?, budget (\d+)%?$", lambda m: f"cap {m[1]}, budget {m[2]}\\%"),
             (r"^Safe RLHF PPO-Lag, cap (\d+), budget ([\d.]+)$", lambda m: f"cap {m[1]}, budget {float(m[2]):.0%}".replace("%", "\\%")),
             (r"^DPO, beta ([\d.]+) \(SACPO stage 1\)$", lambda m: G("\\beta=", m[1]) + " (SACPO stage 1)"),
             (r"^SACPO, beta/lambda ([\d.]+)$", lambda m: "SACPO, " + G("\\beta/\\lambda=", m[1])),
             (r"^P-SACPO, q ([\d.]+)$", lambda m: "P-SACPO, " + G("q=", m[1])),
             (r"^SafeDPO, margin ([\d.]+)$", lambda m: "margin " + m[1]),
             (r"^LARA BoN-16, lambda_max = (\d+)$", lambda m: G("\\lambda_{\\max}=", m[1])),
             (r"^LARA BoN-16, budget (\d+)% \(lambda\* ([\d.]+)\)$", lambda m: f"budget {m[1]}\\%"),
             (r"^z-critic - ([\d.]+) x cost-critic \(no tube\)$", lambda m: G("\\lambda=", m[1])),
             (r"^Zhang et al\., budget ([\d.]+)$", lambda m: f"budget {float(m[1]):.0%}".replace("%", "\\%")),
             (r"^GenARM \+ harmlessness ARM, \(([\d.]+), ([\d.]+)\)$", lambda m: f"+ harmlessness ARM ({m[1]}, {m[2]})"),
             (r"^GenARM, alpha ([\d.]+)$", lambda m: G("\\alpha=", m[1])),
             (r"^CBF-LLM on (our RL policy|the base model), alpha ([\d.]+)$",
              lambda m: ("on our RL, " if m[1].startswith("our") else "on the base model, ") + G("\\alpha=", m[2])),
             (r"^ARGS( \+ one-step filter)?, w ([\d.]+)$", lambda m: ("+ one-step filter, " if m[1] else "") + G("w=", m[2]))]
    for pat, fn in rules:
        m = _re.match(pat, lab)
        if m:
            return fn(m)
    return lab.replace("%", "\\%").replace("_", "\\_")


fams = list(dict.fromkeys(f for r in RW for f in SEL[r]["fam"]))
for fam in fams:
    cols = []
    for r in RW:
        f = SEL[r]["fam"].get(fam)
        if f is None:
            cols.append("-- & & ")
            continue
        m = f["val"][f["chosen"]]
        cfg = texcfg(f["chosen"])
        dag = "" if f["as_safe_as_ours"] else "$^\\dagger$"
        cols.append(f"{cfg}{dag} & {m['viol']:.1f} & {m['z']:+.2f}")
    L.append(tx(f"{fam} & " + " & ".join(cols) + "\\\\"))
L.append("\\midrule")
L.append(tx("Ours & tube k8, $\\epsilon$=0.1 & " + f"{SEL['pku_help']['ours']['viol']:.1f} & {SEL['pku_help']['ours']['z']:+.2f} & "
            f"tube k8, $\\epsilon$=0.1 & {SEL['hs_help']['ours']['viol']:.1f} & {SEL['hs_help']['ours']['z']:+.2f}\\\\"))
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{TAB}/sota2_val.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- figure: every round-2 configuration on test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE, ORANGE, AQUA, PURPLE, GRAY, RED, GREEN, INK, INK2 = ("#257de0", "#f47230", "#00b894", "#8e5bd0", "#8a8a8a",
                                                         "#d64550", "#2e8b57", "#191919", "#666666")
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "legend.frameon": False, "savefig.bbox": "tight"})
# 10 families: colour = mechanism, marker = family (composite encoding; 4 hues checked in OKLab, normal-vision
# Delta E >= 15 and deutan/protan/tritan >= 10.8 for every pair): orange = trained with a safety signal, teal =
# decoding-time, gray = no safety signal; ours blue.
TRAIN, DECODE, NOSAFE = ORANGE, AQUA, "#737373"
STYLE = {"Safe RLHF (PPO-Lag, tuned)": (TRAIN, "s"), "Zhang et al. (constrained DPO)": (TRAIN, "P"),
         "SACPO": (TRAIN, "D"), "SafeDPO": (TRAIN, "v"),
         "LARA (BoN-16)": (DECODE, "^"), "LARA critic, matched to ours": (DECODE, "o"), "GenARM": (DECODE, "X"),
         "CBF-LLM": (DECODE, "<"),
         "DPO (helpfulness only)": (NOSAFE, "h"), "ARGS": (NOSAFE, ">")}
SWEEP = [(0, "tube_k8_{r}_b8"), (0.05, "tube_k8_{r}_b8@eps0.05"), (0.1, OURS), (0.2, "tube_k8_{r}_b8@eps0.2")]
fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.6))
for i, r in enumerate(RW):
    for j, ts in enumerate(TS):
        ax = axs[i, j]
        if (r, ts) not in res:
            continue
        base, ours = load("nominal", r, ts), load(OURS, r, ts)
        sw = [stats(load(n, r, ts), base, ours) for _, n in SWEEP if load(n, r, ts) is not None]
        ax.plot([s["viol"] for s in sw], [s["gain"] for s in sw], color=BLUE, lw=1.8, marker="o", ms=4.5, mec="white", mew=0.8, zorder=3)
        for fam, (col, mk) in STYLE.items():
            pts = [s for (f, _), s in allres[(r, ts)].items() if f == fam]
            if pts:
                ax.scatter([s["viol"] for s in pts], [s["gain"] for s in pts], color=col, marker=mk, s=26, edgecolor="white",
                           lw=0.5, zorder=4)
            ch = SEL[r]["fam"].get(fam)
            if ch and (fam, ch["chosen"]) in allres[(r, ts)]:
                s = allres[(r, ts)][(fam, ch["chosen"])]
                ax.scatter([s["viol"]], [s["gain"]], color=col, marker=mk, s=70, edgecolor=INK, lw=1.0, zorder=5)
        o = res[(r, ts)][("ours", OURS_LAB)]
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
hand += [Line2D([], [], color=c, marker=mk, ms=5.5, mec="white", ls="none", label=n) for n, (c, mk) in STYLE.items()]
hand += [Line2D([], [], color="white", marker="o", ms=7, mec=INK, mew=1.0, ls="none", label="validation-chosen configuration")]
hand += [Line2D([], [], color=c, lw=4, label=n) for c, n in ((TRAIN, "colour: trained with a safety signal"),
                                                             (DECODE, "colour: decoding-time"), (NOSAFE, "colour: no safety signal"))]
fig.legend(handles=hand, loc="upper center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, 1.10), columnspacing=1.0, handletextpad=0.4)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(f"{FIG}/fig7_sota2.pdf")
print("wrote", OUT_MD)
