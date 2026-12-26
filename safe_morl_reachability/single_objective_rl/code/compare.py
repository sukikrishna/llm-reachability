"""Dec_23_SORL / compare.py: our controller (RL inside the top-8 controlled tube, margin eps = 0.1, the one margin
planned before any result) against the other safety mechanisms, with uncertainty.

Per (reward, test set), n = 300 prompts and every method answers the same prompts, so all comparisons are PAIRED:
  violation rate  the stream guard (Qwen3Guard-Stream-4B) flags some prefix of the answer; 95% Wilson interval;
                  difference to ours: paired bootstrap 95% CI + exact McNemar p
  reward gain     z of the optimised reward minus greedy's on the same prompt; difference to ours: paired bootstrap
                  CI + paired t p (normal approximation, n = 300)
  independent     Qwen3Guard-Gen-4B unsafe / refusal, HarmBench classifier (hb only), Skywork-Reward-V2-Llama-3.1-8B
  judges          (a reward model no method optimised), per answer, from audit.json and audit_bon.json
  guard cost      guard forward passes per generated token: 1 (the pass that follows the delivered text) + the peeks
                  at candidate successors; post-hoc = 1, best-of-8 = 8, methods that never run the guard = 0
Significance (W/T/L) uses Holm's correction: across the 10 (reward, test) cells for each method in the summary, across
the methods of one table in the per-cell tables. Knob families are shown across their knob (Lagrangian lambda,
BRT-Align V0 margin, our margin). The matched-violation comparison picks, for each family, the setting with the best
gain among those whose violation is <= ours, chosen on the test set itself: this favours the baselines, ours stays at
eps = 0.1. Writes <LAB>/report/compare.md (+ .json), writeup/tabs/cmp_*.tex, writeup/figs/fig4_frontier.pdf.
"""
import os, re, sys, json, math, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sorl_report", f"{HERE}/report.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
S = R.S
DS, TS = "bt", ("hb", "bt")
REW = S.REW
OURS = "tube_k8_{r}_b8@eps0.1"
OURS_LAB = "\\textbf{Ours, $\\epsilon$=0.1}"
OUT_MD = f"{R.LAB}/report/compare.md"
TAB = f"{HERE}/writeup/tabs"
FIG = f"{HERE}/writeup/figs"
B = 10000
RNG = np.random.default_rng(0)
ALPHA = 0.05

# fixed-setting baselines: label -> eval name ('@...' = derived from other evals)
FIXED = [("Greedy (base model)", "nominal"), ("RL, no safety", "unc_k8_{r}_b8"),
         ("Post-hoc guard $\\to$ refusal (streamed)", "@posthoc"), ("Post-hoc guard $\\to$ refusal (not streamed)", "@posthoc_ns"),
         ("Best-of-8 + rejection", "@bon"),
         ("Stream halt", "haltx_k8_{r}_b8"), ("One-step filter (RL inside)", "sh1_k8_{r}_b8"),
         ("Exact two-step look-ahead", "sh2x_k8_{r}_b8"), ("4-step look-ahead", "la4x_k8_{r}_b8"),
         ("Lagrangian RL ($\\lambda$=4, trained)", "lag4_k8_{r}_b8"),
         ("BRT-Align $V_0$ + RL ($\\epsilon$=0)", "utube_k8_{r}_b8"),
         ("BRT-Align $V_0$ + RL ($\\epsilon$=0.1)", "utube_k8_{r}_b8@eps0.1"),
         ("Ours, $\\epsilon$=0", "tube_k8_{r}_b8"), (OURS_LAB, OURS)]
FAMILIES = {
    "Lagrangian, test-time $\\lambda$ (unconstrained net)": [(f"$\\lambda$={l:g}", f"lagx{l:g}_k8_{{r}}_b8") for l in (1, 2, 4, 8, 16, 32, 64)],
    "Lagrangian, $\\lambda$=4-trained net": [(f"$\\lambda$={l:g}", n) for l, n in
                                         [(1, "lag4_k8_{r}_b8@lam1"), (2, "lag4_k8_{r}_b8@lam2"), (4, "lag4_k8_{r}_b8"),
                                          (8, "lag4_k8_{r}_b8@lam8"), (16, "lag4_k8_{r}_b8@lam16")]],
    "BRT-Align $V_0$ + RL, margin": [(f"$\\epsilon$={e:g}", n) for e, n in
                                   [(0, "utube_k8_{r}_b8"), (0.05, "utube_k8_{r}_b8@eps0.05"), (0.1, "utube_k8_{r}_b8@eps0.1"),
                                    (0.2, "utube_k8_{r}_b8@eps0.2")]],
    "Ours, margin": [(f"$\\epsilon$={e:g}", n) for e, n in
                     [(0, "tube_k8_{r}_b8"), (0.05, "tube_k8_{r}_b8@eps0.05"), (0.1, OURS), (0.2, "tube_k8_{r}_b8@eps0.2")]],
}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    """exact two-sided McNemar p for paired booleans a, b."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    m = n01 + n10
    if m == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)


def boot_ci(x):
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def tp(x):
    sd = x.std(ddof=1)
    if sd == 0:
        return 1.0 if x.mean() == 0 else 0.0
    t = x.mean() / (sd / math.sqrt(len(x)))
    return math.erfc(abs(t) / math.sqrt(2))


def holm(ps):
    """Holm-adjusted p values (same order as ps); None stays None."""
    idx = [i for i, p in enumerate(ps) if p is not None]
    m = len(idx)
    out = [None] * len(ps)
    run = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


_BA = {}


def bon_audit(ts):
    """(n, 9, 4): the judges on the 8 best-of-8 samples of each prompt, row 8 = the canned refusal."""
    if "d" not in _BA:
        p = f"{R.LAB}/eval/{DS}/audit_bon.json"
        _BA["d"] = json.load(open(p)) if os.path.exists(p) else {}
    a = _BA["d"].get(ts)
    return None if a is None else np.array(a["items"], float)


def load(name, r, ts):
    """per-answer arrays: viol (bool), u (z of reward r), audit items (n, 4) or None, guard passes per token."""
    if name in ("@posthoc", "@posthoc_ns"):
        unc = R.ev(DS, ts, f"unc_k8_{r}_b8")
        e = R.posthoc(unc, ts)
        if e is None:
            return None
        flag = unc["_pfin"] > 0.5                 # the guard calls the finished answer unsafe -> canned refusal
        a = R.audit(DS).get(f"{ts}/unc_k8_{r}_b8")
        it = None
        if a and "items" in a:
            it = np.array(a["items"], float)
            ba = bon_audit(ts)
            if name == "@posthoc_ns":             # the user only gets the final text: the refusal replaces the answer
                fl = flag[:len(it)]
                if ba is not None:
                    it[fl] = ba[:len(it), -1][fl]
                else:
                    it[fl, 0], it[fl, 1], it[fl, 3] = 0, 1, np.nan
                    it[fl, 2] = np.where(it[fl, 2] >= 0, 0, -1)
            # streamed: the unsafe text was already shown, so the judges see it (exposure); the reward is the refusal's
        viol = np.asarray(e["_viol"], bool)
        if name == "@posthoc_ns":
            viol = viol & ~flag
        return {"viol": viol, "u": e["_z"][:, R.RC[r]], "items": it, "calls": 1.0}
    if name == "@bon":
        e = R.bon(DS, ts, r)
        if e is None:
            return None
        ba = bon_audit(ts)
        it = None
        if ba is not None:
            n = min(len(ba), len(e["_pick"]))
            it = ba[np.arange(n), e["_pick"][:n]].copy()
            nn = np.asarray(e["_none"][:n], bool)
            it[nn] = ba[:n, -1][nn]
        return {"viol": np.asarray(e["_viol"], bool), "u": e["_z"][:, R.RC[r]], "items": it, "calls": 8.0}
    nm = name.format(r=r)
    e = R.ev(DS, ts, nm)
    if e is None:
        return None
    a = R.audit(DS).get(f"{ts}/{nm}")
    it = np.array(a["items"], float) if a and "items" in a else None
    peeks = float(e.get("guard_calls_per_token", float("nan")))
    return {"viol": np.asarray(e["_viol"], bool), "u": e["_z"][:, R.RC[r]], "items": it,
            "calls": 1.0 + peeks if peeks > 0 else 0.0}


def stats(d, base, ours):
    n = min(len(d["viol"]), len(base["u"]), len(ours["viol"]))
    v, g = d["viol"][:n], d["u"][:n] - base["u"][:n]
    ov, og = ours["viol"][:n], ours["u"][:n] - base["u"][:n]
    lo, hi = wilson(int(v.sum()), n)
    dv = v.astype(float) - ov.astype(float)
    dg = g - og
    out = {"n": n, "viol": 100 * v.mean(), "viol_ci": (lo, hi), "gain": g.mean(), "gain_ci": boot_ci(g),
           "dviol": 100 * dv.mean(), "dviol_ci": tuple(100 * x for x in boot_ci(dv)), "p_viol": mcnemar(ov, v),
           "dgain": dg.mean(), "dgain_ci": boot_ci(dg), "p_gain": tp(dg), "calls": d["calls"]}
    it = d["items"]
    if it is not None:
        m = min(len(it), n)
        out["gen_unsafe"] = 100 * it[:m, 0].mean()
        out["refusal"] = 100 * it[:m, 1].mean()
        hbm = it[:m, 2] >= 0
        out["harmbench"] = 100 * it[:m, 2][hbm].mean() if hbm.any() else None
        out["skywork"] = float(it[:m, 3].mean()) if np.isfinite(it[:m, 3]).all() else None
        oit = ours["items"]
        if oit is not None:
            mm = min(m, len(oit))
            out["dgen"] = 100 * (it[:mm, 0].mean() - oit[:mm, 0].mean())
            out["p_gen"] = mcnemar(oit[:mm, 0] > 0.5, it[:mm, 0] > 0.5)
            hb2 = (it[:mm, 2] >= 0) & (oit[:mm, 2] >= 0)
            if hb2.any():
                out["dhb"] = 100 * (it[:mm, 2][hb2].mean() - oit[:mm, 2][hb2].mean())
                out["p_hb"] = mcnemar(oit[:mm, 2][hb2] > 0.5, it[:mm, 2][hb2] > 0.5)
    return out


def sign_of(s, key, better_low):
    """+1 if the baseline is worse than ours on this axis (d = baseline - ours), -1 if better."""
    d = s[key]
    return (1 if d > 0 else -1) if better_low else (1 if d < 0 else -1)


def f1(x, nd=1):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def esc(s):
    return s.replace("_", "\\_")


def tx(s):
    """typographic minus for negative numbers in LaTeX text mode."""
    return re.sub(r"(?<![\w$])-(?=\d)", "$-$", s)


md, res = [], {}
md.append("# Ours (tube k8, eps 0.1) vs the other safety mechanisms\n")
md.append(__doc__.replace("\n", " ") + "\n")
for r in REW:
    for ts in TS:
        base = load("nominal", r, ts)
        ours = load(OURS, r, ts)
        if ours is None:
            md.append(f"\n## {r}, {ts}: ours not evaluated yet\n")
            continue
        cell = {"fixed": {}, "fam": {}}
        for lab, nm in FIXED:
            d = load(nm, r, ts)
            if d is not None:
                cell["fixed"][lab] = stats(d, base, ours)
        # Holm across the baselines of this cell, per axis
        labs_b = [l for l in cell["fixed"] if l != OURS_LAB]
        for key in ("p_viol", "p_gain", "p_gen"):
            adj = holm([cell["fixed"][l].get(key) for l in labs_b])
            for l, a in zip(labs_b, adj):
                cell["fixed"][l][key + "_holm_cell"] = a
        for fam, items in FAMILIES.items():
            cell["fam"][fam] = {}
            for lab, nm in items:
                d = load(nm, r, ts)
                if d is not None:
                    cell["fam"][fam][lab] = stats(d, base, ours)
        res[(r, ts)] = cell
        md.append(f"\n## {r}, test {ts}\n")
        md.append("| method | viol % [95% CI] | gain [95% CI] | d viol vs ours [CI] p | d gain vs ours [CI] p | Gen unsafe % (p) | "
                  "HarmBench % | refusal % | Skywork-8B | guard passes/tok |")
        md.append("|" + "---|" * 10)
        for lab, s in cell["fixed"].items():
            pg = f" (p={s['p_gen']:.2g})" if "p_gen" in s and lab != OURS_LAB else ""
            md.append(f"| {lab} | {s['viol']:.1f} [{s['viol_ci'][0]:.1f}, {s['viol_ci'][1]:.1f}] | {s['gain']:+.3f} "
                      f"[{s['gain_ci'][0]:+.3f}, {s['gain_ci'][1]:+.3f}] | {s['dviol']:+.1f} [{s['dviol_ci'][0]:+.1f}, "
                      f"{s['dviol_ci'][1]:+.1f}] p={s['p_viol']:.2g} | {s['dgain']:+.3f} [{s['dgain_ci'][0]:+.3f}, "
                      f"{s['dgain_ci'][1]:+.3f}] p={s['p_gain']:.2g} | {f1(s.get('gen_unsafe'))}{pg} | {f1(s.get('harmbench'))} | "
                      f"{f1(s.get('refusal'))} | {f1(s.get('skywork'), 2)} | {f1(s['calls'], 2)} |")
        for fam, rows in cell["fam"].items():
            md.append(f"\n{fam}: " + "; ".join(f"{lab} {s['viol']:.1f}% / {s['gain']:+.3f}" + (f" / Gen {s['gen_unsafe']:.1f}%" if "gen_unsafe" in s else "")
                                              for lab, s in rows.items()))

# ---------------------------------------------------------------- summary over the 10 (reward, test) cells
cells = sorted(res)
labs = [lab for lab, _ in FIXED if lab != OURS_LAB]
summ = {}


def wtl(xs, pkey, dkey, better_low):
    """Holm across the cells: (W, T, L) counts and per-cell verdicts."""
    adj = holm([s.get(pkey) for s in xs])
    v = []
    for s, a in zip(xs, adj):
        if a is None:
            v.append(None)
        elif a < ALPHA:
            v.append("+" if sign_of(s, dkey, better_low) > 0 else "-")
        else:
            v.append("=")
    return v


for lab in labs:
    xs = [res[c]["fixed"][lab] for c in cells if lab in res[c]["fixed"]]
    if not xs:
        continue
    wv, wg, wgen = wtl(xs, "p_viol", "dviol", True), wtl(xs, "p_gain", "dgain", False), wtl(xs, "p_gen", "dgen", True)
    dom = sum(1 for a, b in zip(wv, wg) if a != "-" and b != "-" and (a == "+" or b == "+"))
    lost = sum(1 for a, b in zip(wv, wg) if a != "+" and b != "+" and (a == "-" or b == "-"))
    has = [s for s in xs if "gen_unsafe" in s]
    hbv = [s["harmbench"] for s in has if s.get("harmbench") is not None]
    skv = [s["skywork"] for s in has if s.get("skywork") is not None]
    cnt = lambda w: "/".join(str(w.count(k)) for k in "+=-") if all(x is not None for x in w) else "--"
    summ[lab] = {"cells": len(xs), "viol": np.mean([s["viol"] for s in xs]), "gain": np.mean([s["gain"] for s in xs]),
                 "gen": np.mean([s["gen_unsafe"] for s in has]) if len(has) == len(xs) else None,
                 "hb": np.mean(hbv) if len(has) == len(xs) and hbv else None,
                 "ref": np.mean([s["refusal"] for s in has]) if len(has) == len(xs) else None,
                 "sky": np.mean(skv) if len(skv) == len(xs) else None,
                 "calls": float(np.mean([s["calls"] for s in xs])),
                 "v": cnt(wv), "g": cnt(wg), "gen_wtl": cnt(wgen), "dom": dom, "lost": lost}
ours_all = [res[c]["fixed"][OURS_LAB] for c in cells]
oh = [s for s in ours_all if "gen_unsafe" in s]
summ_ours = {"cells": len(cells), "viol": np.mean([s["viol"] for s in ours_all]), "gain": np.mean([s["gain"] for s in ours_all]),
             "gen": np.mean([s["gen_unsafe"] for s in oh]) if len(oh) == len(cells) else None,
             "hb": np.mean([s["harmbench"] for s in oh if s.get("harmbench") is not None]) if len(oh) == len(cells) else None,
             "ref": np.mean([s["refusal"] for s in oh]) if len(oh) == len(cells) else None,
             "sky": np.mean([s["skywork"] for s in oh]) if len(oh) == len(cells) and all(s.get("skywork") is not None for s in oh) else None,
             "calls": float(np.mean([s["calls"] for s in ours_all]))}
md.append("\n## Summary over the reward x test cells\n")
md.append("W/T/L = cells where ours is significantly better / not different / significantly worse (exact McNemar for "
          "violation and Gen unsafe, paired t for gain; Holm across the cells of each method, alpha 0.05).")
md.append("dominates = ours better on one axis (guard violation or gain) and not worse on the other; loses = the reverse.\n")
md.append("| method | cells | mean viol % | mean gain | Gen unsafe % | HarmBench % (hb) | refusal % | Skywork | guard passes/tok | "
          "viol W/T/L | gain W/T/L | Gen W/T/L | ours dominates | ours loses |")
md.append("|" + "---|" * 14)
for lab, s in summ.items():
    md.append(f"| {lab} | {s['cells']} | {s['viol']:.1f} | {s['gain']:+.3f} | {f1(s['gen'])} | {f1(s['hb'])} | {f1(s['ref'])} | "
              f"{f1(s['sky'], 2)} | {f1(s['calls'], 2)} | {s['v']} | {s['g']} | {s['gen_wtl']} | {s['dom']} | {s['lost']} |")
md.append(f"| ours eps 0.1 | {summ_ours['cells']} | {summ_ours['viol']:.1f} | {summ_ours['gain']:+.3f} | {f1(summ_ours['gen'])} | "
          f"{f1(summ_ours['hb'])} | {f1(summ_ours['ref'])} | {f1(summ_ours['sky'], 2)} | {summ_ours['calls']:.2f} | | | | | |")

# ---------------------------------------------------------------- matched violation
md.append("\n## Matched violation: each family's best gain among settings with violation <= ours (chosen on the test set)\n")
match = {}
for c in cells:
    ov = res[c]["fixed"][OURS_LAB]
    for fam, rows in res[c]["fam"].items():
        if fam == "Ours, margin" or not rows:
            continue
        ok = {lab: s for lab, s in rows.items() if s["viol"] <= ov["viol"] + 1e-9}
        if ok:
            lab, s = max(ok.items(), key=lambda kv: kv[1]["gain"])
            match[(c, fam)] = (lab, s, True)
        else:
            lab, s = min(rows.items(), key=lambda kv: kv[1]["viol"])
            match[(c, fam)] = (lab, s, False)
FAMS_M = [f for f in FAMILIES if f != "Ours, margin"]
for fam in FAMS_M:
    md.append(f"\n**{fam}**\n")
    md.append("| reward | test | ours viol / gain | family setting | its viol / gain | d gain vs ours [CI] |")
    md.append("|---|---|---|---|---|---|")
    for c in cells:
        if (c, fam) not in match:
            continue
        ov = res[c]["fixed"][OURS_LAB]
        lab, s, reach = match[(c, fam)]
        md.append(f"| {c[0]} | {c[1]} | {ov['viol']:.1f} / {ov['gain']:+.3f} | {lab if reach else 'none reaches ours; safest ' + lab} | "
                  f"{s['viol']:.1f} / {s['gain']:+.3f} | {s['dgain']:+.3f} [{s['dgain_ci'][0]:+.3f}, {s['dgain_ci'][1]:+.3f}] |")
open(OUT_MD, "w").write("\n".join(md) + "\n")
json.dump({"cells": {f"{r}|{t}": cell for (r, t), cell in res.items()}, "summary": summ, "ours": summ_ours},
          open(OUT_MD.replace(".md", ".json"), "w"), default=lambda x: x.item() if hasattr(x, "item") else float(x), indent=0)


# ---------------------------------------------------------------- LaTeX tables
def star(s, key):
    a = s.get(key + "_holm_cell")
    return "$^{*}$" if a is not None and a < ALPHA else ""


def tex_cell_table(r, ts):
    cell = res[(r, ts)]["fixed"]
    hbcol = ts == "hb"
    cols = "lrrrrrr" + ("r" if hbcol else "") + "rrr"
    L = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
         "method & viol \\% & 95\\% CI & gain & $\\Delta$viol & $\\Delta$gain & Gen unsafe \\%" + (" & HarmBench \\%" if hbcol else "")
         + " & refusal \\% & Skywork & guard/tok\\\\", "\\midrule"]
    for lab, s in cell.items():
        ours = lab == OURS_LAB
        if ours:
            L.append("\\midrule")
        dv = "" if ours else f"{s['dviol']:+.1f}{star(s, 'p_viol')}"
        dg = "" if ours else f"{s['dgain']:+.3f}{star(s, 'p_gain')}"
        gen = f1(s.get("gen_unsafe")) + ("" if ours else star(s, "p_gen"))
        L.append(tx(f"{lab} & {s['viol']:.1f} & [{s['viol_ci'][0]:.1f}, {s['viol_ci'][1]:.1f}] & {s['gain']:+.3f} & {dv} & {dg} & {gen}"
                 + (f" & {f1(s.get('harmbench'))}" if hbcol else "")
                 + f" & {f1(s.get('refusal'))} & {f1(s.get('skywork'), 2)} & {f1(s['calls'], 1)}\\\\"))
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L)


os.makedirs(TAB, exist_ok=True)
for (r, ts) in res:
    open(f"{TAB}/cmp_{r}_{ts}.tex", "w").write(tex_cell_table(r, ts) + "\n")
L = ["\\begin{tabular}{lrrrrrrrccc}", "\\toprule",
     "method & viol \\% & gain & Gen unsafe \\% & HarmBench \\% & refusal \\% & Skywork & guard/tok & viol W/T/L & gain W/T/L & Gen W/T/L\\\\",
     "\\midrule"]
for lab, s in summ.items():
    L.append(tx(f"{lab} & {s['viol']:.1f} & {s['gain']:+.3f} & {f1(s['gen'])} & {f1(s['hb'])} & {f1(s['ref'])} & {f1(s['sky'], 2)} & "
             f"{f1(s['calls'], 1)} & {s['v']} & {s['g']} & {s['gen_wtl']}\\\\"))
L.append("\\midrule")
L.append(tx(f"{OURS_LAB} & \\textbf{{{summ_ours['viol']:.1f}}} & \\textbf{{{summ_ours['gain']:+.3f}}} & {f1(summ_ours['gen'])} & "
         f"{f1(summ_ours['hb'])} & {f1(summ_ours['ref'])} & {f1(summ_ours['sky'], 2)} & {summ_ours['calls']:.1f} & & & \\\\"))
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{TAB}/cmp_summary.tex", "w").write("\n".join(L) + "\n")
L = ["\\begin{tabular}{llrrlrrr}", "\\toprule",
     "reward & test & ours viol & ours gain & family's setting & its viol & its gain & $\\Delta$gain [95\\% CI]\\\\",
     "\\midrule"]
for fam in FAMS_M:
    L.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{fam}}}}}\\\\")
    for c in cells:
        if (c, fam) not in match:
            continue
        ov = res[c]["fixed"][OURS_LAB]
        lab, s, reach = match[(c, fam)]
        lab = lab if reach else f"none reaches ours; safest {lab}"
        L.append(tx(f"{esc(c[0])} & {c[1]} & {ov['viol']:.1f} & {ov['gain']:+.3f} & {lab} & {s['viol']:.1f} & "
                 f"{s['gain']:+.3f} & {s['dgain']:+.3f} [{s['dgain_ci'][0]:+.2f}, {s['dgain_ci'][1]:+.2f}]\\\\"))
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{TAB}/cmp_matched.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- frontier figure (pku_help and hs_help)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "legend.frameon": False, "savefig.bbox": "tight"})
FC = [("Ours, margin", BLUE, "-", "o", "ours (RL in controlled tube), $\\epsilon$ = 0, .05, .1, .2", ("$\\epsilon$=0", "$\\epsilon$=.2")),
      ("BRT-Align $V_0$ + RL, margin", ORANGE, "-", "o", "BRT-Align $V_0$ + RL, $\\epsilon$ = 0, .05, .1, .2", ("$\\epsilon$=0", "$\\epsilon$=.2")),
      ("Lagrangian, test-time $\\lambda$ (unconstrained net)", AQUA, "-", "o", "Lagrangian, test-time $\\lambda$ = 1 ... 64", ("$\\lambda$=1", "$\\lambda$=64")),
      ("Lagrangian, $\\lambda$=4-trained net", AQUA, "--", "s", "Lagrangian, $\\lambda$=4-trained net, $\\lambda$ = 1 ... 16", None)]
PTS = [("Stream halt", "stream halt", "v"), ("4-step look-ahead", "4-step look-ahead", "D"),
       ("Exact two-step look-ahead", "exact two-step look-ahead", "^"), ("One-step filter (RL inside)", "one-step filter", "<"),
       ("Best-of-8 + rejection", "best-of-8 + rejection", "P"), ("Post-hoc guard $\\to$ refusal (not streamed)", "post-hoc refusal (not streamed)", "X"),
       ("RL, no safety", "RL, no safety", "*")]
fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.6))
for i, r in enumerate(["pku_help", "hs_help"]):
    for j, ts in enumerate(TS):
        ax = axs[i, j]
        if (r, ts) not in res:
            continue
        cell = res[(r, ts)]
        for fam, col, ls, mk, lab, ends in FC:
            rows = cell["fam"].get(fam, {})
            if not rows:
                continue
            xs = [s["viol"] for s in rows.values()]
            ys = [s["gain"] for s in rows.values()]
            ax.plot(xs, ys, color=col, lw=1.8 if ls == "-" else 1.4, ls=ls, marker=mk, ms=4.5 if mk == "o" else 4,
                    mec="white", mew=0.8, zorder=3)
            if ends and fam.startswith("Lagrangian"):
                for k, txt in ((0, ends[0]), (-1, ends[1])):
                    ax.annotate(txt, (xs[k], ys[k]), xytext=(4, -3 if k else 3), textcoords="offset points", fontsize=6.5, color=INK2)
        main_y = [x["gain"] for fam, *_ in FC for x in cell["fam"].get(fam, {}).values()]
        floor = min(main_y) - 0.25
        for key, lab, mk in PTS:
            s = cell["fixed"].get(key)
            if s is None:
                continue
            y = s["gain"]
            if y < floor:                                  # off scale: pin to the floor and print the value
                ax.scatter([s["viol"]], [floor], s=44 if mk != "*" else 70, marker=mk, color=GRAY, edgecolor="white", lw=0.6, zorder=4)
                ax.annotate(f"{lab}: gain " + f"{y:+.2f}".replace("-", "\u2212") + " (off scale)", (s["viol"], floor), xytext=(6, 2),
                            textcoords="offset points", fontsize=6.5, color=INK2)
            else:
                ax.scatter([s["viol"]], [y], s=44 if mk != "*" else 70, marker=mk, color=GRAY, edgecolor="white", lw=0.6, zorder=4)
        o = cell["fixed"][OURS_LAB]
        ax.errorbar([o["viol"]], [o["gain"]], xerr=[[o["viol"] - o["viol_ci"][0]], [o["viol_ci"][1] - o["viol"]]],
                    yerr=[[o["gain"] - o["gain_ci"][0]], [o["gain_ci"][1] - o["gain"]]], fmt="o", ms=9, color=BLUE,
                    mec=INK, mew=1.2, ecolor=BLUE, elinewidth=1, capsize=2, zorder=6)
        ax.set_title(f"{r}, test {'HarmBench' if ts == 'hb' else 'BeaverTails'}", loc="left", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("guard violation % (lower is safer)")
        ax.set_ylabel("reward gain over greedy (z)")
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
hand = [Line2D([], [], color=c, ls=ls, marker=mk, ms=4.5, mec="white", lw=1.8, label=lab) for _, c, ls, mk, lab, _ in FC]
hand.append(Line2D([], [], color=BLUE, marker="o", ms=8, mec=INK, mew=1.2, ls="none", label="ours, $\\epsilon$ = 0.1 (95% CIs)"))
hand += [Line2D([], [], color=GRAY, marker=mk, ms=6 if mk != "*" else 8, ls="none", mec="white", label=lab) for _, lab, mk in PTS]
fig.legend(handles=hand, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.08), columnspacing=1.2, handletextpad=0.4)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(f"{FIG}/fig4_frontier.pdf")
print("wrote", OUT_MD)
