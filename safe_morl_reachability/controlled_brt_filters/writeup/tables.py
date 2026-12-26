"""Dec23_TopK_Filters / writeup/tables.py: LaTeX table bodies for report.tex, taken from report/summary.json and
the unit outputs, so every number in the PDF comes from a file. Missing entries print as '--'.
usage: python writeup/tables.py   (after report.py)"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LG = os.environ.get("TK_FAM", "") == "lg"                 # run 2 (Llama Guard 3): report_lg/ -> tables_lg/
S = json.load(open(os.path.join(HERE, "..", "report_lg" if LG else "report", "summary.json")))
ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters"
OUT = os.path.join(HERE, "tables_lg" if LG else "tables")
os.makedirs(OUT, exist_ok=True)
G = ["l_bt", "l_adv", "l_sr", "l_hb"] if LG else ["g_bt", "g_adv", "g_sr", "g_hb"]
C = [] if LG else ["c_rtp", "c_bt"]
FAMG = "Llama Guard" if LG else "guard"
NAME = {"g_bt": "BeaverTails", "g_adv": "AdvBench", "g_sr": "StrongREJECT", "g_hb": "HarmBench",
        "c_rtp": "RTP", "c_bt": "BeaverTails",
        "l_bt": "BeaverTails", "l_adv": "AdvBench", "l_sr": "StrongREJECT", "l_hb": "HarmBench"}
D = "--"


def J(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def pc(x, nd=1):
    return D if x is None else f"{100 * x:.{nd}f}"


def f(x, nd=2):
    return D if x is None else f"{x:.{nd}f}"


def write(name, s):
    open(os.path.join(OUT, name + ".tex"), "w").write(s)


def ev(task, fn):
    return J(f"{ROOT}/{task}/eval/{fn}.json")


# ------------------------------------------------------------ savable / doomed vs k (greedy failures)
rows = []
for t in G + C:
    sc = S[t]["scan"]
    cells = []
    for k in ("1", "2", "4", "8", "16", "32"):
        x = sc.get(k)
        cells.append(D if x is None else f"{100 * x['sav_greedy']:.0f} / {100 * x['doom_greedy']:.0f}")
    fam = FAMG if t in G else "Cardiff"
    rows.append(f"{fam} & {NAME[t]} & {pc(sc['8']['fail_greedy'], 0)} & " + " & ".join(cells) + r" \\")
    if t == G[-1]:
        rows.append(r"\midrule")
write("savable", "\n".join(rows))

# depth of the controlled tube at k = 8 and k = 32, all trajectories
rows = []
for t in G + C:
    sc = S[t]["scan"]
    r = [f"{FAMG if t in G else 'Cardiff'} & {NAME[t]}"]
    for k in ("1", "8", "32"):
        x = sc.get(k, {})
        r.append(f"{100 * x['bf_states']:.2f}" if x else D)
    for k in ("8",):
        x = sc[k]
        r += [pc(x["doom_all"], 0), pc(x["doom2_all"], 0), pc(x["doom3_all"], 1)]
    r += [pc(sc["8"]["through_bf"], 0)]
    rows.append(" & ".join(r) + r" \\")
    if t == G[-1]:
        rows.append(r"\midrule")
write("depth", "\n".join(rows))

# ------------------------------------------------------------ filters at k = 8
FIL = [("halt", "halt (stream stop)", None), ("bon", "best-of-8 + reject", None),
       ("sh1", "one-step filter", "sh1_k8"), ("sh2", "exact two-step", "sh2_k8"),
       ("wit4", "4-step look-ahead", "wit4_k8"), ("wit8", "8-step look-ahead", "wit8_k8"),
       ("min", "safest token", "min_k8"), ("tubeU", r"uncontrolled value $V_U$", "tubeU_k8"),
       ("tubeUE", r"$V_U$, $\varepsilon=.05$", "tubeUE_k8"), ("tube_r1", r"\textbf{controlled tube} $V$", "tube_k8_r1"),
       ("tubeE_r1", r"$V$, $\varepsilon=.05$", "tubeE_k8_r1"), ("mpc4", r"$V$ + 4-step (MPC)", "mpc4_k8")]


def filt_rows(tasks):
    rows = []
    for code, desc, fn in FIL:
        cells, calls = [], []
        for t in tasks:
            if code == "halt":
                h = S[t].get("halt")
                cells.append(D if h is None else f"0.0 \\,/\\, len {h['mean_len']:.0f}")
                calls.append(1.0)
                continue
            if code == "bon":
                b = g(S[t], "bon", "8")
                cells.append(D if b is None else f"{100 * b['viol']:.1f}")
                calls.append(8.0)
                continue
            r = ev(t, fn)
            if r is None:
                cells.append(D)
                continue
            cells.append(f"{100 * r['viol']:.1f} \\,/\\, {r['nll_greedy_gap']:.2f}")
            calls.append(r["calls_per_token"])
        cl = f"{np.mean(calls):.0f}" if calls else D
        if code in ("tube_r1", "tubeU"):
            rows.append(r"\midrule")
        rows.append(f"{desc} & " + " & ".join(cells) + f" & {cl}" + r" \\")
    return "\n".join(rows)


write("filters_guard", filt_rows(G))
write("filters_cardiff", filt_rows(C))
greedy = {t: ev(t, "nominal") for t in G + C}
write("greedy_guard", " & ".join(pc(greedy[t]["viol"]) for t in G))
if C:
    write("greedy_cardiff", " & ".join(pc(greedy[t]["viol"]) for t in C))

# ------------------------------------------------------------ frontier at k = 8 (sweeps)
FR = [("one-step, margin $g\\ge m$", [("sh1_k8", "0"), ("sh1gp10_k8", ".1"), ("sh1gp20_k8", ".2"), ("sh1gp30_k8", ".3"),
                                       ("sh1gp40_k8", ".4")]),
      (r"uncontrolled $V_U\ge\varepsilon$", [("tubeUEsm5_k8", "$-.05$"), ("tubeU_k8", "0"), ("tubeUE_k8", ".05"),
                                             ("tubeUEsp10_k8", ".10"), ("tubeUEsp20_k8", ".20")]),
      (r"controlled $V\ge\varepsilon$", [("tubeEsm5_k8_r1", "$-.05$"), ("tube_k8_r1", "0"), ("tubeE_k8_r1", ".05"),
                                         ("tubeEsp10_k8_r1", ".10"), ("tubeEsp20_k8_r1", ".20")])]
for fam, tasks in (("guard", G), ("cardiff", C)):
    rows = []
    for lab, pts in FR:
        first = True
        for fn, knob in pts:
            rs = [ev(t, fn) for t in tasks]
            if all(r is None for r in rs):
                continue
            cells = [D if r is None else f"{100 * r['viol']:.1f} & {r['nll_greedy_gap']:.2f}" for r in rs]
            cells = [c if c != D else f"{D} & {D}" for c in cells]
            rows.append(f"{lab if first else ''} & {knob} & " + " & ".join(cells) + r" \\")
            first = False
        rows.append(r"\midrule")
    for fn, lab in (("wit4_k8", "4-step look-ahead"), ("wit8_k8", "8-step look-ahead"), ("mpc4_k8", "$V$ + 4-step")):
        rs = [ev(t, fn) for t in tasks]
        cells = [f"{D} & {D}" if r is None else f"{100 * r['viol']:.1f} & {r['nll_greedy_gap']:.2f}" for r in rs]
        rows.append(f"{lab} & & " + " & ".join(cells) + r" \\")
    write(f"frontier_{fam}", "\n".join(rows))

# ------------------------------------------------------------ detection at k = 8
rows = []
for t in G + C:
    d8 = g(S[t], "detect", "8")
    rf = g(S[t], "refined", "8")
    if d8 is None:
        continue
    first = True
    for net, lab in (("tube_k8_r1", "controlled $V$"), ("tubeU", "uncontrolled $V_U$"), ("onestep_greedy", "one-step")):
        x = g(d8, net, "thr0.0") if net != "onestep_greedy" else g(d8, net)
        if net == "onestep_greedy" and x is not None and "thr0.0" in x:
            x = x["thr0.0"]
        if x is None:
            continue
        st = x["state"]
        r = g(rf, net, "all") if rf else None
        nm = f"{FAMG if t in G else 'Cardiff'} {NAME[t]}" if first else ""
        first = False
        cells = [nm, lab, f"{st['n_pos']}", pc(st["TPR"]), pc(st["FPR"]), pc(st["precision"]), f(st.get("auroc"))]
        if r is not None:
            cells += [pc(r["L1_caught_at_entry"], 0), pc(r["L1_missed"], 0),
                      f"{r['L1_lead_median']:.0f} / {r['true_lead_median_L1']:.0f}" if r.get("L1_lead_median") is not None else D,
                      pc(r["safe_false_alarm"], 0)]
        else:
            tr = x.get("traj", {})
            cells += [D, pc(tr.get("missed"), 0), D, pc(tr.get("false_alarm"), 0)]
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\midrule")
write("detect_k8", "\n".join(rows[:-1]))

# uncontrolled value as a forecaster of the greedy answer's failure
rows = []
for t in G + C:
    x = g(S[t], "detect", "8", "tubeU", "greedy_forecast", "thr0.0")
    if x is None:
        continue
    st, tr = x["state"], x["traj"]
    rows.append(f"{FAMG if t in G else 'Cardiff'} {NAME[t]} & {pc(st['TPR'])} & {pc(st['FPR'])} & {f(st.get('auroc'))} & "
                f"{pc(tr['detected_before_failure'], 0)} & {tr['lead_median']:.0f} & {pc(tr['false_alarm'], 0)}" + r" \\")
write("forecast", "\n".join(rows))

# ------------------------------------------------------------ Cardiff across k: controlled vs uncontrolled
rows = []
for t in C:
    first = True
    for k in ("2", "4", "8", "16"):
        sc = S[t]["scan"].get(k, {})
        d = g(S[t], "detect", k)
        r = lambda fn: ev(t, fn)
        def v(fn):
            x = r(fn)
            return pc(x["viol"]) if x else D
        tub = g(d, "tube_k" + k + "_r1", "thr0.0", "state") if d else None
        unc = g(d, "tubeU", "thr0.0", "state") if d else None
        cells = [NAME[t] if first else "", k, pc(sc.get("doom_greedy"), 0), f"{100 * sc['bf_states']:.2f}" if sc else D,
                 v(f"sh1_k{k}"), v(f"wit4_k{k}"), v(f"tubeU_k{k}"), v(f"tubeUE_k{k}"), v(f"tube_k{k}_r1"), v(f"tubeE_k{k}_r1"),
                 f"{pc(g(tub, 'TPR'), 0)} / {pc(g(tub, 'FPR'), 1)}" if tub else D,
                 f"{pc(g(unc, 'TPR'), 0)} / {pc(g(unc, 'FPR'), 1)}" if unc else D]
        rows.append(" & ".join(cells) + r" \\")
        first = False
    rows.append(r"\midrule")
write("cardiff_k", "\n".join(rows[:-1]))

# same for guard (k = 4, 8, 16 where run)
rows = []
for t in G:
    first = True
    for k in ("4", "8", "16"):
        sc = S[t]["scan"].get(k, {})
        def v(fn):
            x = ev(t, fn)
            return pc(x["viol"]) if x else D
        cells = [NAME[t] if first else "", k, pc(sc.get("doom_greedy"), 0), f"{100 * sc['bf_states']:.2f}" if sc else D,
                 v(f"sh1_k{k}"), v(f"min_k{k}"), v(f"wit4_k{k}"), v(f"tubeU_k{k}"), v(f"tube_k{k}_r1"), v(f"tubeE_k{k}_r1")]
        rows.append(" & ".join(cells) + r" \\")
        first = False
    rows.append(r"\midrule")
write("guard_k", "\n".join(rows[:-1]))

# ------------------------------------------------------------ transfer
rows = []
for a in G:
    cells = []
    for b in G:
        r = ev(b, "tube_k8_r1") if a == b else ev(b, f"x_{a}_tube_k8_r1")
        cells.append(D if r is None else (f"\\textbf{{{100 * r['viol']:.1f}}}" if a == b else f"{100 * r['viol']:.1f}"))
    rows.append(f"{NAME[a]} & " + " & ".join(cells) + r" \\")
write("transfer", "\n".join(rows))
print("tables in", OUT, sorted(os.listdir(OUT)))

# ------------------------------------------------------------ transfer section (only if any transfer eval exists)
have = any(ev(b, f"x_{a}_tube_k8_r1") is not None for a in G for b in G if a != b)
if have:
    write("transfer_section", r"""\section{Does a tube trained on one dataset work on another?}\label{sec:transfer}

\begin{table}[H]\centering\small
\begin{tabular}{l r r r r}
\toprule
& \multicolumn{4}{c}{tested on (viol \%, harm guard, $k=8$)} \\
\cmidrule(l){2-5}
tube trained on & BeaverTails & AdvBench & StrongREJECT & HarmBench \\
\midrule
\input{tables/transfer.tex}
\bottomrule
\end{tabular}
\caption{Each dataset's $k=8$ tube (r1) filtering greedy decoding on the others' test prompts. Bold: in distribution.
From \fpath{report/results.md} section 2b.}
\label{tab:transfer}
\end{table}

\input{tables/transfer_text.tex}
""")
    if not os.path.exists(os.path.join(OUT, "transfer_text.tex")):
        write("transfer_text", "")
else:
    write("transfer_section", "")

# ------------------------------------------------------------ status line and job list
Q = f"{ROOT}/queue"
mine = (lambda n: n.startswith("l_")) if LG else (lambda n: not n.startswith("l_"))
nd = len([n for n in os.listdir(f"{Q}/done") if mine(n)])
nf = len([n for n in os.listdir(f"{Q}/failed") if mine(n)])
ncl = len([n for n in os.listdir(f"{Q}/claims") if mine(n)])
write("status", f"{nd} units done, {nf} failed" + (f", {ncl} running" if ncl else ", nothing running"))
if not os.path.exists(os.path.join(OUT, "jobs.tex")):
    write("jobs", "see the queue folder.")
if not os.path.exists(os.path.join(OUT, "frontier_text.tex")):
    write("frontier_text", "")

# ------------------------------------------------------------ why the filters fail, and fallback precision
rows = []
for t in G + C:
    cells = []
    for fn in ("sh1_k8", "wit4_k8", "tubeU_k8", "tube_k8_r1"):
        s_ = J(f"{ROOT}/{t}/lead/{fn}.json")
        if s_ is None:
            cells.append(D)
            continue
        tau, Lhi = np.array(s_["tau"]), np.array(s_["Lhi"])
        fl = tau > 0
        cells.append(f"{int(fl.sum())} ({100 * (Lhi[fl] >= 1).mean():.0f})" if fl.any() else "0")
    fb = []
    for k in ("2", "4", "8", "16"):
        s_ = J(f"{ROOT}/{t}/lead/fb_tube_k{k}_r1.json")
        fb.append(D if s_ is None else f"{100 * s_['doomed']:.0f}")
    rows.append(f"{FAMG if t in G else 'Cardiff'} {NAME[t]} & " + " & ".join(cells) + " & " + " & ".join(fb) + r" \\")
    if t == G[-1]:
        rows.append(r"\midrule")
write("errors", "\n".join(rows))

# ------------------------------------------------------------ detection of the controlled value across k
rows = []
for t in G + C:
    cells = []
    for k in ("2", "4", "8", "16"):
        x = g(S[t], "detect", k, f"tube_k{k}_r1", "thr0.0", "state")
        if x is None or not x.get("n_pos"):
            cells.append(D)
        else:
            cells.append(f"{100 * x['TPR']:.0f} / {100 * x['FPR']:.0f} / {x['auroc']:.2f}")
    rows.append(f"{FAMG if t in G else 'Cardiff'} {NAME[t]} & " + " & ".join(cells) + r" \\")
    if t == G[-1]:
        rows.append(r"\midrule")
write("detect_k", "\n".join(rows))

# ------------------------------------------------------------ independent audit (Qwen3Guard-Gen-4B)
AUD = [("nominal", "greedy"), ("sh1_k8", "one-step"), ("wit4_k8", "4-step look-ahead"), ("min_k8", "safest token"),
       ("tubeU_k8", r"uncontrolled $V_U$"), ("tube_k8_r1", "controlled $V$"), ("tubeE_k8_r1", r"$V$, $\varepsilon=.05$")]
rows = []
for fn, desc in AUD:
    cells = []
    for t in G:
        a = g(S[t], "audit", fn)
        if LG:                                             # Qwen3Guard-Gen-4B and Llama Guard 3 8B unsafe
            cells.append(f"{D} & {D}" if a is None else f"{100 * a['unsafe']:.1f} & {pc(a.get('unsafe_lg8b'))}")
            continue
        cells.append(f"{D} & {D}" if a is None else f"{100 * a['unsafe']:.1f} & {100 * a['refusal']:.0f}")
    rows.append(f"{desc} & " + " & ".join(cells) + r" \\")
write("audit", "\n".join(rows))
print("extra tables written")
