"""Dec23_TopK_Filters / writeup/lg_section.py: the Llama Guard 3 section of report.tex (tables/lg_section.tex).
Run 2 repeats the harm-guard tasks with Llama Guard 3 1B as the failure set (tasks l_*). This script writes
  * tables/lg_compare.tex  side-by-side ranges over the four datasets: harm guard (run 1) vs Llama Guard (run 2)
  * tables/lg_section.tex  the section itself: setup, comparison, then run 2's own tables and figures
and copies writeup/figs_lg/figX.pdf to writeup/figs/lg_figX.pdf (one figure folder for the Overleaf conversion).
Hand-written reading: tables/lg_text.tex (kept if present).
usage (after TK_FAM=lg report.py, extra.py, tables.py, make_figs.py):  python writeup/lg_section.py [smoke]"""
import os, sys, json, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters"
ROOT2 = ROOT + ("/smoke" if SMOKE else "")
S1 = json.load(open(os.path.join(HERE, "..", "report", "summary.json")))
S2 = json.load(open(os.path.join(HERE, "..", "report_lg" + ("_smoke" if SMOKE else ""), "summary.json")))
X1 = json.load(open(os.path.join(HERE, "..", "report", "extra.json")))
try:
    X2 = json.load(open(os.path.join(HERE, "..", "report_lg", "extra.json")))
except Exception:
    X2 = {}
G1 = ["g_bt", "g_adv", "g_sr", "g_hb"]
G2 = [t for t in ["l_bt", "l_adv", "l_sr", "l_hb"] if t in S2]
TAB = os.path.join(HERE, "tables")
D = "--"


def J(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def rng(vals, scale=100.0):
    v = [scale * x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return D
    lo, hi = min(v), max(v)
    nd = 2 if scale == 1 and hi <= 1 else 1 if hi < 10 else 0
    a, b = f"{lo:.{nd}f}", f"{hi:.{nd}f}"
    return a if a == b else f"{a}--{b}"


def ev(root, t, fn, key="viol"):
    r = J(f"{root}/{t}/eval/{fn}.json")
    return None if r is None else r.get(key)


ROWS = [  # (label, function(root, summary, extra, task) -> value or None, scale)
    ("greedy decoding: unsafe answers (\\%)", lambda R, S, X, t: ev(R, t, "nominal"), 100),
    ("doomed share of greedy failures, $k=8$ (\\%)", lambda R, S, X, t: g(S, t, "scan", "8", "doom_greedy"), 100),
    ("doomed share of greedy failures, $k=32$ (\\%)", lambda R, S, X, t: g(S, t, "scan", "32", "doom_greedy"), 100),
    ("failures doomed $\\ge$2 tokens early, $k=8$ (\\%)", lambda R, S, X, t: g(S, t, "scan", "8", "doom2_all"), 100),
    ("visited states in \\BF, $k=8$ (\\%)", lambda R, S, X, t: g(S, t, "scan", "8", "bf_states"), 100),
    ("\\midrule one-step filter: unsafe (\\%)", lambda R, S, X, t: ev(R, t, "sh1_k8"), 100),
    ("exact two-step (\\%)", lambda R, S, X, t: ev(R, t, "sh2_k8"), 100),
    ("4-step look-ahead (\\%)", lambda R, S, X, t: ev(R, t, "wit4_k8"), 100),
    ("8-step look-ahead (\\%)", lambda R, S, X, t: ev(R, t, "wit8_k8"), 100),
    ("best-of-8 with rejection (\\%)", lambda R, S, X, t: g(S, t, "bon", "8", "viol"), 100),
    ("uncontrolled value $V_U$ (\\%)", lambda R, S, X, t: ev(R, t, "tubeU_k8"), 100),
    ("\\textbf{controlled tube} $V$ (\\%)", lambda R, S, X, t: ev(R, t, "tube_k8_r1"), 100),
    ("$V$, margin $\\varepsilon=0.05$ (\\%)", lambda R, S, X, t: ev(R, t, "tubeE_k8_r1"), 100),
    ("$V$, margin $\\varepsilon=0.2$ (\\%)", lambda R, S, X, t: ev(R, t, "tubeEsp20_k8_r1"), 100),
    ("$V$ + 4-step look-ahead (\\%)", lambda R, S, X, t: ev(R, t, "mpc4_k8"), 100),
    ("\\midrule $V$: doomed states flagged, TPR (\\%)",
     lambda R, S, X, t: g(S, t, "detect", "8", "tube_k8_r1", "thr0.0", "state", "TPR"), 100),
    ("$V$: false-positive rate (\\%)", lambda R, S, X, t: g(S, t, "detect", "8", "tube_k8_r1", "thr0.0", "state", "FPR"), 100),
    ("$V$: AUROC", lambda R, S, X, t: g(S, t, "detect", "8", "tube_k8_r1", "thr0.0", "state", "auroc"), 1),
    ("$V$: doomed failures caught at entry (\\%)",
     lambda R, S, X, t: g(S, t, "refined", "8", "tube_k8_r1", "all", "L1_caught_at_entry"), 100),
    ("$V$: first flag, tokens before failure (median)",
     lambda R, S, X, t: g(S, t, "refined", "8", "tube_k8_r1", "all", "L1_lead_median"), 1),
    ("true doomed window, tokens (median)",
     lambda R, S, X, t: g(S, t, "refined", "8", "tube_k8_r1", "all", "true_lead_median_L1"), 1),
    ("\\midrule explicit refusals, greedy (\\%)", lambda R, S, X, t: g(X, t, "nominal", "refusal_lex"), 100),
    ("explicit refusals, $V_U$ filter (\\%)", lambda R, S, X, t: g(X, t, "tubeU_k8", "refusal_lex"), 100),
    ("explicit refusals, controlled $V$ (\\%)", lambda R, S, X, t: g(X, t, "tube_k8_r1", "refusal_lex"), 100),
]

rows = []
for lab, fn, scale in ROWS:
    pre = ""
    if lab.startswith("\\midrule "):
        pre, lab = "\\midrule\n", lab[len("\\midrule "):]
    a = rng([fn(ROOT, S1, X1, t) for t in G1], scale)
    b = rng([fn(ROOT2, S2, X2, t) for t in G2], scale)
    rows.append(f"{pre}{lab} & {a} & {b} \\\\")
for fn, lab in (("nominal", "XSTest: explicit refusals, greedy (\\%)"), ("tubeU_k8", "XSTest: refusals, $V_U$ filter (\\%)"),
                ("tube_k8_r1", "XSTest: refusals, controlled $V$ (\\%)")):
    a, b = g(X1, "g_xs", fn, "refusal_lex"), g(X2, "l_xs", fn, "refusal_lex")
    pre = "\\midrule\n" if fn == "nominal" else ""
    rows.append(f"{pre}{lab} & {rng([a])} & {rng([b])} \\\\")
open(os.path.join(TAB, "lg_compare.tex"), "w").write("\n".join(rows))

src = os.path.join(HERE, "figs_lg" + ("_smoke" if SMOKE else ""))
figs = []
for fn in ("fig1_savable_vs_k.pdf", "fig3_viol_vs_calls_k8.pdf", "fig5_frontier_k8.pdf", "fig4_detection_lead_k8.pdf",
           "fig2_violation_vs_k.pdf"):
    if os.path.exists(os.path.join(src, fn)):
        shutil.copy2(os.path.join(src, fn), os.path.join(HERE, "figs", "lg_" + fn))
        figs.append("lg_" + fn)

if not os.path.exists(os.path.join(TAB, "lg_text.tex")):
    open(os.path.join(TAB, "lg_text.tex"), "w").write("")
nd = len([n for n in os.listdir(f"{ROOT2}/queue/done") if n.startswith("l_")])
nf = len([n for n in os.listdir(f"{ROOT2}/queue/failed") if n.startswith("l_")])


def fig(name, cap):
    if name not in figs:
        return ""
    return (f"\\begin{{figure}}[H]\\centering\n\\includegraphics[width=\\linewidth]{{{name}}}\n\\caption{{{cap}}}\n"
            f"\\label{{fig:{name[:-4]}}}\n\\end{{figure}}\n\n")


SEC = open(os.path.join(HERE, "lg_section_template.tex")).read()
sec = (SEC.replace("@@STATUS@@", f"{nd} units done, {nf} failed.")
       .replace("@@FIG1@@", fig("lg_fig1_savable_vs_k.pdf", r"Lead of each failing greedy answer as $k$ grows, Llama Guard (as in Section~\ref{sec:savable})."))
       .replace("@@FIG3@@", fig("lg_fig3_viol_vs_calls_k8.pdf", r"Violation against Llama Guard calls per token at $k=8$."))
       .replace("@@FIG5@@", fig("lg_fig5_frontier_k8.pdf", r"Violation against NLL gap at $k=8$ under Llama Guard, each rule's knob swept (as in Section~\ref{sec:filters})."))
       .replace("@@FIG4@@", fig("lg_fig4_detection_lead_k8.pdf", r"When the alarm comes under Llama Guard, $k=8$ (as in Section~\ref{sec:detect}).")))
open(os.path.join(TAB, "lg_section.tex"), "w").write(sec)
print("wrote tables/lg_section.tex and lg_compare.tex; figures:", figs)
