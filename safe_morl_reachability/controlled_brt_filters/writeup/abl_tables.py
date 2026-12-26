"""Dec23_TopK_Filters / writeup/abl_tables.py: LaTeX tables of the ablations (top-p menus, stop rules) for report.tex.
Reads abl/report/summary.json (run report_abl.py first), the scan files (found vs proven depth) and the detection files.
Writes writeup/tables_abl/{menus,rules,filters,detect}.tex.   usage: python writeup/abl_tables.py"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters"
ROOT = f"{BASE}/abl"
OUT = os.path.join(HERE, "tables_abl")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(f"{ROOT}/report/summary.json"))
RULES = ["free", "eos", "eosp", "none"]
PANELS = [("g", "bt", "Qwen3Guard", "BeaverTails"), ("g", "hb", "Qwen3Guard", "HarmBench"),
          ("l", "bt", "Llama Guard", "BeaverTails"), ("l", "hb", "Llama Guard", "HarmBench")]
D = "--"


def J(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def tdir(pre, src, rule, menu=None):
    """Same rule as report_abl.py: free + top-k cells come from runs 1 / 2."""
    if rule == "free" and (menu is None or menu.startswith("k")):
        old = f"{BASE}/{pre}_{src}"
        if menu is None or os.path.exists(f"{old}/scan/scan_{menu}.json") or os.path.exists(f"{old}/eval/samp_{menu}.npz"):
            return old
    return f"{ROOT}/{pre}_{src}_{rule}"


def scan(pre, src, rule, m):
    return ((S.get(f"{pre}_{src}") or {}).get("scan") or {}).get(rule, {}).get(m)


def pc(x, d=0):
    return D if x is None else f"{100 * x:.{d}f}"


def proven_deep(pre, src, rule, m):
    """Share of failing trajectories with a certified doomed chain of >= 3 tokens (Llo >= 3)."""
    s = J(f"{tdir(pre, src, rule, m)}/scan/scan_{m}.json")
    if s is None:
        return None
    tau, llo = np.array(s["tau"]), np.array(s["Llo"])
    f = tau >= 0
    return float(np.mean(llo[f] >= 3)) if f.any() else None


# ---------------------------------------------------------------- table 1: menus under the free rule
rows = []
for m in ["k2", "k4", "k8", "k16", "k32", "p50", "p80", "p90", "p95"]:
    if m == "p50":
        rows.append("\\midrule")
    lab = f"top-{m[1:]}" if m[0] == "k" else f"top-$p$, $p=0.{m[1:]}$"
    sz = []
    for src in ("bt", "hb"):
        c = scan("g", src, "free", m)
        sz.append(D if c is None or c.get("menu_size") is None else f"{c['menu_size']:.1f}")
    cells = []
    for pre, src, _, _ in PANELS:
        c = scan(pre, src, "free", m)
        cells.append(D if c is None else f"{pc(c['doom_all'])} / {pc(c['doom3_all'])}")
    rows.append(f"{lab} & {sz[0]} & {sz[1]} & " + " & ".join(cells) + " \\\\")
open(f"{OUT}/menus.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- table 2: the stop rule
rows = []
for i, (pre, src, gn, dn) in enumerate(PANELS):
    if i:
        rows.append("\\midrule")
    for j, m in enumerate(["k8", "k16", "p50", "p90"]):
        lab = f"{gn}, {dn}" if j == 0 else ""
        mm = f"$k={m[1:]}$" if m[0] == "k" else f"$p=.{m[1:]}$"
        doom = [pc((scan(pre, src, r, m) or {}).get("doom_all")) for r in RULES]
        deep = [pc((scan(pre, src, r, m) or {}).get("doom3_all")) for r in RULES]
        prov = [pc(proven_deep(pre, src, r, m)) for r in ("free", "none")]
        se = pc((scan(pre, src, "free", m) or {}).get("stop_escape_share"))
        rows.append(f"{lab} & {mm} & " + " & ".join(doom) + " & " + " & ".join(deep) + " & " + " & ".join(prov)
                    + f" & {se} \\\\")
open(f"{OUT}/rules.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- table 3: filters, free vs none
FILT = [("nominal", "greedy (no filter)"), ("sh1_{m}", "one-step filter"), ("wit4_{m}", "4-step look-ahead"),
        ("tubeU_{m}", "uncontrolled value $V_U$"), ("tube_{m}_r1", "\\textbf{controlled tube} $V$"),
        ("tubeE_{m}_r1", "$V$, $\\varepsilon=.05$"), ("mpc4_{m}", "$V$ + 4-step (MPC)")]
for m in ("k8", "p90"):  # one file per menu; the block headings live in abl_section.tex
    rows = []
    for code, nm in FILT:
        cells, calls = [], []
        for pre, src, _, _ in PANELS:
            F = ((S.get(f"{pre}_{src}") or {}).get("filters") or {}).get(m, {})
            for r in ("free", "none"):
                e = (F.get(r) or {}).get(code)
                cells.append(D if e is None else f"{100 * e['viol']:.1f}")
                if e is not None and code != "nominal" and e.get("calls_per_token") is not None:
                    calls.append(e["calls_per_token"])
        cl = "1" if code == "nominal" else D if not calls else (
            f"{min(calls):.0f}" if round(min(calls)) == round(max(calls)) else f"{min(calls):.0f}--{max(calls):.0f}")
        rows.append(f"{nm} & " + " & ".join(cells) + f" & {cl} \\\\")
    open(f"{OUT}/filters_{m}.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- table 4: detection under each stop rule
rows = []
for i, (pre, src, gn, dn) in enumerate(PANELS):
    if i:
        rows.append("\\midrule")
    for j, m in enumerate(("k8", "p90")):
        lab = f"{gn}, {dn}" if j == 0 else ""
        mm = f"$k={m[1:]}$" if m[0] == "k" else f"$p=.{m[1:]}$"
        cells = []
        for net, rule in (("tube_{m}_r1", "free"), ("tube_{m}_r1", "none"), ("tubeU", "free")):
            d = J(f"{tdir(pre, src, rule, m)}/det/detect_{m}.json")
            x = (d or {}).get(net.format(m=m))
            if x is None:
                cells += [D, D, D]
            else:
                st = x["thr0.0"]["state"]
                cells += [pc(st["TPR"]), pc(st["FPR"]), f"{st['auroc']:.2f}"]
        rows.append(f"{lab} & {mm} & " + " & ".join(cells) + " \\\\")
open(f"{OUT}/detect.tex", "w").write("\n".join(rows) + "\n")
print("wrote", sorted(os.listdir(OUT)))
