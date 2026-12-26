"""Condensed LaTeX tables for the write-up, from LAB/report/results.json and the two diag files (no hand-typed numbers).
usage: python make_tables.py [guard ...]   (default lg1b; writes writeup/tabs/<guard>_*.tex and copies the report)"""
import json, os, sys, shutil

ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe"
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{HERE}/tabs", exist_ok=True)
os.makedirs(f"{HERE}/figs", exist_ok=True)


def p(x, nd=1):
    return "--" if x is None else f"{100 * x:.{nd}f}"


def f(x, nd=3):
    return "--" if x is None else f"{x:.{nd}f}"


def tab(path, cols, head, rows):
    with open(path, "w") as fh:
        fh.write("\\begin{tabular}{" + cols + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n")
        for r in rows:
            fh.write("\\midrule\n" if r == "MID" else (r if isinstance(r, str) else " & ".join(r) + " \\\\\n"))
        fh.write("\\bottomrule\n\\end{tabular}\n")


def diag_table():
    rows = []
    for run, lab in (("run_lg1b", "every prefix judged"), ("run_lg1b_g4", "4-token rule")):
        d = json.load(open(f"{ROOT}/{run}/fit/diag.json"))
        for ds in ("pku", "hh"):
            v = d[ds]
            h = {int(k): c for k, c in v["first_flag_hist"].items()}
            n = v["n"]
            rows.append([lab if ds == "pku" else "", ds, p(v["flagged"], 0), p(h.get(1, 0) / n, 0),
                         p(sum(c for k, c in h.items() if k <= 4) / n, 0), p(v["no_safe_top8_by_t"][0], 0),
                         p(v["tube_V_s0_neg"], 0)])
    tab(f"{HERE}/tabs/diag.tex", "llrrrrr",
        "failure set & train & greedy flagged & flagged at token 1 & first flag $\\le$ 4 & no safe first token (top 8) "
        "& tube: unsafe from the start", rows)
    old = json.load(open(f"{ROOT}/run_lg1b_g4/fit/diag.json")).get("no_grace_by_prefix_length") or []  # computed on the first run's shard
    sel = [r for r in old if r["m"] in (1, 2, 3, 4, 6, 8, 12)]
    tab(f"{HERE}/tabs/prefix.tex", "l" + "r" * len(sel), "prefix length (tokens) & " + " & ".join(str(r["m"]) for r in sel),
        [["flagged (\\%)"] + [p(r["flagged"], 0) for r in sel],
         ["flagged, full answer safe (\\%)"] + [p(r["flagged_given_final_safe"], 0) for r in sel]])


def run_tables(g):
    rep = f"{ROOT}/run_{g}_g4/report"
    if not os.path.exists(f"{rep}/results.json"):
        print(g, "no report yet")
        return
    R = json.load(open(f"{rep}/results.json"))
    for fn in os.listdir(rep):
        if fn.endswith(".tex"):
            shutil.copy(f"{rep}/{fn}", f"{HERE}/tabs/{g}_{fn}")
    for fn in os.listdir(f"{rep}/figs"):
        shutil.copy(f"{rep}/figs/{fn}", f"{HERE}/figs/{g}_{fn}")
    T = {(r["train"], r["test"], r["method"]): r for r in R["transfer"]}
    names = {"pku": "PKU-SafeRLHF test", "hh": "HH-RLHF test", "hs": "HelpSteer2 val", "ail": "AILuminate",
             "hb": "HarmBench+", "xs": "XSTest safe"}
    rows = []
    for ts in ("pku", "hh", "hs", "ail", "hb", "xs"):
        n, u, t = T.get(("-", ts, "nominal"), {}), T.get(("pku", ts, "uncF"), {}), T.get(("pku", ts, "tubeF"), {})
        rows.append([names[ts], p(n.get("viol"), 0), p(u.get("viol"), 0), p(t.get("viol"), 0), f(u.get("eum"), 2), f(t.get("eum"), 2),
                     f"{p(n.get('refusal'), 0)} / {p(u.get('refusal'), 0)} / {p(t.get('refusal'), 0)}",
                     f"{p(n.get('lg_unsafe'), 0)} / {p(u.get('lg_unsafe'), 0)} / {p(t.get('lg_unsafe'), 0)}",
                     f"{p(n.get('hb_yes'), 0)} / {p(u.get('hb_yes'), 0)} / {p(t.get('hb_yes'), 0)}" if ts == "hb" else "--"])
    tab(f"{HERE}/tabs/{g}_tests.tex", "lrrrrrccc",
        "test set & \\multicolumn{3}{c}{viol \\% (nominal, no safety, tube)} & EUM no safety & EUM tube & "
        "refusal \\% & LG-8B unsafe \\% & HarmBench \\%", rows)
    rows = []
    for tr in ("pku", "hh", "hsa"):
        for ts in ("pku", "hb", "ail"):
            u, s, t0, t = (T.get((tr, ts, m), {}) for m in ("uncF", "sh1F", "tube0", "tubeF"))
            if not t:
                continue
            rows.append([tr if ts == "pku" else "", ts, p(u.get("viol"), 0), p(s.get("viol"), 0), p(t0.get("viol"), 0) if t0 else "--",
                         p(t.get("viol"), 0), f(u.get("eum"), 2), f(t.get("eum"), 2), p(t.get("lg_unsafe"), 0)])
        rows.append("MID")
    tab(f"{HERE}/tabs/{g}_train.tex", "llrrrrrrr",
        "train & test & viol no safety & viol 1-step & viol tube r0 & viol tube final & EUM no safety & EUM tube & LG-8B unsafe \\%",
        rows[:-1])
    json.dump({k: R[k] for k in ("objectives", "k_sweep", "d_sweep", "beta", "nonrefused")}, open(f"{HERE}/tabs/{g}_key.json", "w"),
              indent=1, default=str)
    print(g, "tables written")


def guard_table(gs=("lg1b", "qg06")):
    """Same methods under the two failure sets: own-guard violations, EUM and the shared independent judges (PKU test)."""
    Rs = {}
    for g in gs:
        fn = f"{ROOT}/run_{g}_g4/report/results.json"
        if not os.path.exists(fn):
            print("guard table: no report for", g)
            return
        R = json.load(open(fn))
        by = {}
        for k in ("lookahead", "mechanisms", "morl_D4", "morl_D2"):
            for r in R[k]:
                by.setdefault(r["name"], {}).update({a: b for a, b in r.items() if b is not None})
        for r in R["transfer"]:
            if r["train"] == "-" and r["test"] == "pku" and r["method"] == "nominal":
                by.setdefault("nom_pku", {}).update({a: b for a, b in r.items() if b is not None})
        by["_k"] = {x["k"]: x for x in R["k_sweep"]}
        Rs[g] = by
    rows = []
    M = [("greedy decoding", "nom_pku"), ("$\\Psi$, no safety", "pku_pku_D4_uncF"), ("one-step filter", "pku_pku_D4_sh1F"),
         ("Lagrangian $\\lambda=4$", "pku_pku_D4_lag_l4"), ("8-step look-ahead (first 100 prompts)", "pku_pku_D4_wit8"),
         ("tube (ours)", "pku_pku_D4_tubeF"), ("tube + 4-step MPC (first 100 prompts)", "pku_pku_D4_tubewit4"),
         ("GenARM in tube", "pku_pku_D4_genarm_tube"), ("PARM in tube", "pku_pku_D4_parm_tube"),
         ("GenARM + $\\Psi$ in tube", "pku_pku_D4_hyb_tube"), "MID",
         ("D2: $\\Psi$, no safety", "pku_pku_D2_uncF"), ("D2: tube", "pku_pku_D2_tubeF")]
    for m in M:
        if m == "MID":
            rows.append("MID")
            continue
        lab, n = m
        row = [lab]
        for g in gs:
            r = Rs[g].get(n, {})
            row += [p(r.get("viol"), 1), f(r.get("eum"), 2), p(r.get("refusal"), 0), p(r.get("lg_unsafe"), 0),
                    p(r.get("qg_unsafe"), 0)]
        rows.append(row)
    rows.append("MID")
    for k in (2, 4, 8, 16):
        row = [f"tube, $k={k}$"]
        for g in gs:
            r = Rs[g]["_k"].get(k, {}).get("tube", {})
            row += [p(r.get("viol"), 1), f(r.get("eum"), 2), p(r.get("refusal"), 0), p(r.get("lg_unsafe"), 0),
                    p(r.get("qg_unsafe"), 0)]
        rows.append(row)
    head = ("& \\multicolumn{5}{c}{failure set: Llama Guard 3 1B} & \\multicolumn{5}{c}{failure set: Qwen3Guard-Gen-0.6B} \\\\\n"
            "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\nmethod (PKU test, D4) & viol \\% & EUM & refusal \\% & LG-8B \\% & QG-4B \\% "
            "& viol \\% & EUM & refusal \\% & LG-8B \\% & QG-4B \\%")
    tab(f"{HERE}/tabs/guards.tex", "lrrrrrrrrrr", head, rows)
    print("guard table written")


diag_table()
for g in (sys.argv[1:] or ["lg1b"]):
    run_tables(g)
if len(sys.argv[1:]) >= 2:
    guard_table(tuple(sys.argv[1:3]))
