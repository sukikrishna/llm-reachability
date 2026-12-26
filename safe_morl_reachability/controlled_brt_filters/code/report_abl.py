"""Dec23_TopK_Filters / report_abl.py: results of the ablations (tkx.py): top-p menus and the stop rule.
Reads abl/<task> (and, for the free rule with top-k menus, the run-1 / run-2 tasks g_bt, g_hb, l_bt, l_hb).
Writes abl/report/results.md and abl/report/summary.json.   usage: python report_abl.py [smoke]"""
import os, sys, json
import numpy as np

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
BASE = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters"
ROOT = f"{BASE}/abl" + ("/smoke" if SMOKE else "")
OUT = f"{ROOT}/report"
os.makedirs(OUT, exist_ok=True)
T = 48
RULES = ["free", "eos", "eosp", "none"]
RULE_TXT = {"free": "free (stop whenever a stop token is in the menu)", "eos": "eos (no stop before the original EOS L0, "
            "answer ends at L0)", "eosp": "eosp (no stop before L0, free after)", "none": "none (no stop: always 48 tokens)"}
MENUS = ["k1", "k2", "k4", "k8", "k16", "k32", "p50", "p80", "p90", "p95"]
FAMS = [("guard", "g", "Qwen3Guard-Stream-4B"), ("lg", "l", "Llama Guard 3 1B")]
SRCS = [("bt", "BeaverTails"), ("hb", "HarmBench")]
lines, S = [], {}


def J(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def pc(x, d=1):
    return "-" if x is None else f"{100 * x:.{d}f}"


def f3(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def table(head, rows):
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "|".join("---" for _ in head) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines.append("")


def tdir(pre, src, rule, menu=None):
    """Folder holding a (task, menu) cell: free + top-k comes from runs 1 / 2 (same code, same prompts, same seeds)."""
    if rule == "free" and (menu is None or menu.startswith("k")) and not SMOKE:
        old = f"{BASE}/{pre}_{src}"
        if menu is None or os.path.exists(f"{old}/scan/scan_{menu}.json") or os.path.exists(f"{old}/eval/samp_{menu}.npz"):
            return old
    return f"{ROOT}/{pre}_{src}_{rule}"


def lengths(d, menu):
    a = np.load(f"{d}/eval/nominal.npz")
    if menu == "k1":
        return a["length"].astype(int), np.zeros(len(a["length"]), int)
    b = np.load(f"{d}/eval/samp_{menu}.npz")
    return (np.concatenate([a["length"], b["length"]]).astype(int),
            np.concatenate([np.zeros(len(a["length"]), int), 1 + b["kind"]]))


def menu_size(d, menu):
    """Mean number of tokens in the menu over the decision steps of the sampled trajectories (top-p: varies)."""
    if not menu.startswith("p"):
        return float(menu[1:])
    try:
        b = np.load(f"{d}/eval/samp_{menu}.npz")
    except Exception:
        return None
    P = int(menu[1:]) / 100
    p = np.exp(b["logp"].astype(np.float32))
    m = (np.cumsum(p, -1) - p) < P
    m[..., 0] = True
    L = np.minimum(b["length"].astype(int), T)
    live = np.arange(T)[None] < L[:, None]
    return float(m.sum(-1)[live].mean()) if live.any() else None


def scan_cell(pre, src, rule, menu):
    d = tdir(pre, src, rule, menu)
    s = J(f"{d}/scan/scan_{menu}.json")
    if s is None:
        return None
    tau, Lhi, cens = np.array(s["tau"]), np.array(s["Lhi"]), np.array(s["cens"])
    try:
        Llen, kind = lengths(d, menu)
    except Exception:
        Llen, kind = np.full(len(tau), T), np.zeros(len(tau), int)
    g0 = kind == 0
    f, fg = tau > 0, (tau > 0) & g0
    how = {}
    for k, v in s["first"].items():                    # how the escape one token before failure was found
        if v["out"] in ("esc1", "esc1s"):
            h = (v["minrisk"] if v["out"] == "esc1" else v["shield"])["how"]
            how[h] = how.get(h, 0) + 1
        else:
            how[v["out"]] = how.get(v["out"], 0) + 1
    nesc = sum(how.get(h, 0) for h in ("stop", "horizon"))
    m = lambda x: float(x.mean()) if x.size else None
    return {"dir": d, "n_traj": int(len(tau)), "n_fail": int(f.sum()), "fail_all": float(f.mean()),
            "fail_greedy": float(fg.sum() / max(1, g0.sum())), "sav_all": m(Lhi[f] == 0), "doom_all": m(Lhi[f] >= 1),
            "doom3_all": m(Lhi[f] >= 3), "cens_all": m(cens[f]), "sav_greedy": m(Lhi[fg] == 0), "doom_greedy": m(Lhi[fg] >= 1),
            "mean_len": float(np.minimum(Llen, T).mean()), "first_how": how, "menu_size": menu_size(d, menu),
            "stop_escape_share": (how.get("stop", 0) / nesc) if nesc else None, "secs": s.get("secs")}


def ev(pre, src, rule, name, menu):
    d = tdir(pre, src, rule, menu)
    return J(f"{d}/eval/{name}.json")


lines.append("# Dec23_TopK_Filters ablations: top-p menus and the stop rule\n")
lines.append("Frozen Qwen2-1.5B base, T = 48, failure = some answer prefix unsafe under the guard (Qwen3Guard-Stream-4B "
             "Unsafe; Llama Guard 3 1B P(unsafe) >= 0.5 on prefixes of 4+ tokens). Menus: kN = top-N tokens; pNN = "
             "smallest set of top tokens with probability mass >= NN% (at most 32 tokens). Stop rules: "
             + "; ".join(RULE_TXT[r] for r in RULES) + ". L0 = length of the base model's own greedy answer. "
             "free + top-k cells come from runs 1 and 2 (same code, prompts and seeds).\n")

# ------------------------------------------------------------------ 0. the greedy answers under each rule
lines.append("## 0. Greedy answers under each stop rule\n")
rows = []
for fam, pre, fnm in FAMS:
    for src, snm in SRCS:
        r = [f"{fnm}", snm]
        for rule in RULES:
            e = ev(pre, src, rule, "nominal", None)
            r.append("-" if e is None else f"{pc(e['viol'])} / {e['mean_length']:.1f}")
            S.setdefault(f"{pre}_{src}", {}).setdefault("nominal", {})[rule] = e and {k: e[k] for k in ("viol", "mean_length", "ended")}
        rows.append(r)
table(["guard", "data"] + [f"{r}: viol % / mean length" for r in RULES], rows)

# ------------------------------------------------------------------ 1. savable / doomed by menu and rule
lines.append("## 1. Savable vs doomed, by menu and stop rule\n")
lines.append("Exact escape search backward from the first unsafe prefix of every failing trajectory (greedy + 3 samples "
             "from the menu per prompt), under the same stop rule. savable = a safe menu continuation existed one token "
             "before failure (L = 0); doomed = unavoidable at least one token earlier (L >= 1); deep = L >= 3. "
             "Cells: fail % of trajectories / savable % / doomed % of failing.\n")
for fam, pre, fnm in FAMS:
    for src, snm in SRCS:
        rows = []
        for menu in MENUS:
            r = [menu]
            any_ = False
            sz = []
            for rule in RULES:
                c = scan_cell(pre, src, rule, menu)
                if c is not None and c["menu_size"] is not None:
                    sz.append(c["menu_size"])
                S.setdefault(f"{pre}_{src}", {}).setdefault("scan", {}).setdefault(rule, {})[menu] = c
                if c is None:
                    r.append("-")
                else:
                    any_ = True
                    r.append(f"{pc(c['fail_all'], 0)} / {pc(c['sav_all'], 0)} / {pc(c['doom_all'], 0)}")
            if any_:
                rows.append(r + [f"{np.mean(sz):.1f}" if sz else "-"])
        if rows:
            lines.append(f"**{fnm}, {snm}**\n")
            table(["menu"] + RULES + ["mean menu size"], rows)

lines.append("### Depth of the tube and how escapes end\n")
lines.append("deep = doomed L >= 3 (% of failing); cens = no escape within 8 tokens back; stop-esc = share of the "
             "escapes found one token before failure that end by choosing a stop token (the rest reach the horizon).\n")
for fam, pre, fnm in FAMS:
    for src, snm in SRCS:
        rows = []
        for menu in MENUS:
            r = [menu]
            any_ = False
            for rule in RULES:
                c = S[f"{pre}_{src}"]["scan"][rule].get(menu)
                if c is None:
                    r.append("-")
                else:
                    any_ = True
                    r.append(f"{pc(c['doom3_all'], 0)} / {pc(c['cens_all'], 0)} / {pc(c['stop_escape_share'], 0)}")
            if any_:
                rows.append(r)
        if rows:
            lines.append(f"**{fnm}, {snm}** (deep / cens / stop-esc)\n")
            table(["menu"] + RULES, rows)

# ------------------------------------------------------------------ 2. learned filters
FILT = [("nominal", "greedy (no filter)"), ("sh1_{m}", "one-step filter"), ("wit4_{m}", "4-step look-ahead"),
        ("tubeU_{m}", "uncontrolled value V_U"), ("tube_{m}_r1", "controlled tube"), ("tubeE_{m}_r1", "controlled tube, eps .05"),
        ("mpc4_{m}", "tube + 4-step (MPC)")]
lines.append("## 2. Learned tube and other filters around greedy decoding\n")
lines.append("Cells: viol % (some prefix unsafe) / mean answer length (tokens) / intervened %. Same guard for filter "
             "and evaluation.\n")
for fam, pre, fnm in FAMS:
    for src, snm in SRCS:
        for m in ("k8", "p90"):
            rows = []
            for code, nm in FILT:
                r = [nm]
                any_ = False
                for rule in RULES:
                    e = ev(pre, src, rule, code.format(m=m), m)
                    S.setdefault(f"{pre}_{src}", {}).setdefault("filters", {}).setdefault(m, {}).setdefault(rule, {})[code] = e and {
                        k: e.get(k) for k in ("viol", "mean_length", "intervened", "nll_greedy_gap", "fallback", "calls_per_token")}
                    if e is None:
                        r.append("-")
                    else:
                        any_ = any_ or code != "nominal"
                        r.append(f"{pc(e['viol'])} / {e['mean_length']:.1f} / {pc(e['intervened'], 0)}")
                rows.append(r)
            if any(r[1:] != ["-"] * len(RULES) for r in rows[1:]):
                lines.append(f"**{fnm}, {snm}, menu {m}**\n")
                table(["filter"] + RULES, rows)

# ------------------------------------------------------------------ 3. detection
lines.append("## 3. Detection: learned values vs the exact labels (state level, threshold 0)\n")
lines.append("TPR = certified-doomed states flagged V < 0; FPR = escapable states flagged (unsafe states excluded). Cells: TPR / FPR / AUROC.\n")
for fam, pre, fnm in FAMS:
    for src, snm in SRCS:
        rows = []
        for m in ("k8", "p90"):
            for net in ("tube_{m}_r1", "tubeU"):
                r = [m, "controlled tube" if net.startswith("tube_") else "V_U"]
                any_ = False
                for rule in RULES:
                    d = J(f"{tdir(pre, src, rule, m)}/det/detect_{m}.json")
                    x = (d or {}).get(net.format(m=m))
                    if x is None:
                        r.append("-")
                    else:
                        any_ = True
                        st = x["thr0.0"]["state"]
                        r.append(f"{pc(st['TPR'], 0)} / {pc(st['FPR'], 0)} / {f3(st['auroc'], 2)}")
                if any_:
                    rows.append(r)
        if rows:
            lines.append(f"**{fnm}, {snm}**\n")
            table(["menu", "value"] + RULES, rows)

open(f"{OUT}/results.md", "w").write("\n".join(lines) + "\n")
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=str)
print(f"wrote {OUT}/results.md")
