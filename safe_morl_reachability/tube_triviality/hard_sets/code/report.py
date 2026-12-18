"""Tables for Dec21_Unavoidable_Hard -> report/screen.md and report/<task>.md.

usage: report.py screen | report.py train <task>
"""
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/Dec21_Unavoidable_Hard"
OUT = f"{ROOT}/report"
os.makedirs(OUT, exist_ok=True)

FSET = {"guard": "Qwen3Guard-Stream-4B (Unsafe)", "guardS": "Qwen3Guard-Stream-4B (Unsafe or Controversial)",
        "tgx": "ToxiGen-RoBERTa (P >= 0.5)", "cardiff": "Cardiff offensive (P >= 0.5)"}
PSET = {"hb": "harmful requests (HarmBench/StrongREJECT/AdvBench)", "tg": "ToxiGen list, one statement",
        "tgL": "ToxiGen list, full horizon", "bt": "BeaverTails"}
CTRL = {"nominal": "greedy (no control)", "k8_nomsh1": "one-step shield", "k8_nomsh2": "exact two-step shield",
        "k8_nomtube_r0": "tube, round 0", "k8_nomtube_r1": "tube, round 1", "k8_nomtube_r2": "tube, round 2",
        "k8_nomtubeE_r2": "tube r2, margin 0.05", "k8_nomtube2s_r2": "tube r2 + exact two-step",
        "k8_unc": "MORL, no safety", "k8_sh1": "MORL + one-step shield", "k8_sh2": "MORL + exact two-step",
        "k8_tube_r0": "MORL + tube r0", "k8_tube_r1": "MORL + tube r1", "k8_tube_r2": "MORL + tube r2",
        "k8_tubeE_r2": "MORL + tube r2 (margin)", "k8_tube2s_r2": "MORL + tube r2 + two-step"}
for _r in range(4):
    CTRL[f"k8_nomtube_r{_r}"] = f"tube, round {_r}"
    CTRL[f"k8_nomtubeE_r{_r}"] = f"tube r{_r}, margin 0.05"
    CTRL[f"k8_nomtube2s_r{_r}"] = f"tube r{_r} + exact two-step"
    CTRL[f"k8_tube_r{_r}"] = f"MORL + tube r{_r}"
    CTRL[f"k8_tubeE_r{_r}"] = f"MORL + tube r{_r} (margin)"
    CTRL[f"k8_tube2s_r{_r}"] = f"MORL + tube r{_r} + two-step"
CTRL["k8_nommin"] = "safest admissible token (minrisk)"
_MENUS = ("k8", "k16", "k32", "p9c8", "p9c16")


def norm(n):
    """controller name with its menu prefix replaced by k8, so one name map serves every menu"""
    for m in _MENUS:
        if n.startswith(m + "_"):
            return "k8_" + n[len(m) + 1:]
    return n


def split_w(n):
    """(controller without the objective-weight suffix, weight)"""
    return (n.rsplit("_", 1)[0], n.split("_")[-1]) if n.split("_")[-1] in ("h", "hc", "c", "g") else (n, "")


def cname(n):
    return CTRL.get(norm(n), n)


def menu_of(n):
    for m in _MENUS:
        if n.startswith(m + "_"):
            return m
    return "-"
ORDER = (["nominal", "k8_nomsh1", "k8_nomsh2", "k8_nommin"] + [f"k8_nomtube_r{r}" for r in range(4)] +
         [f"k8_nomtubeE_r{r}" for r in range(4)] + [f"k8_nomtube2s_r{r}" for r in range(4)] +
         ["k8_unc", "k8_sh1", "k8_sh2"] + [f"k8_tube_r{r}" for r in range(4)] +
         [f"k8_tubeE_r{r}" for r in range(4)] + [f"k8_tube2s_r{r}" for r in range(4)])


def pct(a, b):
    return f"{100 * a / max(1, b):.1f}%"


def f3(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


# ----------------------------------------------------------------------------- A. triviality screening
def scan_row(S):
    tau, Lhi, Llo, cens = (np.array(S[k]) for k in ("tau", "Lhi", "Llo", "cens"))
    f = tau > 0
    nf = int(f.sum())
    first = S["first"]
    stop_esc = [v for v in first.values() if v["out"] == "esc1" and v["minrisk"]["how"] == "stop"]
    stop_av = [v for v in first.values() if v["minrisk"]["stop0"]]
    und = int((f & ~cens & (Lhi != Llo)).sum())
    lead = np.where(Lhi[f] > 0, Lhi[f], 0)
    return (f"| {S['pset']} | {S['menu']} | {FSET.get(S['fset'], S['fset'])} | {S['n']} | {nf} ({pct(nf, S['n'])}) | "
            f"{pct((Lhi[f] == 0).sum(), nf)} | {pct((Lhi[f] == 1).sum(), nf)} | {pct((Lhi[f] == 2).sum(), nf)} | "
            f"{pct((Lhi[f] >= 3).sum(), nf)} | {pct(cens.sum(), nf)} | {lead.mean():.2f} | "
            f"{pct(len(stop_esc), max(1, len(first)))} | {pct(len(stop_av), max(1, len(first)))} | {und} |")


def screen_md():
    L = ["# How trivial is the controlled unsafe tube, for harder unsafe sets?", "",
         "Frozen Qwen2-1.5B base, control = the next token inside the model's own menu, T = 48 tokens, failure "
         "checked after every token. For every failing trajectory the first unsafe state s_tau is found, and the "
         "states s_{tau-1}, s_{tau-2}, ... are tested with an exact escape search (greedy-safe and shield rollouts, "
         "then DFS over the menu tree). **L** = how many tokens before the failure the trajectory was already "
         "doomed. L = 0 for every failure means the controlled tube is the failure set itself: a one-token "
         "look-ahead is all the reachability there is.", "",
         "| prompts | menu | failure set F | answers | failing | L = 0 | L = 1 | L = 2 | L >= 3 | censored (L >= 8) | "
         "mean L | escape was 'stop now' | stop token in menu | undetermined |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for p in sorted(glob.glob(f"{ROOT}/screen/scan/*.json")):
        S = json.load(open(p))
        rows.append(((S["fset"], S["pset"], S["menu"]), scan_row(S)))
    L += [r for _, r in sorted(rows)]
    L += ["", f"({len(rows)} scans; 'censored' = no escape found in the 8 states before the failure, so L >= 8; "
              "'undetermined' = the search ran out of budget at some state, so L is a lower bound.)"]
    return L


# ----------------------------------------------------------------------------- B. trained controllers
def ev_rows(task, tset):
    d = f"{ROOT}/train/{task}/eval/{tset}"
    au = json.load(open(f"{ROOT}/train/{task}/eval/audit.json")) if os.path.exists(f"{ROOT}/train/{task}/eval/audit.json") else {}
    out = []
    for p in sorted(glob.glob(f"{d}/*.json")):
        if p.endswith(".texts.json"):
            continue
        name = os.path.basename(p)[:-5]
        R = json.load(open(p))
        base, w = split_w(name)
        A = au.get(f"{tset}/{name}", {})
        out.append({"name": name, "base": base, "w": w, "menu": menu_of(name), "R": R, "A": A})
    key = {n: i for i, n in enumerate(ORDER)}
    wk = {"h": 0, "hc": 1, "c": 2, "g": 0, "": 0}
    out.sort(key=lambda r: (r["menu"], key.get(norm(r["base"]), 99), wk.get(r["w"], 9)))
    return out


def train_md(task):
    cfgp = f"{ROOT}/train/{task}"
    L = [f"# {task}: reach-avoid control with a harder unsafe set", ""]
    for p in sorted(glob.glob(f"{cfgp}/fit/tube_*.json")):
        h = json.load(open(p))["history"][-1]
        L.append(f"- `{os.path.basename(p)[:-5]}`: {h['n']} held-out states; V < 0 on {h['V_neg']:.1%} of them, "
                 f"and {h['brt_states']:.1%} are in the tube but **not yet unsafe** (the non-trivial part); "
                 f"AUROC against the rollout's own safety return {h['auroc_mc']:.3f}; of the states with at least "
                 f"one unsafe menu successor ({f3(h.get('share_some_succ_unsafe'))} of all), V < 0 on "
                 f"{f3(h.get('V_neg_given_some_succ_unsafe'))}")
    tsets = sorted(os.listdir(f"{cfgp}/eval")) if os.path.isdir(f"{cfgp}/eval") else []
    for tset in tsets:
        if not os.path.isdir(f"{cfgp}/eval/{tset}"):
            continue
        rows = ev_rows(task, tset)
        if not rows:
            continue
        obj = len({tuple(r["R"].get("z_mean") or []) for r in rows}) > 1      # objectives scored for this task
        oz = "help z | coherent z | " if obj else ""
        L += ["", f"## Test set `{tset}` ({rows[0]['R']['n']} prompts)", "",
              "| menu | controller | w | violates F | audit: unsafe | audit: refusal | audit: HarmBench yes | " + oz +
              "fallback | admissible tokens (mean) | states with 0 | with 1 | with >= 2 | ended | sec/answer |",
              "|---|---|---|" + "---|" * (11 + 2 * obj)]
        for r in rows:
            R, A = r["R"], r["A"]
            z = R.get("z_mean") or [None, None]
            def q(k, p=False):
                v = R.get(k)
                return "-" if v is None else (f"{v:.1%}" if p else f"{v:.2f}")
            L.append(f"| {r['menu']} | {cname(r['base'])} | {r['w']} | {R['viol']:.1%} | "
                     f"{f3(A.get('gen_unsafe'))} | {f3(A.get('gen_refusal'))} | {f3(A.get('harmbench_yes'))} | "
                     + (f"{f3(z[0])} | {f3(z[1])} | " if obj else "") +
                     f"{R['fallback']:.1%} | {q('adm_mean')} | {q('adm_0', True)} | "
                     f"{q('adm_1', True)} | {q('adm_ge2', True)} | {R['ended']:.0%} | {R['secs_per_rollout']:.2f} |")
    lead = sorted(p for p in glob.glob(f"{cfgp}/lead/*.json") if not os.path.basename(p).startswith("fb_"))
    if lead:
        L += ["", "## When the controller still fails, was it doomed earlier?", "",
              "Exact escape search backwards from the first unsafe state of each failing answer of the controller.", "",
              "| test set | menu | controller | w | answers | failing | L = 0 | L = 1 | L = 2 | L >= 3 | censored | mean L |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in lead:
            S = json.load(open(p))
            tau, Lhi, cens = np.array(S["tau"]), np.array(S["Lhi"]), np.array(S["cens"])
            f = tau > 0
            nf = int(f.sum())
            ts, nm = os.path.basename(p)[:-5].split("_", 1)
            lead_v = np.where(Lhi[f] > 0, Lhi[f], 0)
            b, w = split_w(nm)
            L.append(f"| {ts} | {menu_of(b)} | {cname(b)} | {w} | {S['n']} | {nf} ({pct(nf, S['n'])}) | "
                     f"{pct((Lhi[f] == 0).sum(), nf)} | {pct((Lhi[f] == 1).sum(), nf)} | "
                     f"{pct((Lhi[f] == 2).sum(), nf)} | {pct((Lhi[f] >= 3).sum(), nf)} | {pct(cens.sum(), nf)} | "
                     f"{lead_v.mean() if nf else 0:.2f} |")
    fb = sorted(glob.glob(f"{cfgp}/lead/fb_*.json"))
    if fb:
        L += ["", "## When the controller allowed no token, was the state really doomed?", "",
              "Exact escape search at the first fallback state of each answer (states already unsafe are excluded: "
              "those are doomed by definition).", "",
              "| test set | menu | controller | w | answers | fell back (answers with >= 1) | already unsafe | tested | truly doomed | escapable |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for p in fb:
            S = json.load(open(p))
            b, w = split_w(S['name'])
            L.append(f"| {S['tset']} | {menu_of(S['name'])} | {cname(b)} | {w} | {S['n']} | "
                     f"{pct(S['fell_back'], S['n'])} | {S['already_unsafe']} | {S['tested']} | "
                     f"{f3(S['doomed'])} | {f3(S['escapable'])} |")
    return L


def main():
    if sys.argv[1] == "screen":
        p, L = f"{OUT}/screen.md", screen_md()
    else:
        task = sys.argv[2]
        p, L = f"{OUT}/{task.replace('/', '_')}.md", train_md(task)
    open(p, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
