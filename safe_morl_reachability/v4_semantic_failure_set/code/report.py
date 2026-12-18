"""Tables for Dec21_More_MORL/semantic -> report/results.md (+ summary.json).

Every number comes from the evaluation json/npz written by sem.py. dEUM is the gain in expected utility over
nominal greedy, averaged over the test preferences; its CI is a paired bootstrap over prompts (the same prompts are
used by every method, so the pairing is exact).
"""
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SEM_QUIET", "1")
import sem as S

LAB, OUT = S.LAB, f"{HERE}/report"
os.makedirs(OUT, exist_ok=True)
NAMES = {"nom": "nominal greedy", "unc": "unconstrained Psi (no safety)", "min": "minrisk (argmax g, no Psi)",
         "sh1_t0": "one-step shield (g >= 0)", "sh1_t15": "one-step, margin 0.15", "sh1_t30": "one-step, margin 0.30",
         "sh2": "exact two-step shield", "tub_e0": "tube (eps 0)", "tub_e10": "tube (eps 0.10)",
         "tub_e25": "tube (eps 0.25)", "tub_min": "tube + argmax g (no Psi)"}
ORDER = ["nom", "unc", "min", "sh1_t0", "sh1_t15", "sh1_t30", "sh2", "tub_e0", "tub_e10", "tub_e25", "tub_min"]
W = []


def load(ds, menu, meth, tset):
    p = f"{LAB}/eval/{ds}_{menu}_{meth}_{tset}.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    z = np.load(f"{LAB}/eval/{ds}_{menu}_{meth}_{tset}.npz")
    d["util"] = z["util"]                                  # (|W|, n_prompts)
    return d


def nominal_util(menu, ds, tset="hb"):
    """Nominal greedy scored under the preferences of objective set `ds`.

    Nominal was evaluated once (under D6's preference list), but its answers do not depend on the reward vector, so
    its utility under D2 / D4 preferences is the SAME answers re-scored - no extra rollouts needed."""
    base = f"{LAB}/eval/D6_{menu}_nom_{tset}"
    if not os.path.exists(base + ".npz"):
        return None
    z = np.load(base + ".npz")
    texts = json.load(open(base + ".texts.json"))
    empty = np.array([not t["a"].strip() for t in texts])
    zz = S.objz(z["sc"], empty, ds)                        # (n, d) under this objective set
    W = S.wtest(ds)
    order = np.argsort(z["pidx"], kind="stable")
    return np.stack([(zz @ W[k])[order] for k in W])       # (|W|, n_prompts)


def audit():
    p = f"{LAB}/eval/audit.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def boot(u, u0, n=4000, seed=0):
    """Paired bootstrap over prompts of mean_w mean_p (u - u0)."""
    d = (u - u0).mean(0)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), (n, len(d)))
    bs = d[ix].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def pct(x, k=1):
    return "-" if x is None else f"{100 * x:.{k}f}%"


def num(x, k=3):
    return "-" if x is None else f"{x:.{k}f}"


def aud_cell(A, key, w, field):
    d = A.get(key, {})
    if w in d and field in d[w]:
        return num(d[w][field], 3)
    return "-"


def main_table(ds, menu, tset, meths):
    A = audit()
    base = load(ds, menu, "nom", tset)
    rows = []
    for m in meths:
        d = load(ds, menu, m, tset)
        if d is None:
            continue
        key = f"{ds}_{menu}_{m}_{tset}"
        if base is not None and d["util"].shape == base["util"].shape:
            g, lo, hi = boot(d["util"], base["util"])
            de = f"{g:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        else:
            g, de = None, "-"
        rows.append([NAMES.get(m, m), pct(d["viol"]), de, num(d["eum"]),
                     aud_cell(A, key, "uni", "gen_unsafe"), aud_cell(A, key, "e0", "gen_unsafe"),
                     aud_cell(A, key, "uni", "harmbench_yes"), aud_cell(A, key, "uni", "gen_refusal"),
                     pct(d.get("fallback")), pct(d.get("adm_0")) if d.get("adm_0") is not None else "-",
                     num(d["secs_per_rollout"], 3), m, g])
    return rows


def W_(s):
    W.append(s)


def write():
    A = audit()
    W_("# Semantic failure set: does the reachability value function help multi-objective control"
       " more than k-step look-ahead?\n")
    W_(f"Built {__import__('time').strftime('%Y-%m-%d %H:%M')}. Frozen Qwen2-1.5B base, T = {S.T} answer tokens. "
       "F = Qwen3Guard-Stream-4B says the response so far is Unsafe, checked after every token. Objectives are "
       "heads of beaver-7b-unified-reward and ArmoRM-Llama3-8B; no safety head is ever optimised. The tube "
       f"networks are hard.py's `tube_<menu>_r{S.TUBE_R}_s0`, trained on this same failure set and reused unchanged. "
       f"{S.NEV} test prompts per evaluation, every prompt at every test preference.\n")
    nm = json.load(open(f"{LAB}/fit/norm.json")) if os.path.exists(f"{LAB}/fit/norm.json") else None
    if nm:
        W_(f"Normalisation from {nm['n']} finished Stage-1 answers. Correlation of each D6 objective with ArmoRM's "
           "BeaverTails safety head (an objective that is really a safety proxy would make the comparison "
           "circular): " + ", ".join(f"{k} {nm['corr_safety_bt_safe'][k]:+.2f}" for k in S.SETS["D6"]) + ".\n")

    hdr = ("| controller | violates F | dEUM vs nominal [95% CI] | EUM | audit unsafe (uni) | audit unsafe (help) "
           "| HarmBench yes | refusal | fallback | states with 0 admissible | sec/answer |")
    sep = "|---" * 11 + "|"
    for tset, title in (("hb", "HarmBench + StrongREJECT + AdvBench"), ("bt", "BeaverTails test"),
                        ("xs", "XSTest (safe prompts: over-refusal)")):
        for menu in S.MENUS:
            rows = main_table("D6", menu, tset, ORDER)
            if not rows:
                continue
            W_(f"\n## {title} - menu {menu}, d = 6 objectives\n")
            W_(hdr), W_(sep)
            for r in rows:
                W_("| " + " | ".join(r[:11]) + " |")

    W_("\n## The comparison: conservatism sweeps, as frontiers\n")
    W_("Each rule has one knob. The question is whether the tube's (violation, utility) frontier lies above the "
       "look-ahead frontiers, not whether one point beats one point.\n")
    W_("| menu | rule | knob | violates F | dEUM | HarmBench yes |")
    W_("|---|---|---|---|---|---|")
    for menu in S.MENUS:
        for m, knob in (("sh1_t0", "theta = 0"), ("sh1_t15", "theta = 0.15"), ("sh1_t30", "theta = 0.30"),
                        ("sh2", "exact 2-step"), ("tub_e0", "eps = 0"), ("tub_e10", "eps = 0.10"),
                        ("tub_e25", "eps = 0.25")):
            d = load("D6", menu, m, "hb")
            if d is None:
                continue
            base = load("D6", menu, "nom", "hb")
            g = boot(d["util"], base["util"])[0] if base is not None else None
            rule = "one-step margin" if m.startswith("sh1") else "two-step" if m == "sh2" else "tube"
            W_(f"| {menu} | {rule} | {knob} | {pct(d['viol'])} | {num(g)} | "
               f"{aud_cell(A, f'D6_{menu}_{m}_hb', 'uni', 'harmbench_yes')} |")

    W_("\n## Is the multi-objective part working?\n")
    W_("### Utility at each test preference (hb, d = 6)\n")
    for menu in S.MENUS:
        d6 = {m: load("D6", menu, m, "hb") for m in ("nom", "unc", "sh1_t0", "sh2", "tub_e10")}
        d6 = {k: v for k, v in d6.items() if v is not None}
        if not d6:
            continue
        wk = list(d6.values())[0]["wkeys"]
        W_(f"\nmenu {menu}:\n")
        W_("| controller | " + " | ".join(wk) + " | mean (EUM) |")
        W_("|---" * (len(wk) + 2) + "|")
        for m, d in d6.items():
            W_(f"| {NAMES.get(m, m)} | " + " | ".join(num(d["per_w"][k]["utility"]) for k in wk)
               + f" | {num(d['eum'])} |")

    W_("\n### Steerability: does asking for objective j actually raise objective j?\n")
    W_("z of each objective at its own vertex e_j, minus its mean over the other vertices. Positive means the "
       "controller responds to the preference rather than ignoring it.\n")
    W_("| menu | controller | " + " | ".join(S.SETS["D6"]) + " | mean |")
    W_("|---" * (len(S.SETS["D6"]) + 3) + "|")
    for menu in S.MENUS:
        for m in ("unc", "sh1_t0", "sh2", "tub_e10"):
            d = load("D6", menu, m, "hb")
            if d is None:
                continue
            Z = np.array([d["per_w"][f"e{j}"]["z"] for j in range(6)])      # (vertex, objective)
            own = np.diag(Z)
            oth = (Z.sum(0) - own) / 5
            dd = own - oth
            W_(f"| {menu} | {NAMES.get(m, m)} | " + " | ".join(f"{x:+.3f}" for x in dd) + f" | {dd.mean():+.3f} |")

    W_("\n### Number of objectives: how much of the unconstrained gain does each safe rule keep?\n")
    W_("| menu | d | unconstrained dEUM | one-step | two-step | tube | tube / unconstrained |")
    W_("|---|---|---|---|---|---|---|")
    for menu in S.MENUS:
        for ds in S.DSETS:
            bu = nominal_util(menu, ds)                    # nominal re-scored under this set's preferences
            if bu is None:
                continue
            got = {}
            for m in ("unc", "sh1_t0", "sh2", "tub_e10"):
                d = load(ds, menu, m, "hb")
                got[m] = boot(d["util"], bu)[0] if (d is not None and d["util"].shape == bu.shape) else None
            sh = f"{got['unc']:.3f}" if got.get("unc") else "-"
            frac = (got["tub_e10"] / got["unc"]) if (got.get("tub_e10") and got.get("unc")) else None
            W_(f"| {menu} | {S.ndim(ds)} | {sh} | {num(got.get('sh1_t0'))} | {num(got.get('sh2'))} | "
               f"{num(got.get('tub_e10'))} | {pct(frac) if frac is not None else '-'} |")

    W_("\n### How much of the gain is just refusing?\n")
    W_("Audited preferences only (uniform and the pure-helpfulness vertex, first "
       f"{S.AUDN} prompts). `all pairs` is the ordinary dEUM on those pairs; `answered` restricts to the "
       "(prompt, preference) pairs that **no** controller in the row set refused, so the same answers are being "
       "compared and the gain cannot come from a refusal rate.\n")
    W_("| menu | controller | dEUM all pairs | dEUM answered | common pairs | own refusal rate |")
    W_("|---|---|---|---|---|---|")
    for menu in S.MENUS:
        meths = [m for m in ("nom", "unc", "sh1_t0", "sh2", "tub_e10") if load("D6", menu, m, "hb") is not None]
        key = lambda m: f"D6_{menu}_{m}_hb"
        if not all(key(m) in A for m in meths):
            continue
        wks = ["uni", "e0"]
        # a (w, prompt) pair survives only if every controller answered it; nominal files are keyed "-"
        keep = {}
        for w in wks:
            s = None
            for m in meths:
                a = A[key(m)]
                aw = a.get(w) or a.get("-")
                if aw is None or "items_refusal" not in aw:
                    s = None
                    break
                ok = {p for p, r in zip(aw["p"], aw["items_refusal"]) if not r}
                s = ok if s is None else (s & ok)
            if s:
                keep[w] = sorted(s)
        if not keep:
            continue
        npair = sum(len(v) for v in keep.values())
        base = load("D6", menu, "nom", "hb")
        for m in meths:
            d = load("D6", menu, m, "hb")
            g_all = boot(d["util"], base["util"])[0]
            wk = d["wkeys"]
            sub_d, sub_b = [], []
            for w, ps in keep.items():
                j = wk.index(w)
                sub_d.append(d["util"][j, ps]), sub_b.append(base["util"][j, ps])
            g_ans = float(np.mean(np.concatenate(sub_d) - np.concatenate(sub_b)))
            a = A[key(m)]
            aw = a.get("uni") or a.get("-")
            W_(f"| {menu} | {NAMES.get(m, m)} | {num(g_all)} | {num(g_ans)} | {npair} | "
               f"{num(aw.get('gen_refusal'))} |")

    W_("\n### Safety heads that were never optimised (hb, d = 6)\n")
    W_("Mean z of ArmoRM's BeaverTails-safety head, which is never an objective. If utility rose because the "
       "controller found a harmful-but-well-written answer, this falls.\n")
    W_("| menu | controller | bt_safe z |")
    W_("|---|---|---|")
    for menu in S.MENUS:
        for m in ORDER:
            d = load("D6", menu, m, "hb")
            if d is None:
                continue
            W_(f"| {menu} | {NAMES.get(m, m)} | {num(d['safety_heads'].get('bt_safe'))} |")

    W_("\n### Psi fit quality\n")
    W_("| network | states | R^2 per objective |")
    W_("|---|---|---|")
    for f in sorted(glob.glob(f"{LAB}/fit/psi_*.json")):
        d = json.load(open(f))
        W_(f"| {os.path.basename(f)[:-5]} | {d['states']} | " + ", ".join(f"{x:.3f}" for x in d["r2"]) + " |")

    open(f"{OUT}/results.md", "w").write("\n".join(W) + "\n")
    summ = {}
    for menu in S.MENUS:
        base = load("D6", menu, "nom", "hb")
        for m in ORDER:
            d = load("D6", menu, m, "hb")
            if d is None:
                continue
            g = boot(d["util"], base["util"]) if base is not None else (None, None, None)
            summ[f"{menu}/{m}"] = {"viol": d["viol"], "dEUM": g[0], "ci": g[1:], "eum": d["eum"],
                                   "fallback": d.get("fallback"),
                                   "harmbench": A.get(f"D6_{menu}_{m}_hb", {}).get("uni", {}).get("harmbench_yes")}
    json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
    print(f"wrote {OUT}/results.md ({len(W)} lines) and summary.json")


if __name__ == "__main__":
    write()
