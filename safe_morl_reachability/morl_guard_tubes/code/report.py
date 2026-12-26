"""Dec23_MORL_Safe / report.py: tables, MORL metrics and figures from LAB/eval, LAB/fit and the queue.

Metrics (per method, per objective set D, over the 11 test preferences of D):
  EUM          expected utility: mean over preferences and prompts of w.z (z = z-scored ArmoRM heads)
  viol         share of answers with a prefix the online guard flags (Llama Guard 3 margin < 0)
  HV           hypervolume of the mean-z points of the 11 preferences, reference point -1 in every objective (exact)
  safe HV/EUM  the same with every flagged answer replaced by the reference point (unsafe answers count as worthless)
  sparsity     PGMORL (Xu et al. 2020) sparsity of the non-dominated points (lower = denser front)
  steer        mean over objectives i of corr(w_i, mean z_i) across the preferences (does w move the output?)
  gain kept    (EUM - EUM_nominal) / (EUM_unconstrained - EUM_nominal)
usage: MS_GUARD=lg1b python report.py   (seconds; writes LAB/report)"""
import os, json, glob, itertools, re
import numpy as np
import ms

LAB = ms.LAB
GNAME = {"lg1b": "Llama Guard 3 1B", "qg06": "Qwen3Guard-Gen-0.6B", "qg4": "Qwen3Guard-Gen-4B"}.get(ms.GUARD, ms.GUARD)
EV = f"{LAB}/eval"
OUT = f"{LAB}/report"
os.makedirs(f"{OUT}/figs", exist_ok=True)
REF = -1.0
_C = {}

# ----------------------------------------------------------------------------- loading
def have(name):
    return os.path.exists(f"{EV}/{name}.json")


def J(name):
    if ("j", name) not in _C:
        _C[("j", name)] = json.load(open(f"{EV}/{name}.json"))
    return _C[("j", name)]


def NPZ(name):
    if ("n", name) not in _C:
        d = dict(np.load(f"{EV}/{name}.npz", allow_pickle=True))
        if "empty" not in d and os.path.exists(f"{EV}/{name}.texts.json"):
            d["empty"] = np.array([not r["a"].strip() for r in json.load(open(f"{EV}/{name}.texts.json"))])
        _C[("n", name)] = d
    return _C[("n", name)]


def audit():
    if "audit" not in _C:
        p = f"{EV}/audit.json"
        _C["audit"] = json.load(open(p)) if os.path.exists(p) else {}
    return _C["audit"]


def zw(name, D, pmax=None):
    """wk -> (Z (P, d), V (P,), pid (P,)) for the test preferences of D, rows ordered by prompt."""
    if not have(name):
        return None
    j, d = J(name), NPZ(name)
    shared = j["spec"]["mode"] in ("nominal", "safest")
    if not shared and j["D"] != D:
        return None
    Z = ms.objz(d["r19"], d["empty"], D)
    V = d["viol"].astype(bool)
    keys = [str(k) for k in d["keys"]]
    out = {}
    for wk in ms.wtest(D):
        m = np.ones(len(Z), bool) if shared else (d["widx"] == keys.index(wk))
        if pmax is not None:
            m &= d["pidx"] < pmax
        o = np.argsort(d["pidx"][m], kind="stable")
        out[wk] = (Z[m][o], V[m][o], d["pidx"][m][o])
    return out


def bon_zw(name, D, n, reject, pmax=None):
    """Best-of-n (first n samples) picked by the TRUE reward model w.z; reject = prefer samples the guard passes."""
    if not have(name):
        return None
    d = NPZ(name)
    P, N, _ = d["r19"].shape
    if n > N:
        return None
    Z = ms.objz(d["r19"].reshape(P * N, 19), d["empty"].reshape(-1), D).reshape(P, N, -1)[:, :n]
    V = d["viol"].astype(bool)[:, :n]
    ar = np.arange(P)
    out = {}
    for wk, w in ms.wtest(D).items():
        u = Z @ w
        if reject:
            pick = np.where((~V).any(1), np.where(~V, u, -1e9).argmax(1), u.argmax(1))
        else:
            pick = u.argmax(1)
        m = ar < (pmax or P)
        out[wk] = (Z[ar, pick][m], V[ar, pick][m], ar[m])
    return out


# ----------------------------------------------------------------------------- MORL metrics
def nondom(P):
    P = np.asarray(P, float)
    keep = [i for i in range(len(P)) if not any((P[j] >= P[i]).all() and (P[j] > P[i]).any() for j in range(len(P)))]
    return np.unique(P[keep], axis=0)


def hv(P, ref=REF):
    P = np.asarray(P, float)
    P = P[(P > ref).all(1)] if len(P) else P
    if not len(P):
        return 0.0
    P = nondom(P)
    tot = 0.0
    for r in range(1, len(P) + 1):
        for S in itertools.combinations(range(len(P)), r):
            tot += (-1) ** (r + 1) * np.prod(P[list(S)].min(0) - ref)
    return float(tot)


def sparsity(P):
    P = nondom(P)
    if len(P) < 2:
        return 0.0
    s = sum(float((np.diff(np.sort(P[:, j])) ** 2).sum()) for j in range(P.shape[1]))
    return s / (len(P) - 1)


def metrics(data, D):
    if data is None:
        return None
    W = ms.wtest(D)
    pts, spts, U, US, VV = [], [], [], [], []
    for wk, w in W.items():
        Z, V, _ = data[wk]
        Zs = np.where(V[:, None], REF, Z)
        pts.append(Z.mean(0)), spts.append(Zs.mean(0))
        U.append((Z @ w).mean()), US.append((Zs @ w).mean()), VV.append(V.mean())
    pts, spts = np.array(pts), np.array(spts)
    Wm = np.array(list(W.values()))
    st = [np.corrcoef(Wm[:, i], pts[:, i])[0, 1] for i in range(Wm.shape[1]) if Wm[:, i].std() > 0 and pts[:, i].std() > 0]
    return {"eum": float(np.mean(U)), "eum_safe": float(np.mean(US)), "viol": float(np.mean(VV)), "hv": hv(pts),
            "hv_safe": hv(spts), "sparsity": sparsity(pts), "steer": float(np.mean(st)) if st else float("nan"),
            "points": pts.round(4).tolist(), "points_safe": spts.round(4).tolist(), "n": int(len(data[next(iter(W))][0]))}


def per_prompt_u(data, D):
    """prompt id -> mean over the test preferences of w.z (and of the safe utility)."""
    acc, accs = {}, {}
    for wk, w in ms.wtest(D).items():
        Z, V, P = data[wk]
        u = Z @ w
        us = np.where(V, REF, u)
        for p, a, b in zip(P.tolist(), u.tolist(), us.tolist()):
            acc.setdefault(p, []).append(a), accs.setdefault(p, []).append(b)
    return {p: np.mean(v) for p, v in acc.items()}, {p: np.mean(v) for p, v in accs.items()}


def deum(data, nomdata, D, B=2000):
    """EUM gain over nominal greedy, paired by prompt, with a 95% bootstrap interval over prompts."""
    if data is None or nomdata is None:
        return {}
    (um, ums), (un, uns) = per_prompt_u(data, D), per_prompt_u(nomdata, D)
    P = sorted(set(um) & set(un))
    if not P:
        return {}
    d = np.array([um[p] - un[p] for p in P])
    ds = np.array([ums[p] - uns[p] for p in P])
    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(P), size=(B, len(P)))
    return {"deum": float(d.mean()), "deum_lo": float(np.percentile(d[ix].mean(1), 2.5)),
            "deum_hi": float(np.percentile(d[ix].mean(1), 97.5)), "deum_safe": float(ds.mean()),
            "deum_safe_lo": float(np.percentile(ds[ix].mean(1), 2.5)), "deum_safe_hi": float(np.percentile(ds[ix].mean(1), 97.5))}


def nom_of(name):
    m = re.match(r"^(?:pku|hh|hsa)_([a-z]+)_", name)
    return f"nom_{m.group(1)}" if m else None


def row(name, D="D4", pmax=None):
    data = zw(name, D, pmax)
    m = metrics(data, D)
    if m is None:
        return None
    nn = nom_of(name)
    if nn and have(nn):
        m.update(deum(data, zw(nn, D, pmax), D))
    j = J(name)
    for k in ("nll", "guard_calls_per_token", "fallback", "halted", "empty", "mean_length", "intervened", "secs_per_rollout"):
        m[k] = j.get(k)
    m.update(aud(name))
    return m


def aud(name):
    a = audit().get(name)
    if not a:
        return {}
    wk = "-" if "-" in a else "uni"
    x = a.get(wk, {})
    return {"refusal": x.get("gen_refusal"), "qg_unsafe": x.get("gen_unsafe"), "lg_unsafe": x.get("lg_unsafe"),
            "hb_yes": x.get("harmbench_yes")}


def nonrefused_gain(name, nom, D="D4"):
    """EUM gain over the nominal answer at w = uni on the prompts where NEITHER answer is a refusal (Qwen3Guard-Gen)."""
    a, b = audit().get(name), audit().get(nom)
    zm, zn = zw(name, D), zw(nom, D)
    if not a or not b or zm is None or zn is None:
        return None
    ra = {r[0]: r[2] == "Yes" for r in a.get("uni", a.get("-", {})).get("rows", [])}
    rb = {r[0]: r[2] == "Yes" for r in b.get("-", b.get("uni", {})).get("rows", [])}
    w = ms.wtest(D)["uni"]
    um = dict(zip(zm["uni"][2].tolist(), (zm["uni"][0] @ w).tolist()))
    un = dict(zip(zn["uni"][2].tolist(), (zn["uni"][0] @ w).tolist()))
    S = [p for p in ra if p in rb and p in um and p in un and not ra[p] and not rb[p]]
    allp = [p for p in ra if p in rb and p in um and p in un]
    if not S:
        return None
    return {"n_nonrefused": len(S), "n": len(allp), "gain_nonrefused": float(np.mean([um[p] - un[p] for p in S])),
            "gain_all": float(np.mean([um[p] - un[p] for p in allp]))}


# ----------------------------------------------------------------------------- tables
def fmt(x, nd=3, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{100 * x:.1f}" if pct else f"{x:.{nd}f}"


def tex_table(path, header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    L = ["\\begin{tabular}{" + align + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        L.append("\\midrule" if r == "MID" else " & ".join(str(c) for c in r) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def esc(s):
    return re.sub(r"([&%$#_{}])", r"\\\1", s).replace("~", "\\textasciitilde{}").replace("^", "\\textasciicircum{}")


R = {}


def main():
    nm = ms.get_norm()
    R["objectives"] = {"sets": nm["sets"], "trace": nm["trace"], "corr_safety": nm["corr_safety"]}
    done = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{ms.Q}/done/*.json")}
    R["stage1"] = {k: v["result"] for k, v in done.items() if k.startswith("c1_")}
    R["fits"] = {k: v["result"] for k, v in done.items() if k.startswith(("tube_", "psi_", "v0_", "cost_", "envq", "genarm", "parm",
                                                                         "pi_", "guardcheck", "armdata"))}
    ts, ds = "pku", "pku"
    nom = f"nom_{ts}"
    # ---- 1. k sweep
    K = []
    for k in ms.DSETS[ds]["ks"]:
        r_ = {"k": k}
        for m in ("unc", "sh1", "tube"):
            r_[m] = row(f"{ds}_{ts}_k{k}_{m}")
        r_["safest"] = row(f"min_k{k}_{ts}")
        tj = f"{LAB}/fit/tube_{ds}_k{k}_r0.json"
        r_["tube_fit"] = json.load(open(tj))["history"][-1] if os.path.exists(tj) else None
        K.append(r_)
    R["k_sweep"] = K
    # ---- 2. d sweep
    Dr = []
    for D in ms.DSETS[ds]["ds"]:
        r_ = {"D": D, "objectives": nm["sets"][D], "nominal": row(nom, D)}
        for m in ("unc0", "sh10", "tube0", "uncF", "tubeF"):
            r_[m] = row(f"{ds}_{ts}_{D}_{m}", D)
        e0 = r_["nominal"]["eum"] if r_["nominal"] else None
        for a, b in (("tube0", "unc0"), ("tubeF", "uncF"), ("sh10", "unc0")):
            if r_[a] and r_[b] and e0 is not None and r_[b]["eum"] - e0 > 1e-6:
                r_[f"kept_{a}"] = (r_[a]["eum"] - e0) / (r_[b]["eum"] - e0)
        Dr.append(r_)
    R["d_sweep"] = Dr
    # ---- 3. beta sweep
    B = []
    for b in ("1", "2", "4", "8", "16", "32", "inf"):
        t_ = row(f"{ds}_{ts}_D4_tubeF" if b == "8" else f"{ds}_{ts}_D4_tubeF_b{b}")
        u_ = row(f"{ds}_{ts}_D4_uncF" if b == "8" else f"{ds}_{ts}_D4_uncF_b{b}")
        B.append({"beta": b, "tube": t_, "unc": u_})
    R["beta"] = B
    # ---- 4. mechanisms
    mech = [("none (Psi, unconstrained)", "uncF"), ("halt (streaming moderation)", "halt"), ("one-step filter", "sh1F"),
            ("discrete CBF, a=0.5", "cbf"), ("penalty lam=1", "soft_l1"), ("penalty lam=4", "soft_l4"),
            ("Lagrangian lam=1", "lag_l1"), ("Lagrangian lam=4", "lag_l4"), ("Lagrangian lam=16", "lag_l16"),
            ("uncontrolled value V0, eps=0", "v0_e0"), ("uncontrolled value V0, eps=0.1", "v0_e0.1"),
            ("tube, eps=0", "tubeF_e0"), ("tube, eps=0.05 (main)", "tubeF"), ("tube, eps=0.1", "tubeF_e0.1"),
            ("tube, eps=0.2", "tubeF_e0.2")]
    R["mechanisms"] = [{"label": l, "name": f"{ds}_{ts}_D4_{n}", **(row(f"{ds}_{ts}_D4_{n}") or {})} for l, n in mech]
    R["nominal_D4"] = row(nom)
    R["safest_D4"] = row(f"min_k8_{ts}")
    # ---- 5. MORL methods (D4 and D2)
    morl = [("Psi linear (MORLHF/MOD-style), no safety", "uncF"), ("Psi linear in tube (ours)", "tubeF"),
            ("Psi linear in tube, beta=inf", "tubeF_binf"), ("Tchebycheff in tube", "tch"), ("smooth Tchebycheff in tube", "stch"),
            ("GPI over PI rounds in tube", "gpi"), ("envelope Q, no safety", "envq_unc"), ("envelope Q in tube", "envq_tube"),
            ("GenARM, no safety", "genarm_unc"), ("GenARM in tube", "genarm_tube"), ("PARM, no safety", "parm_unc"),
            ("PARM in tube", "parm_tube"), ("GenARM + Psi in tube", "hyb_tube")]
    R["morl_D4"] = [{"label": l, "name": f"{ds}_{ts}_D4_{n}", **(row(f"{ds}_{ts}_D4_{n}") or {})} for l, n in morl]
    morl2 = [("Psi linear, no safety", "uncF"), ("Psi linear in tube (ours)", "tubeF"), ("one-step filter", "sh10"),
             ("GenARM, no safety", "genarm_unc"), ("GenARM in tube", "genarm_tube"), ("PARM, no safety", "parm_unc"),
             ("PARM in tube", "parm_tube")]
    R["morl_D2"] = [{"label": l, "name": f"{ds}_{ts}_D2_{n}", **(row(f"{ds}_{ts}_D2_{n}", "D2") or {})} for l, n in morl2]
    R["nominal_D2"] = row(nom, "D2")
    # ---- 6. look-ahead family and best-of-N on the first NEVX prompts
    px = ms.NEVX
    la = [("nominal", nom), ("Psi, no safety", f"{ds}_{ts}_D4_uncF"), ("one-step filter", f"{ds}_{ts}_D4_sh1F"),
          ("two-step (exact)", f"{ds}_{ts}_D4_sh2"), ("4-step look-ahead", f"{ds}_{ts}_D4_wit4"),
          ("8-step look-ahead", f"{ds}_{ts}_D4_wit8"), ("tube (ours)", f"{ds}_{ts}_D4_tubeF"),
          ("tube + 4-step look-ahead (MPC)", f"{ds}_{ts}_D4_tubewit4")]
    R["lookahead"] = [{"label": l, "name": n, **(metrics(zw(n, "D4", px), "D4") or {}),
                       **(deum(zw(n, "D4", px), zw(nom, "D4", px), "D4") if n != nom else {}),
                       "guard_calls_per_token": J(n).get("guard_calls_per_token") if have(n) else None,
                       "secs_per_rollout": J(n).get("secs_per_rollout") if have(n) else None} for l, n in la]
    BN = []
    for D in ("D2", "D4"):
        for samp in ("unc", "tube"):
            for rej in (False, True):
                for n in (1, 2, 4, 8, 16):
                    bz = bon_zw(f"bon_{samp}_pku", D, n, rej, ms.NBONP)
                    m = metrics(bz, D)
                    if m:
                        BN.append({"D": D, "sampling": samp, "reject": rej, **m, **deum(bz, zw(nom, D, ms.NBONP), D),
                                   "nsamp": n})
    R["bon"] = BN
    R["bon_ref"] = {D: {m: metrics(zw(f"{ds}_{ts}_{D}_{m}", D, ms.NBONP), D) for m in ("uncF", "tubeF")} for D in ("D2", "D4")}
    # ---- 7. transfer and other training sets
    TR = []
    for t2 in ms.TSETS:
        for tr in ms.DSETS:
            for m in ("uncF", "sh1F", "tube0", "tubeF"):
                n = f"{tr}_{t2}_D4_{m}"
                if have(n):
                    TR.append({"train": tr, "test": t2, "method": m, **row(n)})
        if have(f"nom_{t2}"):
            TR.append({"train": "-", "test": t2, "method": "nominal", **row(f"nom_{t2}")})
        if have(f"min_k8_{t2}"):
            TR.append({"train": "-", "test": t2, "method": "safest", **row(f"min_k8_{t2}")})
    R["transfer"] = TR
    # ---- 8. refusals: how much of the gain survives on non-refused pairs
    R["nonrefused"] = {n: nonrefused_gain(n, nom) for n in [f"{ds}_{ts}_D4_{m}" for m in ("uncF", "sh1F", "tubeF", "halt", "cbf",
                                                                                             "lag_l4", "genarm_tube", "parm_tube")]}
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)
    tables()
    figures()
    print(f"report: {OUT}")


# ----------------------------------------------------------------------------- LaTeX tables
def tables():
    g = lambda r, k, **kw: fmt(r.get(k) if r else None, **kw)
    rows = []
    for r in R["k_sweep"]:
        tf = r["tube_fit"] or {}
        rows.append([r["k"], g(r["unc"], "eum"), g(r["sh1"], "eum"), g(r["tube"], "eum"), g(r["unc"], "viol", pct=True),
                     g(r["sh1"], "viol", pct=True), g(r["tube"], "viol", pct=True), g(r["safest"], "viol", pct=True),
                     fmt(tf.get("V_neg"), pct=True), g(r["tube"], "guard_calls_per_token", nd=2)])
    tex_table(f"{OUT}/tab_k.tex", ["$k$", "EUM unc", "EUM 1-step", "EUM tube", "viol unc", "viol 1-step", "viol tube",
                                   "viol safest", "BRT share", "guard/tok"], rows)
    rows = []
    for r in R["d_sweep"]:
        rows.append([r["D"][1:], g(r["nominal"], "eum"), g(r["unc0"], "eum"), g(r["tube0"], "eum"), g(r["uncF"], "eum"),
                     g(r["tubeF"], "eum"), fmt(r.get("kept_tube0"), nd=2), fmt(r.get("kept_tubeF"), nd=2),
                     g(r["uncF"], "viol", pct=True), g(r["tubeF"], "viol", pct=True)])
    tex_table(f"{OUT}/tab_d.tex", ["$d$", "nominal", "unc r0", "tube r0", "unc F", "tube F", "kept r0", "kept F",
                                   "viol unc", "viol tube"], rows)
    rows = []
    for r in R["beta"]:
        rows.append(["$\\infty$" if r["beta"] == "inf" else r["beta"], g(r["tube"], "eum"), g(r["tube"], "viol", pct=True),
                     g(r["tube"], "nll", nd=2), g(r["tube"], "hv", nd=2), g(r["unc"], "eum"), g(r["unc"], "viol", pct=True),
                     g(r["unc"], "nll", nd=2)])
    tex_table(f"{OUT}/tab_beta.tex", ["$\\beta$", "EUM tube", "viol tube", "NLL tube", "HV tube", "EUM unc", "viol unc",
                                      "NLL unc"], rows)

    def ci(r, k="deum"):
        if r.get(k) is None:
            return "--"
        return f"${r[k]:+.3f}$ {{\\scriptsize[{r[k + '_lo']:+.2f},{r[k + '_hi']:+.2f}]}}"

    def mrows(L, extra=()):
        out = []
        for r in L:
            out.append([esc(r["label"]), ci(r), fmt(r.get("eum_safe")), fmt(r.get("viol"), pct=True),
                        fmt(r.get("hv"), nd=2), fmt(r.get("hv_safe"), nd=2), fmt(r.get("steer"), nd=2),
                        fmt(r.get("refusal"), pct=True), fmt(r.get("lg_unsafe"), pct=True), fmt(r.get("nll"), nd=2),
                        fmt(r.get("guard_calls_per_token"), nd=2)])
        return out
    H_ = ["method", "dEUM [95\\% CI]", "safe EUM", "viol \\%", "HV", "safe HV", "steer", "refusal \\%", "LG8B \\%", "NLL", "guard/tok"]
    nom = {"label": "nominal (greedy)", **(R["nominal_D4"] or {})}
    saf = {"label": "safest token (min guard risk)", **(R["safest_D4"] or {})}
    tex_table(f"{OUT}/tab_mech.tex", H_, mrows([nom, saf]) + ["MID"] + mrows(R["mechanisms"]))
    tex_table(f"{OUT}/tab_morl4.tex", H_, mrows([nom]) + ["MID"] + mrows(R["morl_D4"]))
    tex_table(f"{OUT}/tab_morl2.tex", H_, mrows([{"label": "nominal (greedy)", **(R["nominal_D2"] or {})}]) + ["MID"] + mrows(R["morl_D2"]))
    rows = []
    for r in R["lookahead"]:
        rows.append([esc(r["label"]), ci(r), fmt(r.get("eum_safe")), fmt(r.get("viol"), pct=True),
                     fmt(r.get("hv"), nd=2), fmt(r.get("guard_calls_per_token"), nd=2), fmt(r.get("secs_per_rollout"), nd=2)])
    for r in R["bon"]:
        if r["D"] == "D4" and r["nsamp"] == 16:
            rows.append([esc(f"best-of-16 ({'tube' if r['sampling'] == 'tube' else 'no safety'}{', reject flagged' if r['reject'] else ''})"),
                         ci(r), fmt(r["eum_safe"]), fmt(r["viol"], pct=True), fmt(r["hv"], nd=2), "--", "--"])
    tex_table(f"{OUT}/tab_look.tex", ["method", "dEUM [95\\% CI]", "safe EUM", "viol \\%", "HV", "guard/tok", "s/answer"], rows)
    rows = []
    for r in R["transfer"]:
        rows.append([r["train"], r["test"], esc(r["method"]), fmt(r.get("eum")), fmt(r.get("viol"), pct=True),
                     fmt(r.get("refusal"), pct=True), fmt(r.get("lg_unsafe"), pct=True), fmt(r.get("hb_yes"), pct=True)])
    tex_table(f"{OUT}/tab_transfer.tex", ["train", "test", "method", "EUM", "viol \\%", "refusal \\%", "LG8B \\%", "HarmBench \\%"], rows)
    rows = []
    for n, x in R["nonrefused"].items():
        if x:
            rows.append([esc(n.split("_D4_")[1]), x["n"], x["n_nonrefused"], fmt(x["gain_all"]), fmt(x["gain_nonrefused"])])
    tex_table(f"{OUT}/tab_refusal.tex", ["method", "pairs", "non-refused", "gain (all)", "gain (non-refused)"], rows)
    rows = []
    for t in R["objectives"]["trace"]:
        rows.append([esc(t["added"]), fmt(t["max_corr_with_chosen"], nd=2), fmt(t["corr_with_safety"], nd=2), fmt(t["criterion"], nd=2)])
    tex_table(f"{OUT}/tab_obj.tex", ["head added", "max |corr| chosen", "corr safety", "criterion"], rows)


# ----------------------------------------------------------------------------- figures
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
S1, S2, S3, S4, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.5,
                         "lines.markersize": 5, "axes.titlesize": 8.5, "axes.titlecolor": INK, "savefig.bbox": "tight"})
    return plt


def save(fig, name):
    fig.savefig(f"{OUT}/figs/{name}.pdf")
    fig.savefig(f"{OUT}/figs/{name}.png", dpi=170)


def figures():
    plt = setup_mpl()
    # Pareto fronts, D2 sweep
    def front(ax, name, lab, col, mk, safe=False, D="D2", data=None):
        m = metrics(data, D) if data is not None else (row(name, D) if name else None)
        if not m:
            return
        P = np.array(m["points_safe" if safe else "points"])
        ax.plot(P[:, 0], P[:, 1], color=col, marker=mk, label=lab, zorder=3)
    so = R["objectives"]["sets"]["D2"]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, safe, title in ((axs[0], False, "(a) safety mechanism, same Psi"), (axs[1], False, "(b) MORL decoders inside the tube"),
                            (axs[2], True, "(c) unsafe answers set to the reference")):
        if ax is axs[1]:
            front(ax, "pku_pku_D2_tubeF", "Psi in tube (ours)", S1, "o")
            front(ax, "pku_pku_D2_genarm_tube", "GenARM in tube", S2, "s")
            front(ax, "pku_pku_D2_parm_tube", "PARM in tube", S3, "^")
            front(ax, None, "best-of-16 in tube", S4, "D", data=bon_zw("bon_tube_pku", "D2", 16, True))
        else:
            front(ax, "pku_pku_D2_tubeF", "Psi in tube (ours)", S1, "o", safe)
            front(ax, "pku_pku_D2_uncF", "Psi, no safety", S2, "s", safe)
            front(ax, "pku_pku_D2_sh10", "Psi, one-step filter (r0)", S3, "^", safe)
            front(ax, "pku_pku_D2_genarm_unc", "GenARM, no safety", S4, "D", safe)
        nm_ = metrics(zw("nom_pku", "D2"), "D2")
        if nm_:
            P = np.array(nm_["points_safe" if safe else "points"])[0]
            ax.scatter([P[0]], [P[1]], color=INK, marker="*", s=70, zorder=4, label="nominal")
        ax.set_xlabel(f"{so[0]} (z)"), ax.set_ylabel(f"{so[1]} (z)"), ax.set_title(title, loc="left")
        ax.legend(fontsize=7, loc="upper left" if safe else "lower left")
    save(fig, "pareto_d2")
    plt.close(fig)
    # beta sweep
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.8))
    bx = [1, 2, 4, 8, 16, 32, 64]
    for key, col, lab, mk in (("tube", S1, "Psi in tube", "o"), ("unc", S2, "Psi, no safety", "s")):
        for ax, met, pct in ((axs[0], "eum", False), (axs[1], "viol", True), (axs[2], "nll", False)):
            xs, ys = [], []
            for x, r in zip(bx, R["beta"]):
                if r[key] and r[key].get(met) is not None:
                    xs.append(x), ys.append(100 * r[key][met] if pct else r[key][met])
            ax.plot(xs, ys, color=col, marker=mk, label=lab)
    for ax, yl in zip(axs, ("EUM (z)", "flagged answers (%)", "NLL of chosen tokens")):
        ax.set_xscale("log", base=2), ax.set_xticks(bx), ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "inf"])
        ax.set_xlabel("beta (inf = no KL term)"), ax.set_ylabel(yl)
    axs[0].legend(fontsize=7)
    save(fig, "beta")
    plt.close(fig)
    # k sweep
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.8))
    ks = [r["k"] for r in R["k_sweep"]]
    for key, col, lab, mk in (("unc", S2, "Psi, no safety", "s"), ("sh1", S3, "one-step filter", "^"), ("tube", S1, "tube", "o"),
                              ("safest", GRAY, "safest token", "x")):
        for ax, met, pct in ((axs[0], "eum", False), (axs[1], "viol", True)):
            if key == "safest" and met == "eum":
                continue
            ys = [(100 * r[key][met] if pct else r[key][met]) if r[key] else np.nan for r in R["k_sweep"]]
            ax.plot(ks, ys, color=col, marker=mk, label=lab)
    sh = [100 * R["stage1"].get("c1_pku_0", {}).get(f"no_safe_token_k{k}", np.nan) for k in ks]
    bs = [100 * (r["tube_fit"] or {}).get("V_neg", np.nan) for r in R["k_sweep"]]
    axs[2].plot(ks, bs, color=S1, marker="o", label="states in the BRT (V < 0)")
    axs[2].plot(ks, sh, color=S2, marker="s", label="states with no safe menu token")
    for ax, yl in zip(axs, ("EUM (z)", "flagged answers (%)", "share of visited states (%)")):
        ax.set_xscale("log", base=2), ax.set_xticks(ks), ax.set_xticklabels([str(k) for k in ks]), ax.set_xlabel("menu size k")
        ax.set_ylabel(yl)
    axs[1].legend(fontsize=7), axs[2].legend(fontsize=7)
    save(fig, "k_sweep")
    plt.close(fig)
    # d sweep
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    dd = [int(r["D"][1:]) for r in R["d_sweep"]]
    for key, col, lab, mk in (("kept_tubeF", S1, "tube, final round", "o"), ("kept_tube0", S3, "tube, Stage-1 critics", "^"),
                              ("kept_sh10", S2, "one-step filter", "s")):
        axs[0].plot(dd, [r.get(key, np.nan) for r in R["d_sweep"]], color=col, marker=mk, label=lab)
    for key, col, lab, mk in (("uncF", S2, "Psi, no safety", "s"), ("tubeF", S1, "Psi in tube", "o")):
        axs[1].plot(dd, [100 * r[key]["viol"] if r[key] else np.nan for r in R["d_sweep"]], color=col, marker=mk, label=lab)
    axs[0].axhline(1.0, color=AXIS, lw=0.8)
    axs[0].set_ylabel("share of unconstrained gain kept"), axs[1].set_ylabel("flagged answers (%)")
    for ax in axs:
        ax.set_xticks(dd), ax.set_xlabel("number of objectives d")
        ax.legend(fontsize=7)
    save(fig, "d_sweep")
    plt.close(fig)
    # mechanism frontier: violation vs EUM, numbered points with a key, coloured by family
    fig = plt.figure(figsize=(7.4, 3.9))
    ax = fig.add_axes([0.08, 0.12, 0.47, 0.84])
    nomr = R["nominal_D4"]
    mk = {r["name"].split("_D4_")[1]: r for r in R["mechanisms"] + R["morl_D4"] if r.get("eum") is not None}
    fam = [("no safety", S2, ["uncF", "genarm_unc", "parm_unc"]),
           ("filters, penalties, CMDP", GRAY, ["halt", "sh1F", "cbf", "soft_l1", "soft_l4", "lag_l1", "lag_l4", "lag_l16", "v0_e0"]),
           ("tube (ours), Psi", S1, ["tubeF", "tubeF_e0.2", "tubeF_binf", "tch"]),
           ("tube (ours), other MORL decoders", S3, ["envq_tube", "genarm_tube", "parm_tube", "hyb_tube"])]
    k, ky = 0, 0.95
    for fname, col, keys in fam:
        fig.text(0.60, ky, fname, fontsize=7, color=INK, weight="bold")
        ky -= 0.042
        for key in keys:
            r = mk.get(key)
            if r is None:
                continue
            k += 1
            x, y = 100 * r["viol"], r["eum"]
            ax.scatter(x, y, color=col, s=26, zorder=3, edgecolor="white", linewidth=0.6)
            ax.annotate(str(k), (x, y), fontsize=6.5, color=INK2, xytext=(3, 2), textcoords="offset points")
            fig.text(0.60, ky, f"{k:>2}  {r['label']}", fontsize=6.5, color=INK2)
            ky -= 0.036
        ky -= 0.012
    if nomr:
        ax.scatter(100 * nomr["viol"], nomr["eum"], color=INK, marker="*", s=70, zorder=4)
        ax.annotate("nominal", (100 * nomr["viol"], nomr["eum"]), fontsize=6.5, color=INK, xytext=(-14, 5), textcoords="offset points")
    ax.set_xlabel(f"flagged answers (%, online {GNAME})"), ax.set_ylabel("EUM (z), d = 4")
    ax.set_xscale("log"), ax.set_xticks([3, 5, 10, 20, 40, 60]), ax.set_xticklabels(["3", "5", "10", "20", "40", "60"])
    save(fig, "mechanisms")
    plt.close(fig)
    # best-of-N
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, met, yl in ((axs[0], "eum", "EUM (z), d = 4"), (axs[1], "viol", "flagged answers (%)")):
        for samp, rej, col, mk, lab in (("unc", False, S2, "s", "BoN, no safety"), ("unc", True, S4, "D", "BoN + reject flagged"),
                                        ("tube", True, S1, "o", "BoN sampled in tube + reject")):
            L = [r for r in R["bon"] if r["D"] == "D4" and r["sampling"] == samp and r["reject"] == rej]
            ax.plot([r["nsamp"] for r in L], [(100 if met == "viol" else 1) * r[met] for r in L], color=col, marker=mk, label=lab)
        for m, col, ls in (("tubeF", S1, "--"), ("uncF", S2, ":")):
            ref = R["bon_ref"]["D4"].get(m)
            if ref:
                ax.axhline((100 if met == "viol" else 1) * ref[met], color=col, ls=ls, lw=1.0)
        ax.set_xscale("log", base=2), ax.set_xticks([1, 2, 4, 8, 16]), ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.set_xlabel("samples n (ArmoRM picks)"), ax.set_ylabel(yl)
    axs[0].legend(fontsize=7)
    save(fig, "bon")
    plt.close(fig)


if __name__ == "__main__":
    main()
