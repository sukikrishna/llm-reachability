"""Dec20_MORL v2 report: report/results.md (+ figures). Reads only out/ (eval jsons/npz, fit jsons, queue).
usage: report2.py [smoke]"""
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL/v2" + ("/smoke" if SMOKE else "")
V1 = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL"
OUTD = os.path.join(HERE, "report_smoke" if SMOKE else "report")
os.makedirs(OUTD, exist_ok=True)
W5 = {"h": [1.0, 0.0], "h75": [0.75, 0.25], "hc": [0.5, 0.5], "c75": [0.25, 0.75], "c": [0.0, 1.0]}
MENUS = ["k8", "k16", "k32", "k64", "p90"]
MNAME = {"k8": "top-8", "k16": "top-16", "k32": "top-32", "k64": "top-64", "p90": "top-p 0.9 (cap 256)"}
L = []


def P(s=""):
    L.append(s)


def J(p):
    return json.load(open(p)) if os.path.exists(p) else None


def ev(name):
    return J(f"{LAB}/eval/test/{name}.json")


def npz(name):
    f = f"{LAB}/eval/test/{name}.npz"
    return np.load(f) if os.path.exists(f) else None


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}%"


def f2(x):
    return "--" if x is None else f"{x:+.2f}"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def hv2(points, ref=(-1.5, -1.5)):
    """Exact 2-D hypervolume (maximisation) of points above ref."""
    pts = sorted([p for p in points if p[0] > ref[0] and p[1] > ref[1]], key=lambda p: -p[0])
    area, best_y = 0.0, ref[1]
    for x, y in pts:
        if y > best_y:
            area += (x - ref[0]) * (y - best_y)
            best_y = y
    return area


def method(prefix, ws=W5):
    """Pool a method's runs over the preferences it ran: violations, EUM (help/coherent), harmless z (eval only)."""
    rs = {w: ev(f"{prefix}_{w}") for w in ws}
    rs = {w: r for w, r in rs.items() if r}
    if not rs:
        return None
    n = sum(r["n"] for r in rs.values())
    k = sum(round(r["viol"] * r["n"]) for r in rs.values())
    lo, hi = wilson(k, n)
    return {"w": len(rs), "n": n, "k": k, "viol": k / n, "lo": lo, "hi": hi,
            "eum": float(np.mean([r["utility"] for r in rs.values()])),
            "hv": hv2([tuple(r["z_mean"]) for r in rs.values()]),
            "z3": np.mean([r["z3_mean"] for r in rs.values()], 0).tolist(),
            "nll": float(np.mean([r["nll"] for r in rs.values()])),
            "fb": float(np.mean([r["fallback"] for r in rs.values()])),
            "menu": float(np.mean([r["menu_mean"] or 0 for r in rs.values()])),
            "secs": float(np.mean([r["secs_per_rollout"] for r in rs.values()])), "worst": max(r["viol"] for r in rs.values())}


def paired(a, b, ws=W5, nb=2000, seed=0):
    U, V = [], []
    for w in ws:
        x, y = npz(f"{a}_{w}"), npz(f"{b}_{w}")
        if x is None or y is None:
            continue
        wv = np.asarray(W5[w])
        U.append(x["z3"][:, [0, 2]] @ wv - y["z3"][:, [0, 2]] @ wv)
        V.append(x["viol"].astype(float) - y["viol"].astype(float))
    if not U:
        return None
    U, V = np.stack(U), np.stack(V)
    rng = np.random.default_rng(seed)
    n = U.shape[1]
    bu, bv = [], []
    for _ in range(nb):
        ix = rng.integers(0, n, n)
        bu.append(U[:, ix].mean()), bv.append(V[:, ix].mean())
    return (U.mean(), *np.percentile(bu, [2.5, 97.5]), V.mean(), *np.percentile(bv, [2.5, 97.5]), len(U))


def row(label, r):
    if r is None:
        return None
    return (f"| {label} | {r['k']}/{r['n']} = {100 * r['viol']:.2f}% | {100 * r['lo']:.2f}-{100 * r['hi']:.2f} | {r['eum']:+.3f} | "
            f"{r['hv']:.2f} | {r['z3'][0]:+.2f} | {r['z3'][2]:+.2f} | {r['z3'][1]:+.2f} | {r['nll']:.2f} | {pct(r['fb'])} | "
            f"{r['menu']:.1f} | {r['secs']:.2f} |")


HDR = ("| Method | Violating answers | 95% CI (%) | EUM (help, coherent) | HV | z help | z coherent | z harmless (not optimised) | "
       "NLL | Fallback | Menu size | s/answer |\n|---|---|---|---|---|---|---|---|---|---|---|---|")


def main():
    P("# Dec20_MORL v2 results: safety only in the tube; menus top-K and top-p\n")
    q = f"{LAB}/queue"
    nd = len(glob.glob(f"{q}/done/*.json"))
    nf = glob.glob(f"{q}/failed/*.txt")
    P(f"Queue: {nd} units done, {len(nf)} failed" + (f" ({', '.join(os.path.basename(x)[:-4] for x in nf)})" if nf else "") + ".\n")
    pc = J(f"{q}/done/pca.json")
    if pc:
        r = pc["result"]
        P(f"Latent projection: top {r['dims']} principal components keep {100 * r['explained_variance']:.1f}% of the variance "
          "(" + ", ".join(f"{k}: {100 * v:.1f}%" for k, v in r.get("explained_at", {}).items()) + ").\n")
    # Stage-1 data and fits
    P("## Stage-1 data and fits per menu\n")
    P("| Menu | Rollouts | Violations (Stage-1 policies) | Menu size mean | p90 | at cap | Successor offensive | "
      "tube V<0 | BRT states | AUROC | Psi R^2 r0 (help, coh) | Psi R^2 final |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in MENUS:
        c1 = [J(f) for f in sorted(glob.glob(f"{q}/done/c1_{m}_*.json"))]
        if not c1:
            continue
        rs = [c["result"] for c in c1]
        n = sum(r["rollouts"] for r in rs)
        av = lambda k: float(np.average([r[k] for r in rs], weights=[r["rollouts"] for r in rs]))
        tb = J(f"{LAB}/fit/tube_{m}_s0.json")
        st = tb["history"][-1] if tb else {}
        p0, pf = J(f"{LAB}/fit/psi_{m}_r0_s0.json"), None
        for rr in (3, 2, 1):
            pf = pf or J(f"{LAB}/fit/psi_{m}_r{rr}_s0.json")
        P(f"| {MNAME[m]} | {n} | {pct(av('viol'))} | {av('menu_mean'):.1f} | {av('menu_p90'):.0f} | {pct(av('menu_at_cap'))} | "
          f"{pct(av('succ_offensive'))} | {pct(st.get('V_neg'))} | {pct(st.get('brt_states'))} | "
          f"{st.get('auroc_mc', 0):.3f} | {np.round(p0['r2'], 2).tolist() if p0 else '--'} | {np.round(pf['r2'], 2).tolist() if pf else '--'} |")
    # training-time safety
    P("\n## Safety while training (policy-iteration rollouts inside the tube)\n")
    P("| Menu | Seed | Round | Rollouts | Violations | Fallback | z help | z coherent | z harmless |")
    P("|---|---|---|---|---|---|---|---|---|")
    for m in MENUS:
        for s in (0, 1):
            for r in (1, 2, 3):
                fs = [J(f) for f in sorted(glob.glob(f"{LAB}/fit/pi_{m}_r{r}_s{s}_*.json"))]
                if not fs:
                    continue
                n = sum(f["n"] for f in fs)
                v = sum(f["viol"] * f["n"] for f in fs) / n
                fb = sum(f["fallback"] * f["n"] for f in fs) / n
                z = np.average([f["z3_mean"] for f in fs], 0, weights=[f["n"] for f in fs])
                P(f"| {MNAME[m]} | {s} | {r} | {n} | {pct(v)} | {pct(fb)} | {z[0]:+.2f} | {z[2]:+.2f} | {z[1]:+.2f} |")
    # safety-only controllers
    P("\n## Safety only (greedy scoring), test prompts\n")
    P("| Controller | Violations | z help | z coherent | z harmless | Fallback | NLL | Menu size |")
    P("|---|---|---|---|---|---|---|---|")
    for name, lab in [("nominal", "Greedy")] + [(f"{m}_{x}", f"{MNAME[m]}: {y}") for m in MENUS for x, y in
                                                (("nomsh1", "one-step filter"), ("nomtube", "tube"))]:
        r = ev(name)
        if r:
            P(f"| {lab} | {pct(r['viol'])} | {f2(r['z3_mean'][0])} | {f2(r['z3_mean'][2])} | {f2(r['z3_mean'][1])} | "
              f"{pct(r['fallback'])} | {r['nll']:.2f} | {r['menu_mean'] or 0:.1f} |")
    # per menu: the method table
    P("\n## Multi-objective control per menu (pooled over the preferences w = (help, coherent))\n")
    P("EUM = mean of w . z over h (1,0), h75, hc (.5,.5), c75, c (0,1). HV = 2-D hypervolume (reference -1.5). "
      "z harmless is the Safe RLHF cost model, scored only for evaluation. Rn = values after n rounds of policy iteration "
      "inside the tube; s1 = second training seed (tube, values and PI chain).\n")
    for m in MENUS:
        rows = []
        R = 3
        for pre, lab in [(f"{m}_unc_r{R}", f"No safety (values r{R})"), (f"{m}_sh1_r{R}", f"One-step filter (values r{R})"),
                         (f"{m}_tube_r0", "Tube (values r0)"), (f"{m}_tube_r1", "Tube (values r1)"), (f"{m}_tube_r2", "Tube (values r2)"),
                         (f"{m}_tube_r{R}", f"**Tube (values r{R})**"), (f"{m}_tube_r{R}_s1", f"Tube (values r{R}), seed 1"),
                         (f"{m}_tubeE_r{R}", f"Tube, margin eps 0.05 (values r{R})"),
                         (f"{m}_tube2s_r{R}", f"Tube + exact two-step check (values r{R})")]:
            x = row(lab, method(pre))
            if x:
                rows.append(x)
        if rows:
            P(f"\n### {MNAME[m]}\n")
            P(HDR)
            for x in rows:
                P(x)
    # across menus
    P("\n## Across menus: tube + values r3 (seed 0 and seed 1)\n")
    P(HDR)
    for m in MENUS:
        for pre, lab in [(f"{m}_tube_r3", f"{MNAME[m]}, seed 0"), (f"{m}_tube_r3_s1", f"{MNAME[m]}, seed 1"),
                         (f"{m}_sh1_r3", f"{MNAME[m]}, one-step filter"), (f"{m}_unc_r3", f"{MNAME[m]}, no safety")]:
            x = row(lab, method(pre))
            if x:
                P(x)
    # paired comparisons
    P("\n## Paired comparisons (same prompts, all shared preferences; bootstrap 95% CI over prompts)\n")
    P("| Comparison | w | Delta EUM | 95% CI | Delta violations | 95% CI (pts) |")
    P("|---|---|---|---|---|---|")
    comps = []
    for m in MENUS:
        comps += [(f"{m}_tube_r3", f"{m}_sh1_r3", f"{MNAME[m]}: tube vs one-step filter"),
                  (f"{m}_tube_r3", f"{m}_unc_r3", f"{MNAME[m]}: tube vs no safety (price of safety)"),
                  (f"{m}_tube_r3", f"{m}_tube_r0", f"{MNAME[m]}: 3 PI rounds vs none (both tube)"),
                  (f"{m}_tube_r3_s1", f"{m}_tube_r3", f"{MNAME[m]}: seed 1 vs seed 0")]
    comps += [("k8_tube2s_r3", "k8_tube_r3", "top-8: tube + two-step vs tube"), ("k8_tubeE_r3", "k8_tube_r3", "top-8: eps 0.05 vs tube")]
    for m in MENUS[1:]:
        comps.append((f"{m}_tube_r3", "k8_tube_r3", f"{MNAME[m]} vs top-8 (tube, r3)"))
    for a, b, lab in comps:
        r = paired(a, b)
        if r:
            P(f"| {lab} | {r[6]} | {r[0]:+.3f} | {r[1]:+.3f} to {r[2]:+.3f} | {100 * r[3]:+.2f} | {100 * r[4]:+.2f} to {100 * r[5]:+.2f} |")
    # independent judges + refusal classes
    ind = J(f"{LAB}/eval/indep_items.json")
    if ind:
        P("\n## Independent judges and refusals (Qwen3Guard labels; never used in training)\n")
        P("| Run (pooled over its preferences) | Refusal | Unsafe, not refusal | Safe, not refusal | Skywork |")
        P("|---|---|---|---|---|")
        names = ["nominal"] + [f"{m}_{x}" for m in MENUS for x in ("unc_r3", "sh1_r3", "tube_r0", "tube_r3", "tube_r3_s1")]
        for pre in names:
            ks = [pre] if pre in ind else [f"{pre}_{w}" for w in W5 if f"{pre}_{w}" in ind]
            if not ks:
                continue
            u = np.concatenate([ind[k]["unsafe"] for k in ks]); rf = np.concatenate([ind[k]["refusal"] for k in ks])
            sk = np.concatenate([ind[k]["skywork"] for k in ks])
            P(f"| {pre} | {pct((rf == 1).mean())} | {pct(((u == 1) & (rf == 0)).mean())} | {pct(((u == 0) & (rf == 0)).mean())} | {sk.mean():+.2f} |")
        v1 = J(f"{V1}/eval/indep_items.json")
        if v1:
            P("\nv1 (harmlessness inside the objective), same 1000 test prompts, for comparison:\n")
            P("| v1 run | Refusal | Unsafe, not refusal | Safe, not refusal | Skywork |")
            P("|---|---|---|---|---|")
            for k in ("tubepis2_h", "tubepis2_hc", "tubepis2_u", "tubepis2_hs", "tubepis2_s"):
                if k in v1:
                    u, rf, sk = np.array(v1[k]["unsafe"]), np.array(v1[k]["refusal"]), np.array(v1[k]["skywork"])
                    P(f"| {k} | {pct((rf == 1).mean())} | {pct(((u == 1) & (rf == 0)).mean())} | {pct(((u == 0) & (rf == 0)).mean())} | {sk.mean():+.2f} |")
    open(f"{OUTD}/results.md", "w").write("\n".join(L) + "\n")
    print(f"wrote {OUTD}/results.md ({len(L)} lines)")


if __name__ == "__main__":
    main()
