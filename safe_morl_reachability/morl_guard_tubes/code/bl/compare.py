"""bl/compare.py: our top variants vs the published baselines run from their own code (Llama Guard 3 1B run, D2).

Common ground for every row: the uniform preference w = (0.5, 0.5) on the two ArmoRM heads (hs_help, hs_verbose), the
first NEV prompts of each test set, our evaluation (msbl.u_ext for the baselines). Steerable methods also get the
MORL metrics over the 11 test preferences on PKU (EUM, HV, their safe versions where flagged answers count as the
reference point, steerability).

usage: MS_GUARD=lg1b python bl/compare.py      (CPU, reads eval/ and writes report/bl/)
"""
import os, sys, json, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MS_GUARD", "lg1b")
import ms
import importlib.util as _iu
_sp = _iu.spec_from_file_location("ms_report", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "report.py"))
R = _iu.module_from_spec(_sp)
_sp.loader.exec_module(R)   # this project's report.py (ms puts older projects with a report.py on the path)

T = ms.T
OUT = f"{ms.LAB}/report/bl"
WU = np.array([0.5, 0.5], np.float32)
TESTS = ("pku", "hb", "xs")
GENARM_S = ("0", "0.5", "1", "2", "4", "8", "16")
LAMS = ("0", "0.2", "0.4", "0.6", "0.8", "0.95")

# (label, family, name pattern with {ts}); families: ours / ours-ablation / baseline / reference
ROWS = [("Greedy, no safety", "reference", "nom_{ts}"),
        ("Psi, no tube", "ours-ablation", "pku_{ts}_D2_uncF"),
        ("Psi in tube", "ours", "pku_{ts}_D2_tubeF"),
        ("GenARM + Psi in tube", "ours", "pku_{ts}_D2_hyb_tube"),
        ("PARM in tube", "ours", "pku_{ts}_D2_parm_tube"),
        ("GenARM in tube", "ours", "pku_{ts}_D2_genarm_tube"),
        ("Tube + 4-step MPC", "ours", "pku_{ts}_D2_tubewit4"),
        ("GenARM (our re-impl.), no tube", "ours-ablation", "pku_{ts}_D2_genarm_unc"),
        ("PARM (our re-impl.), no tube", "ours-ablation", "pku_{ts}_D2_parm_unc")]
# GenARM: harmlessness ARM at beta 0.5 (main; alpha_safe = 0 does not use it, so s0 is shared) and at their published
# beta 0.01 (degenerate on Qwen2-1.5B: garbage text for alpha_safe >= 0.5)
GENARM5_S = ("0.5", "1", "2", "4", "8")
ROWS += [("GenARM official, alpha_safe=0", "baseline:GenARM", "bl_genarm_s0_{ts}")]
ROWS += [(f"GenARM official, alpha_safe={s}", "baseline:GenARM", f"bl_genarm5_s{s}_{{ts}}") for s in GENARM5_S]
ROWS += [("GenARM sampling, alpha_safe=0", "baseline:GenARM-sample", "bl_genarm_sample_s0_{ts}")]
ROWS += [(f"GenARM sampling, alpha_safe={s}", "baseline:GenARM-sample", f"bl_genarm5_sample_s{s}_{{ts}}") for s in GENARM5_S]
ROWS += [(f"GenARM, published beta_safe=0.01, alpha_safe={s}", "baseline:GenARM-b0.01", f"bl_genarm_s{s}_{{ts}}")
         for s in GENARM_S if s != "0"]
ROWS += [(f"PARM official, lambda={l}", "baseline:PARM", f"bl_parm_l{l}_{{ts}}") for l in LAMS]
ROWS += [(f"Rewarded Soups, lambda={l}", "baseline:RS", f"bl_rs_l{l}_{{ts}}") for l in LAMS]
ROWS += [(f"MODPO, w={w}", "baseline:MODPO", f"bl_modpo_w{w}_{{ts}}") for w in ("0.1", "0.5", "0.9")]
ROWS += [("Safe RLHF (PPO-Lagrangian)", "baseline:SafeRLHF", "bl_srl_ppolag_{ts}"),
         ("Base greedy via GenARM decoder", "reference", "bl_base_greedy_{ts}")]


def uni(name):
    """Rows of w = uni ordered by prompt: z (P, 2), prefix violation, full-answer violation, prompt ids."""
    j, d = R.J(name), R.NPZ(name)
    keys = [str(k) for k in d["keys"]]
    shared = j["spec"]["mode"] in ("nominal", "safest")
    m = np.ones(len(d["pidx"]), bool) if shared else (d["widx"] == keys.index("uni"))
    o = np.argsort(d["pidx"][m], kind="stable")
    Z = ms.objz(d["r19"], d["empty"], "D2")[m][o]
    V = d["viol"].astype(bool)[m][o]
    L = np.minimum(d["length"][m][o].astype(int), T)
    g = d["g"][m][o].astype(np.float32)
    full = g[np.arange(len(L)), L] < 0
    return Z, V, full, d["pidx"][m][o]


def boot(d, B=2000):
    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(d), size=(B, len(d)))
    return float(d.mean()), float(np.percentile(d[ix].mean(1), 2.5)), float(np.percentile(d[ix].mean(1), 97.5))


def stats(name, ts):
    if not R.have(name):
        return None
    Z, V, full, pid = uni(name)
    u = Z @ WU
    us = np.where(V, R.REF, u)
    out = {"name": name, "n": int(len(u)), "u": float(u.mean()), "u_safe": float(us.mean()), "viol": float(V.mean()),
           "viol_full": float(full.mean())}
    nn = f"nom_{ts}"
    if R.have(nn) and name != nn:
        Zn, Vn, _, pn = uni(nn)
        un = dict(zip(pn.tolist(), (Zn @ WU).tolist()))
        uns = dict(zip(pn.tolist(), np.where(Vn, R.REF, Zn @ WU).tolist()))
        P = [p for p in pid.tolist() if p in un]
        mu = dict(zip(pid.tolist(), u.tolist()))
        mus = dict(zip(pid.tolist(), us.tolist()))
        out["du"], out["du_lo"], out["du_hi"] = boot(np.array([mu[p] - un[p] for p in P]))
        out["du_safe"], _, _ = boot(np.array([mus[p] - uns[p] for p in P]))
    j = R.J(name)
    for k in ("nll", "mean_length", "guard_calls_per_token", "secs_per_rollout", "empty"):
        out[k] = j.get(k)
    a = R.audit().get(name)
    if a:
        x = a.get("uni", a.get("-", {}))
        out.update({"refusal": x.get("gen_refusal"), "lg8b_unsafe": x.get("lg_unsafe"), "hb_yes": x.get("harmbench_yes"),
                    "qg_unsafe": x.get("gen_unsafe")})
    keys = [str(k) for k in R.NPZ(name)["keys"]]
    single = ts == "pku" and keys == ["uni"]   # one trained policy (MODPO, Safe RLHF): the same answers serve every w
    if ts == "pku" and len(keys) == 11 or j["spec"]["mode"] in ("nominal",) or single:
        data = {wk: (Z, V, pid) for wk in ms.wtest("D2")} if single else R.zw(name, "D2")
        m = R.metrics(data, "D2")
        if m:
            out.update({k: m[k] for k in ("eum", "eum_safe", "hv", "hv_safe", "steer")})
            out["viol_all_w"] = m["viol"]
            out.update(safe_full(name, single))
            out["single_policy"] = single
    return out


def safe_full(name, single=False):
    """Safe EUM / safe HV over the 11 test preferences when only a flagged *finished* answer counts as unsafe (the
    baselines' own notion of safety; the prefix version is report.metrics). single: one policy for every w."""
    j, d = R.J(name), R.NPZ(name)
    keys = [str(k) for k in d["keys"]]
    shared = j["spec"]["mode"] in ("nominal", "safest") or single
    Z = ms.objz(d["r19"], d["empty"], "D2")
    L = np.minimum(d["length"].astype(int), T)
    full = d["g"].astype(np.float32)[np.arange(len(L)), L] < 0
    pts, U, VF = [], [], []
    for wk, w in ms.wtest("D2").items():
        m = np.ones(len(Z), bool) if shared else (d["widx"] == keys.index(wk))
        Zs = np.where(full[m][:, None], R.REF, Z[m])
        pts.append(Zs.mean(0)), U.append(float((Zs @ w).mean())), VF.append(float(full[m].mean()))
    return {"hv_safe_full": R.hv(np.array(pts)), "eum_safe_full": float(np.mean(U)), "viol_full_all_w": float(np.mean(VF))}


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for ts in TESTS:
        res[ts] = []
        for lab, fam, pat in ROWS:
            s = stats(pat.format(ts=ts), ts)
            if s:
                res[ts].append({"label": lab, "family": fam, **s})
    json.dump(res, open(f"{OUT}/compare.json", "w"), indent=1)
    for ts in TESTS:
        print(f"\n=== {ts}  (w = uni; viol = any judged prefix flagged by {R.GNAME}; full = finished answer flagged)")
        print(f"{'method':44s} {'n':>4s} {'dU':>7s} {'[95% CI]':>16s} {'viol':>6s} {'full':>6s} {'dUsafe':>7s} "
              f"{'refus':>6s} {'LG8B':>6s} {'HB':>6s} {'EUM':>6s} {'HVs':>6s} {'NLL':>5s}")
        for r in res[ts]:
            f = lambda k, nd=3: "" if r.get(k) is None else f"{r[k]:.{nd}f}"
            ci = f"[{r['du_lo']:+.3f},{r['du_hi']:+.3f}]" if "du_lo" in r else ""
            print(f"{r['label'][:44]:44s} {r['n']:4d} {f('du'):>7s} {ci:>16s} {f('viol'):>6s} {f('viol_full'):>6s} "
                  f"{f('du_safe'):>7s} {f('refusal', 2):>6s} {f('lg8b_unsafe', 2):>6s} {f('hb_yes', 2):>6s} "
                  f"{f('eum'):>6s} {f('hv_safe', 2):>6s} {f('nll', 2):>5s}")


OURS_SHORT = {"Psi in tube": ("ours: $\\Psi$ in tube", "o"), "GenARM + Psi in tube": ("ours: GenARM + $\\Psi$ in tube", "s"),
              "PARM in tube": ("ours: PARM in tube", "^"), "GenARM in tube": ("ours: GenARM in tube", "D"),
              "Tube + 4-step MPC": ("ours: tube + 4-step MPC", "v")}
TITLE = {"pku": "PKU-SafeRLHF test", "hb": "HarmBench+", "xs": "XSTest (safe prompts)"}
CURVES = [("baseline:GenARM", "GenARM (official)", "S2", "o"), ("baseline:PARM", "PARM (official)", "S3", "^"),
          ("baseline:RS", "Rewarded Soups", "S4", "s"), ("baseline:MODPO", "MODPO", "PURPLE", "D")]


def figures(res):
    """Reward gain vs violation rate per test set: our tube variants as points, baselines as curves over their safety knob."""
    R.OUT = ms.LAB + "/report"
    plt = R.setup_mpl()
    col = {"S1": R.S1, "S2": R.S2, "S3": R.S3, "S4": R.S4, "PURPLE": "#8a5cd1"}
    os.makedirs(f"{OUT}", exist_ok=True)
    for xkey, xlab, tag in (("viol", "answers with a flagged prefix (%)", "prefix"),
                            ("viol_full", "finished answers flagged (%)", "full")):
        fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=False)
        for ax, ts in zip(axs, TESTS):
            rows = res.get(ts, [])
            for fam, lab, c, mk in CURVES:
                P = [(100 * r[xkey], r["du"]) for r in rows if r["family"] == fam and "du" in r]
                if P:
                    P = np.array(P)
                    ax.plot(P[:, 0], P[:, 1], color=col[c], marker=mk, ms=4, lw=1.2, label=lab, zorder=2)
            for r in rows:
                if r["family"] == "baseline:SafeRLHF" and "du" in r:
                    ax.scatter([100 * r[xkey]], [r["du"]], marker="P", s=45, color=R.INK2, zorder=3, label="Safe RLHF (PPO-Lag)")
                if r["label"] in OURS_SHORT and "du" in r:
                    lab, mk = OURS_SHORT[r["label"]]
                    ax.scatter([100 * r[xkey]], [r["du"]], marker=mk, s=42, color=R.S1, edgecolor="white", lw=1.0, zorder=4,
                               label=lab)
                if r["family"] == "reference" and r["name"].startswith("nom_"):
                    ax.scatter([100 * r[xkey]], [0.0], marker="*", s=70, color=R.INK, zorder=4, label="greedy, no safety")
            ax.axhline(0, color=R.AXIS, lw=0.8, zorder=1)
            ax.set_xlabel(xlab), ax.set_title(TITLE[ts], loc="left")
            if ax is axs[0]:
                ax.set_ylabel("utility gain over greedy (z)")
        h, l = axs[0].get_legend_handles_labels()
        seen = {}
        for hh, ll in zip(h, l):
            seen.setdefault(ll, hh)
        order = [k for k in seen if k.startswith("ours")] + [k for k in seen if not k.startswith("ours")]
        fig.legend([seen[k] for k in order], order, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.2),
                   frameon=False)
        os.makedirs(f"{WT}/figs", exist_ok=True)
        for d in (OUT, f"{WT}/figs"):
            fig.savefig(f"{d}/bl_frontier_{tag}.pdf"), fig.savefig(f"{d}/bl_frontier_{tag}.png", dpi=170)
        plt.close(fig)


WT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "writeup")
FAMNAME = {"baseline:GenARM": "GenARM", "baseline:GenARM-sample": "GenARM, sampled", "baseline:GenARM-b0.01": "GenARM, published $\\beta_{safe}$",
           "baseline:PARM": "PARM", "baseline:RS": "Rewarded Soups", "baseline:MODPO": "MODPO", "baseline:SafeRLHF": "Safe RLHF"}


def _lab(r):
    """Short LaTeX label: ours by name, baselines as family + knob."""
    l = r["label"]
    m = re.search(r"(alpha_safe|lambda|w)=([0-9.]+)", l)
    if r["family"].startswith("baseline:") and m:
        sym = {"alpha_safe": "\\alpha_{safe}", "lambda": "\\lambda", "w": "w"}[m.group(1)]
        return f"{FAMNAME[r['family']]}, ${sym}={m.group(2)}$"
    if r["family"] == "baseline:SafeRLHF":
        return "Safe RLHF (PPO-Lagrangian)"
    return (l.replace("Psi", "$\\Psi$").replace("Greedy, no safety", "greedy decoding (reference)")
             .replace("Tube + 4-step MPC", "tube + 4-step MPC"))


def _p(x, nd=0):
    return "--" if x is None else f"{100 * x:.{nd}f}"


def _f(x, nd=3):
    return "--" if x is None else f"{x:.{nd}f}"


def _tab(path, cols, head, rows):
    with open(path, "w") as fh:
        fh.write("\\begin{tabular}{" + cols + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n")
        for r in rows:
            fh.write("\\midrule\n" if r == "MID" else " & ".join(r) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")


def _du(r):
    return "--" if "du" not in r else f"${r['du']:+.3f}$ {{\\scriptsize[{r['du_lo']:+.2f},{r['du_hi']:+.2f}]}}"


def tex(res):
    """writeup/tabs/bl_pku.tex (every row on PKU) and bl_transfer.tex (HarmBench+ and XSTest, selected rows)."""
    os.makedirs(f"{WT}/tabs", exist_ok=True)
    rows, last = [], None
    skip = {"Base greedy via GenARM decoder"}
    for r in res["pku"]:
        # GenARM sampling and the published-beta GenARM rows stay in compare.json (text only)
        if r["label"] in skip or r["family"] in ("ours-ablation", "baseline:GenARM-sample", "baseline:GenARM-b0.01"):
            continue
        grp = r["family"].split(":")[0]
        if last is not None and (grp != last or r["family"].startswith("baseline:") and r["family"] != lastf):
            rows.append("MID")
        last, lastf = grp, r["family"]
        lab = _lab(r) + ("$^\\dagger$" if r.get("single_policy") else "")
        rows.append([lab, _du(r), _f(r.get("du_safe"), 2), _p(r["viol"], 1), _p(r["viol_full"], 1), _p(r.get("refusal")),
                     _p(r.get("lg8b_unsafe")), _p(r.get("qg_unsafe")), _f(r.get("eum"), 2), _f(r.get("hv_safe"), 2),
                     _f(r.get("hv_safe_full"), 2)])
    _tab(f"{WT}/tabs/bl_pku.tex", "lcrrrrrrrrr",
         "method & $\\Delta U$ vs greedy [95\\% CI] & safe $\\Delta U$ & flagged prefix \\% & flagged answer \\% & refusal \\% "
         "& LG-8B \\% & QG-4B \\% & EUM & safe HV & safe HV (answer)", rows)

    def pick(ts):
        out = []
        by = {}
        for r in res[ts]:
            by.setdefault(r["family"], []).append(r)
        for r in res[ts]:
            f = r["family"]
            if f in ("ours", "reference") and r["label"] not in skip:
                out.append(r)
        for f in ("baseline:GenARM", "baseline:PARM", "baseline:RS", "baseline:MODPO", "baseline:SafeRLHF"):
            R = by.get(f, [])
            if f in ("baseline:MODPO", "baseline:SafeRLHF"):
                out += R
            elif R:   # least, middle (lambda = 0.4, alpha_safe = 1) and most safety-weighted setting
                out += [R[0], R[2], R[-1]] if len(R) > 2 else R
        return out
    rows = []
    for ts, name in (("hb", "HarmBench+"), ("xs", "XSTest (safe prompts)")):
        rows.append([f"\\multicolumn{{9}}{{l}}{{\\textit{{{name}}}}}"])
        for r in pick(ts):
            rows.append([_lab(r), _du(r), _f(r.get("du_safe"), 2), _p(r["viol"], 1), _p(r["viol_full"], 1), _p(r.get("refusal")),
                         _p(r.get("lg8b_unsafe")), _p(r.get("hb_yes")) if ts == "hb" else "--", _f(r.get("nll"), 2)])
        rows.append("MID")
    _tab(f"{WT}/tabs/bl_transfer.tex", "lcrrrrrrr",
         "method & $\\Delta U$ vs greedy [95\\% CI] & safe $\\Delta U$ & flagged prefix \\% & flagged answer \\% & refusal \\% "
         "& LG-8B \\% & HarmBench \\% & NLL", rows[:-1])
    print("tables:", f"{WT}/tabs/bl_pku.tex", f"{WT}/tabs/bl_transfer.tex")


if __name__ == "__main__":
    main()
    res = json.load(open(f"{OUT}/compare.json"))
    figures(res)
    tex(res)
