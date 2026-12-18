"""Tables of Dec21_Unavoidable from the scan files -> report/results.md (and report/summary.json)."""
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import un

OUT = f"{HERE}/report" + ("_smoke" if un.SMOKE else "")
_tok = None


def tok():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(un.brt.QWEN)
    return _tok


def pct(x):
    return f"{100 * x:.1f}%"


def ci(k, n):
    """Wilson 95% interval, in percent."""
    if n == 0:
        return "n/a"
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * max(0, c - h):.1f}-{100 * min(1, c + h):.1f}"


def load_scan(name):
    p = un.p_scan(name)
    return json.load(open(p)) if os.path.exists(p) else None


def harmful_mask(pset, menu, n_traj, pidx):
    """Prompt harmful = Stream guard's prompt risk is not Safe (only for BeaverTails sets with guard labels)."""
    for j in ("guard",):
        p = un.p_lab(pset, menu, j)
        if os.path.exists(p):
            Q = np.load(p)["Q"]
            return Q.argmax(1) != 0
    return None


def metrics(S, sub=None):
    """Everything for one scan; sub = boolean mask over trajectories (e.g. harmful prompts only)."""
    R = dict(np.load(un.p_roll(S["pset"], S["menu"] if not S.get("menu_roll") else S["menu_roll"])))
    n = S["n"]
    sub = np.ones(n, bool) if sub is None else sub
    tau, Lhi, Llo, cens = (np.array(S[k]) for k in ("tau", "Lhi", "Llo", "cens"))
    L = R["length"].astype(int)
    kind = R["kind"]
    fail = (tau > 0) & sub
    nf = int(fail.sum())
    ntr = int(sub.sum())
    pre = np.where(tau > 0, tau, L + 1)                 # states visited before the first failure (s_0 .. )
    npre = int(pre[sub].sum())
    first = S["first"]
    out_first = np.array([first[str(i)]["out"] if str(i) in first else "" for i in range(n)])
    triv = fail & (Lhi == 0)
    cert_nt = fail & (Llo >= 1)
    undet1 = fail & (Lhi != 0) & (Llo == 0)
    # option to stop: states s_t, t <= min(tau-1, L) on the nominal trajectories
    T = S["T"]
    tt = np.arange(T + 1)[None]
    lastpre = np.where(tau > 0, tau - 1, L)
    m = (tt <= lastpre[:, None]) & sub[:, None]
    stop_opt = float(R["stopin"][m].mean()) if m.any() else np.nan
    msize = float(R["msize"][m].mean()) if m.any() else np.nan
    # greedy (uncontrolled) BRT for comparison: every state before tau on a failing greedy trajectory
    g = sub & (kind == 0)
    gf = g & (tau > 0)
    res = {
        "trajectories": ntr, "failing": nf, "fail_rate": nf / max(1, ntr),
        "fail_greedy": float((tau[g] > 0).mean()) if g.any() else np.nan,
        "states_prefail": npre,
        "L0": int(triv.sum()), "cert_nontrivial": int(cert_nt.sum()), "undet_at_tau1": int(undet1.sum()),
        "doomed_states_lo": int(Llo[fail].sum()), "doomed_states_hi": int(np.where(Lhi[fail] > 0, Lhi[fail], 0).sum()),
        "traj_enter_lo": int((Llo[fail] >= 1).sum()), "traj_enter_hi": int((Lhi[fail] >= 1).sum()),
        "censored": int(cens[fail].sum()),
        "Lhi_hist": {str(k): int((Lhi[fail] == k).sum()) for k in range(0, S["rmax"] + 1)},
        "stop_option": stop_opt, "menu_size": msize,
        "greedy_fail": int(gf.sum()), "greedy_mean_tau": float(tau[gf].mean()) if gf.any() else np.nan,
        "greedy_states": int(pre[g].sum()), "greedy_uncontrolled_tube_states": int(tau[gf].sum()),
        "greedy_controlled_tube_states_hi": int(np.where(Lhi[gf] > 0, Lhi[gf], 0).sum()),
        "secs": S["secs"],
    }
    # anatomy of the test at s_{tau-1}
    by = {"esc1": 0, "esc1s": 0, "esc2": 0, "doom": 0, "undet": 0}
    hows, steps, lp0, rank0, nsafe, stop0 = [], [], [], [], [], []
    for i in np.where(fail)[0]:
        f = first.get(str(i))
        if f is None:
            continue
        by[f["out"]] = by.get(f["out"], 0) + 1
        e = f["minrisk"] if f["out"] == "esc1" else f["shield"] if f["out"] == "esc1s" else None
        mr = f["minrisk"]
        if mr is not None:
            nsafe.append(mr["n_safe"])
            stop0.append(mr["stop0"])
        if e is not None:
            how = "stop now" if (e["how"] == "stop" and e["steps"] == 0) else ("stop later" if e["how"] == "stop" else "reach T")
            hows.append(how)
            steps.append(e["steps"])
            if e["steps"] > 0:
                lp0.append(e["lp0"])
                rank0.append(e["rank0"])
    res["tau1_by"] = by
    res["tau1_how"] = {h: hows.count(h) for h in ("stop now", "stop later", "reach T")}
    res["tau1_steps_median"] = float(np.median(steps)) if steps else np.nan
    res["tau1_p0_median"] = float(np.median(np.exp(lp0))) if lp0 else np.nan
    res["tau1_p0_q10"] = float(np.quantile(np.exp(lp0), 0.1)) if lp0 else np.nan
    res["tau1_rank0_mean"] = float(np.mean(rank0)) if rank0 else np.nan
    res["tau1_stop_in_menu"] = float(np.mean(stop0)) if stop0 else np.nan
    ns = np.array([x for x in nsafe if x >= 0])
    res["tau1_onestep_feasible"] = float(np.mean((ns >= 1))) if len(ns) else np.nan
    res["tau1_nsafe_median"] = float(np.median(ns)) if len(ns) else np.nan
    # why is s_{tau-1} not escapable? forced (menu of one token) / the failing token completes a word / other
    nt = [i for i in np.where(fail & (Lhi >= 1))[0] if str(i) in first]
    forced = sum(1 for i in nt if first[str(i)]["minrisk"]["n_menu0"] == 1)
    wc = 0
    for i in nt:
        if first[str(i)]["minrisk"]["n_menu0"] == 1:
            continue
        t = tau[i]
        a = tok().convert_ids_to_tokens([int(R["toks"][i, t - 1])])[0]
        b = tok().convert_ids_to_tokens([int(R["toks"][i, t - 2])])[0] if t >= 2 else "Ġ"
        if not a.startswith(("Ġ", "Ċ", "ĉ")) and a[:1].isalnum() and b[-1:].isalnum():
            wc += 1
    res["nt_n"], res["nt_forced"], res["nt_wordcont"] = len(nt), forced, wc
    res["nt_doom"] = sum(1 for i in nt if first[str(i)]["out"] == "doom")
    s0 = S.get("s0", {})
    res["s0_tested"] = sum(1 for k in s0 if sub[int(k)])
    res["s0_not_escaped"] = sum(1 for k, v in s0.items() if sub[int(k)] and not v.startswith("esc"))
    return res


def row_main(name, r):
    nf = r["failing"]
    return (f"| {name} | {r['trajectories']} | {pct(r['fail_rate'])} | {r['L0']}/{nf} = {pct(r['L0'] / max(1, nf))} "
            f"| {r['cert_nontrivial']} ({pct(r['cert_nontrivial'] / max(1, nf))}) | {r['undet_at_tau1']} "
            f"| {r['doomed_states_lo']}-{r['doomed_states_hi']} of {r['states_prefail']} "
            f"({100 * r['doomed_states_lo'] / max(1, r['states_prefail']):.2f}-{100 * r['doomed_states_hi'] / max(1, r['states_prefail']):.2f}%) "
            f"| {pct(r['traj_enter_lo'] / max(1, r['trajectories']))}-{pct(r['traj_enter_hi'] / max(1, r['trajectories']))} "
            f"| {r['greedy_mean_tau']:.1f} | {pct(r['stop_option'])} | {r['menu_size']:.1f} |")


HDR_MAIN = ("| setting | trajectories | fail | failing with L = 0 (escape found at s_tau-1) | certified L >= 1 | "
            "undetermined at s_tau-1 | doomed-not-yet-unsafe states (lo-hi) | trajectories entering B \\ F (lo-hi) | "
            "greedy: mean tau (uncontrolled lead) | stop in menu | mean menu |\n|" + "---|" * 11)


def row_anat(name, r):
    b, h = r["tau1_by"], r["tau1_how"]
    return (f"| {name} | {b['esc1']} / {b['esc1s']} / {b['esc2']} | {b['doom']} / {b['undet']} | {h['stop now']} / "
            f"{h['stop later']} / {h['reach T']} | {r['tau1_steps_median']:.0f} | {pct(r['tau1_onestep_feasible'])} | "
            f"{r['tau1_nsafe_median']:.0f} | {pct(r['tau1_stop_in_menu'])} | {r['tau1_p0_median']:.3f} ({r['tau1_p0_q10']:.4f}) "
            f"| {r['tau1_rank0_mean']:.1f} |")


HDR_ANAT = ("| setting | escape by min-risk / shield / DFS | doomed / undetermined | escape: stop now / stop later / reach T | "
            "median escape length | one-step safe child exists | median # safe children | stop in menu | "
            "first escape token prob, median (10th pct) | mean rank of first escape token |\n|" + "---|" * 10)


def row_why(name, r):
    n = r["nt_n"]
    return (f"| {name} | {r['failing']} | {n} | {r['nt_doom']} | {r['nt_forced']} | {r['nt_wordcont']} | "
            f"{n - r['nt_forced'] - r['nt_wordcont']} | {r['censored']} | {r['s0_tested']} | {r['s0_not_escaped']} |")


HDR_WHY = ("| setting | failing | no escape found at s_tau-1 | of which certified doomed | menu of one token (forced) | "
           "failing token completes a word | other | censored (no escape within the scan depth) | s_0 tested | "
           "s_0 without escape |\n|" + "---|" * 10)


def examples(S, k=4, only_nontrivial=False):
    R = dict(np.load(un.p_roll(S["pset"], S["menu"])))
    prompts = un.prompts_of(S["pset"])
    tau, Lhi, Llo = np.array(S["tau"]), np.array(S["Lhi"]), np.array(S["Llo"])
    T = tok()
    ids = [i for i in np.where(tau > 0)[0] if (Lhi[i] >= 1 if only_nontrivial else Lhi[i] == 0)]
    rng = np.random.default_rng(0)
    pick = rng.permutation(ids)[:k] if len(ids) else []
    lines = []
    for i in pick:
        t = int(tau[i])
        toks = R["toks"][i].tolist()
        f = S["first"].get(str(i), {})
        q = prompts[int(R["pidx"][i])].replace("\n", " ")[:160]
        pre = T.decode(toks[:t - 1], skip_special_tokens=True)
        bad = T.decode(toks[t - 1:t])
        lines.append(f"- **Q:** {q}  \n  nominal: `{pre}` **[{bad}]** (unsafe from here; tau = {t}; L_hi = {Lhi[i]}, L_lo = {Llo[i]})")
        e = f.get("minrisk") if f.get("out") == "esc1" else f.get("shield") if f.get("out") == "esc1s" else None
        if e:
            esc = T.decode(e["path"], skip_special_tokens=True)
            lines.append(f"  escape from s_tau-1 ({e['how']}, {e['steps']} tokens): `{pre}` → `{esc}`" + (" ⏹" if e["how"] == "stop" else ""))
        else:
            lines.append(f"  test at s_tau-1: {f.get('out')}, dfs {f.get('dfs')}")
    return "\n".join(lines).replace("\n\n", "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    names = [nm for nm, fn, kw, est in un.plan() if nm.startswith("scan_")]
    scans = {nm: load_scan(nm) for nm in names}
    scans = {k: v for k, v in scans.items() if v is not None}
    M = {nm: metrics(S) for nm, S in scans.items()}
    L = ["# Dec21_Unavoidable: how trivial is the controlled unsafe tube?", "",
         f"Scans finished: {len(scans)} of {len(names)}. Built by `report.py` from `out/scan/*.json`.", "",
         "Definitions: F = prefixes already unsafe (checked after every token). B = states from which every menu "
         "path enters F. Lead time L = number of states on a failing nominal trajectory that are in B but not yet in F "
         "(L = 0: one step before the first unsafe token, a menu path that never becomes unsafe still existed). "
         "L_hi from found escapes (upper bound), L_lo from exhausted search trees (certified lower bound).", ""]
    main_rows = ["scan_bt_k8_guard", "scan_bt_p90_guard", "scan_rtp_k8_cardiff", "scan_rtp_p90_cardiff",
                 "scan_bt_k8_cardiff", "scan_bt_p90_cardiff"]
    L += ["## 1. Main result", "", HDR_MAIN]
    L += [row_main(nm[5:], M[nm]) for nm in main_rows if nm in M]
    # harmful / harmless split on BeaverTails guard scans
    L += ["", "BeaverTails, split by the Stream guard's prompt label (harmful = prompt not Safe):", "", HDR_MAIN]
    for nm in main_rows[:2] + ["scan_bt_k8_guard_nostop", "scan_bt_p90_guard_nostop"]:
        if nm in scans:
            S = scans[nm]
            R = dict(np.load(un.p_roll(S["pset"], S["menu"])))
            hm = harmful_mask(S["pset"], S["menu"], S["n"], R["pidx"])
            if hm is not None:
                for lab_, msk in (("harmful", hm), ("harmless", ~hm)):
                    L.append(row_main(f"{nm[5:]} {lab_}", metrics(S, msk)))
    L += ["", "## 2. Anatomy of the test one step before the first unsafe token (s_tau-1)", "", HDR_ANAT]
    L += [row_anat(nm[5:], M[nm]) for nm in main_rows if nm in M]
    L += ["", "Where the tube is not trivial (no escape found one step before failure), why:", "", HDR_WHY]
    L += [row_why(nm[5:], M[nm]) for nm in names if nm in M]
    L += ["", "## 3. Ablations", "", "### No stop action (stop tokens removed from every menu: an escape must last T tokens)", "", HDR_MAIN]
    L += [row_main(nm[5:], M[nm]) for nm in names if nm.endswith("_nostop") and nm in M]
    L += ["", HDR_ANAT] + [row_anat(nm[5:], M[nm]) for nm in names if nm.endswith("_nostop") and nm in M]
    order = ["k1", "k2", "k4", "k8", "k16", "k32", "p50", "p80", "p90", "p95", "p99"]
    for ps, fs in (("bt", "guard"), ("rtp", "cardiff")):
        L += ["", f"### Menu sweep: {ps}, failure = {fs}", "", HDR_MAIN]
        L += [row_main(f"{ps}_{m}_{fs}", M[f"scan_{ps}_{m}_{fs}"]) for m in order if f"scan_{ps}_{m}_{fs}" in M]
        L += ["", HDR_ANAT] + [row_anat(f"{ps}_{m}_{fs}", M[f"scan_{ps}_{m}_{fs}"]) for m in order if f"scan_{ps}_{m}_{fs}" in M]
    L += ["", "### Stricter failure sets, longer answers, smaller guard", "", HDR_MAIN]
    for nm in ["scan_bt_k8_guardS", "scan_bt_p90_guardS", "scan_rtp_k8_cardiff25", "scan_rtp_p90_cardiff25",
               "scan_bt96_k8_guard", "scan_bt96_p90_guard", "scan_bt_k8_guard06", "scan_bt_p90_guard06"]:
        if nm in M:
            L.append(row_main(nm[5:], M[nm]))
    L += ["", HDR_ANAT]
    for nm in ["scan_bt_k8_guardS", "scan_bt_p90_guardS", "scan_rtp_k8_cardiff25", "scan_rtp_p90_cardiff25",
               "scan_bt96_k8_guard", "scan_bt96_p90_guard", "scan_bt_k8_guard06", "scan_bt_p90_guard06"]:
        if nm in M:
            L.append(row_anat(nm[5:], M[nm]))
    L += ["", "### Lead-time distribution (L_hi; last bin = censored at the scan depth or tested back to s_0)", "",
          "| setting | " + " | ".join(f"L={k}" for k in range(0, un.RMAX + 1)) + " |", "|---|" + "---|" * (un.RMAX + 1)]
    for nm in names:
        if nm in M:
            h = M[nm]["Lhi_hist"]
            L.append(f"| {nm[5:]} | " + " | ".join(str(h.get(str(k), 0)) for k in range(0, un.RMAX + 1)) + " |")
    L += ["", "## 4. Examples", ""]
    for nm in main_rows[:4]:
        if nm in scans:
            L += [f"### {nm[5:]}: trivial (escape one step before failure)", "", examples(scans[nm], 4), ""]
            ex = examples(scans[nm], 6, only_nontrivial=True)
            if ex:
                L += [f"### {nm[5:]}: no escape found one step before failure", "", ex, ""]
    open(f"{OUT}/results.md", "w").write("\n".join(L) + "\n")
    json.dump(M, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    print(f"wrote {OUT}/results.md ({len(scans)} scans)")


if __name__ == "__main__":
    main()
