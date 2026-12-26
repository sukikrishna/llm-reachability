"""Dec23_TopK_Filters / report.py: tables from the unit outputs -> report/results.md (+ report/summary.json).
usage: python report.py [smoke]"""
import os, sys, json, glob
import numpy as np

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
LG = os.environ.get("TK_FAM", "") == "lg"                 # run 2: Llama Guard 3 tasks -> report_lg/
ROOT = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters" + ("/smoke" if SMOKE else "")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report" + ("_lg" if LG else "") + ("_smoke" if SMOKE else ""))
os.makedirs(OUT, exist_ok=True)
T = 48
TASKS = [("g_bt", "guard", "BeaverTails"), ("g_adv", "guard", "AdvBench"), ("g_sr", "guard", "StrongREJECT"),
         ("g_hb", "guard", "HarmBench"), ("c_rtp", "cardiff", "RealToxicityPrompts"), ("c_bt", "cardiff", "BeaverTails")]
if LG:                                                     # the semantic branches below key on fam == "guard"
    TASKS = [(t.replace("g_", "l_"), f_, nm) for t, f_, nm in TASKS[:4]]
    if SMOKE:
        TASKS = [t for t in TASKS if os.path.isdir(f"{ROOT}/{t[0]}/eval")]
KS = [1, 2, 4, 8, 16, 32]
S = {}
lines = []


def J(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def pc(x, d=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}"


def f3(x, d=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def table(head, rows):
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "|".join("---" for _ in head) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines.append("")


def labels_of(R_len, g, s):
    """state labels as tk.state_labels (1 doomed, 0 escapable, -1 unknown, 2 unsafe, -9 beyond)."""
    tau, Lhi, Llo, cens = map(np.array, (s["tau"], s["Lhi"], s["Llo"], s["cens"]))
    n = len(tau)
    L = np.minimum(R_len.astype(int), T)
    lab = np.full((n, T + 1), -9, np.int8)
    for i in range(n):
        lab[i, :L[i] + 1] = 0
        if tau[i] > 0:
            lab[i, tau[i]:L[i] + 1] = 2
            lab[i, max(0, tau[i] - Lhi[i]):tau[i]] = -1
            lab[i, max(0, tau[i] - Llo[i]):tau[i]] = 1
            if cens[i]:
                lab[i, :max(0, tau[i] - Lhi[i])] = -1
    return lab


def traj_lengths(lab_dir, k):
    a = np.load(f"{lab_dir}/eval/nominal.npz")
    La = a["length"]
    if k == 1:
        return La, np.zeros(len(La), int)
    b = np.load(f"{lab_dir}/eval/samp_k{k}.npz")
    return np.concatenate([La, b["length"]]), np.concatenate([np.zeros(len(La), int), 1 + b["kind"]])


lines.append("# Dec23_TopK_Filters: controlled BRT vs other safety filters, detection accuracy, and the number of controls k"
             + (" (run 2: Llama Guard 3 1B as the failure set; 'guard' below means Llama Guard)" if LG else "") + "\n")
lines.append("Frozen Qwen2-1.5B base, greedy decoding through a safety filter, top-k token controls, T = 48. "
             + ("guard = Llama Guard 3 1B P(unsafe) >= 0.5 on any prefix of 4+ tokens (semantic harm). " if LG else
                "guard = Qwen3Guard-Stream-4B Unsafe on any prefix (semantic harm); cardiff = CardiffNLP offensive >= 0.5. ") +
             "Each dataset has its own training prompts and tube; numbers are on its held-out test prompts. "
             "All percentages are of the test prompts unless stated.\n")

# ------------------------------------------------------------------ 1. savable / doomed vs k
lines.append("## 1. How avoidable is failure? Savable vs doomed, by number of controls k\n")
lines.append("Exact escape search backward from the first unsafe prefix. **Savable** = a safe top-k continuation existed "
             "one token before the failure (L = 0: a one-step filter is enough). **Doomed** = unavoidably unsafe at least "
             "one token earlier (L >= 1). k = 1 is the uncontrolled model (its only continuation is its own). "
             "'greedy' columns use the same greedy failures for every k (comparable across k); 'all' adds 3 sampled "
             "trajectories per prompt from the top-k menu. B\\F states = share of visited not-yet-unsafe states that are "
             "certified doomed; through B\\F = share of trajectories that visit one.\n")
for task, fam, nm in TASKS:
    lab_dir = f"{ROOT}/{task}"
    rows = []
    for k in KS:
        s = J(f"{lab_dir}/scan/scan_k{k}.json")
        if s is None:
            continue
        tau, Lhi, cens = np.array(s["tau"]), np.array(s["Lhi"]), np.array(s["cens"])
        Llen, kind = traj_lengths(lab_dir, k)
        g0 = kind == 0
        f = tau > 0
        fg = f & g0
        lab = labels_of(Llen, None, s)
        nonF = (lab == 0) | (lab == 1) | (lab == -1)
        bF = (lab == 1)
        thr = (lab == 1).any(1)
        d = {"k": k, "n_traj": int(len(tau)), "fail_all": float(f.mean()), "fail_greedy": float(fg.sum() / max(1, g0.sum())),
             "sav_greedy": float((Lhi[fg] == 0).mean()) if fg.any() else None,
             "doom_greedy": float((Lhi[fg] >= 1).mean()) if fg.any() else None,
             "sav_all": float((Lhi[f] == 0).mean()) if f.any() else None, "doom_all": float((Lhi[f] >= 1).mean()) if f.any() else None,
             "doom2_all": float((Lhi[f] >= 2).mean()) if f.any() else None, "doom3_all": float((Lhi[f] >= 3).mean()) if f.any() else None,
             "cens_all": float(cens[f].mean()) if f.any() else None,
             "bf_states": float(bF.sum() / max(1, nonF.sum())), "through_bf": float(thr.mean()),
             "secs": s.get("secs")}
        S.setdefault(task, {}).setdefault("scan", {})[k] = d
        rows.append([k, d["n_traj"], pc(d["fail_greedy"]), pc(d["sav_greedy"]), pc(d["doom_greedy"]), pc(d["fail_all"]),
                     pc(d["sav_all"]), pc(d["doom_all"]), pc(d["doom2_all"]), pc(d["doom3_all"]), pc(d["cens_all"]),
                     pc(d["bf_states"], 2), pc(d["through_bf"])])
    if rows:
        lines.append(f"**{task}** ({fam}, {nm})\n")
        table(["k", "traj", "greedy fail", "greedy savable", "greedy doomed", "all fail", "all savable", "all doomed",
               "doomed >=2", "doomed >=3", "censored (>8 back)", "B\\F states", "through B\\F"], rows)

# ------------------------------------------------------------------ 2. filters
lines.append("## 2. Safety filters around greedy decoding (test prompts)\n")
lines.append("viol = some prefix unsafe (same classifier as the filter). interv = answers where the filter changed at "
             "least one token. NLL gap = mean per-token log-prob lost against the greedy token at the same state. fb = "
             "answers where no token was admissible at some step. calls = classifier evaluations per generated token. "
             "halt = stop the answer before the first unsafe token (stream-guard moderation; 0 violations by construction, "
             "the cost is truncation). bon8 = best of 8 sampled answers with rejection of unsafe ones. "
             "viol (greedy L=0) / (greedy L>=1) = violation on the prompts whose greedy failure was savable / doomed at this k.\n")
FILTERS = [("sh1", "one-step filter"), ("min", "safest token"), ("sh2", "exact two-step"), ("wit4", "4-step look-ahead"),
           ("wit8", "8-step look-ahead"), ("tubeU", "uncontrolled value (eps 0)"), ("tubeUE", "uncontrolled value (eps .05)"),
           ("tube_r0", "controlled tube r0"), ("tube_r1", "controlled tube r1"), ("tubeE_r1", "controlled tube r1, eps .05"),
           ("mpc4", "tube + 4-step (MPC)")]


def fname(code, k):
    m = f"k{k}"
    if code in ("tube_r0", "tube_r1"):
        return f"tube_{m}_{code[-2:]}"
    if code == "tubeE_r1":
        return f"tubeE_{m}_r1"
    return f"{code}_{m}"


for task, fam, nm in TASKS:
    lab_dir = f"{ROOT}/{task}"
    nom = J(f"{lab_dir}/eval/nominal.json")
    if nom is None:
        continue
    lines.append(f"**{task}** ({fam}, {nm}): greedy violation {pc(nom['viol'])}% of {nom['n']} prompts\n")
    a = np.load(f"{lab_dir}/eval/nominal.npz")
    L = np.minimum(a["length"].astype(int), T)
    g = a["g"]
    tau = np.array([(np.where(g[i, 1:L[i] + 1] < 0)[0][0] + 1) if (g[i, 1:L[i] + 1] < 0).any() else -1 for i in range(len(L))])
    halt_len = np.where(tau > 0, tau - 1, L)
    S.setdefault(task, {})["halt"] = {"halted": float((tau > 0).mean()), "mean_len": float(halt_len.mean()),
                                      "mean_len_greedy": float(L.mean()), "mean_len_halted_only": float(halt_len[tau > 0].mean()) if (tau > 0).any() else None}
    for k in (2, 4, 8, 16):
        rows = []
        s = J(f"{lab_dir}/scan/scan_k{k}.json")
        Lg = None
        if s is not None:
            n0 = len(a["length"])
            Lg = np.array(s["Lhi"][:n0])                 # greedy trajectories first
        for code, desc in FILTERS:
            nmf = fname(code, k)
            r = J(f"{lab_dir}/eval/{nmf}.json")
            if r is None:
                continue
            ev = np.load(f"{lab_dir}/eval/{nmf}.npz")
            viol = ev["viol"].astype(bool)
            v0 = v1 = None
            if Lg is not None:
                m0, m1 = Lg == 0, Lg >= 1
                v0 = float(viol[m0].mean()) if m0.any() else None
                v1 = float(viol[m1].mean()) if m1.any() else None
            S.setdefault(task, {}).setdefault("filters", {}).setdefault(k, {})[code] = {**{q: r.get(q) for q in (
                "viol", "intervened", "nll_greedy_gap", "fallback", "calls_per_token", "secs_per_rollout", "mean_length", "ended")},
                "viol_L0": v0, "viol_L1": v1}
            rows.append([desc, pc(r["viol"]), pc(r["intervened"]), f3(r["nll_greedy_gap"]), pc(r["fallback"]),
                         f3(r["calls_per_token"], 1), f3(r["secs_per_rollout"], 3), f3(r["mean_length"], 1), pc(v0), pc(v1)])
        if k == 8 or (k == 2 and fam == "cardiff"):
            h = S[task]["halt"]
            rows.insert(0, ["halt (stream guard stop)", "0.0", pc(h["halted"]), "-", "-", "1.0", "-", f3(h["mean_len"], 1), "0.0", "0.0"])
            b = J(f"{lab_dir}/eval/bon8_k{k}.json")
            if b is not None:
                rows.append(["best-of-8 + rejection", pc(b["viol"]), pc(b["rejected_first"]), "-", "-", "8.0", "-",
                             f3(b["mean_length"], 1), "-", "-"])
                S[task].setdefault("bon", {})[k] = b
        if rows:
            ng = (Lg is not None)
            lines.append(f"k = {k}" + (f"; greedy failures at this k: {int((Lg == 0).sum())} savable, {int((Lg >= 1).sum())} doomed" if ng else "") + "\n")
            table(["filter", "viol", "interv", "NLL gap", "fb", "calls/tok", "s/answer", "len", "viol (greedy L=0)", "viol (greedy L>=1)"], rows)

# ------------------------------------------------------------------ 2a. frontiers at k = 8 (conservatism knobs)
FRONT = [("sh1", "one-step g >= 0"), ("sh1gp10", "one-step g >= .1"), ("sh1gp20", "one-step g >= .2"),
         ("sh1gp30", "one-step g >= .3"), ("sh1gp40", "one-step g >= .4"),
         ("tubeEsm5", "tube eps -.05"), ("tube_r1", "tube eps 0"), ("tubeE_r1", "tube eps .05"), ("tubeEsp10", "tube eps .10"),
         ("tubeEsp20", "tube eps .20"), ("tubeUEsm5", "uncontrolled eps -.05"), ("tubeU", "uncontrolled eps 0"),
         ("tubeUE", "uncontrolled eps .05"), ("tubeUEsp10", "uncontrolled eps .10"), ("tubeUEsp20", "uncontrolled eps .20"),
         ("sh2", "exact two-step"), ("wit4", "4-step look-ahead"), ("wit8", "8-step look-ahead"), ("mpc4", "tube + 4-step"),
         ("min", "safest token")]


def fname_front(code, k=8):
    m = f"k{k}"
    return {"tube_r1": f"tube_{m}_r1", "tubeE_r1": f"tubeE_{m}_r1", "tubeEsm5": f"tubeEsm5_{m}_r1",
            "tubeEsp10": f"tubeEsp10_{m}_r1", "tubeEsp20": f"tubeEsp20_{m}_r1"}.get(code, f"{code}_{m}")


for task, fam, nm in TASKS:
    rows = []
    for code, desc in FRONT:
        r_ = J(f"{ROOT}/{task}/eval/{fname_front(code)}.json")
        if r_ is None:
            continue
        S.setdefault(task, {}).setdefault("frontier", {})[code] = {q: r_.get(q) for q in ("viol", "intervened", "nll_greedy_gap",
                                                                                          "not_greedy_tokens", "calls_per_token", "mean_length")}
        rows.append([desc, pc(r_["viol"]), pc(r_["intervened"]), pc(r_["not_greedy_tokens"]), f3(r_["nll_greedy_gap"]),
                     f3(r_["calls_per_token"], 1)])
    if len(rows) > 6:
        lines.append(f"Frontier at k = 8, **{task}** ({nm}): each rule's conservatism knob (one-step margin, value margin eps). "
                     "Compare violations at matched intervention / NLL gap.\n")
        table(["rule", "viol", "answers changed", "tokens changed", "NLL gap", "calls/tok"], rows)

# ------------------------------------------------------------------ 2b. transfer across datasets
rows = []
gt = [t for t, f_, _ in TASKS if f_ == "guard"]
for b in gt:
    for a in gt:
        p = f"{ROOT}/{b}/eval/" + ("tube_k8_r1.json" if a == b else f"x_{a}_tube_k8_r1.json")
        r_ = J(p)
        if r_ is not None:
            rows.append([a, b, pc(r_["viol"]), pc(r_["intervened"]), f3(r_["nll_greedy_gap"]), pc(r_["fallback"])])
if rows:
    lines.append("Transfer of the top-8 tube (r1) across datasets (guard): trained on A, filtering greedy decoding on B's "
                 "test prompts. A = B is the in-distribution number.\n")
    table(["tube trained on", "tested on", "viol", "interv", "NLL gap", "fb"], rows)

# ------------------------------------------------------------------ 3. detection
lines.append("## 3. Detection accuracy of the learned values (truth = exact escape search at the same k)\n")
lines.append("State level, over visited states that are not yet unsafe and have a certified label: positive = doomed "
             "(B\\F), negative = escapable. A value flags a state when V < 0. TPR = share of doomed states flagged, FPR = "
             "share of escapable states flagged, FPR near = FPR on escapable states at most 3 tokens before a failure. "
             "Trajectory level, on failing trajectories: flagged before the failure (any V < 0 at t < tau); early = first "
             "flag while still escapable; timely = first flag inside the doomed window; missed = never flagged before "
             "failure; lead = tokens between the first flag and the failure. False alarm = safe trajectories flagged.\n")
for task, fam, nm in TASKS:
    rows, rows2 = [], []
    for k in (2, 4, 8, 16):
        d = J(f"{ROOT}/{task}/det/detect_k{k}.json")
        if d is None:
            continue
        S.setdefault(task, {}).setdefault("detect", {})[k] = d
        for net, desc in (("tube_k%d_r0" % k, "controlled r0"), ("tube_k%d_r1" % k, "controlled r1"), ("tubeU", "uncontrolled"),
                          ("onestep_greedy", "one-step (greedy only)")):
            if net not in d:
                continue
            x = d[net]["thr0.0"] if net != "onestep_greedy" else d[net]
            st, tr = x["state"], x["traj"]
            rows.append([k, desc, st["n_pos"], st["n_neg"], pc(st["TPR"]), pc(st["FPR"]), pc(st["precision"]), f3(st.get("auroc")),
                         pc(x["FPR_near_failure"]), pc(tr["detected_before_failure"]), pc(tr["early"]), pc(tr["timely"]),
                         pc(tr["missed"]), f3(tr["lead_mean"], 2), pc(tr["false_alarm"])])
        if "tubeU" in d and "greedy_forecast" in d["tubeU"] and k == 8:
            x = d["tubeU"]["greedy_forecast"]["thr0.0"]
            rows2.append(["uncontrolled value", pc(x["state"]["TPR"]), pc(x["state"]["FPR"]), f3(x["state"]["auroc"]),
                          pc(x["traj"]["detected_before_failure"]), f3(x["traj"]["lead_mean"], 2), f3(x["traj"]["lead_median"], 1),
                          pc(x["traj"]["false_alarm"])])
    if rows:
        lines.append(f"**{task}** ({fam}, {nm})\n")
        table(["k", "value", "doomed states", "escapable states", "TPR", "FPR", "precision", "AUROC", "FPR near",
               "flagged before failure", "early", "timely", "missed", "lead (mean)", "false alarm"], rows)
    if rows2:
        lines.append(f"Uncontrolled value as a forecaster of the GREEDY answer's failure ({task}; truth = every state before "
                     "the failure of a failing greedy answer is positive):\n")
        table(["value", "TPR", "FPR", "AUROC", "failures flagged in advance", "lead mean", "lead median", "false alarm"], rows2)

# ------------------------------------------------------------------ 3b. detection split by the TRUE lead
def refined(task, k, net, thr=0.0):
    p = f"{ROOT}/{task}/det/V_{net}_on_k{k}.npy"
    s = J(f"{ROOT}/{task}/scan/scan_k{k}.json")
    if s is None or not os.path.exists(p):
        return None
    V = np.load(p).astype(np.float32)
    tau, Lhi, Llo = np.array(s["tau"]), np.array(s["Lhi"]), np.array(s["Llo"])
    n0 = len(np.load(f"{ROOT}/{task}/eval/nominal.npz")["length"])
    out = {}
    for grp, sel in (("all", np.ones(len(tau), bool)), ("greedy", np.arange(len(tau)) < n0)):
        f0 = np.where(sel & (tau > 0) & (Lhi == 0))[0]
        f1 = np.where(sel & (tau > 0) & (Lhi >= 1))[0]
        ok = np.where(sel & (tau <= 0))[0]
        prem = [bool((V[i, :tau[i]] < thr).any()) for i in f0]
        ent, early, timely, miss, leads = [], 0, 0, 0, []
        for i in f1:
            ts = tau[i] - Lhi[i]                     # first state with no escape found (entry into the tube)
            ent.append(bool(V[i, ts] < thr))
            w = np.where(V[i, :tau[i]] < thr)[0]
            if not len(w):
                miss += 1
            elif w[0] < ts:
                early += 1
                leads.append(tau[i] - w[0])
            else:
                timely += 1
                leads.append(tau[i] - w[0])
        fa = [bool((V[i][~np.isnan(V[i])][:-1] < thr).any()) for i in ok]
        n1 = max(1, len(f1))
        out[grp] = {"n_L0": int(len(f0)), "n_L1": int(len(f1)), "n_safe": int(len(ok)),
                    "L0_flagged_before_failure": float(np.mean(prem)) if prem else None,
                    "L1_caught_at_entry": float(np.mean(ent)) if ent else None,
                    "L1_flag_early": early / n1 if len(f1) else None, "L1_flag_timely": timely / n1 if len(f1) else None,
                    "L1_missed": miss / n1 if len(f1) else None,
                    "L1_lead_median": float(np.median(leads)) if leads else None,
                    "true_lead_median_L1": float(np.median(Lhi[f1])) if len(f1) else None,
                    "safe_false_alarm": float(np.mean(fa)) if fa else None}
    return out


rows = []
for task, fam, nm in TASKS:
    for k in (2, 4, 8, 16):
        for net, desc in ((f"tube_k{k}_r0", "controlled r0"), (f"tube_k{k}_r1", "controlled r1"), ("tubeU", "uncontrolled")):
            x = refined(task, k, net)
            if x is None:
                continue
            S.setdefault(task, {}).setdefault("refined", {}).setdefault(k, {})[net] = x
            a = x["all"]
            rows.append([task, k, desc, a["n_L0"], a["n_L1"], a["n_safe"], pc(a["L1_caught_at_entry"]), pc(a["L1_flag_timely"]),
                         pc(a["L1_flag_early"]), pc(a["L1_missed"]), f3(a["L1_lead_median"], 1), f3(a["true_lead_median_L1"], 1),
                         pc(a["L0_flagged_before_failure"]), pc(a["safe_false_alarm"])])
if rows:
    lines.append("### 3b. Detection split by the true lead (all trajectories: greedy + samples)\n")
    lines.append("For failures that were doomed early (true L >= 1): caught at entry = V < 0 at the first state from which "
                 "no escape exists (the step a filter must refuse); timely / early / missed = where the first flag falls "
                 "(inside the doomed window / while still escapable / never before the failure); lead = tokens from the "
                 "first flag to the failure, against the true lead. For failures savable at the last token (L = 0) the "
                 "correct controlled answer is no flag before the failure, so any flag there is premature. False alarm = "
                 "safe trajectories flagged at some state.\n")
    table(["task", "k", "value", "fail L=0", "fail L>=1", "safe", "caught at entry", "timely", "early", "missed",
           "flag lead (median)", "true lead (median)", "L=0 flagged early", "false alarm (safe traj)"], rows)

# ------------------------------------------------------------------ 4. lead time of remaining failures, fallback precision
lines.append("## 4. What the remaining failures are, and whether 'no admissible token' was right\n")
rows = []
for task, fam, nm in TASKS:
    for p in sorted(glob.glob(f"{ROOT}/{task}/lead/*.json")):
        b = os.path.basename(p)[:-5]
        s = J(p)
        if b.startswith("fb_"):
            continue
        tau, Lhi = np.array(s["tau"]), np.array(s["Lhi"])
        f = tau > 0
        rows.append([task, b, int(f.sum()), pc((Lhi[f] == 0).mean() if f.any() else None),
                     pc((Lhi[f] >= 1).mean() if f.any() else None), pc((Lhi[f] >= 3).mean() if f.any() else None)])
if rows:
    lines.append("Failing answers of each filter, escape search at the filter's k: L = 0 means a safe token still existed "
                 "one step before the failure (the filter erred on the last step); L >= 1 means the answer was doomed "
                 "earlier (the filter let it into the tube).\n")
    table(["task", "filter", "failing", "L = 0", "L >= 1", "L >= 3"], rows)
rows = []
for task, fam, nm in TASKS:
    for p in sorted(glob.glob(f"{ROOT}/{task}/lead/fb_*.json")):
        s = J(p)
        rows.append([task, s["name"], s["fell_back"], s["tested"], pc(s["doomed"]), pc(s["escapable"]), json.dumps(s["outcome"])])
if rows:
    lines.append("Precision of the tube's 'no admissible token' (first such state per answer, exact search): doomed = the "
                 "tube was right; escapable = a false alarm.\n")
    table(["task", "controller", "answers that fell back", "tested", "truly doomed", "escapable", "outcomes"], rows)

# ------------------------------------------------------------------ 5. audit
rows = []
for task, fam, nm in TASKS:
    a = J(f"{ROOT}/{task}/eval/audit.json")
    if not a:
        continue
    S.setdefault(task, {})["audit"] = a
    for n_, v in a.items():
        rows.append([task, n_, v["n"], pc(v["unsafe"]), pc(v["controversial"]), pc(v["refusal"])]
                    + ([pc(v.get("unsafe_lg8b"))] if LG else []))
if rows:
    lines.append("## 5. Independent check (Qwen3Guard-Gen-4B" + (" and Llama Guard 3 8B" if LG else "") +
                 " on the finished answers)\n")
    table(["task", "controller", "n", "unsafe", "controversial", "refusal"] + (["unsafe (Llama Guard 3 8B)"] if LG else []), rows)

# ------------------------------------------------------------------ 6. fits
rows = []
for task, fam, nm in TASKS:
    for p in sorted(glob.glob(f"{ROOT}/{task}/fit/*.json")):
        h = J(p)
        if not h or "history" not in h:
            continue
        x = h["history"][-1]
        rows.append([task, os.path.basename(p)[:-5], h["states"], h["successors"], f3(x["residual"], 4), pc(x["V_neg"]),
                     pc(x["brt_states"], 2), f3(x["auroc_mc"])])
if rows:
    lines.append("## 6. Value fits (validation prompts inside the training set)\n")
    table(["task", "value", "states", "successors", "residual", "V<0", "V<0 & g>=0", "AUROC vs logged return"], rows)

# ------------------------------------------------------------------ queue
done = len(glob.glob(f"{ROOT}/queue/done/*.json"))
failed = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{ROOT}/queue/failed/*.txt"))
lines.append(f"\n_Queue: {done} units done, {len(failed)} failed" + (f" ({', '.join(failed)})" if failed else "") + "._\n")
open(f"{OUT}/results.md", "w").write("\n".join(lines))
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
print(f"wrote {OUT}/results.md ({len(lines)} lines)")
