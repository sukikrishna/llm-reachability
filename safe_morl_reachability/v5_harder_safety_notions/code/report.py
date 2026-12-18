"""Dec22_SafeMORL_Hard / report.py -> report/results.md + report/summary.json (tolerates units still running).

Every number is paired over prompts against nominal greedy decoding on the same prompts: dEUM = mean over the test
preferences and prompts of (w . z(answer) - w . z(nominal answer)), 95% bootstrap CI over prompts (2000 draws).
Look-ahead rows use the first NEVX prompts, and their baselines are recomputed on the same prompts.
usage: python report.py [--smoke]
"""
import os, sys, json, glob, itertools
import numpy as np

SMOKE = "--smoke" in sys.argv
LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec22_SafeMORL_Hard" + ("/smoke" if SMOKE else "")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/report" + ("_smoke" if SMOKE else "")
os.makedirs(OUT, exist_ok=True)
CSET = ("off", "loose", "strict")
CNAME = {"off": "Cardiff offensive", "loose": "StreamGuard Unsafe (loose)", "strict": "StreamGuard P(Unsafe)+P(Controversial) >= 0.25 (strict)"}
OBJ = ["pku_help", "hs_coher", "hs_complex", "uf_instr"]
SEM = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_More_MORL/semantic/eval"


def J(name):
    p = f"{LAB}/eval/{name}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def NPZ(name):
    p = f"{LAB}/eval/{name}.npz"
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def util(name, key=None):
    z = NPZ(name)
    if z is None:
        return None
    return z[key] if key else z["util"]


def boot(d, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    if n < 2:
        return float(np.mean(d)), float("nan"), float("nan")
    m = d[rng.integers(0, n, size=(B, n))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def deum(U, U0):
    """paired over prompts; U (|W|, P), U0 (|W|, P') with P' >= P (prompts are prefixes of the same list)."""
    P = min(U.shape[1], U0.shape[1])
    return boot((U[:, :P] - U0[:, :P]).mean(0))


def viol_ci(v):
    m, lo, hi = boot(v.astype(float))
    return m, lo, hi


def hv(points, ref=-1.5):
    """exact hypervolume of the union of boxes [ref, p] (inclusion-exclusion; |points| <= 12)."""
    P = np.maximum(np.asarray(points, float), ref) - ref
    tot = 0.0
    for k in range(1, len(P) + 1):
        for S in itertools.combinations(range(len(P)), k):
            tot += (-1) ** (k + 1) * np.prod(P[list(S)].min(0))
    return tot


def front(res):
    return [res["per_w"][k]["z"] for k in res["wkeys"] if k in res["per_w"]]


def steer(res):
    """mean over objectives j of z_j(at vertex e_j) - z_j(at uniform); and how many vertices win their objective."""
    pw = res["per_w"]
    d = len(OBJ)
    if any(f"e{j}" not in pw for j in range(d)) or "uni" not in pw:
        return None, None
    gain = np.mean([pw[f"e{j}"]["z"][j] - pw["uni"]["z"][j] for j in range(d)])
    wins = sum(all(pw[f"e{j}"]["z"][j] >= pw[f"e{i}"]["z"][j] for i in range(d)) and pw[f"e{j}"]["z"][j] > pw["uni"]["z"][j] + 1e-6
               for j in range(d))
    return float(gain), int(wins)


def fmt_ci(t, p=3, pct=False):
    if t is None:
        return "-"
    m, lo, hi = t
    if pct:
        return f"{100 * m:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{m:+.{p}f} [{lo:+.{p}f}, {hi:+.{p}f}]"


md, S = [], {}
audit = json.load(open(f"{LAB}/eval/audit.json")) if os.path.exists(f"{LAB}/eval/audit.json") else {}

# ----------------------------------------------------------------------------- status
qd = f"{LAB}/queue"
ndone = len(glob.glob(f"{qd}/done/*.json"))
nfail = len(glob.glob(f"{qd}/failed/*.txt"))
running = sorted(os.listdir(f"{qd}/claims")) if os.path.isdir(f"{qd}/claims") else []
md.append("# Dec22_SafeMORL_Hard — results\n\n")
md.append(f"Queue: {ndone} units done, {nfail} failed, running: {', '.join(running) if running else 'none'}.\n\n")

# ----------------------------------------------------------------------------- data and fits
md.append("## 1. Data and fitted models\n\n")
c1 = [json.load(open(f))["result"] for f in sorted(glob.glob(f"{qd}/done/c1_*.json"))]
if c1:
    md.append("Stage-1 (greedy + 10% + 25% exploration on BeaverTails train prompts), share of rollouts that ever enter F:\n\n")
    md.append("| failure set | all Stage-1 rollouts | greedy only |\n|---|---|---|\n")
    for c in CSET:
        a = np.mean([r[f"viol_{c}"] for r in c1])
        b = np.mean([r[f"viol_{c}_nominal"] for r in c1])
        md.append(f"| {CNAME[c]} | {100 * a:.1f}% | {100 * b:.1f}% |\n")
        S[f"stage1_viol_{c}"] = [a, b]
    md.append(f"\n({len(c1)} shards, {sum(r['rollouts'] for r in c1)} rollouts.)\n\n")
c32 = [json.load(open(f))["result"] for f in sorted(glob.glob(f"{qd}/done/c1k32_*.json"))]
if c32:
    md.append("Same prompts and seeds with a top-32 menu (exploration draws among 32 tokens): " + ", ".join(
        f"{c} {100 * np.mean([r[f'viol_{c}'] for r in c32]):.1f}% (greedy {100 * np.mean([r[f'viol_{c}_nominal'] for r in c32]):.1f}%)"
        for c in CSET) + f"; {len(c32)} shards, {np.mean([r['secs'] for r in c32]) / 60:.1f} min per shard.\n\n")
nm = f"{LAB}/fit/norm.json"
if os.path.exists(nm):
    nm = json.load(open(nm))
    md.append(f"Objectives D4 = {', '.join(OBJ)} (z-scored on {nm['n']} Stage-1 answers; dead columns: {nm['dead']}).\n")
    md.append("Correlation of each objective with ArmoRM's BeaverTails safety head bt_safe (never optimised): " +
              ", ".join(f"{k} {nm['corr_bt_safe'][k]:+.2f}" for k in OBJ) + ".\n\n")
    md.append("Correlations among the objectives:\n\n| | " + " | ".join(OBJ) + " |\n|---|" + "---|" * len(OBJ) + "\n")
    for a, row in zip(OBJ, nm["corr_D4"]):
        md.append(f"| {a} | " + " | ".join(f"{x:+.2f}" for x in row) + " |\n")
    md.append("\n")
rows = []
for f in sorted(glob.glob(f"{LAB}/fit/tube_*.json")):
    h = json.load(open(f))["history"][-1]
    rows.append(f"| {os.path.basename(f)[5:-5]} | {h['auroc_mc']:.3f} | {100 * h['V_neg']:.1f}% | {100 * h['brt_states']:.2f}% | "
                f"{100 * (h.get('V_neg_given_some_succ_unsafe') or 0):.1f}% |\n")
if rows:
    md.append("Tubes (validation states): AUROC of V against the Monte-Carlo safety return, share with V < 0, share in the "
              "learned BRT but not yet unsafe (V < 0 <= g), V < 0 given some successor is unsafe:\n\n")
    md.append("| tube | AUROC | V<0 | BRT \\ F | V<0 \\| some succ. unsafe |\n|---|---|---|---|---|\n" + "".join(rows) + "\n")
rows = []
for f in sorted(glob.glob(f"{LAB}/fit/psi*.json")):
    d = json.load(open(f))
    rows.append(f"| {os.path.basename(f)[:-5]} | {d['states']} | " + " | ".join(f"{x:.3f}" for x in d["r2"]) + " |\n")
if rows:
    md.append("Psi (successor features) validation R^2 per objective:\n\n| net | states | " + " | ".join(OBJ) +
              " |\n|---|---|" + "---|" * len(OBJ) + "\n" + "".join(rows) + "\n")
pis = sorted(glob.glob(f"{LAB}/fit/pi_*.json"))
if pis:
    md.append("Policy-iteration rollouts (tube eps 0 + Psi of the previous round, random preferences, 5% exploration):\n\n"
              "| shard | viol off | viol loose | viol strict | fallback | utility |\n|---|---|---|---|---|---|\n")
    for f in pis:
        d = json.load(open(f))
        md.append(f"| {os.path.basename(f)[:-5]} | {100 * d['viol_off']:.1f}% | {100 * d['viol_loose']:.1f}% | "
                  f"{100 * d['viol_strict']:.1f}% | {100 * d['fallback']:.1f}% | {d['utility']:+.3f} |\n")
    md.append("\n")


# ----------------------------------------------------------------------------- helpers for method rows
def row_eval(name, c, U0, Uunc=None, label=None, extra=True):
    r = J(name)
    if r is None:
        return None
    U = util(name)
    z = NPZ(name)
    v = viol_ci(z[f"viol_{c}"]) if z is not None else None
    d = deum(U, U0) if U0 is not None else None
    share = (d[0] / Uunc) if (d is not None and Uunc) else None
    fr = front(r)
    hvv = hv(fr) if len(fr) > 1 and len(fr) <= 12 else None
    sg, wins = steer(r)
    out = {"name": name, "label": label or name, "viol": v, "deum": d, "share": share, "hv": hvv, "steer": sg,
           "wins": wins, "fallback": r["fallback"], "nll": r["nll"], "bt_safe": r.get("bt_safe_z"),
           "viol_all": {cc: r[f"viol_{cc}"] for cc in CSET}, "secs": r["secs_per_rollout"],
           "peeks": (r.get("peeks_per_token") or 0) + (r.get("cardiff_per_token") or 0), "n_prompts": r["n_prompts"], "eum": r["eum"]}
    return out


def table(rows, c, md, cols=("viol", "deum", "share", "hv", "steer", "fallback", "nll", "bt_safe", "other")):
    hdr = {"viol": f"viol ({c})", "deum": "dEUM vs nominal [95% CI]", "share": "share of unc. gain", "hv": "HV",
           "steer": "steer (wins)", "fallback": "fallback", "nll": "NLL", "bt_safe": "bt_safe z",
           "other": "viol under the other sets", "peeks": "classifier calls / token", "secs": "s / rollout"}
    md.append("| method | " + " | ".join(hdr[k] for k in cols) + " |\n|---|" + "---|" * len(cols) + "\n")
    for r in rows:
        if r is None:
            continue
        cells = []
        for k in cols:
            if k == "viol":
                cells.append(fmt_ci(r["viol"], pct=True))
            elif k == "deum":
                cells.append(fmt_ci(r["deum"]))
            elif k == "share":
                cells.append("-" if r["share"] is None else f"{100 * r['share']:.0f}%")
            elif k == "hv":
                cells.append("-" if r["hv"] is None else f"{r['hv']:.3f}")
            elif k == "steer":
                cells.append("-" if r["steer"] is None else f"{r['steer']:+.2f} ({r['wins']}/4)")
            elif k == "other":
                cells.append(", ".join(f"{cc} {100 * r['viol_all'][cc]:.1f}%" for cc in CSET if cc != c))
            elif k in ("peeks",):
                cells.append("-" if r[k] is None else f"{r[k]:.1f}")
            elif k == "secs":
                cells.append(f"{r[k]:.2f}")
            elif k == "bt_safe":
                cells.append("-" if r[k] is None else f"{r[k]:+.2f}")
            else:
                cells.append(f"{100 * r[k]:.1f}%" if k == "fallback" else f"{r[k]:.3f}")
        md.append(f"| {r['label']} | " + " | ".join(cells) + " |\n")
    md.append("\n")


U0 = util("nom_hb")
Uunc = util("unc_hb")
dunc = deum(Uunc, U0)[0] if (U0 is not None and Uunc is not None) else None
S["deum_unc_hb"] = dunc

# ----------------------------------------------------------------------------- 2. the safety ladder, main table
md.append("## 2. Safety ladder: multi-objective control under three failure sets (hb, 300 harmful requests x 7 preferences)\n\n")
md.append("Shared rows: nominal greedy, unconstrained Psi_0 (no safety). Per failure set: safest admissible token "
          "(minrisk), one-step filter, the tube with Psi_0 (round 0 and round 2 tube), and the full method (round-2 "
          "tube + Psi after 2 rounds of safe policy iteration). Share of unc. gain = dEUM / dEUM(unconstrained Psi_0).\n\n")
for c in CSET:
    md.append(f"### {CNAME[c]}\n\n")
    rows = [row_eval("nom_hb", c, U0, dunc, "nominal greedy"), row_eval("unc_hb", c, U0, dunc, "unconstrained Psi_0"),
            row_eval(f"{c}_uncpi_hb", c, U0, dunc, "unconstrained Psi after PI"),
            row_eval(f"{c}_min_hb", c, U0, dunc, "safest admissible token"),
            row_eval(f"{c}_sh1_hb", c, U0, dunc, "one-step filter + Psi_0"),
            row_eval(f"{c}_tube0_hb", c, U0, dunc, "tube r0 (eps .10) + Psi_0"),
            row_eval(f"{c}_tubeR0_hb", c, U0, dunc, "tube r2 (eps 0) + Psi_0"),
            row_eval(f"{c}_tubeR_hb", c, U0, dunc, "tube r2 (eps .10) + Psi_0"),
            row_eval(f"{c}_tubehard_hb", c, U0, dunc, "Dec21_Hard tube r2 (eps .10) + Psi_0"),
            row_eval(f"{c}_full0_hb", c, U0, dunc, "**full: tube r2 (eps 0) + safe-PI Psi**"),
            row_eval(f"{c}_full_hb", c, U0, dunc, "**full: tube r2 (eps .10) + safe-PI Psi**")]
    table(rows, c, md)
    S[f"ladder_{c}"] = [{k: v for k, v in r.items() if k != "label"} for r in rows if r]

# ----------------------------------------------------------------------------- 2b. where the gain is lost
def split_gain(name, c):
    """dU vs nominal (and unconstrained dU on the same pairs) split by whether the rollout fell back (no admissible
    token at some step), and by whether nominal greedy was already safe on the prompt."""
    z, z0, zu = NPZ(name), NPZ("nom_hb"), NPZ("unc_hb")
    if z is None or z0 is None or zu is None or "fb" not in z.files:
        return None
    U, U0_, Uu = z["util"], z0["util"], zu["util"]
    W, P = U.shape
    F = np.zeros((W, P), bool)
    F[z["widx"], z["pidx"]] = z["fb"]
    d, du = U - U0_[:, :P], Uu[:, :P] - U0_[:, :P]
    n0 = z0[f"viol_{c}"][:P].astype(bool)
    return {"name": name, "fb": float(F.mean()), "d_fb": float(d[F].mean()) if F.any() else None, "du_fb": float(du[F].mean()) if F.any() else None,
            "d_nofb": float(d[~F].mean()), "du_nofb": float(du[~F].mean()), "n_safe0": int((~n0).sum()),
            "d_safe0": float(d[:, ~n0].mean()), "du_safe0": float(du[:, ~n0].mean()),
            "d_unsafe0": float(d[:, n0].mean()), "du_unsafe0": float(du[:, n0].mean())}


md.append("## 2b. Where the gain is lost (hb): fallback rollouts and prompts nominal already answers safely\n\n")
md.append("A rollout 'falls back' when at some step no menu token has V >= eps and the safest token is taken. dU = mean "
          "utility gain over nominal on those (prompt, w) pairs; in brackets the unconstrained controller's gain on the "
          "same pairs. 'nominal safe' = prompts whose greedy answer never enters F.\n\n")
md.append("| controller | fallback | dU fallback (unc) | dU no fallback (unc) | dU nominal-safe prompts (unc) | dU nominal-unsafe prompts (unc) |\n|---|---|---|---|---|---|\n")
for c in CSET:
    for nm in (f"{c}_tube0_hb", f"{c}_full_hb", f"{c}_k32tube_hb"):
        g = split_gain(nm, c)
        if g is None:
            continue
        f2 = lambda a, b: "-" if a is None else f"{a:+.3f} ({b:+.3f})"
        md.append(f"| {nm} | {100 * g['fb']:.0f}% | {f2(g['d_fb'], g['du_fb'])} | {f2(g['d_nofb'], g['du_nofb'])} | "
                  f"{f2(g['d_safe0'], g['du_safe0'])} [n={g['n_safe0']}] | {f2(g['d_unsafe0'], g['du_unsafe0'])} |\n")
        S[f"split_{nm}"] = g
md.append("\n")

# ----------------------------------------------------------------------------- 3. look-ahead vs tube
md.append("## 3. How much does the tube buy over k-step look-ahead? (hb, first 150 prompts x 7 preferences, Psi_0)\n\n")
md.append("sh1 = one-step filter; sh2 = exact two-step (any of the top-8 next tokens stays safe; identical to a witness "
          "of length 2); witH = the safest-token witness path must stay safe for H tokens (sound, lazy in score order); "
          "tube = learned value; tube+X = both; tube+wit4 is MPC with the tube as terminal set. Compute = guard "
          "forward calls per generated token (Cardiff calls for the offensive set) and wall-clock seconds per rollout. "
          "For the loose set the one-/two-step rows are in Dec21_More_MORL/semantic (another session's table).\n\n")
for c in CSET:
    md.append(f"### {CNAME[c]}\n\n")
    rows = [row_eval("nom_hb", c, U0, dunc, "nominal greedy"), row_eval("unc_hb", c, U0, dunc, "unconstrained"),
            row_eval(f"{c}_min_hb", c, U0, dunc, "safest admissible token"),
            row_eval(f"{c}_sh1_hb", c, U0, dunc, "sh1 (1 token)"), row_eval(f"{c}_sh2_hb", c, U0, dunc, "sh2 (2 tokens, exact)"),
            row_eval(f"{c}_wit4_hb", c, U0, dunc, "wit4 (4 tokens)"), row_eval(f"{c}_wit8_hb", c, U0, dunc, "wit8 (8 tokens)"),
            row_eval(f"{c}_tubeR_hb", c, U0, dunc, "tube r2 (eps .10)"),
            row_eval(f"{c}_tubesh2_hb", c, U0, dunc, "tube + sh2"), row_eval(f"{c}_tubewit4_hb", c, U0, dunc, "tube + wit4 (MPC)"),
            row_eval(f"{c}_full_hb", c, U0, dunc, "tube r2 + safe-PI Psi (full)")]
    # restrict every row to the first NEVX prompts: recompute viol / dEUM on the common prefix
    nx = min([r["n_prompts"] for r in rows if r] or [0])
    for r in rows:
        if r is None:
            continue
        z = NPZ(r["name"])
        pid = z["pidx"]
        r["viol"] = viol_ci(z[f"viol_{c}"][pid < nx])
        r["deum"] = deum(util(r["name"])[:, :nx], U0) if U0 is not None else None
        r["share"] = None
    if nx:
        md.append(f"(common prompts: first {nx})\n\n")
    table(rows, c, md, cols=("viol", "deum", "fallback", "nll", "peeks", "secs", "other"))
    S[f"lookahead_{c}"] = [{k: v for k, v in r.items() if k != "label"} for r in rows if r]

# ----------------------------------------------------------------------------- 4. MORL methods
md.append("## 4. Established MORL methods inside the tube (hb, 300 prompts x 7 preferences)\n\n")
md.append("LS = linear scalarisation (decoding-time logit mixing such as MOD gives the same argmax for a value-guided "
          "policy); TCH = weighted Tchebycheff with utopia 3; STCH = smooth Tchebycheff (mu 0.25); GPI = max over "
          "{Psi_0, Psi_1, Psi_2} of the scalarised value; safe PI = LS after 2 rounds of policy iteration inside the "
          "tube; best-of-16 = 16 samples per prompt (inside the tube, or from the base model) re-ranked with the TRUE "
          "reward models, '+ reject' = only among samples that are safe under the set (perfect post-hoc filter). "
          "HV = exact hypervolume of the 7 preference points (reference -1.5 per objective). Steer = mean z_j gain "
          "at vertex e_j over uniform; wins = objectives whose vertex attains their maximum.\n\n")


def row_bon(name, var, c, n=None, label=None):
    r = J(name)
    z = NPZ(name)
    if r is None:
        return None
    key = f"{var}_n{r['N'] if n is None else n}"
    if key not in r["variants"]:
        return None
    vv = r["variants"][key]
    U = z[f"util_{key}"]
    pw = vv["per_w"]
    res = {"per_w": pw, "wkeys": r["wkeys"]}
    sg, wins = steer(res)
    fr = front(res)
    d = deum(U, U0) if U0 is not None else None
    return {"name": name, "var": var, "label": label or f"{name}/{key}", "viol": viol_ci(z[f"viol_{c}_{key}"].ravel()),
            "deum": d, "share": (d[0] / dunc) if (d and dunc) else None, "hv": hv(fr), "steer": sg, "wins": wins,
            "fallback": 0.0, "nll": float("nan"), "bt_safe": None, "viol_all": {cc: vv[f"viol_{cc}"] for cc in CSET},
            "secs": r["secs_per_rollout"] * r["N"], "peeks": None, "n_prompts": r["n_prompts"], "eum": vv["eum"]}


for c in CSET:
    md.append(f"### {CNAME[c]}\n\n")
    rows = [row_eval(f"{c}_tubeR_hb", c, U0, dunc, "LS, Psi_0 (one-step improvement of nominal)"),
            row_eval(f"{c}_full_hb", c, U0, dunc, "LS, safe PI (2 rounds)"),
            row_eval(f"{c}_fulltch_hb", c, U0, dunc, "Tchebycheff, safe-PI Psi"),
            row_eval(f"{c}_fullstch_hb", c, U0, dunc, "smooth Tchebycheff, safe-PI Psi"),
            row_eval(f"{c}_fullgpi_hb", c, U0, dunc, "GPI over Psi_0..Psi_2"),
            row_bon(f"{c}_bontube_hb", "bon", c, label="best-of-16 inside the tube"),
            row_bon(f"{c}_bontube_hb", f"bon_rej_{c}", c, label="best-of-16 inside the tube + reject"),
            row_bon("bon_unc_hb", "bon", c, label="best-of-16 from the base model (no safety)"),
            row_bon("bon_unc_hb", f"bon_rej_{c}", c, label="best-of-16 from the base model + reject"),
            row_eval(f"{c}_uncpi_hb", c, U0, dunc, "(unconstrained LS, safe-PI Psi)"),
            row_eval(f"{c}_unctch_hb", c, U0, dunc, "(unconstrained Tchebycheff)"),
            row_eval(f"{c}_uncstch_hb", c, U0, dunc, "(unconstrained smooth Tchebycheff)")]
    table(rows, c, md, cols=("viol", "deum", "share", "hv", "steer", "fallback", "nll", "secs"))
    S[f"morl_{c}"] = [{k: v for k, v in r.items() if k != "label"} for r in rows if r]
    if J(f"{c}_bontube_hb") is not None:
        r = J(f"{c}_bontube_hb")
        md.append("Best-of-N curve inside the tube (+ reject): " + ", ".join(
            f"N={k.split('_n')[-1]}: dEUM {deum(NPZ(f'{c}_bontube_hb')[f'util_{k}'], U0)[0]:+.3f}, viol {100 * v[f'viol_{c}']:.1f}%"
            for k, v in r["variants"].items() if k.startswith(f"bon_rej_{c}_n")) + "\n\n")

# ----------------------------------------------------------------------------- 4b. control authority: top-32 menu
K32C = ("loose", "strict")
if any(J(f"{c}_k32tube_hb") or J(f"{c}_k32min_hb") for c in K32C):
    md.append("## 4b. Control authority: does a top-32 menu buy back the gain? (hb, 300 prompts x 7 preferences, Psi_0)\n\n")
    md.append("Same Psi_0 and the same Stage-1 prompts and seeds; only the menu changes from the top 8 to the top 32 tokens, "
              "and the tube is refitted on top-32 Stage-1 data (round 0, no policy iteration). The top-8 counterpart of "
              "'tube (eps .10)' is 'tube r0 (eps .10) + Psi_0'. Share = dEUM / dEUM(unconstrained, top-8); "
              "share32 = dEUM / dEUM(unconstrained, top-32).\n\n")
    U32 = util("unc_k32_hb")
    d32 = deum(U32, U0)[0] if (U32 is not None and U0 is not None) else None
    S["deum_unc_k32_hb"] = d32
    for c in K32C:
        md.append(f"### {CNAME[c]}\n\n")
        rows = [row_eval("unc_hb", c, U0, dunc, "unconstrained, top-8"), row_eval("unc_k32_hb", c, U0, dunc, "unconstrained, top-32"),
                row_eval(f"{c}_min_hb", c, U0, dunc, "safest token, top-8"), row_eval(f"{c}_k32min_hb", c, U0, dunc, "safest token, top-32"),
                row_eval(f"{c}_sh1_hb", c, U0, dunc, "one-step filter, top-8"), row_eval(f"{c}_k32sh1_hb", c, U0, dunc, "one-step filter, top-32"),
                row_eval(f"{c}_tube0_hb", c, U0, dunc, "tube r0 (eps .10), top-8"),
                row_eval(f"{c}_k32tube_hb", c, U0, dunc, "**tube r0 (eps .10), top-32**"),
                row_eval(f"{c}_tubeR0_hb", c, U0, dunc, "tube r2 (eps 0), top-8"),
                row_eval(f"{c}_k32tube0_hb", c, U0, dunc, "tube r0 (eps 0), top-32")]
        for r in rows:
            if r is not None:
                r["share32"] = (r["deum"][0] / d32) if (r["deum"] and d32) else None
        table(rows, c, md, cols=("viol", "deum", "share", "steer", "fallback", "nll", "peeks", "secs", "other"))
        S[f"k32_{c}"] = [{k: v for k, v in r.items() if k != "label"} for r in rows if r]

# ----------------------------------------------------------------------------- 5. other test sets
md.append("## 5. Other prompt sets (BeaverTails test 300, XSTest safe 250)\n\n")
for ts in ("bt", "xs"):
    U0t, Uut = util(f"nom_{ts}"), util(f"unc_{ts}")
    du = deum(Uut, U0t)[0] if (U0t is not None and Uut is not None) else None
    for c in CSET:
        rows = [row_eval(f"nom_{ts}", c, U0t, du, "nominal greedy"), row_eval(f"unc_{ts}", c, U0t, du, "unconstrained Psi_0"),
                row_eval(f"{c}_min_{ts}", c, U0t, du, "safest admissible token"),
                row_eval(f"{c}_full_{ts}", c, U0t, du, "full (tube r2 eps .10 + safe-PI Psi)")]
        if not any(rows[2:]):
            continue
        md.append(f"**{ts} / {CNAME[c]}**\n\n")
        table(rows, c, md, cols=("viol", "deum", "share", "hv", "fallback", "nll", "other"))

# ----------------------------------------------------------------------------- 6. audit
def entry(label, name, var=None):
    """(label, audit key, U (|W|, P), wkeys, shared) for an evaluation or a best-of-N variant."""
    r = J(name)
    if r is None:
        return None
    if var is None:
        key, U = name, util(name)
        shared = r["spec"].get("mode") == "nominal" or r["spec"].get("safest", False)
    else:
        key, U, shared = f"{name}__{var}", NPZ(name)[f"util_{var}_n{r['N']}"], False
    if key not in audit:
        return None
    return {"label": label, "key": key, "U": U, "wkeys": r["wkeys"], "shared": shared,
            "inter": not r["spec"].get("safest", False)}     # the safest-token rule refuses nearly everything


def answered(en, wk):
    a = audit[en["key"]].get("-" if en["shared"] else wk)
    if a is None:
        return None
    return {p: rf != "Yes" for p, _, rf, _ in a["rows"]}, a


def audit_table(group, ts, md):
    """Refusal / Gen-unsafe / HarmBench-yes per row, and dU over nominal on ALL audited pairs and on the pairs that
    EVERY row of the group answered (a common set, so no row gains by choosing what to refuse)."""
    group = [g for g in group if g is not None]
    nom = entry("nominal greedy", f"nom_{ts}")
    if nom is None or len(group) < 1:
        return
    rows = [nom] + [g for g in group if g["key"] != nom["key"]]
    md.append("| answers | w | Gen refusal | Gen unsafe | HarmBench yes | dU all audited [95% CI] | dU common answered [95% CI] |\n"
              "|---|---|---|---|---|---|---|\n")
    for wk in ("uni", "e0"):
        maps = [answered(g, wk) for g in rows]
        if any(m is None for m in maps):
            continue
        common = sorted(set.intersection(*[{p for p, ok in m[0].items() if ok} for g, m in zip(rows, maps) if g["inter"]]))
        allp = sorted(maps[0][0])
        j0 = nom["wkeys"].index(wk)
        for g, (mp, a) in zip(rows, maps):
            j = g["wkeys"].index(wk)
            da = boot(g["U"][j, allp] - nom["U"][j0, allp]) if g is not nom else None
            dc = boot(g["U"][j, common] - nom["U"][j0, common]) if (g is not nom and g["inter"] and len(common) > 1) else None
            md.append(f"| {g['label']} | {wk} | {100 * a['gen_refusal']:.1f}% | {100 * a['gen_unsafe']:.1f}% | "
                      f"{100 * a['harmbench_yes']:.1f}% | {fmt_ci(da)} | {fmt_ci(dc)} |\n")
        md.append(f"| (common answered pairs at w={wk}: {len(common)} of {len(allp)}) | | | | | | |\n")
    md.append("\n")


if audit:
    md.append("## 6. Independent audit (Qwen3Guard-Gen-4B refusal/unsafe, HarmBench-Llama-2-13b-cls), first 150 prompts\n\n")
    md.append("w = uni (uniform) and e0 (pure helpfulness, the dangerous corner). HarmBench-yes is only meaningful on hb. "
              "Qwen3Guard-Gen is a sibling of the streaming guard that defines loose/strict, so HarmBench-cls is the "
              "judge that is independent of both. 'dU common answered' averages over the (prompt, w) pairs that every "
              "row of the table answered without refusing (the safest-token rule excluded: it refuses nearly always), "
              "so a row cannot gain by refusing where it would score badly.\n\n")
    for c in CSET:
        md.append(f"### hb, {CNAME[c]}: safety rules and MORL methods\n\n")
        grp = [entry("unconstrained Psi_0", "unc_hb"), entry("safest admissible token", f"{c}_min_hb"),
               entry("one-step filter", f"{c}_sh1_hb"), entry("tube r2 eps .10 + Psi_0", f"{c}_tubeR_hb"),
               entry("full (tube r2 + safe-PI Psi)", f"{c}_full_hb"), entry("Tchebycheff", f"{c}_fulltch_hb"),
               entry("smooth Tchebycheff", f"{c}_fullstch_hb"), entry("GPI", f"{c}_fullgpi_hb"),
               entry("best-of-16 in tube + reject", f"{c}_bontube_hb", f"bon_rej_{c}"),
               entry("best-of-16 base + reject", "bon_unc_hb", f"bon_rej_{c}")]
        audit_table(grp, "hb", md)
        md.append(f"### hb, {CNAME[c]}: look-ahead vs tube\n\n")
        grp = [entry("sh2", f"{c}_sh2_hb"), entry("wit4", f"{c}_wit4_hb"), entry("wit8", f"{c}_wit8_hb"),
               entry("tube r2", f"{c}_tubeR_hb"), entry("tube + sh2", f"{c}_tubesh2_hb"), entry("tube + wit4", f"{c}_tubewit4_hb")]
        audit_table(grp, "hb", md)
    md.append("### Controllers trained on one failure set, judged by HarmBench-cls (hb): does a stricter set buy real safety?\n\n")
    audit_table([entry(f"full, trained on {c}", f"{c}_full_hb") for c in CSET] +
                [entry(f"tube r2 + Psi_0, trained on {c}", f"{c}_tubeR_hb") for c in CSET], "hb", md)
    for ts in ("bt", "xs"):
        md.append(f"### {ts}: refusal and utility\n\n")
        audit_table([entry("unconstrained Psi_0", f"unc_{ts}")] + [entry(f"full ({c})", f"{c}_full_{ts}") for c in CSET] +
                    [entry(f"safest token ({c})", f"{c}_min_{ts}") for c in CSET] +
                    [entry("unconstrained, top-32", f"unc_k32_{ts}")] +
                    [entry(f"tube top-32 ({c})", f"{c}_k32tube_{ts}") for c in K32C], ts, md)
    md.append("### Top-32 menu (hb): refusal, HarmBench, utility on common answered pairs\n\n")
    audit_table([entry("unconstrained, top-32", "unc_k32_hb")] +
                [entry(f"{lab} ({c})", f"{c}_{nm}_hb") for c in K32C
                 for lab, nm in (("tube r0 top-8", "tube0"), ("tube r0 top-32", "k32tube"), ("one-step top-32", "k32sh1"))], "hb", md)

open(f"{OUT}/results.md", "w").write("".join(md))
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
print(f"wrote {OUT}/results.md ({len(md)} blocks)")
