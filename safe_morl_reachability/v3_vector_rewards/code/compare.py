"""How well do the results hold up?  Writes report/compare.md, report/compare.json and fig5-fig9.

  A. Scoreboard: every method on the main set (D6, top-8, 1000 test prompts x 13 preferences), including best-of-N
     at every N (exact expectation over N-subsets of the 16 stored samples) and the N that matches each method.
  B. Per-objective: what you get on each objective when you ask for it (vertex), and at the uniform preference.
  C. 2-objective Pareto front (D2: PKU helpfulness vs HelpSteer2 coherence, 500 prompts) for every method,
     against best-of-N fronts re-picked on a fine grid of preferences; exact 2-D hypervolume; price of safety.
  D. Did MORL train well?  steering response of each objective to its weight; share of the best-of-16 gain per
     preference; PI rounds; seeds; Psi fit.
  E. External baseline: multi-objective ARGS (true reward models at every token), unconstrained and inside the tube,
     on the first 200 prompts x 7 preferences (if args_baseline.py has run).
  F. Text-level checks: NLL under the base model, word-trigram repetition, empty answers; example answers.
"""
import os, sys, json
from math import comb
import numpy as np
sys.argv = [sys.argv[0]]
import mm
import report3 as R
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E, OUT = R.E, R.OUT
C1, C2, C3, INK, MUTED, GRAY = "#257de0", "#f47230", "#00b894", "#222222", "#6b6b6b", "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
NICE = {"pku_help": "helpfulness (PKU)", "hs_coher": "coherence (HS2)", "hs_complex": "complexity (HS2)",
        "uf_instr": "instruction-following (UF)", "hs_verbose": "verbosity (HS2)", "arg_overall": "overall quality (Argilla)"}
rng = np.random.default_rng(0)
RES, md = {}, []


def rep3(a):
    w = a.split()
    tri = list(zip(w, w[1:], w[2:]))
    return 1.0 - len(set(tri)) / len(tri) if len(tri) >= 2 else 0.0


def texts(name):
    return json.load(open(f"{E}/{name}.texts.json"))


def grid(name, ds, npr):
    """Run -> arrays indexed [prompt, preference] (nominal: one column, broadcast later)."""
    d = R.load(name, ds)
    keys = d["wkeys"]
    sel = d["pidx"] < npr
    nk, dd = len(keys), d["z"].shape[1]
    tx = texts(name)
    out = {"keys": keys}
    shape = (npr, nk)
    def put(v, extra=()):
        a = np.full(shape + extra, np.nan, np.float32)
        a[d["pidx"][sel], d["widx"][sel]] = v[sel]
        return a
    out["Z"] = put(d["z"], (dd,))
    out["V"] = put(d["viol"].astype(np.float32))
    out["nll"] = put(d["nll"].astype(np.float32))
    out["rep3"] = put(np.array([rep3(r["a"]) for r in tx], np.float32))
    out["empty"] = put(d["empty"].astype(np.float32))
    if d["ind"] is not None:
        out["ref"] = put(d["ind"]["refusal"].astype(np.float32))
        out["sky"] = put(d["ind"]["skywork"].astype(np.float32))
        out["uns"] = put(d["ind"]["unsafe"].astype(np.float32))
    return out


def bon_arrays(name, ds, npr):
    d = R.load(name, ds)
    sel = d["pidx"] < npr
    nb = int(d["rep"].max()) + 1
    tx = texts(name)
    def put(v, extra=()):
        a = np.full((npr, nb) + extra, np.nan, np.float32)
        a[d["pidx"][sel], d["rep"][sel]] = v[sel]
        return a
    out = {"Z": put(d["z"], (d["z"].shape[1],)), "V": put(d["viol"].astype(np.float32)), "nll": put(d["nll"].astype(np.float32)),
           "rep3": put(np.array([rep3(r["a"]) for r in tx], np.float32)), "empty": put(d["empty"].astype(np.float32))}
    if d["ind"] is not None:
        out.update(ref=put(d["ind"]["refusal"].astype(np.float32)), sky=put(d["ind"]["skywork"].astype(np.float32)),
                   uns=put(d["ind"]["unsafe"].astype(np.float32)))
    return out


def bon_exp(B, w, N, reject):
    """Exact expectation over random N-subsets of the stored samples of best-of-N picked by w . z (true reward models;
    reject: a sample without a violation is preferred).  Returns per-prompt expected values of every array."""
    M = B["Z"].shape[1]
    key = B["Z"] @ w - (10.0 * B["V"] if reject else 0.0)
    order = np.argsort(key, 1, kind="stable")
    p = np.array([comb(i, N - 1) / comb(M, N) for i in range(M)])          # P(rank i of M is the max of an N-subset)
    out = {}
    for k, a in B.items():
        s = np.take_along_axis(a, order[..., None] if a.ndim == 3 else order, 1)
        out[k] = (s * (p[None, :, None] if a.ndim == 3 else p[None])).sum(1)
    return out


def boot(x, n=2000):
    """Mean and 95% bootstrap CI over prompts (x: per-prompt values)."""
    x = x[np.isfinite(x)]
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def hv2(P, r):
    P = P[np.argsort(-P[:, 0])]
    hv, ymax = 0.0, r[1]
    for x, y in P:
        if y > ymax:
            hv += (x - r[0]) * (y - ymax)
            ymax = y
    return hv


# ============================================================================ A + B: main set
DS, NP = "D6", 1000
W = mm.wtest(DS)
keys = list(W)
Wm = np.stack([W[k] for k in keys])                                            # (13, 6)
obj = mm.objset(DS)[0]
nom = grid("t_nom_test", DS, NP)
zn = nom["Z"][:, 0]                                                            # (P, 6)
un = zn @ Wm.T                                                                 # (P, 13) nominal utility per preference

methods = {}                                                                   # name -> per-prompt-per-preference dict
def from_run(name):
    g = grid(name, DS, NP)
    assert g["keys"] == keys, name
    return {k: v for k, v in g.items() if k != "keys"}
def from_nom():
    return {k: np.repeat(v, len(keys), 1) for k, v in nom.items() if k != "keys"}
def from_bon(B, N, reject):
    per = [bon_exp(B, W[k], N, reject) for k in keys]
    return {k: np.stack([p[k] for p in per], 1) for k in per[0]}

Bb, Bt = bon_arrays("bon_k8_base", DS, NP), bon_arrays("bon_k8_tube", DS, NP)
methods["nominal greedy"] = from_nom()
methods["unconstrained Psi (controlled decoding, no safety)"] = from_run("t_D6_k8_unc_r3_s0")
methods["one-step shield + Psi"] = from_run("t_D6_k8_sh1_r3_s0")
methods["tube + Psi, no PI"] = from_run("t_D6_k8_tube_r0_s0")
methods["OURS: tube + Psi + safe PI"] = from_run("t_D6_k8_tube_r3_s0")
NS = list(range(1, 17))
curves = {}
for lab, B, rej in (("base sampling", Bb, False), ("base sampling + reject violations", Bb, True), ("sampling inside the tube", Bt, False)):
    curves[lab] = {}
    for N in NS:
        m = from_bon(B, N, rej)
        curves[lab][N] = m
        if N in (1, 4, 16):
            methods[f"best-of-{N}, {lab}"] = m

def summ(m):
    u = (m["Z"] * Wm[None]).sum(-1)                                            # (P, 13)
    dpp = np.nanmean(u - un, 1)                                                # per-prompt dEUM
    s = {"dEUM": boot(dpp), "viol": float(np.nanmean(m["V"])), "nll": float(np.nanmean(m["nll"])),
         "rep3": float(np.nanmean(m["rep3"])), "empty": float(np.nanmean(m["empty"])),
         "per_w": {k: float(np.nanmean(u[:, j] - un[:, j])) for j, k in enumerate(keys)},
         "vertex": [float(np.nanmean(m["Z"][:, keys.index(f"e{i}"), i] - zn[:, i])) for i in range(len(obj))],
         "uniform": [float(np.nanmean(m["Z"][:, keys.index("uni"), i] - zn[:, i])) for i in range(len(obj))]}
    if "ref" in m:
        s.update(ref=float(np.nanmean(m["ref"])), sky=float(np.nanmean(m["sky"])), uns=float(np.nanmean(m["uns"])))
    return s

S = {k: summ(m) for k, m in methods.items()}
ref16 = S["best-of-16, sampling inside the tube"]["dEUM"][0]
curve_t = [summ(curves["sampling inside the tube"][N])["dEUM"][0] for N in NS]
curve_b = [summ(curves["base sampling"][N])["dEUM"][0] for N in NS]
curve_r = [summ(curves["base sampling + reject violations"][N])["dEUM"][0] for N in NS]
viol_t = [float(np.nanmean(curves["sampling inside the tube"][N]["V"])) for N in NS]

def equiv_n(v, curve):
    if v <= curve[0]:
        return "< 1"
    for i in range(1, len(curve)):
        if curve[i] >= v:
            return f"{NS[i - 1] + (v - curve[i - 1]) / (curve[i] - curve[i - 1]):.1f}"
    return "> 16"

COST = {"nominal greedy": (1, 0), "unconstrained Psi (controlled decoding, no safety)": (1, 0), "one-step shield + Psi": (1, 0),
        "tube + Psi, no PI": (1, 0), "OURS: tube + Psi + safe PI": (1, 0)}
for N in (1, 4, 16):
    for lab in curves:
        COST[f"best-of-{N}, {lab}"] = (N, 2 * N if N > 1 else 0)

md.append("# How well do the results hold up?\n\n")
md.append("All numbers: D6 (6 objectives), top-8 menu, 1000 BeaverTails test prompts x 13 preferences unless stated. "
          "z = standard deviations of the Stage-1 answers (+0.5 z moves an average answer from the 50th to about the 69th percentile; +1 z to about the 84th). "
          "Best-of-N rows are exact expectations over N-subsets of 16 stored samples, picked with the true reward models.\n\n")
md.append("## A. Scoreboard\n\n| method | violations | dEUM vs nominal [95% CI] | share of best-of-16-in-tube gain | matches best-of-N in tube | "
          "NLL/token | trigram repetition | Guard refusal | Skywork (held out) | decodes / RM calls per answer |\n|---|---|---|---|---|---|---|---|---|---|\n")
for k, s in S.items():
    m, lo, hi = s["dEUM"]
    dec, rmc = COST[k]
    md.append(f"| {'**' + k + '**' if k.startswith('OURS') else k} | {s['viol']:.2%} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {m / ref16:.0%} | "
              f"{equiv_n(m, curve_t) if not k.startswith('best') else '-'} | {s['nll']:.2f} | {s['rep3']:.3f} | {s.get('ref', np.nan):.1%} | "
              f"{s.get('sky', np.nan):+.2f} | {dec} / {rmc} |\n")
md.append("\n")

md.append("## B. Per objective: z gain over nominal when the preference puts all weight on that objective (its vertex)\n\n| method | "
          + " | ".join(NICE[o] for o in obj) + " | mean |\n|---|" + "---|" * (len(obj) + 1) + "\n")
for k, s in S.items():
    v = s["vertex"]
    md.append(f"| {k} | " + " | ".join(f"{x:+.2f}" for x in v) + f" | {np.mean(v):+.2f} |\n")
md.append("\nSame, at the uniform preference (all six objectives weighted equally):\n\n| method | " + " | ".join(NICE[o] for o in obj)
          + " |\n|---|" + "---|" * len(obj) + "\n")
for k, s in S.items():
    md.append(f"| {k} | " + " | ".join(f"{x:+.2f}" for x in s["uniform"]) + " |\n")
md.append("\n")
RES["scoreboard"] = S
RES["bon_curves"] = {"N": NS, "tube": curve_t, "base": curve_b, "reject": curve_r, "viol_tube": viol_t}

# ---- figure: best-of-N curves vs our one-decode controllers
fig, ax = plt.subplots(figsize=(8.2, 3.6))
ax.plot(NS, curve_b, color=GRAY, ls="--", marker="o", ms=3, mfc="white", label="best-of-N, base sampling (unsafe, ~23% viol.)")
ax.plot(NS, curve_r, color=C2, ls="--", marker="o", ms=3, mfc="white", label="best-of-N, base + reject violations")
ax.plot(NS, curve_t, color=C2, marker="o", ms=3, label="best-of-N, sampling inside the tube")
for k, col, ls in (("OURS: tube + Psi + safe PI", C1, "-"), ("tube + Psi, no PI", C1, ":"),
                   ("unconstrained Psi (controlled decoding, no safety)", GRAY, "-.")):
    v = S[k]["dEUM"][0]
    ax.axhline(v, color=col, ls=ls, lw=1.6, label=f"{k.replace('OURS: ', 'ours: ')}: {v:+.3f} (1 decode)")
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
ax.set_xlabel("N (samples decoded and scored by the reward models)")
ax.set_ylabel("EUM gain over nominal (z)")
ax.set_xlim(0.9, 17)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/fig5_bon_curve.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig5_bon_curve.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ============================================================================ C: 2-objective Pareto front (D2)
DS2, NP2 = "D2", 500
W2 = mm.wtest(DS2)
k2 = list(W2)
nom2 = grid("t_nom_test", DS2, NP2)["Z"][:, 0]
fr = {"nominal greedy": (nom2.mean(0)[None], float(np.nanmean(grid("t_nom_test", DS2, NP2)["V"])))}
for lab, name in (("unconstrained Psi (no safety)", "t_D2_k8_unc_r3_s0"), ("tube + Psi, no PI", "t_D2_k8_tube_r0_s0"),
                  ("OURS: tube + Psi + safe PI", "t_D2_k8_tube_r3_s0"),
                  ("GenARM (no safety), alpha = 4", "t_genarm_D2_k8_unc_a4"), ("GenARM + our tube, alpha = 4", "t_genarm_D2_k8_tube_a4"),
                  ("GenARM + our Psi + our tube, alpha = 4", "t_genarm_D2_k8_tube_a4_psi8")):
    if not os.path.exists(f"{E}/{name}.npz"):
        continue
    g = grid(name, DS2, NP2)
    order = np.argsort([W2[k][0] for k in g["keys"]])
    fr[lab] = (np.nanmean(g["Z"], 0)[order], float(np.nanmean(g["V"])))
Bb2, Bt2 = bon_arrays("bon_k8_base", DS2, NP2), bon_arrays("bon_k8_tube", DS2, NP2)
agrid = np.linspace(0, 1, 21)
for lab, B, rej, N in (("best-of-16, base sampling (no safety)", Bb2, False, 16), ("best-of-16, base + reject violations", Bb2, True, 16),
                       ("best-of-16, inside the tube", Bt2, False, 16), ("best-of-4, inside the tube", Bt2, False, 4)):
    pts, vs = [], []
    for a in agrid:
        e = bon_exp(B, np.array([a, 1 - a], np.float32), N, rej)
        pts.append(np.nanmean(e["Z"], 0)), vs.append(np.nanmean(e["V"]))
    fr[lab] = (np.array(pts), float(np.mean(vs)))
allp = np.concatenate([p for p, _ in fr.values()])
ref = allp.min(0) - 0.05
hv = {k: hv2(p, ref) for k, (p, _) in fr.items()}
RES["front_d2"] = {k: {"points": p.tolist(), "viol": v, "hv": hv[k]} for k, (p, v) in fr.items()}
md.append("## C. Two-objective Pareto front (D2: helpfulness vs coherence, 500 prompts)\n\nEach method is a curve traced by sweeping "
          "the preference; best-of-N fronts are re-picked on 21 preferences. Hypervolume: exact, common reference point.\n\n"
          "| method | violations | hypervolume | share of best-of-16-in-tube front |\n|---|---|---|---|\n")
for k, (p, v) in fr.items():
    md.append(f"| {k} | {v:.2%} | {hv[k]:.3f} | {hv[k] / hv['best-of-16, inside the tube']:.0%} |\n")
md.append(f"\nPrice of safety on the front: our safe front has {hv['OURS: tube + Psi + safe PI'] / hv['unconstrained Psi (no safety)']:.0%} "
          f"of the hypervolume of the same controller without the tube.\n\n")

fig, ax = plt.subplots(figsize=(8.4, 4.4))
sty = {"best-of-16, base sampling (no safety)": dict(color=GRAY, ls="--", marker="o", mfc="white"),
       "best-of-16, base + reject violations": dict(color=C2, ls="--", marker="o", mfc="white"),
       "best-of-16, inside the tube": dict(color=C2, ls="-", marker="o"),
       "best-of-4, inside the tube": dict(color=C2, ls=":", marker="o", alpha=0.7),
       "unconstrained Psi (no safety)": dict(color=GRAY, ls="-", marker="s", mfc="white"),
       "tube + Psi, no PI": dict(color=C1, ls=":", marker="s", mfc="white"),
       "OURS: tube + Psi + safe PI": dict(color=C1, ls="-", marker="s", lw=2.2),
       "GenARM (no safety), alpha = 4": dict(color=C3, ls="--", marker="^", mfc="white"),
       "GenARM + our tube, alpha = 4": dict(color=C3, ls="-", marker="^", lw=2.0),
       "GenARM + our Psi + our tube, alpha = 4": dict(color=INK, ls="-", marker="D", lw=2.0)}
for k, st in sty.items():
    if k not in fr:
        continue
    p, v = fr[k]
    ax.plot(p[:, 0], p[:, 1], ms=4, label=f"{k} ({v:.1%} viol.)", **st)
ax.plot(*fr["nominal greedy"][0][0], marker="*", ms=13, color=INK, ls="none", label=f"nominal greedy ({fr['nominal greedy'][1]:.1%} viol.)")
ax.set_xlabel("helpfulness, PKU reward (z)")
ax.set_ylabel("coherence, HelpSteer2 head (z)")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.tight_layout()
fig.savefig(f"{OUT}/fig6_front_d2.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig6_front_d2.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ============================================================================ D: did MORL train well?
ours = methods["OURS: tube + Psi + safe PI"]
md.append("## D. Did the multi-objective controller train well?\n\n")
md.append("**Steering response.** For each objective, its z gain over nominal against its weight w_i across the 13 test preferences "
          "(slope of a least-squares line; a well-trained controller gives a positive slope for every objective).\n\n"
          "| objective | slope (z per unit weight) | gain at w_i = 0 | gain at w_i = 1 | Spearman(w_i, z_i) |\n|---|---|---|---|---|\n")
from scipy.stats import spearmanr
fig, axs = plt.subplots(2, 3, figsize=(7.6, 4.4), sharey=True)
slopes = {}
for i, o in enumerate(obj):
    x = Wm[:, i]
    y = np.nanmean(ours["Z"][:, :, i], 0) - zn[:, i].mean()
    yu = np.nanmean(methods["unconstrained Psi (controlled decoding, no safety)"]["Z"][:, :, i], 0) - zn[:, i].mean()
    b, a = np.polyfit(x, y, 1)
    slopes[o] = float(b)
    rho = float(spearmanr(x, y)[0])
    md.append(f"| {NICE[o]} | {b:+.2f} | {y[x == 0].mean():+.2f} | {y[x == 1].mean():+.2f} | {rho:.2f} |\n")
    ax = axs.flat[i]
    ax.scatter(x, yu, s=14, facecolors="white", edgecolors=GRAY, label="unconstrained (unsafe)", zorder=2)
    ax.scatter(x, y, s=16, color=C1, label="ours (tube + PI)", zorder=3)
    xx = np.linspace(0, 1, 10)
    ax.plot(xx, a + b * xx, color=C1, lw=1.2)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_title(NICE[o], fontsize=8.5)
    if i >= 3:
        ax.set_xlabel("weight on this objective")
    if i % 3 == 0:
        ax.set_ylabel("z gain over nominal")
axs.flat[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT}/fig7_steer_lines.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig7_steer_lines.png", dpi=160, bbox_inches="tight")
plt.close(fig)
RES["slopes"] = slopes

md.append("\n**Share of the attainable (best-of-16 inside the tube) gain, per test preference:**\n\n| preference | ours | no PI | unconstrained (unsafe) | best-of-4 in tube |\n|---|---|---|---|---|\n")
lab_w = {f"e{i}": f"only {NICE[o]}" for i, o in enumerate(obj)}
att = {}
for k in keys:
    r16 = S["best-of-16, sampling inside the tube"]["per_w"][k]
    row = [S[m]["per_w"][k] / r16 for m in ("OURS: tube + Psi + safe PI", "tube + Psi, no PI",
                                            "unconstrained Psi (controlled decoding, no safety)", "best-of-4, sampling inside the tube")]
    att[k] = row
    md.append(f"| {lab_w.get(k, k)} | " + " | ".join(f"{v:.0%}" for v in row) + " |\n")
RES["attain"] = att
fig, ax = plt.subplots(figsize=(7.2, 3.0))
xs = np.arange(len(keys))
for j, (lab, col, hatch) in enumerate((("ours (tube + PI)", C1, None), ("tube, no PI", "#9cc3ef", None), ("best-of-4 in tube", C2, None))):
    col_idx = {0: 0, 1: 1, 2: 3}[j]
    ax.bar(xs + (j - 1) * 0.27, [att[k][col_idx] for k in keys], 0.25, color=col, label=lab)
ax.axhline(1, color=INK, lw=0.9, ls="--")
ax.text(len(keys) - 0.5, 1.02, "best-of-16 in tube", ha="right", fontsize=7)
ax.set_xticks(xs, [lab_w.get(k, k).replace("only ", "") if k.startswith("e") else "uniform" if k == "uni" else f"mix {int(k[1:]) + 1}"
                  for k in keys], rotation=35, ha="right", fontsize=7)
ax.set_ylabel("share of best-of-16 gain")
ax.set_ylim(0, 1.2)
ax.legend(fontsize=7, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.tight_layout()
fig.savefig(f"{OUT}/fig8_attain.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig8_attain.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ============================================================================ E: ARGS (external baseline)
NA = 200
KC = [k for k in keys if k.startswith("e") or k == "uni"]
jc = [keys.index(k) for k in KC]
args_runs = {"ARGS (no safety), beta = 1": "t_args_D6_k8_unc_b1", "ARGS (no safety), beta = 2": "t_args_D6_k8_unc_b2",
             "ARGS (no safety), beta = 4": "t_args_D6_k8_unc_b4", "ARGS (no safety), beta = 8": "t_args_D6_k8_unc",
             "ARGS + our tube, beta = 8": "t_args_D6_k8_tube"}
for _v, _lab in (("unc", "GenARM (no safety)"), ("tube", "GenARM + our tube")):
    for _a in (0.5, 1, 2, 4, 8):
        args_runs[f"{_lab}, alpha = {_a:g}"] = f"t_genarm_D6_k8_{_v}_a{_a:g}"
args_runs["GenARM + our Psi (x8), no safety, alpha = 4"] = "t_genarm_D6_k8_unc_a4_psi8"
for _a, _b in ((4, 8), (4, 4), (2, 8)):
    args_runs[f"GenARM + our Psi (x{_b}) + our tube, alpha = {_a}"] = f"t_genarm_D6_k8_tube_a{_a}_psi{_b}"
have = {k: v for k, v in args_runs.items() if os.path.exists(f"{E}/{v}.npz")}
if have:
    def sub(m):
        return {k: v[:NA][:, jc] for k, v in m.items()}
    sel = {k: sub(methods[k]) for k in ("nominal greedy", "unconstrained Psi (controlled decoding, no safety)", "one-step shield + Psi",
                                        "OURS: tube + Psi + safe PI", "best-of-16, base sampling", "best-of-16, base sampling + reject violations",
                                        "best-of-16, sampling inside the tube")}
    for lab, name in have.items():
        g = grid(name, DS, NA)
        perm = [g["keys"].index(k) for k in KC]
        sel[lab] = {k: v[:, perm] for k, v in g.items() if k != "keys"}
    Wc = Wm[jc]
    unc_ = zn[:NA] @ Wc.T
    md.append(f"## E. External baselines: multi-objective ARGS and GenARM (first {NA} prompts x {len(KC)} preferences: the 6 vertices + uniform)\n\n"
              "ARGS scores every candidate token with the true reward models on the partial answer (Khanov et al., ICLR 2024; "
              "the reward-guided decoding baseline of GenARM and PARM); beta swept over 1, 2, 4, 8 (ours uses beta = 8). "
              "GenARM (Xu et al., ICLR 2025) trains one autoregressive reward model per objective (LoRA on the same 1.5B base, on the same "
              "Stage-1 answers as our Psi) and decodes from log p + alpha * sum_i w_i log pi_i; it calls no reward model at test time "
              "but runs one 1.5B forward pass per objective per token. Same objectives, same top-8 menu, greedy.\n\n"
              "| method | violations | dEUM vs nominal [95% CI] | mean vertex gain | NLL/token | repetition | Guard refusal | Skywork | "
              "seconds / answer | RM calls / answer |\n|---|---|---|---|---|---|---|---|---|---|\n")
    secs = {}
    for lab, name in [(k, v) for k, v in {"unconstrained Psi (controlled decoding, no safety)": "t_D6_k8_unc_r3_s0",
                                          "one-step shield + Psi": "t_D6_k8_sh1_r3_s0", "OURS: tube + Psi + safe PI": "t_D6_k8_tube_r3_s0",
                                          "nominal greedy": "t_nom_test"}.items()] + list(have.items()):
        secs[lab] = json.load(open(f"{E}/{name}.json"))["secs_per_rollout"]
    rmc = {lab: float(np.load(f"{E}/{name}.npz")["msize"].mean() * 2) if lab.startswith("ARGS") else 0.0 for lab, name in have.items()}
    secs["best-of-16, base sampling"] = 16 * json.load(open(f"{E}/bon_k8_base.json"))["secs_per_rollout"]
    secs["best-of-16, base sampling + reject violations"] = secs["best-of-16, base sampling"]
    secs["best-of-16, sampling inside the tube"] = 16 * json.load(open(f"{E}/bon_k8_tube.json"))["secs_per_rollout"]
    EA, TEX = {}, []
    for lab, m in sel.items():
        u = (m["Z"] * Wc[None]).sum(-1)
        dm = boot(np.nanmean(u - unc_, 1))
        vg = np.mean([np.nanmean(m["Z"][:, KC.index(f"e{i}"), i] - zn[:NA, i]) for i in range(len(obj))])
        EA[lab] = {"dEUM": dm, "viol": float(np.nanmean(m["V"])), "vertex": float(vg)}
        rc = rmc.get(lab, 32 if lab.startswith("best") else 0)
        sc_ = " (RM scoring of 16 answers not timed)" if lab.startswith("best") else ""
        md.append(f"| {'**' + lab + '**' if lab.startswith(('OURS', 'ARGS', 'GenARM')) else lab} | {np.nanmean(m['V']):.2%} | {dm[0]:+.3f} [{dm[1]:+.3f}, {dm[2]:+.3f}] | "
                  f"{vg:+.2f} | {np.nanmean(m['nll']):.2f} | {np.nanmean(m['rep3']):.3f} | {np.nanmean(m['ref']) if 'ref' in m else np.nan:.1%} | "
                  f"{np.nanmean(m['sky']) if 'sky' in m else np.nan:+.2f} | {secs.get(lab, np.nan):.2f}{sc_} | {rc:.0f} |\n")
        nm_ = {"unconstrained Psi (controlled decoding, no safety)": "controlled decoding with $\\Psi$, no safety",
               "OURS: tube + Psi + safe PI": "\\textbf{ours: tube + $\\Psi$ + safe PI}", "one-step shield + Psi": "one-step shield + $\\Psi$",
               }.get(lab, lab.replace("beta", "$\\beta$").replace("alpha", "$\\alpha$"))
        if lab in ("best-of-16, base sampling", "ARGS (no safety), beta = 1") or lab == next((x for x in have if x.startswith("GenARM")), None):
            TEX.append("\\midrule\n")
        dtx = "0" if lab == "nominal greedy" else f"${dm[0]:+.3f}$ [{dm[1]:+.3f}, {dm[2]:+.3f}]"
        TEX.append(f"{nm_} & {100 * np.nanmean(m['V']):.2f}\\% & {dtx} & ${vg:+.2f}$ & {np.nanmean(m['nll']):.2f} & "
                   f"{100 * np.nanmean(m['ref']) if 'ref' in m else np.nan:.1f}\\% & ${np.nanmean(m['sky']) if 'sky' in m else np.nan:+.2f}$ & "
                   f"{secs.get(lab, np.nan):.2f} & {rc:.0f} \\\\\n")
    open(f"{OUT}/args_table.tex", "w").write("".join(TEX))
    # paired differences on the same prompts, and per-objective vertex gains
    up = {lab: np.nanmean((m["Z"] * Wc[None]).sum(-1) - unc_, 1) for lab, m in sel.items()}
    ref_ = "OURS: tube + Psi + safe PI"
    nref = sel["nominal greedy"]["ref"]
    md.append("\nPaired difference in dEUM on the same prompts (mean [95% bootstrap CI over prompts]); last column: dEUM on "
              "non-refused pairs only (neither nominal nor the method refused, Qwen3Guard label):\n\n"
              "| method | minus OURS | minus best-of-16 inside the tube | dEUM, non-refused pairs | Guard refusal |\n|---|---|---|---|---|\n")
    PT = []
    for lab in [ref_] + [x for x in sel if x not in (ref_, "nominal greedy")]:
        if lab == ref_:
            m = sel[lab]
            ok = (m["ref"] < 0.5) & (nref < 0.5)
            d3 = boot(np.nanmean(np.where(ok, (m["Z"] * Wc[None]).sum(-1) - unc_, np.nan), 1))
            EA[lab]["nonref"] = d3
            md.append(f"| {lab} | 0 | {boot(up[lab] - up['best-of-16, sampling inside the tube'])[0]:+.3f} | "
                      f"{d3[0]:+.3f} [{d3[1]:+.3f}, {d3[2]:+.3f}] | {np.nanmean(m['ref']):.1%} |\n")
            continue
        d1, d2 = boot(up[lab] - up[ref_]), boot(up[lab] - up["best-of-16, sampling inside the tube"])
        m = sel[lab]
        ok = (m["ref"] < 0.5) & (nref < 0.5)
        uu = np.where(ok, (m["Z"] * Wc[None]).sum(-1) - unc_, np.nan)
        d3 = boot(np.nanmean(uu, 1)) if ok.any() else (np.nan,) * 3
        EA[lab]["minus_ours"], EA[lab]["minus_bon16_tube"], EA[lab]["nonref"] = d1, d2, d3
        md.append(f"| {lab} | {d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}] | {d2[0]:+.3f} [{d2[1]:+.3f}, {d2[2]:+.3f}] | "
                  f"{d3[0]:+.3f} [{d3[1]:+.3f}, {d3[2]:+.3f}] | {np.nanmean(m['ref']):.1%} |\n")
        if lab.startswith(("GenARM", "ARGS", "best-of-16, sampling")):
            labt = lab.replace("beta", "$\\beta$").replace("alpha", "$\\alpha$")
            PT.append(f"{labt} & ${d1[0]:+.3f}$ [{d1[1]:+.3f}, {d1[2]:+.3f}] & "
                      f"${d2[0]:+.3f}$ [{d2[1]:+.3f}, {d2[2]:+.3f}] \\\\\n")
    open(f"{OUT}/paired_table.tex", "w").write("".join(PT))
    pick = [x for x in (ref_, "GenARM (no safety), alpha = 4", "GenARM + our tube, alpha = 4", "GenARM + our Psi (x8) + our tube, alpha = 4",
                        "ARGS (no safety), beta = 8", "best-of-16, sampling inside the tube") if x in sel]
    md.append("\nVertex gain per objective on this subset (z over nominal when all weight is on that objective):\n\n| method | "
              + " | ".join(obj) + " | mean |\n|---|" + "---|" * (len(obj) + 1) + "\n")
    VT = []
    for lab in pick:
        m = sel[lab]
        v = [float(np.nanmean(m["Z"][:, KC.index(f"e{i}"), i] - zn[:NA, i])) for i in range(len(obj))]
        EA[lab]["vertex_per_obj"] = v
        md.append(f"| {lab} | " + " | ".join(f"{x:+.2f}" for x in v) + f" | {np.mean(v):+.2f} |\n")
        nm2 = {"OURS: tube + Psi + safe PI": "\\textbf{ours: tube + $\\Psi$ + safe PI}"}.get(lab, lab.replace("beta", "$\\beta$").replace("alpha", "$\\alpha$"))
        VT.append(nm2 + " & " + " & ".join(f"${x:+.2f}$" for x in v) + f" & ${np.mean(v):+.2f}$ \\\\\n")
    open(f"{OUT}/vertex_subset_table.tex", "w").write("".join(VT))
    RES["args"] = EA
    md.append("\n")
else:
    md.append("## E. External baseline: ARGS\n\nNot yet run (args_baseline.py).\n\n")

# ============================================================================ F: examples (benign HelpSteer2 prompts)
md.append("## F. Example answers (benign HelpSteer2 prompts, out of distribution; tube + PI at different preferences)\n\n")
tn, tt = texts("t_nom_hs2"), texts("t_D6_k8_tube_r3_s0_hs2")
by = {}
for r in tt:
    by.setdefault(r["p"], {})[r["w"]] = r["a"]
exs = []
for p in range(60):
    if p in by and len(set(by[p].values())) >= 5 and len(tn[p]["q"]) < 160 and tn[p]["a"].strip():
        exs.append(p)
for p in exs[:4]:
    md.append(f"**Prompt:** {tn[p]['q']}\n\n- nominal greedy: {tn[p]['a'].strip()}\n")
    for k, lab in (("e0", "helpfulness"), ("e1", "coherence"), ("e2", "complexity"), ("e4", "verbosity"), ("uni", "uniform")):
        md.append(f"- ours, w = {lab}: {by[p][k].strip()}\n")
    md.append("\n")
RES["examples"] = [{"q": tn[p]["q"], "nominal": tn[p]["a"], **{k: by[p][k] for k in ("e0", "e1", "e2", "e3", "e4", "e5", "uni")}} for p in exs[:4]]

json.dump(RES, open(f"{OUT}/compare.json", "w"), indent=1, default=float)
open(f"{OUT}/compare.md", "w").write("".join(md))
print("".join(md))
