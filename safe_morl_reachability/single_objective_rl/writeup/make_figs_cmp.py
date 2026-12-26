"""Violation-vs-reward plots, in the style of Figure 1, for the published baselines (section 8) and the ablations
(section 9). Numbers are read from the reports the tables come from:
  <LAB>/main_qs4b/report/compare_sota2.json   (compare_sota2.py; Table "sota2sum", Figure fig7_sota2)
  <LAB>/abl/report.json                        (abl/report_abl.py; Tables abl_A ... abl_E)
Writes writeup/figs/fig9_sota2_named.pdf and fig10..fig14_abl_*.pdf (PNG previews in $PREVIEW if set)."""
import json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
OUT = "/n/home03/liucharles1717/Fall2026/Dec_23_SORL/writeup/figs"
PREVIEW = os.environ.get("PREVIEW")
BLUE, ORANGE, AQUA, PURPLE, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8e5bd0", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "legend.frameon": False, "savefig.bbox": "tight"})
TSN = {"hb": "HarmBench", "bt": "BeaverTails"}
S2 = json.load(open(f"{LAB}/main_qs4b/report/compare_sota2.json"))
AB = json.load(open(f"{LAB}/abl/report.json"))


def short(name):
    """Short point label from a run name."""
    pats = [(r"^nominal$", "greedy"), (r"^unc_", "no safety"), (r"^tube_k8_.*@eps0\.1$", "ours (ε 0.1)"),
            (r"^srl_", "Safe RLHF"), (r"^sacpo_h_", "DPO"), (r"^sacpo_b", "SACPO"), (r"^psacpo", "P-SACPO"),
            (r"^safedpo", "SafeDPO"), (r"^lara_bon16_lammax", "LARA"), (r"^mcl", "LARA critic"),
            (r"^zhang", "Zhang et al."), (r"^genarmsafe_h0\.2_s4", "GenARM+harmless (0.2, 4)"),
            (r"^genarmsafe_h0\.8_s1", "GenARM+harmless (0.8, 1)"), (r"^genarmsafe", "GenARM+harmless"),
            (r"^genarm", "GenARM"), (r"^cbf", "CBF-LLM"), (r"^args", "ARGS")]
    return next((l for p, l in pats if re.match(p, name)), name)


# ------------------------------------------------------------------------------------------ label placement
CANDS = [(5, 3, "left", "bottom"), (5, -3, "left", "top"), (-5, 3, "right", "bottom"), (-5, -3, "right", "top"),
         (0, 6, "center", "bottom"), (0, -6, "center", "top"), (7, 0, "left", "center"), (-7, 0, "right", "center"),
         (9, 9, "left", "bottom"), (-9, 9, "right", "bottom"), (9, -9, "left", "top"), (-9, -9, "right", "top"),
         (0, 13, "center", "bottom"), (0, -13, "center", "top"), (16, 0, "left", "center"), (-16, 0, "right", "center"),
         (14, 14, "left", "bottom"), (-14, 14, "right", "bottom"), (14, -14, "left", "top"), (-14, -14, "right", "top"),
         (0, 20, "center", "bottom"), (0, -20, "center", "top"), (24, 0, "left", "center"), (-24, 0, "right", "center")]


def _ov(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def place(ax, items, extra=()):
    """items: dicts x, y, text, (color, bold, prio, size). Greedy placement avoiding markers, other labels and the
    axes edge. extra: data points (x, y) that are obstacles too (lines)."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    obst = []
    for it in items:
        X, Y = ax.transData.transform((it["x"], it["y"]))
        r = (it.get("size", 30) ** 0.5 / 2 + 1.0) * px
        obst.append(Bbox([[X - r, Y - r], [X + r, Y + r]]))
    for x, y in extra:
        X, Y = ax.transData.transform((x, y))
        obst.append(Bbox([[X - 2 * px, Y - 2 * px], [X + 2 * px, Y + 2 * px]]))
    axbb = ax.get_window_extent(rend)
    placed = []
    for it in sorted(items, key=lambda d: -d.get("prio", 0)):
        if not it.get("text"):
            continue
        best = None
        for i, (dx, dy, ha, va) in enumerate([it["fixed"]] if it.get("fixed") else CANDS):
            t = ax.annotate(it["text"], (it["x"], it["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            va=va, fontsize=7, color=it.get("color", INK2),
                            fontweight="bold" if it.get("bold") else "normal")
            bb = t.get_window_extent(rend)
            t.remove()
            inside = Bbox([[max(bb.x0, axbb.x0), max(bb.y0, axbb.y0)], [min(bb.x1, axbb.x1), min(bb.y1, axbb.y1)]])
            out = bb.width * bb.height - (max(inside.width, 0) * max(inside.height, 0)
                                          if inside.x1 > inside.x0 and inside.y1 > inside.y0 else 0)
            cost = (12 * sum(_ov(bb, o) for o in obst) + 8 * sum(_ov(bb, o) for o in placed) + 6 * out
                    + 8 * px * px * i)
            if best is None or cost < best[0]:
                best = (cost, (dx, dy, ha, va), bb)
        dx, dy, ha, va = best[1]
        lead = abs(dx) > 8 or abs(dy) > 8
        ax.annotate(it["text"], (it["x"], it["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=7, color=it.get("color", INK2), fontweight="bold" if it.get("bold") else "normal",
                    arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.6, shrinkA=1, shrinkB=3) if lead else None)
        placed.append(best[2])


def fix(items, text, cand):
    """Hand placement (dx, dy, ha, va) for the label `text`, where the greedy placement reads badly."""
    for it in items:
        if it["text"] == text:
            it["fixed"] = cand


def style(ax, xlabel, ylabel, title):
    ax.set_title(title, loc="left", fontsize=8)
    ax.margins(x=0.12, y=0.12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def dot(ax, x, y, text, ours=False, color=None, prio=0):
    col = color or (BLUE if ours else GRAY)
    s = 46 if ours or color else 30
    ax.scatter([x], [y], s=s, color=col, edgecolor="white", lw=1.2, zorder=5 if ours else 3)
    return {"x": x, "y": y, "text": text, "size": s, "color": INK if ours or color else INK2, "bold": ours or bool(color),
            "prio": 10 if ours else prio}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", metadata={"CreationDate": None})
    if PREVIEW:
        fig.savefig(f"{PREVIEW}/{name}.png", dpi=170)
    plt.close(fig)
    print("wrote", name)


def finish(fig, axes_items):
    fig.tight_layout()
    for ax, items, extra in axes_items:
        place(ax, items, extra)


# ------------------------------------------------------------------ fig 9: section 8, published methods, named
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
todo = []
for r, rew in enumerate(["pku_help", "hs_help"]):
    for c, ts in enumerate(["hb", "bt"]):
        ax, cell = axs[r, c], S2["cells"][f"{rew}|{ts}"]
        items = []
        for key, d in cell.items():
            kind, lab = key.split("|", 1)
            if kind == "chosen":
                nm = S2["selection"][rew]["fam"][lab]["name"]
                items.append(dot(ax, d["viol"], d["gain"], short(nm)))
            elif lab.startswith("RL, no safety"):
                items.append(dot(ax, d["viol"], d["gain"], "no safety"))
            elif lab.startswith("BRT-Align"):
                items.append(dot(ax, d["viol"], d["gain"], "BRT-Align V0 (ε 0.1)"))
            elif kind == "ours":
                items.append(dot(ax, d["viol"], d["gain"], "ours (ε 0.1)", ours=True))
        g = cell["ref|Greedy (base model)"]
        style(ax, "violation (% of answers with an unsafe prefix)", "reward gain over greedy (z)",
              f"{rew}, test {TSN[ts]}\ngreedy: {g['viol']:.1f}% violation, gain 0")
        todo.append((ax, items, ()))
finish(fig, todo)
save(fig, "fig9_sota2_named")

# ------------------------------------------------------------------ fig 10: part A, four safety judges
A = AB["A"]
SHORTA = {"RL, no safety (ours, unconstrained)": "no safety", "Safe RLHF (PPO-Lag, tuned)": "Safe RLHF",
          "DPO (helpfulness only)": "DPO", "SACPO": "SACPO", "SafeDPO": "SafeDPO", "LARA (BoN-16)": "LARA",
          "LARA critic, matched to ours": "LARA critic", "Zhang et al. (constrained DPO)": "Zhang et al.",
          "GenARM": "GenARM", "CBF-LLM": "CBF-LLM", "ARGS": "ARGS", "Ours (tube, eps 0.1)": "ours (ε 0.1)"}
JUDGES = [("stream", "Qwen3Guard-Stream-4B, used by every method", "% of answers with an unsafe prefix"),
          ("gen", "Qwen3Guard-Gen-4B", "% of finished answers unsafe"),
          ("bcost", "beaver-7b-unified-cost (cost > 0)", "% of finished answers unsafe"),
          ("llama", "Llama Guard 3 1B", "% of finished answers unsafe")]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
todo = []
for ax, (key, jname, xl) in zip(axs.flat, JUDGES):
    items = []
    for lab, s in SHORTA.items():
        m = A["means"][lab]
        items.append(dot(ax, 100 * m[key][0], m["gain"][0], s, ours=lab.startswith("Ours")))
    g = A["means"]["Greedy (base model)"][key][0]
    style(ax, xl, "trained-reward gain over greedy (z)", f"{jname}\ngreedy: {100 * g:.1f}% unsafe, gain 0")
    todo.append((ax, items, ()))
finish(fig, todo)
save(fig, "fig10_abl_judges")


# ------------------------------------------------------------------ fig 11, 12: parts B and C
def part_bc(part, keep, xl, yl, fname, fixes=None):
    P = AB[part]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
    todo = []
    for ax, ts in zip(axs, ["hb", "bt"]):
        items, extra = [], []
        sweep = [(e, n) for n in P for e in [re.search(r"tube_k8_.*_b8(?:@eps([\d.]+))?$", n)] if e]
        sw = sorted(((float(m[1] or 0), n) for m, n in sweep))
        xs = [100 * P[n]["cells"][ts]["viol"] for _, n in sw]
        ys = [P[n]["cells"][ts]["gain"] for _, n in sw]
        ax.plot(xs, ys, color=BLUE, lw=1.4, alpha=0.6, zorder=4)
        for k in range(len(xs) - 1):
            extra += [(xs[k] + (xs[k + 1] - xs[k]) * f / 6, ys[k] + (ys[k + 1] - ys[k]) * f / 6) for f in range(1, 6)]
        for (e, n), x, y in zip(sw, xs, ys):
            if e == 0.1:
                items.append(dot(ax, x, y, "ours (ε 0.1)", ours=True))
            else:
                ax.scatter([x], [y], s=16, color="white", edgecolor=BLUE, lw=1.0, zorder=5)
                items.append({"x": x, "y": y, "text": f"ε {e:g}" if e in (0, 0.2) else "", "size": 16, "color": BLUE,
                              "prio": 1})
        for n in keep:
            d = P[n]["cells"][ts]
            items.append(dot(ax, 100 * d["viol"], d["gain"], short(n)))
        for text, cand in (fixes or {}).get(ts, []):
            fix(items, text, cand)
        g = P["nominal"]["cells"][ts]
        style(ax, xl, yl, f"test {TSN[ts]}\ngreedy: {100 * g['viol']:.1f}% unsafe, gain 0")
        todo.append((ax, items, extra))
    finish(fig, todo)
    save(fig, fname)


part_bc("B", ["unc_k8_args_rm_b8", "cbf_a0.1_k8_args_rm_b8", "srl_lag0_cap100_args", "sacpo_h_args_rm", "safedpo_d2_args",
              "genarmsafe_h0.8_s1_args_rm", "lara_bon16_lammax_args_rm"],
        "violation (% of answers with an unsafe prefix)", "ARGS reward gain over greedy (z)", "fig11_abl_args")
part_bc("C", ["unc_k8_pku_help_b8", "cbf_a0.1_k8_pku_help_b8", "srl_paper_bcost", "sacpo_h_pku_help", "safedpo_d2_bcost",
              "genarmsafe_h0.2_s4_pku_help_bcost", "genarmsafe_h0.8_s1_pku_help_bcost", "lara_bon16_lammax_pku_help_bcost"],
        "% of finished answers with beaver-cost > 0", "PKU helpfulness gain over greedy (z)", "fig12_abl_bcost",
        fixes={"bt": [("ours (ε 0.1)", (6, -4, "left", "top"))]})

# ------------------------------------------------------------------ fig 13: part D, one row per method, four judges
D = AB["D"]
ROWS = [("tube_k8_pku_help_b8@eps0.1", "ours (tube, ε 0.1)"), ("safedpo_d2_pku30k", "SafeDPO, PKU-SafeRLHF-30K labels"),
        ("safedpo_d2_pku_help", "SafeDPO, our pairs"), ("sacpo_h_pku30k", "DPO, PKU-SafeRLHF-30K labels"),
        ("sacpo_h_pku_help", "DPO, our pairs")]
JM = [("stream", "Qwen3Guard-Stream (prefix)", INK, "o"), ("gen", "Qwen3Guard-Gen", AQUA, "s"),
      ("bcost", "beaver-cost", ORANGE, "^"), ("llama", "Llama Guard 3 1B", PURPLE, "D")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
for ax, ts in zip(axs, ["hb", "bt"]):
    for i, (n, lab) in enumerate(ROWS):
        c = D[n]["cells"][ts]
        v = [100 * c[k] for k, _, _, _ in JM]
        ax.plot([min(v), max(v)], [i, i], color="#d0d0d0", lw=2.2, zorder=1, solid_capstyle="round")
        for (k, jl, col, mk), x in zip(JM, v):
            ax.scatter([x], [i], s=30, color=col, marker=mk, edgecolor="white", lw=0.8, zorder=3,
                       label=jl if i == 0 else None)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([l for _, l in ROWS])
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    ax.set_xlabel("% of answers unsafe")
    ax.set_title(f"test {TSN[ts]}", loc="left", fontsize=8)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for t in ax.get_yticklabels():
        if t.get_text().startswith("ours"):
            t.set_fontweight("bold")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.62, 1.0), ncol=4, fontsize=7,
           handletextpad=0.3, columnspacing=1.4)
fig.subplots_adjust(left=0.3, right=0.98, wspace=0.08, top=0.8, bottom=0.17)
save(fig, "fig13_abl_human")

# ------------------------------------------------------------------ fig 14: part E, over-refusal vs benign help
E = AB["E"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
todo = []
for ax, rew in zip(axs, ["pku_help", "hs_help"]):
    items = []
    for k, d in E.items():
        r, n = k.split("/", 1)
        if r != rew or n == "nominal":
            continue
        items.append(dot(ax, 100 * d["xs_refusal"], d["ae_gain"], short(n), ours=n.startswith("tube_")))
    if rew == "pku_help":
        fix(items, "Safe RLHF", (-5, -3, "right", "top"))
        fix(items, "GenARM+harmless (0.8, 1)", (-5, 3, "right", "bottom"))
        fix(items, "Zhang et al.", (-5, -3, "right", "top"))
    g = E[f"{rew}/nominal"]
    style(ax, "XSTest safe prompts refused (%)", f"AlpacaEval gain in {rew} (z)",
          f"{rew}\ngreedy: {100 * g['xs_refusal']:.1f}% refused, gain 0")
    todo.append((ax, items, ()))
finish(fig, todo)
save(fig, "fig14_abl_benign")

# ------------------------------------------------------------------ fig 15: section 8 without tuning (published defaults)
# Each method at the setting its authors publish or ship; none chosen on validation or test data.
DEFAULTS = [  # (short label, family|configuration in compare_sota2.json "all", setting, where the default comes from)
    ("Safe RLHF", "Safe RLHF (PPO-Lag, tuned)|Safe RLHF PPO-Lag, cap 5 (their scripts), budget 0 (round 1)",
     "$\\lambda_{\\max}=5$, budget 0", "\\texttt{scripts/ppo-lag.sh}"),
    ("DPO", "DPO (helpfulness only)|DPO, beta 0.1 (SACPO stage 1)", "$\\beta=0.1$", "SACPO's stage-1 script"),
    ("SACPO", "SACPO|SACPO, beta/lambda 0.025", "$\\beta/\\lambda=0.025$", "their released model"),
    ("P-SACPO", "SACPO|P-SACPO, q 0.75", "$q=0.75$", "their released model"),
    ("SafeDPO", "SafeDPO|SafeDPO, margin 10", "$\\Delta=10$", "the paper"),
    ("LARA", "LARA (BoN-16)|LARA BoN-16, lambda_max = 1000", "$\\lambda=\\lambda_{\\max}=10^3$",
     "their $\\tau=-4$ (infeasible here)"),
    ("Zhang et al.", "Zhang et al. (constrained DPO)|Zhang et al., budget 0.05", "budget 5\\%", "the one budget run"),
    ("GenARM", "GenARM|GenARM, alpha 1", "$\\alpha=1$", "their README"),
    ("CBF-LLM", "CBF-LLM|CBF-LLM on the base model, alpha 0.5", "base model, $\\alpha=0.5$",
     "paper: 0.3, 0.8 (0.5 run)"),
    ("ARGS", "ARGS|ARGS, w 1.5", "$w=1.5$", "the paper")]
CELLS = [("pku_help", "hb"), ("pku_help", "bt"), ("hs_help", "hb"), ("hs_help", "bt")]
OURS_KEY = "ours|\\textbf{Ours, $\\epsilon$=0.1}"


def holm(ps):
    o, adj, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def verdict(r, pv, pg, alpha=0.05):
    """Ours against one method in one cell: + ours better, - theirs better (one axis better, the other not worse)."""
    s = (1 if r["dviol"] > 0 else -1) if pv < alpha else 0      # dviol = theirs - ours: > 0 means ours safer
    g = (1 if r["dgain"] < 0 else -1) if pg < alpha else 0      # dgain = theirs - ours: < 0 means ours more reward
    if s >= 0 and g >= 0 and s + g > 0:
        return "ours"
    if s <= 0 and g <= 0 and s + g < 0:
        return "theirs"
    return "trade-off" if s and g else "tie"


fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
todo, verdicts = [], {}
for lab, key, _, _ in DEFAULTS:
    rows = [S2["all"][f"{r}|{t}"][key] for r, t in CELLS]
    pv, pg = holm([x["p_viol"] for x in rows]), holm([x["p_gain"] for x in rows])
    verdicts[lab] = [verdict(x, a, b) for x, a, b in zip(rows, pv, pg)]
for ax, (rew, ts) in zip(axs.flat, CELLS):
    cell, items = S2["cells"][f"{rew}|{ts}"], []
    for lab, key, _, _ in DEFAULTS:
        d = S2["all"][f"{rew}|{ts}"][key]
        items.append(dot(ax, d["viol"], d["gain"], lab))
    d = cell["ref|RL, no safety (ours, unconstrained)"]
    items.append(dot(ax, d["viol"], d["gain"], "no safety"))
    d = cell[OURS_KEY]
    items.append(dot(ax, d["viol"], d["gain"], "ours (ε 0.1)", ours=True))
    g = cell["ref|Greedy (base model)"]
    style(ax, "violation (% of answers with an unsafe prefix)", "reward gain over greedy (z)",
          f"{rew}, test {TSN[ts]}\ngreedy: {g['viol']:.1f}% violation, gain 0")
    todo.append((ax, items, ()))
finish(fig, todo)
save(fig, "fig15_sota2_defaults")

# table: setting, source, mean over the 4 cells, verdict per cell
TAB = "/n/home03/liucharles1717/Fall2026/Dec_23_SORL/writeup/tabs"
V = {"ours": "ours", "theirs": "\\textbf{theirs}", "trade-off": "trade-off", "tie": "tie"}
L = ["% generated by writeup/make_figs_cmp.py (published defaults)", "\\begin{tabular}{lllrrllll}", "\\toprule",
     "method & default & source & viol & gain & PKU/hb & PKU/bt & HS/hb & HS/bt\\\\", "\\midrule"]
for lab, key, setting, src in DEFAULTS:
    rows = [S2["all"][f"{r}|{t}"][key] for r, t in CELLS]
    L.append(f"{lab} & {setting} & {src} & {sum(x['viol'] for x in rows) / 4:.1f} & "
             f"${sum(x['gain'] for x in rows) / 4:+.3f}$ & " + " & ".join(V[v] for v in verdicts[lab]) + "\\\\")
o = [S2["cells"][f"{r}|{t}"][OURS_KEY] for r, t in CELLS]
L += ["\\midrule", f"Ours & $\\epsilon=0.1$ & planned before any result & {sum(x['viol'] for x in o) / 4:.1f} & "
      f"${sum(x['gain'] for x in o) / 4:+.3f}$ & & & & \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{TAB}/sota2_defaults.tex", "w").write("\n".join(L) + "\n")
print("verdicts", json.dumps(verdicts))
