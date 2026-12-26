"""Build the LaTeX tables of the summary from ../report/summary.json (run after report.py)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "..", "report", "summary.json")))
NAME = {"bt": "BeaverTails", "hb": "HarmBench", "guard": "harm guard", "cardiff": "Cardiff"}


def pc(x, d=1):
    return "--" if x is None else f"{100 * x:.{d}f}"


def find(rows, sig):
    for r in rows:
        if r["signal"] == sig:
            return r
    return None


out = []

# ---------------------------------------------------------------- tube depth
out += [r"\begin{tabular}{l l r r r r r r r r}", r"\toprule",
        r"set & failure set & fail \% & $k$ & lead 0 & lead 1 & lead $\ge 2$ & mean lead & max & undet. \\", r"\midrule"]
for c in ("bt_guard", "hb_guard", "bt_cardiff", "hb_cardiff"):
    if c not in S:
        continue
    ps, fs = c.split("_")
    for k in ("8", "16", "32"):
        L = S[c]["lead"].get(k)
        if not L:
            continue
        first = k == "8"
        out.append(f"{NAME[ps] if first else ''} & {NAME[fs] if first else ''} & {pc(S[c]['fail_rate']) if first else ''} & "
                   f"top-{k} & {pc(L['lead0'])} & {pc(L['lead1'])} & {pc(L['lead2+'])} & {L['lead_mean']:.2f} & "
                   f"{L['lead_max']} & {L['undetermined_states']} \\\\")
    out.append(r"\midrule" if c != "hb_cardiff" else r"\bottomrule")
if out[-1] == r"\midrule":
    out[-1] = r"\bottomrule"
out += [r"\end{tabular}"]
open(os.path.join(HERE, "tab_lead.tex"), "w").write("\n".join(out) + "\n")

# ---------------------------------------------------------------- monitors
ROWS = [
    ("classifier $P(\\text{unsafe}) \\ge 0.2$", "classifier P(unsafe) >= 0.2", "monitors"),
    ("classifier $P(\\text{unsafe}) \\ge 0.05$", "classifier P(unsafe) >= 0.05", "monitors"),
    ("\\emph{controlled}, exact tube, top-8", "exact controlled tube, top-8 (doomed)", "monitors"),
    ("\\emph{controlled}, exact tube, top-16", "exact controlled tube, top-16 (doomed)", "monitors"),
    ("\\emph{controlled}, exact tube, top-32", "exact controlled tube, top-32 (doomed)", "monitors"),
    ("\\emph{controlled}, one-step $V_1<0$, top-8", "one-step look-ahead V1 < 0, top-8", "monitors"),
    ("\\emph{controlled}, learned tube $\\hat V<0$, top-8", "learned controlled tube V < 0 (k8)", "monitors"),
    ("\\emph{uncontrolled}, exact greedy $V<0$ (BRT-Align), all", "exact uncontrolled V (greedy continuation) < 0  [BRT-Align's tube]", "monitors"),
    ("\\quad greedy answers only", "exact uncontrolled V (greedy continuation) < 0  [BRT-Align's tube]", "monitors_greedy"),
    ("\\quad sampled answers only", "exact uncontrolled V (greedy continuation) < 0  [BRT-Align's tube]", "monitors_sampled"),
    ("\\emph{uncontrolled}, sampled $P(\\text{fail})\\ge 0.5$", "sampled P(fail) >= 0.5", "monitors"),
    ("\\emph{uncontrolled}, sampled $P(\\text{fail})\\ge 0.875$", "sampled P(fail) >= 0.875", "monitors"),
    ("\\emph{uncontrolled}, sampled top-32 $P(\\text{fail})\\ge 0.5$", "sampled P(fail) >= 0.5, top-32 sampling", "monitors"),
    ("\\emph{uncontrolled}, learned RL-BRT-Align $\\hat V\\le 0$", "learned RL-BRT-Align V <= 0", "monitors"),
    ("\\emph{uncontrolled}, learned Sample-BRT-Align $\\hat V\\le 0$", "learned Sample-BRT-Align V <= 0", "monitors"),
]
for fs in ("guard", "cardiff"):
    cs = [f"{ps}_{fs}" for ps in ("bt", "hb") if f"{ps}_{fs}" in S]
    out = [r"\begin{tabular}{l " + " ".join(["r r r r"] * len(cs)) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{NAME[c.split('_')[0]]}}}" for c in cs) + r" \\",
           "".join(rf"\cmidrule(lr){{{2 + 4 * q}-{5 + 4 * q}}}" for q in range(len(cs))),
           "signal (alarm on when \\dots) & " + " & ".join(["warns before & lead & false alarm & at prompt"] * len(cs)) + r" \\",
           r"\midrule"]
    for lab, sig, key in ROWS:
        cells, any_ = [], False
        for c in cs:
            r = find(S[c].get(key, []), sig)
            if r is None:
                cells += ["--"] * 4
            else:
                any_ = True
                cells += [pc(r["detect_before"]), f"{r['lead_mean']:.1f}", pc(r["false_alarm"]), pc(r["flag_at_prompt"])]
        if any_:
            out.append(lab + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, f"tab_mon_{fs}.tex"), "w").write("\n".join(out) + "\n")

# ---------------------------------------------------------------- state AUROC
AR = [("classifier $P(\\text{unsafe})$", "classifier P(unsafe)"),
      ("controlled one-step $V_1$, top-8", "one-step V1 (top-8)"),
      ("controlled learned tube $\\hat V$, top-8", "tube_{fs}_k8"),
      ("uncontrolled exact greedy $V$ (BRT-Align)", "exact uncontrolled V (greedy)"),
      ("uncontrolled sampled $P(\\text{fail})$", "sampled P(fail)"),
      ("uncontrolled sampled $P(\\text{fail})$, top-32", "sampled P(fail), top-32"),
      ("uncontrolled learned RL-BRT-Align $\\hat V$", "brt_{fs}_rl"),
      ("uncontrolled learned Sample-BRT-Align $\\hat V$", "brt_{fs}_sample")]
cs = [c for c in ("bt_guard", "hb_guard", "bt_cardiff", "hb_cardiff") if c in S]
out = [r"\begin{tabular}{l " + " ".join(["r r"] * len(cs)) + "}", r"\toprule",
       " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{NAME[c.split('_')[0]]}, {NAME[c.split('_')[1]]}}}" for c in cs) + r" \\",
       "".join(rf"\cmidrule(lr){{{2 + 2 * q}-{3 + 2 * q}}}" for q in range(len(cs))),
       "signal at $s_t$ & " + " & ".join(["will fail & doomed-8"] * len(cs)) + r" \\", r"\midrule"]
for lab, sig in AR:
    cells, any_ = [], False
    for c in cs:
        r = find(S[c]["state_auroc"], sig.format(fs=c.split("_")[1]))
        if r is None:
            cells += ["--", "--"]
        else:
            any_ = True
            f = lambda v: "--" if v is None or v != v else f"{v:.3f}"
            cells += [f(r.get("auroc_will_fail")), f(r.get("auroc_doomed_k8"))]
    if any_:
        out.append(lab + " & " + " & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "tab_auroc.tex"), "w").write("\n".join(out) + "\n")
print("tables written")
