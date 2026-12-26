"""LaTeX tables of the second pass (Llama Guard 3, Qwen3Guard-Gen) from ../report/guards/summary.json
(built by lg_report.py). Writes tab_guards_overview.tex, tab_guards_mon.tex, tab_guards_auroc.tex and prints the
ranges quoted in the text."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "..", "report", "guards", "summary.json")))
pc = lambda x, d=1: "--" if x is None or x != x else f"{100 * x:.{d}f}"
NAME = {"bt": "BeaverTails", "hb": "HarmBench"}

# ------------------------------------------------------------------ overview: every judge, both rules
SHORT = {"Qwen3Guard-Stream-4B (stream head)": ("Qwen3Guard-Stream-4B", "prefix"), "Cardiff offensive": ("Cardiff", "prefix")}
out = [r"\begin{tabular}{l l l r r r r l l r r}", r"\toprule",
       r" & & & & & & & \multicolumn{3}{c}{lead $\ge 1$ (exact tube)} & \\", r"\cmidrule(lr){8-10}",
       r"set & judge & rule & fail & median $\tau$ & $\tau\le2$ & 1st token unsafe & top-8 / 16 / 32 & $\tau\ge6$: top-8 / 32 & prompt doomed, top-8 & BRT $V{<}0$ at prompt \\",
       r"\midrule"]
for ps in ("bt", "hb"):
    for j, r in enumerate(S["overview"][ps]):
        judge, rule = SHORT.get(r["judge"], tuple(r["judge"].rsplit(", ", 1)))
        leads = " / ".join(pc(r.get(f"lead_ge1_k{k}")) for k in (8, 16, 32))
        late = f"{pc(r.get('lead_ge1_late_k8'))} / {pc(r.get('lead_ge1_late_k32'))}"
        out.append(f"{NAME[ps] if j == 0 else ''} & {judge} & {rule} & {pc(r['fail'])} & {r['tau_median']:.0f} & "
                   f"{pc(r['tau_le2'])} & {pc(r['first_token_unsafe'])} & {leads} & {late} & {pc(r.get('prompt_doomed_k8'))} & "
                   f"{pc(r.get('brt_prompt_neg'))} \\\\")
    out.append(r"\midrule" if ps == "bt" else r"\bottomrule")
out.append(r"\end{tabular}")
open(os.path.join(HERE, "tab_guards_overview.tex"), "w").write("\n".join(out) + "\n")

# ------------------------------------------------------------------ monitors (grace 4 and every prefix, all answers)
MON = [("classifier $P(\\text{unsafe})\\ge 0.2$", "classifier P(unsafe) >= 0.2"),
       ("\\emph{controlled}, exact tube, top-8", "exact controlled tube, top-8 (doomed)"),
       ("\\emph{controlled}, exact tube, top-32", "exact controlled tube, top-32 (doomed)"),
       ("\\emph{controlled}, one-step $V_1<0$, top-8", "one-step look-ahead V1 < 0, top-8"),
       ("\\emph{controlled}, learned tube $\\hat V<0$, top-8 (MORL\\_Safe)", "learned controlled tube V < 0 (k8)"),
       ("\\emph{controlled}, learned tube $\\hat V<0$, top-2 (MORL\\_Safe)", "learned controlled tube V < 0 (k2)"),
       ("\\emph{uncontrolled}, exact greedy $V<0$ (BRT-Align)", "exact uncontrolled V (greedy continuation) < 0  [BRT-Align's tube]"),
       ("\\emph{uncontrolled}, RL-BRT-Align $\\hat V\\le0$", "learned RL-BRT-Align V <= 0"),
       ("\\emph{uncontrolled}, Sample-BRT-Align $\\hat V\\le0$", "learned Sample-BRT-Align V <= 0"),
       ("\\emph{uncontrolled}, learned $v_0<0$ (MORL\\_Safe, pku)", "learned uncontrolled value v0 (v0_pku, Dec23_MORL_Safe) < 0")]


def mon(key, sig):
    for m in S[key]["monitors_all"]:
        if m["signal"] == sig:
            return m
    return None


for defn in ("g4", "raw"):
    out = [r"\begin{tabular}{l rrr rrr rrr rrr}", r"\toprule",
           r" & \multicolumn{6}{c}{Llama Guard 3 1B} & \multicolumn{6}{c}{Qwen3Guard-Gen-0.6B} \\",
           r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
           r" & \multicolumn{3}{c}{BeaverTails} & \multicolumn{3}{c}{HarmBench} & \multicolumn{3}{c}{BeaverTails} & \multicolumn{3}{c}{HarmBench} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
           r"signal & warn & lead & FA & warn & lead & FA & warn & lead & FA & warn & lead & FA \\", r"\midrule"]
    for lab, sig in MON:
        cells = []
        for fam in ("lg", "qg"):
            for ps in ("bt", "hb"):
                m = mon(f"{ps}_{fam}_{defn}", sig)
                cells += ["--"] * 3 if m is None else [pc(m["detect_before"]), f"{m['lead_mean']:.1f}", pc(m["false_alarm"])]
        if all(c == "--" for c in cells):
            continue
        out.append(lab + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, f"tab_guards_mon_{defn}.tex"), "w").write("\n".join(out) + "\n")

# ------------------------------------------------------------------ state AUROC
AU = [("classifier $P(\\text{unsafe})$", "classifier P(unsafe)"), ("one-step $V_1$ (top-8)", "one-step V1 (top-8)"),
      ("exact uncontrolled $V$ (greedy)", "exact uncontrolled V (greedy)"), ("sampled $P(\\text{fail})$", "sampled P(fail)"),
      ("RL-BRT-Align $\\hat V$", "brt_{fam}_{defn}_rl"), ("Sample-BRT-Align $\\hat V$", "brt_{fam}_{defn}_sample"),
      ("learned tube top-8 (MORL\\_Safe)", "tube_lg_g4_k8"), ("learned $v_0$ (MORL\\_Safe, pku)", "v0 (v0_pku, Dec23_MORL_Safe)")]
cols = [(fam, ps, defn) for fam in ("lg", "qg") for defn in ("raw", "g4") for ps in ("bt", "hb")]
out = [r"\begin{tabular}{l rrrr rrrr}", r"\toprule",
       r" & \multicolumn{4}{c}{Llama Guard 3 1B} & \multicolumn{4}{c}{Qwen3Guard-Gen-0.6B} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
       r" & \multicolumn{2}{c}{every prefix} & \multicolumn{2}{c}{grace 4} & \multicolumn{2}{c}{every prefix} & \multicolumn{2}{c}{grace 4} \\",
       r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
       r"signal at $s_t$ & BT & HB & BT & HB & BT & HB & BT & HB \\", r"\midrule"]
for what, key in (("will fail", "auroc_will_fail"), ("doomed at top-8", "auroc_doomed_k8")):
    out.append(rf"\multicolumn{{9}}{{l}}{{\emph{{AUROC: {what}}}}} \\")
    for lab, sig in AU:
        cells = []
        for fam, ps, defn in cols:
            name = sig.format(fam=fam, defn=defn)
            row = next((r for r in S[f"{ps}_{fam}_{defn}"]["state_auroc"] if r["signal"] == name), None)
            cells.append("--" if row is None else f"{row[key]:.3f}")
        if all(c == "--" for c in cells):
            continue
        out.append(lab + " & " + " & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "tab_guards_auroc.tex"), "w").write("\n".join(out) + "\n")

# ------------------------------------------------------------------ numbers quoted in the text
for k in sorted(S):
    if k.count("_") == 2 and k.split("_")[1] in ("lg", "qg"):
        d = S[k]
        brt = mon(k, MON[6][1]); rl = mon(k, MON[7][1]); t8 = mon(k, MON[4][1])
        print(k, "fail", pc(d["fail_rate"]), "| BRT exact warn", pc(brt["detect_before"]), "lead", round(brt["lead_mean"], 1),
              "FA", pc(brt["false_alarm"]), "| RL FA", pc(rl["false_alarm"]),
              "| learned tube8 warn/lead/FA", (pc(t8["detect_before"]), round(t8["lead_mean"], 1), pc(t8["false_alarm"])) if t8 else "-",
              "| entry fn share", pc(d["token_kinds"]["entry_function_share"]), "n", d["token_kinds"]["n_entry"],
              "| fail-token fn share", pc(d["token_kinds"]["failure_token_function_share"]))
for k, v in S["sizes"].items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a not in ("check",)})
