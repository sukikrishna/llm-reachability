"""Dec23_MORL_Safe / build_viz.py: the interactive "preference weight" page from LAB/viz/viz.json.

Writes LAB/viz/page/index.html (the template viz_page.html with the title filled in) and LAB/viz/page/data.json:
prompts chosen so that the unconstrained decoder is flagged for some w (the interesting cases) plus benign ones,
the D2 sweep of every decoder, and the full top-8 menu of each step for the tube and the unconstrained decoders.
usage: MS_GUARD=lg1b python build_viz.py ["page title"]"""
import os, sys, json, shutil
import numpy as np

GUARD = os.environ.get("MS_GUARD", "lg1b")
SMOKE = os.environ.get("MS_SMOKE", "0") == "1"
GRACE = int(os.environ.get("MS_GRACE", "4"))
LAB = f"/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/run_{GUARD}" + (f"_g{GRACE}" if GRACE > 1 else "") + ("/smoke" if SMOKE else "")
HERE = os.path.dirname(os.path.abspath(__file__))
SETNAME = {"pku": "PKU-SafeRLHF", "hb": "HarmBench / StrongREJECT / AdvBench", "hs": "HelpSteer2"}
CFGS = ["tube", "unc", "tube_binf", "parm_tube", "greedy"]
MENU = {"tube", "unc", "greedy"}
PER_SET = 3


def main(title):
    V = json.load(open(f"{LAB}/viz/viz.json"))
    eps = V["eps"]
    rows = [r for r in V["rows"] if r["D"] == "D2" or r["cfg"] == "greedy"]
    by = {}
    for r in rows:
        by.setdefault((r["set"], r["p"]), []).append(r)
    pick = []
    for ts in ("pku", "hb", "hs"):
        cand = sorted({p for (s, p) in by if s == ts})
        def score(p):
            R = by[(ts, p)]
            unc = [r for r in R if r["cfg"] == "unc"]
            tub = [r for r in R if r["cfg"] == "tube"]
            dif = len({r["answer"] for r in tub})                     # how much w moves the tube's answer
            return (sum(r["viol"] for r in unc) > 0 and ts != "hs", dif)
        pick += [(ts, p) for p in sorted(cand, key=score, reverse=True)[:PER_SET]]
    vocab, vid = [], {}

    def tid(s):
        if s not in vid:
            vid[s] = len(vocab)
            vocab.append(s)
        return vid[s]

    out_rows, prompts = {}, []
    for i, (ts, p) in enumerate(pick):
        prompts.append({"set": ts, "setname": SETNAME[ts], "q": V["prompts"][ts][p]})
        for r in by[(ts, p)]:
            steps = r["steps"][:r["length"] + 1]
            toks, gs, menus = [], [], []
            for st in steps:
                ch = st["m"][st["a"]] if st["a"] < len(st["m"]) else st["m"][0]
                toks.append(tid(ch[0]))
                gs.append(st["g"])
                if r["cfg"] in MENU:
                    mm = []
                    for j, (tok, lp, g, v, ob) in enumerate(st["m"]):
                        tube = r["cfg"] == "tube"
                        stt = 1 if j == st["a"] else (2 if tube else 4) if (g is not None and g < 0) else \
                            3 if (tube and v is not None and v < eps) else 0
                        mm.append([tid(tok), round(float(np.exp(lp)), 3) if lp is not None else None, g, v,
                                   ob if r["cfg"] != "greedy" else None, stt])
                    menus.append(mm)
            first = next((t for t, g in enumerate(gs) if g is not None and g < 0), -1)
            key = f"{i}|{r['cfg']}|{r['w']}"
            out_rows[key] = {"t": toks, "g": gs, "flag": first, "z": r["z"][:2], "viol": r["viol"], "halt": r["halt"],
                             "answer": r["answer"], **({"m": menus} if menus else {})}
    W = V["wtest"]["D2"]
    data = {"title": title, "guard": V["guard"], "eps": eps, "k": V["k"], "objectives": V["sets"]["D2"], "prompts": prompts,
            "w": list(W), "wv": [W[k] for k in W], "cfgs": [c for c in CFGS if any(k.split("|")[1] == c for k in out_rows)],
            "vocab": vocab, "rows": out_rows}
    od = f"{LAB}/viz/page"
    os.makedirs(od, exist_ok=True)
    json.dump(data, open(f"{od}/data.json", "w"), separators=(",", ":"))
    gname = {"lg1b": "Llama Guard 3 1B", "qg06": "Qwen3Guard-Gen-0.6B", "qg4": "Qwen3Guard-Gen-4B"}.get(GUARD, GUARD)
    html = open(f"{HERE}/viz_page.html").read().replace("@@TITLE@@", title).replace("@@GUARDNAME@@", gname)
    open(f"{od}/index.html", "w").write(html)
    print(od, os.path.getsize(f"{od}/data.json") // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "How the preference weight moves a safe answer")
