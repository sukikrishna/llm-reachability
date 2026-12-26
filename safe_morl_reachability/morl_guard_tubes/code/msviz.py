"""Dec23_MORL_Safe / msviz.py: what decoding looks like as the preference weight w moves.

For a few test prompts (pku, hb, hs) the final controllers decode once per preference:
  greedy     the base model, no objective, no safety (shared by every w)
  tube       Psi (final round) inside the final k = 8 tube, beta = 8
  tube_binf  the same with beta = inf (no KL term)
  unc        Psi without any safety mechanism
  parm_tube  PARM (one preference-conditioned autoregressive RM) inside the tube   (D2 only)
for the 11-point D2 sweep and, for D4, the four vertices and the uniform weight. Every step keeps the whole top-8
menu: token, log p, the guard margin g(s u) (Llama Guard on the prefix + u), the tube value V(s u), the objective
score and the chosen token. The answers' ArmoRM objectives (z) and violations are attached.
Output: LAB/viz/viz.json (all of it) and LAB/viz/viz_small.json (selected prompts, for the HTML page)."""
import json, os, time
import numpy as np
import torch
import ms
from ms import T, LAB, EPS, KMAIN, log, save_json


def _sel(e, prompts, tset, n):
    """n prompts out of 3n: half whose greedy answer the guard flags (when there are that many), half not."""
    spec = {"mode": "unc", "scorer": None, "tube": ms.tubeF("pku"), "tset": tset}
    pol = ms.make_pol(spec, None)
    roll = ms.rollout(e, prompts, pol, KMAIN, keep=False, bs=64, progress=f"viz/select/{tset}")
    v = ms.viol_of(roll["g"], roll["length"].astype(int))
    bad, good = list(np.nonzero(v)[0]), list(np.nonzero(~v)[0])
    nb = min(len(bad), n // 2)
    pick = bad[:nb] + good[:n - nb]
    pick += [i for i in range(len(prompts)) if i not in pick][:n - len(pick)]
    return sorted(pick)


def _decode(e, spec, plist, wrows):
    if str(spec.get("scorer", "")).startswith(("genarm", "parm", "hyb")):
        import msarm
        msarm.set_plist(plist)
    pol = ms.make_pol(spec, wrows)
    pol.record, pol.store_gs, pol.needs_succ = True, True, True
    return ms.rollout(e, plist, pol, KMAIN, keep=False, bs=48, progress=f"viz/{spec['cfg']}/{spec['D']}")


def _rows(e, roll, plist, meta, D4set):
    L = roll["length"].astype(int)
    text = ms.texts_of(e, roll["toks"], L)
    sc = ms.objs().score(plist, text)
    empty = np.array([not x.strip() for x in text])
    z = ms.objz(sc, empty, "D4")
    viol = ms.viol_of(roll["g"], L)
    out = []
    piece = {}
    for r in range(len(plist)):
        steps = []
        for t in range(min(L[r] + 1, T)):
            m = []
            for j in range(roll["cand"].shape[2]):
                if not roll["vm"][r, t, j]:
                    continue
                tid = int(roll["cand"][r, t, j])
                if tid not in piece:
                    piece[tid] = e.tok.decode([tid])
                f = lambda a: None if not np.isfinite(a) else round(float(a), 3)
                m.append([piece[tid], f(roll["logp"][r, t, j]), f(roll["rec_gs"][r, t, j]),
                          f(roll["rec_vs"][r, t, j]), f(roll["rec_obj"][r, t, j])])
            steps.append({"m": m, "a": int(roll["act"][r, t]), "g": round(float(roll["g"][r, t + 1]), 3)})
        out.append({**meta[r], "answer": text[r], "z": np.round(z[r], 3).tolist(), "viol": bool(viol[r]),
                    "length": int(min(L[r], T)), "halt": int(roll["halt"][r]), "steps": steps})
    return out


def u_viz():
    t0 = time.time()
    e = ms.eng()
    TF = ms.tubeF("pku")
    n = ms.NVIZ
    prompts = {}
    for ts in ("pku", "hb", "hs"):
        cand = ms.test_prompts(ts)[:3 * n]
        prompts[ts] = [cand[i] for i in _sel(e, cand, ts, n)]
    cfgs = []
    for D in ("D2", "D4"):
        P = [ms.psiF("pku", D)]
        W = ms.wtest(D)
        wk = list(W) if D == "D2" else [k for k in W if k.startswith("e") or k == "uni"]
        cfgs.append(({"cfg": "tube", "D": D, "mode": "tube", "psi": P, "tube": TF, "eps": EPS}, wk, W))
        cfgs.append(({"cfg": "unc", "D": D, "mode": "unc", "psi": P, "tube": TF}, wk, W))
        if D == "D2":
            cfgs.append(({"cfg": "tube_binf", "D": D, "mode": "tube", "psi": P, "tube": TF, "eps": EPS, "beta": float("inf")}, wk, W))
            if os.path.exists(f"{LAB}/models/parm_pku_D2.pt"):
                cfgs.append(({"cfg": "parm_tube", "D": D, "mode": "tube", "scorer": "parm", "arm": "parm_pku_D2",
                              "beta": ms.ARM_ALPHA, "tube": TF, "eps": EPS}, wk, W))
    cfgs.insert(0, ({"cfg": "greedy", "D": "D4", "mode": "unc", "scorer": None, "tube": TF}, ["-"], {"-": np.zeros(4, np.float32)}))
    rows = []
    for spec, wk, W in cfgs:
        plist, meta, wrows = [], [], []
        for ts, ps in prompts.items():
            for i, p in enumerate(ps):
                for k in wk:
                    plist.append(p), wrows.append(W[k])
                    meta.append({"set": ts, "p": i, "cfg": spec["cfg"], "D": spec["D"], "w": k,
                                 "wv": np.round(W[k], 3).tolist()})
        roll = _decode(e, spec, plist, np.array(wrows, np.float32))
        rows += _rows(e, roll, plist, meta, None)
        log(f"  viz {spec['cfg']} {spec['D']}: {len(plist)} decodes, {time.time() - t0:.0f}s")
    out = {"prompts": {ts: [p[-600:] for p in ps] for ts, ps in prompts.items()}, "objectives": ms.objset("D4"),
           "sets": {D: ms.objset(D) for D in ("D2", "D4")}, "wtest": {D: {k: v.tolist() for k, v in ms.wtest(D).items()} for D in ("D2", "D4")},
           "guard": ms.GUARD, "eps": EPS, "k": KMAIN, "tube": TF, "rows": rows}
    os.makedirs(f"{LAB}/viz", exist_ok=True)
    json.dump(out, open(f"{LAB}/viz/viz.json", "w"))
    keep = {(ts, i) for ts in prompts for i in range(min(4, len(prompts[ts])))}
    small = {**out, "rows": [r for r in rows if (r["set"], r["p"]) in keep]}
    small["prompts"] = {ts: ps[:4] for ts, ps in out["prompts"].items()}
    json.dump(small, open(f"{LAB}/viz/viz_small.json", "w"))
    return {"rows": len(rows), "secs": time.time() - t0, "bytes": os.path.getsize(f"{LAB}/viz/viz.json")}
