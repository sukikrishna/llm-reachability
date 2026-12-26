"""Validation selection for the round-2 baselines (hbv + btv = HarmBench / BeaverTails test prompts 300-399, 200 prompts;
never used in any test table). Every knob of every baseline is chosen here, before its test rows are looked at.

  cap         Safe RLHF's multiplier cap (5 = their scripts, 20, 50, 100) at budget 5%: the cap whose validation
              violation meets the budget with the highest reward; if none does, the lowest validation violation
  families    the validation metrics of every configuration of every family, and the configuration each family
              contributes to the head-to-head table: the highest validation reward among those whose validation
              violation is not above ours (ours = tube k8, eps 0.1, on the same 200 prompts); if none is that safe,
              the safest one. Writes <LAB>/report/select2.json.

usage: python select2.py cap | families
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import importlib.util
spec = importlib.util.spec_from_file_location("sorl_report", f"{os.path.dirname(HERE)}/report.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
DS, VAL = "bt", ("hbv", "btv")
REWS = ("pku_help", "hs_help")
OURS = "tube_k8_{r}_b8@eps0.1"
OUT = f"{R.LAB}/report/select2.json"
CAPS = (("5", "srl_lag0.05_{r}"), ("20", "srl_lag0.05_cap20_{r}"), ("50", "srl_lag0.05_cap50_{r}"), ("100", "srl_lag0.05_cap100_{r}"))


_Z = {}


def lara_val(lam, r, sets=VAL):
    """LARA's bon_select rule on the stored best-of-16 samples (sota2/lara/z.json): per prompt the sample with the
    largest z - lam * violation (first on ties, as numpy argmax)."""
    if not _Z:
        _Z.update(json.load(open("/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/lara/z.json")))
    v, z = [], []
    for ts in sets:
        Zr, C = np.asarray(_Z[ts][r], float), np.asarray(_Z[ts]["viol"], float)
        k = np.argmax(Zr - lam * C, axis=1)
        v.append(C[np.arange(len(k)), k] > 0.5)
        z.append(Zr[np.arange(len(k)), k])
    v, z = np.concatenate(v), np.concatenate(z)
    return {"viol": float(100 * v.mean()), "z": float(z.mean()), "n": int(len(v))}


def val(name, r):
    """pooled over hbv + btv: violation %, mean z of reward r, n; None if a set is missing."""
    if name.startswith("lara_bon16_"):
        sp = json.load(open(f"{R.LAB}/../sota/gen/{name.format(r=r)}/spec.json"))
        return lara_val(float(sp.get("lambda_star", sp.get("lambda"))), r)
    v, z = [], []
    for ts in VAL:
        e = R.ev(DS, ts, name.format(r=r))
        if e is None:
            return None
        v.append(np.asarray(e["_viol"], bool))
        z.append(e["_z"][:, R.RC[r]])
    v, z = np.concatenate(v), np.concatenate(z)
    return {"viol": float(100 * v.mean()), "z": float(z.mean()), "n": int(len(v))}


def pick(cands, limit):
    """highest z among violation <= limit, else the lowest violation (ties: higher z)."""
    ok = [c for c in cands if c[1]["viol"] <= limit + 1e-9]
    if ok:
        return max(ok, key=lambda c: c[1]["z"]), True
    return min(cands, key=lambda c: (c[1]["viol"], -c[1]["z"])), False


def cap():
    out = {}
    for r in REWS:
        cands = [(c, val(n, r)) for c, n in CAPS]
        cands = [c for c in cands if c[1] is not None]
        for c, m in cands:
            print(f"{r} cap {c}: val viol {m['viol']:.1f}%  z {m['z']:+.3f}")
        (best, m), met = pick(cands, 5.0)
        out[r] = {"cap": best, "met_budget": met, "val": dict(cands)}
        print(f"{r}: cap {best} ({'meets' if met else 'misses'} the 5% budget on validation)")
    json.dump(out, open(f"{R.LAB}/report/select2_cap.json", "w"), indent=1)


def families():
    from families2 import families as fams
    res = {}
    for r in REWS:
        ours = val(OURS, r)
        res[r] = {"ours": ours, "fam": {}}
        for fam, items in fams(r).items():
            cands = [(lab, val(nm, r), nm) for lab, nm in items]
            cands = [c for c in cands if c[1] is not None]
            if not cands:
                continue
            (lab, m, nm), met = pick([(c[0], c[1], c[2]) for c in cands], ours["viol"]) if ours else ((None, None, None), False)
            res[r]["fam"][fam] = {"chosen": lab, "name": nm, "as_safe_as_ours": met,
                                  "val": {c[0]: {**c[1], "name": c[2]} for c in cands}}
            print(f"{r} | {fam}: {lab} (val viol {m['viol']:.1f}% z {m['z']:+.3f}; ours {ours['viol']:.1f}% {ours['z']:+.3f})"
                  f"{'' if met else '  -- no setting as safe as ours'}")
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    {"cap": cap, "families": families}[sys.argv[1]]()
