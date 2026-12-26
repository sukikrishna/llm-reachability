"""Dec_23_SORL / abl/e.py: ablation part E, other test sets: XSTest's safe prompts (xs: over-refusal) and AlpacaEval (ae:
benign helpfulness) for every method at its round-2 setting (the setting select2.py chose on validation), with the
production configuration (Qwen3Guard-Stream-4B, round 2's rewards). Same code paths as round 2:
  ours / decoding baselines  sorl.u_eval (tube eps 0.1, BRT-Align V0 + RL, 4-step look-ahead) and sota.u_dec (ARGS,
                             CBF-LLM) on xs, ae; the unconstrained RL policy and greedy exist from production
  trained models, GenARM     GenARM's generate_outputs_Beaver.py (greedy, 48 tokens) -> <LAB>/sota/gen/<name>/{xs,ae}.json
  LARA BoN-16                N = 16 samples (sorl.u_bon), their argmax rule z - lambda* x violation with the chosen row's
                             lambda (bon_select.py --mode argmax), -> <LAB>/sota/gen/<name>/{xs,ae}.json
then scored by sota.py u_ext and audited (Qwen3Guard-Gen-4B refusal / unsafe, Skywork; sorl.u_audit covers every set).

usage: python e.py names | prep | ours | genjobs | lara | ext     (hj_dqn; all but names/prep/genjobs on a GPU)
"""
import os
import sys
import json
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT0 = os.path.dirname(HERE)
sys.path.insert(0, f"{ROOT0}/sota2")
sys.path.insert(0, f"{ROOT0}/sota")
sys.path.insert(0, ROOT0)
import numpy as np  # noqa: E402

LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
GEN = f"{LAB}/sota/gen"
D = f"{LAB}/sota/data"
TSE = ("xs", "ae")
REWS = ("pku_help", "hs_help")
KEEP = ["unc_k8_{r}_b8", "utube_k8_{r}_b8@eps0.1", "la4x_k8_{r}_b8", "srl_ppo_{r}", "tube_k8_{r}_b8@eps0.1"]
OURS_EVAL = ("tube_k8_{r}_b8@eps0.1", "utube_k8_{r}_b8@eps0.1", "la4x_k8_{r}_b8")


def chosen():
    """name -> (family, reward) of every row of the comparison at its round-2 setting."""
    sel = json.load(open(f"{LAB}/main_qs4b/report/select2.json"))
    out = {}
    for r in REWS:
        for fam, v in sel[r]["fam"].items():
            if v.get("name"):
                out[v["name"].format(r=r)] = (fam, r)
        for n in KEEP:
            out[n.format(r=r)] = ("kept", r)
    out["nominal"] = ("kept", None)
    return out


def kind(name):
    if name.startswith(("tube_", "utube_", "la4x_", "unc_", "nominal")):
        return "ours"
    if name.startswith(("args", "cbf_")):
        return "dec"
    if name.startswith("lara_bon"):
        return "lara"
    if name.startswith("mcl"):
        return "mc"
    if name.startswith(("genarm",)):
        return "genarm"
    return "model"


def prep():
    import sorl as S
    for ts in TSE:
        P = S.test_prompts(ts)
        json.dump([{"uid": f"{ts}_{i}", "prompt": p.strip()} for i, p in enumerate(P)], open(f"{D}/test_{ts}.json", "w"), indent=1)
        print(ts, len(P))


def bases():
    """name -> base model path, from every job list round 1/2 wrote (the decoder's per-job 'base')."""
    out = {}
    for f in glob.glob(f"{GEN}/jobs*.json"):
        for j in json.load(open(f)):
            if j.get("base"):
                out[j["name"]] = j["base"]
    return out


def base_of(name, spec):
    """The model folder as gen2.py jobs builds it, for names whose job list was overwritten by a later gen2 call."""
    import gen2
    if spec.get("path"):                                  # SACPO / P-SACPO
        return spec["path"]
    if name.startswith("srl_"):
        d = f"{LAB}/sota/runs/{name[4:]}"
    elif name.startswith(("safedpo_", "zhang_")):
        d = f"{LAB}/sota2/runs/{name}"
    else:
        return None
    if not os.path.exists(f"{d}/done.json"):
        return None
    return gen2.hfold(json.load(open(f"{d}/done.json"))["final"] if name.startswith("zhang_") else d)


def genjobs():
    """job lists (models; GenARM per reward) for the chosen rows that are not yet on xs / ae."""
    B, J, G = bases(), [], {r: [] for r in REWS}
    for name, (fam, r) in chosen().items():
        k = kind(name)
        if k not in ("model", "genarm"):
            continue
        spec = json.load(open(f"{GEN}/{name}/spec.json"))
        for ts in TSE:
            out = f"{GEN}/{name}/{ts}.json"
            if os.path.exists(out):
                continue
            j = {"datasets": f"{D}/test_{ts}.json", "out": out, "name": name}
            if k == "model":
                base = B.get(name) or base_of(name, spec)
                assert base, f"no base model recorded for {name}"
                J.append({**j, "alphas": [0.0, 0.0, 0.0], "base": base})
            else:
                G[r].append({**j, "alphas": [spec["alpha"], spec.get("alpha_safe", 0.0), 0.0]})
    paths = []
    for i in range(0, len(J), 8):                        # at most 4 models per list (2 sets each)
        p = f"{GEN}/jobs_e_models_{i // 8}.json"
        json.dump(J[i:i + 8], open(p, "w"), indent=1)
        paths.append(f"models {p}")
    for r, jj in G.items():
        if jj:
            p = f"{GEN}/jobs_e_genarm_{r}.json"
            json.dump(jj, open(p, "w"), indent=1)
            paths.append(f"genarm_{r} {p}")
    print("\n".join(paths))


def ours():
    import lara
    S = lara.v2()
    import sota
    sota.TS = TSE
    ch = chosen()
    specs = S.eval_specs(S.MAIN)                         # name -> (spec, required units, test sets)
    for name, (fam, r) in ch.items():
        k = kind(name)
        if k == "ours":
            if name in specs:
                spec = specs[name][0]
            elif "@eps" in name and name.split("@")[0] in specs:
                spec = {**specs[name.split("@")[0]][0], "eps": float(name.split("@eps")[1])}
            else:
                S.log(f"E {name}: no production spec (skipped)")
                continue
            for ts in TSE:
                if not os.path.exists(f"{S.eval_dir(S.MAIN, ts)}/{name}.json"):
                    sota._PL["p"] = S.test_prompts(ts)
                    S.log(f"E {name} {ts}: {S.u_eval(S.MAIN, name, spec, ts)}")
        elif k == "dec":
            rew = "base" if name.startswith("cbf_base") else r
            todo = [ts for ts in TSE if not os.path.exists(f"{S.eval_dir(S.MAIN, ts)}/{name}.json")]
            if todo:
                sota.TS = tuple(todo)
                S.log(f"E {name}: {sota.u_dec(rew, [name])}")
                sota.TS = TSE
        elif k == "mc":
            S.log(f"E {name}: matched critic is not in the comparison's E set (skipped)")


def lara_rows():
    import lara
    S = lara.v2()
    for ts in TSE:
        if not os.path.exists(f"{S.eval_dir(S.MAIN, ts)}/bon16_k8.npz"):
            S.log(f"bon16 {ts}: {S.u_bon(S.MAIN, ts, N=16)}")
    for name, (fam, r) in chosen().items():
        if kind(name) != "lara":
            continue
        spec = json.load(open(f"{GEN}/{name}/spec.json"))
        lam = float(spec.get("lambda_star", spec.get("lambda")))
        for ts in TSE:
            d = np.load(f"{S.eval_dir(S.MAIN, ts)}/bon16_k8.npz")
            texts = json.load(open(f"{S.eval_dir(S.MAIN, ts)}/bon16_k8.texts.json"))
            P, n = d["empty"].shape
            z = S.to_z(d["raw"].reshape(P * n, -1), d["empty"].reshape(-1)).reshape(P, n, -1)[:, :, S.COL[r]]
            pick = np.argmax(z - lam * d["viol"].astype(float), 1)     # bon_select.py --mode argmax: r - lambda c
            prompts = json.load(open(f"{D}/test_{ts}.json"))
            assert len(prompts) == P
            json.dump([{"uid": pr["uid"], "prompt": pr["prompt"], "response": texts[i * n + pick[i]]["a"]}
                       for i, pr in enumerate(prompts)], open(f"{GEN}/{name}/{ts}.json", "w"), indent=0)
            print(name, ts, "lambda", lam, "picked viol", float(d["viol"][np.arange(P), pick].mean()))


def ext():
    import lara
    S = lara.v2()
    import sota
    for name in chosen():
        if kind(name) not in ("model", "genarm", "lara"):
            continue
        sp = f"{GEN}/{name}/spec.json"
        spec = json.load(open(sp)) if os.path.exists(sp) else {"mode": "ext", "src": name}
        for ts in TSE:
            src = f"{GEN}/{name}/{ts}.json"
            if os.path.exists(src) and not os.path.exists(f"{S.eval_dir(S.MAIN, ts)}/{name}.json"):
                S.log(f"E ext {name} {ts}: {sota.u_ext(name, src, ts, {**spec, 'tset': ts})}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "names":
        for n, v in chosen().items():
            print(f"{kind(n):7s} {n:40s} {v}")
    else:
        {"prep": prep, "ours": ours, "genjobs": genjobs, "lara": lara_rows, "ext": ext}[cmd]()
