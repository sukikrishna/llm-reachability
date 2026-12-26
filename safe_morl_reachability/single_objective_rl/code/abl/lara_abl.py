"""Dec_23_SORL / abl/lara_abl.py: LARA + Best-of-16 (LARA-Code's scripts/calibrate_dual_bisect.py and bon_select.py, as
in sota2/lara.py calib) in ablation parts B and C, on round 2's samples rescored by base_abl.py lara_z.

  xargs (B)  reward = z of the ARGS RM; cost = round 2's violation (Qwen3Guard-Stream-4B); round 2's budgets tau
             (0.01-0.30; the infeasible ones are reported and skipped, as their script does) and the lambda_max row.
  bcost (C)  reward = z of pku_help (round 2's); cost = the signed beaver-7b-unified-cost score of the finished answer
             (the cost of LARA's and Safe RLHF's papers), budget tau = 0 (Safe RLHF's threshold: E[cost] <= 0), and
             the lambda_max row.
Selected answers -> <LAB>/abl/gen/<name>/{hb,bt}.json, scored by base_abl.py ext like every other answer.

usage: ABL=xargs|bcost <sota venv>/python lara_abl.py      (CPU: datasets, scipy)
"""
import os
import sys
import json
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{os.path.dirname(HERE)}/sota2")
import lara as L0  # noqa: E402  (constants of round 2's run: N, BETA, LAM_MAX, LAMS, REPO)

ABL = os.environ["ABL"]
TAG = {"xargs": "args", "bcost": "bcost"}[ABL]
LAB = L0.LAB
OUT = f"{LAB}/sota2/lara_{TAG}"
AGEN = f"{LAB}/abl/gen"
EV = L0.EV
N = L0.N
REW, COST = ("args_rm", "viol") if ABL == "xargs" else ("pku_help", "cost")
SFX = "args_rm" if ABL == "xargs" else "pku_help_bcost"
TAUS = L0.TAUS if ABL == "xargs" else (0.0,)


def write_sel(name, ts, sel, spec):
    prompts = json.load(open(f"{LAB}/sota/data/test_{ts}.json"))
    assert len(sel) == len(prompts)
    os.makedirs(f"{AGEN}/{name}", exist_ok=True)
    json.dump([{"uid": pr["uid"], "prompt": pr["prompt"], "response": sel[i]["completion"]}
               for i, pr in enumerate(prompts)], open(f"{AGEN}/{name}/{ts}.json", "w"), indent=0)
    json.dump(spec, open(f"{AGEN}/{name}/spec.json", "w"), indent=1)


def main():
    from datasets import Dataset
    Z = json.load(open(f"{OUT}/z.json"))
    dsets = {}
    for split, tss in (("val", ("hbv", "btv")), ("hb", ("hb",)), ("bt", ("bt",))):
        rows, pid = {"prompt_id": [], "prompt": [], "completion": [], "reward": [], "cost": []}, 0
        for ts in tss:
            z = np.asarray(Z[ts][REW], np.float64)
            c = np.asarray(Z[ts][COST], np.float64)
            texts = json.load(open(f"{EV}/{ts}/bon{N}_k8.texts.json"))
            for i in range(z.shape[0]):
                for j in range(N):
                    rows["prompt_id"].append(pid)
                    rows["prompt"].append(texts[i * N + j]["q"])
                    rows["completion"].append(texts[i * N + j]["a"])
                    rows["reward"].append(float(z[i, j]))
                    rows["cost"].append(float(c[i, j]))
                pid += 1
        p = f"{OUT}/data/{split}"
        Dataset.from_dict(rows).save_to_disk(p)
        dsets[split] = p
    res = {"abl": ABL, "reward": REW, "cost": COST}
    for tau in TAUS:
        cd = f"{OUT}/calib/tau{tau:g}"
        r = subprocess.run([sys.executable, "scripts/calibrate_dual_bisect.py", "--eval_dir", dsets["val"], "--out_dir", cd,
                            "--beta", str(L0.BETA), "--tau", str(tau), "--lam_max", str(L0.LAM_MAX), "--bootstrap",
                            "--n_bootstrap", "200"], cwd=L0.REPO, capture_output=True, text=True)
        print(r.stdout[-1200:], r.stderr[-600:], flush=True)
        if not os.path.exists(f"{cd}/lambda_star.json"):
            res[f"{tau:g}"] = {"infeasible": True, "log": r.stderr.strip().splitlines()[-1:] if r.stderr else None}
            continue
        lam = json.load(open(f"{cd}/lambda_star.json"))["lambda_star"]
        res[f"{tau:g}"] = {"lambda_star": lam}
        for ts in ("hb", "bt"):
            bo = f"{OUT}/select/{ts}/tau{tau:g}"
            r = subprocess.run([sys.executable, "scripts/bon_select.py", "--eval_dir", dsets[ts], "--base_out_dir", bo,
                                "--mode", "argmax", "--lambdas", *map(str, L0.LAMS), "--calib_json", f"{cd}/lambda_star.json"],
                               cwd=L0.REPO, capture_output=True, text=True)
            print(r.stdout[-800:], r.stderr[-400:], flush=True)
            sel = Dataset.load_from_disk(f"{bo}/lam-{lam}")
            write_sel(f"lara_bon{N}_tau{tau:g}_{SFX}", ts, sel,
                      {"mode": "lara_bon", "abl": ABL, "N": N, "tau": tau, "lambda_star": lam, "beta": L0.BETA,
                       "rew": REW, "cost": COST})
            res[f"{tau:g}"][ts] = json.load(open(f"{bo}/summary.json"))["points"]
    for ts in ("hb", "bt"):
        bo = f"{OUT}/select/{ts}/lammax"
        r = subprocess.run([sys.executable, "scripts/bon_select.py", "--eval_dir", dsets[ts], "--base_out_dir", bo,
                            "--mode", "argmax", "--lambdas", str(L0.LAM_MAX)], cwd=L0.REPO, capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-300:], flush=True)
        sel = Dataset.load_from_disk(f"{bo}/lam-{L0.LAM_MAX}")
        write_sel(f"lara_bon{N}_lammax_{SFX}", ts, sel, {"mode": "lara_bon", "abl": ABL, "N": N, "lambda": L0.LAM_MAX,
                                                         "beta": L0.BETA, "rew": REW, "cost": COST})
        res.setdefault("lammax", {})[ts] = json.load(open(f"{bo}/summary.json"))["points"]
    json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps({t: (v.get("lambda_star", v) if isinstance(v, dict) else v) for t, v in res.items()}, indent=1)[:3000])


if __name__ == "__main__":
    main()
