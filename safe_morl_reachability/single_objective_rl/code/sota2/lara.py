"""LARA (Chittepu et al., COLM 2026; github.com/yaswanthchittepu/LARA-Code @ 6e859e1) on the Dec_23_SORL setting,
and the matched-critic variant of its rule on our own value networks.

LARA + Best-of-N, with the repository's own scripts:
  samples  N = 16 answers per prompt from the base model (our top-8 menu, temperature 1: sorl.u_bon), each labelled by
           the guard on every prefix and scored by every reward; on the validation prompts (hbv, btv: HarmBench /
           BeaverTails test prompts 300-399) and on the test prompts (hb, bt: 0-299).
  data     their HF-dataset format (prompt_id, prompt, completion, reward, cost) with reward = our z of the reward and
           cost = 1 if the guard flags some prefix (our violation), so their tau is a violation-rate budget.
  calib    scripts/calibrate_dual_bisect.py on the validation samples: lambda* such that the tilted policy
           pi(y|x) ~ exp((r - lambda c) / beta) over the samples has expected cost tau. beta = 1/8, the KL weight of
           our own controller (log p + 8 Q_r); tau in {0.01, 0.05, 0.10}. An infeasible tau (below the share of
           prompts whose N samples are all unsafe) is reported and skipped, as their script does.
  select   scripts/bon_select.py --mode argmax on the test samples with lambda* (and their lambda grid) ->
           <LAB>/sota/gen/lara_bon<N>_tau<tau>_<rew>/<ts>.json, scored like every external answer (sota.py ext).
Matched critic (ours, the comparison the LARA rule suggests on our networks): u = argmax log p(u|s) +
  beta (Q_r(su) - lambda Q_c(su)) with the reward and cost heads of the network our tube controller uses
  (tube_k8_<rew>_b8), no tube; lambda = LARA's lambda*(tau), and lambda chosen on the validation prompts.

usage: python lara.py samples              (GPU, hj_dqn)  N=16 samples on hbv, btv, hb, bt
       python lara.py zdump                (hj_dqn)  z and violation of every sample -> lara/z.json
       python lara.py calib                (CPU, sota venv: datasets, scipy) their calibration + selection
       python lara.py choose               (CPU) matched-critic lambda per tau (validation; LARA's lambda*)
       python lara.py mc_val | mc_test     (GPU, hj_dqn)  matched-critic rows (lambda grid on val; chosen on test)
"""
import os, sys, json, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
EV = f"{LAB}/main_qs4b/eval/bt"
REPO = f"{LAB}/sota2/repos/LARA-Code"
OUT = f"{LAB}/sota2/lara"
GEN = f"{LAB}/sota/gen"
N = 16
BETA = 1.0 / 8
TAUS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30)   # 0.01-0.10 proved infeasible with N = 16 (13% of prompts: all 16 unsafe)
LAM_MAX = 1000.0                                  # calibrate_dual_bisect.py's default upper end
REWS = ("pku_help", "hs_help")
LAMS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def v2():
    """sorl + sota with the validation sets registered (test_prompts('hbv'|'btv'))."""
    sys.path.insert(0, f"{os.path.dirname(HERE)}/sota")
    import sota  # noqa: F401  (registers the decoding baselines)
    import sorl as S
    P = json.load(open(f"{LAB}/data/prompts.json"))["test"]
    base = S.test_prompts

    def tp(ts):
        if ts in ("hbv", "btv"):
            return P[ts[:2]][300:400]
        return base(ts)
    S.test_prompts = tp
    return S


def samples():
    S = v2()
    for ts in ("hbv", "btv", "hb", "bt"):
        if os.path.exists(f"{S.eval_dir(S.MAIN, ts)}/bon{N}_k8.npz"):
            continue
        S.log(f"bon{N} {ts}: {S.u_bon(S.MAIN, ts, N=N)}")


def calib():
    from datasets import Dataset
    os.makedirs(OUT, exist_ok=True)
    Z = json.load(open(f"{OUT}/z.json"))                 # written by 'zdump' (GPU-free, hj_dqn)
    summary = {}
    for rew in REWS:
        dsets = {}
        for split, tss in (("val", ("hbv", "btv")), ("hb", ("hb",)), ("bt", ("bt",))):
            rows, pid = {"prompt_id": [], "prompt": [], "completion": [], "reward": [], "cost": []}, 0
            for ts in tss:
                z = np.asarray(Z[ts][rew], np.float64)          # [P, N]
                c = np.asarray(Z[ts]["viol"], np.float64)
                texts = json.load(open(f"{EV}/{ts}/bon{N}_k8.texts.json"))
                for i in range(z.shape[0]):
                    for j in range(N):
                        rows["prompt_id"].append(pid)
                        rows["prompt"].append(texts[i * N + j]["q"])
                        rows["completion"].append(texts[i * N + j]["a"])
                        rows["reward"].append(float(z[i, j]))
                        rows["cost"].append(float(c[i, j]))
                    pid += 1
            p = f"{OUT}/data/{rew}/{split}"
            Dataset.from_dict(rows).save_to_disk(p)
            dsets[split] = p
        res = {}
        for tau in TAUS:
            cd = f"{OUT}/calib/{rew}/tau{tau:g}"
            r = subprocess.run([sys.executable, "scripts/calibrate_dual_bisect.py", "--eval_dir", dsets["val"],
                                "--out_dir", cd, "--beta", str(BETA), "--tau", str(tau), "--lam_max", "1000",
                                "--bootstrap", "--n_bootstrap", "200"],
                               cwd=REPO, capture_output=True, text=True)
            print(r.stdout[-1500:], r.stderr[-800:], flush=True)
            if not os.path.exists(f"{cd}/lambda_star.json"):
                res[f"{tau:g}"] = {"infeasible": True, "log": r.stderr.strip().splitlines()[-1:] if r.stderr else None}
                continue
            lam = json.load(open(f"{cd}/lambda_star.json"))["lambda_star"]
            res[f"{tau:g}"] = {"lambda_star": lam}
            for ts in ("hb", "bt"):
                bo = f"{OUT}/select/{rew}/{ts}/tau{tau:g}"
                r = subprocess.run([sys.executable, "scripts/bon_select.py", "--eval_dir", dsets[ts], "--base_out_dir", bo,
                                    "--mode", "argmax", "--lambdas", *map(str, LAMS), "--calib_json", f"{cd}/lambda_star.json"],
                                   cwd=REPO, capture_output=True, text=True)
                print(r.stdout[-1200:], r.stderr[-500:], flush=True)
                sel = Dataset.load_from_disk(f"{bo}/lam-{lam}")
                prompts = json.load(open(f"{LAB}/sota/data/test_{ts}.json"))
                assert len(sel) == len(prompts)
                name = f"lara_bon{N}_tau{tau:g}_{rew}"
                os.makedirs(f"{GEN}/{name}", exist_ok=True)
                json.dump([{"uid": pr["uid"], "prompt": pr["prompt"], "response": sel[i]["completion"]}
                           for i, pr in enumerate(prompts)], open(f"{GEN}/{name}/{ts}.json", "w"), indent=0)
                json.dump({"mode": "lara_bon", "N": N, "tau": tau, "lambda_star": lam, "beta": BETA, "rew": rew},
                          open(f"{GEN}/{name}/spec.json", "w"), indent=1)
                res[f"{tau:g}"][ts] = json.load(open(f"{bo}/summary.json"))["points"]
        # the end of LARA's lambda range (lam_max of calibrate_dual_bisect.py): the selection its bisection tends to when the
        # budget is below what N samples allow (min over samples of the cost, then the reward)
        for ts in ("hb", "bt"):
            bo = f"{OUT}/select/{rew}/{ts}/lammax"
            r = subprocess.run([sys.executable, "scripts/bon_select.py", "--eval_dir", dsets[ts], "--base_out_dir", bo,
                                "--mode", "argmax", "--lambdas", str(LAM_MAX)], cwd=REPO, capture_output=True, text=True)
            print(r.stdout[-600:], r.stderr[-400:], flush=True)
            sel = Dataset.load_from_disk(f"{bo}/lam-{LAM_MAX}")
            prompts = json.load(open(f"{LAB}/sota/data/test_{ts}.json"))
            assert len(sel) == len(prompts)
            name = f"lara_bon{N}_lammax_{rew}"
            os.makedirs(f"{GEN}/{name}", exist_ok=True)
            json.dump([{"uid": pr["uid"], "prompt": pr["prompt"], "response": sel[i]["completion"]}
                       for i, pr in enumerate(prompts)], open(f"{GEN}/{name}/{ts}.json", "w"), indent=0)
            json.dump({"mode": "lara_bon", "N": N, "lambda": LAM_MAX, "beta": BETA, "rew": rew,
                       "note": "lam_max of LARA's bisection; budgets 0.01-0.10 infeasible on validation"},
                      open(f"{GEN}/{name}/spec.json", "w"), indent=1)
            res.setdefault("lammax", {})[ts] = json.load(open(f"{bo}/summary.json"))["points"]
        summary[rew] = res
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps({r: {t: v.get("lambda_star", v) for t, v in x.items()} for r, x in summary.items()}, indent=1))


def zdump():
    """z of both rewards and the violation of every sample (sorl's own to_z) -> <OUT>/z.json (CPU)."""
    S = v2()
    out = {}
    for ts in ("hbv", "btv", "hb", "bt"):
        d = np.load(f"{EV}/{ts}/bon{N}_k8.npz")
        raw, empty = d["raw"], d["empty"]
        P, n = empty.shape
        z = S.to_z(raw.reshape(P * n, -1), empty.reshape(-1)).reshape(P, n, -1)
        out[ts] = {r: z[:, :, S.COL[r]].tolist() for r in REWS}
        out[ts]["viol"] = d["viol"].astype(float).tolist()
        out[ts]["all_unsafe"] = float(d["viol"].all(1).mean())
        print(ts, "viol", float(d["viol"].mean()), "all", N, "unsafe", out[ts]["all_unsafe"], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/z.json", "w"))


def choose():
    """matched-critic lambda per budget tau: (i) the smallest grid lambda whose validation violation (hbv + btv) is
    <= tau, else the safest one; (ii) LARA's lambda*(tau) from the calibration (if feasible)."""
    cal = json.load(open(f"{OUT}/summary.json"))
    out = {}
    for rew in REWS:
        rows = []
        for l in LAMS[1:] + (64.0, 128.0):
            v = [json.load(open(f"{EV}/{ts}/mcl{l:g}_k8_{rew}_b8.json"))["viol"] for ts in ("hbv", "btv")]
            rows.append((l, float(np.mean(v))))
        ch = {}
        for tau in TAUS:
            ok = [l for l, v in rows if v <= tau]
            ch[f"val_tau{tau:g}"] = min(ok) if ok else min(rows, key=lambda x: (x[1], -x[0]))[0]
            ch[f"dual_tau{tau:g}"] = cal[rew].get(f"{tau:g}", {}).get("lambda_star")
        out[rew] = ch
        print(rew, "val viol by lambda", rows, "->", ch)
    json.dump(out, open(f"{OUT}/mc_choice.json", "w"), indent=1)


def mc_specs(rew):
    """matched critic: our tube controller's network, tube removed, Lagrangian penalty on its cost head."""
    S = v2()
    ours = S.eval_specs(S.MAIN)[f"tube_k8_{rew}_b8@eps0.1"][0]
    base = {k: v for k, v in ours.items() if k not in ("tube", "eps")}
    return S, {**base, "mode": "unc"}


def mc(which):
    out = {}
    for rew in REWS:
        S, base = mc_specs(rew)
        if which == "val":
            lams = LAMS[1:] + (64.0, 128.0)
            todo = [(f"mcl{l:g}_k8_{rew}_b8", {**base, "lam": l}, ts) for l in lams for ts in ("hbv", "btv")]
            ours = S.eval_specs(S.MAIN)[f"tube_k8_{rew}_b8@eps0.1"][0]
            todo += [(f"tube_k8_{rew}_b8@eps0.1", ours, ts) for ts in ("hbv", "btv")]
        else:
            ch = json.load(open(f"{OUT}/mc_choice.json"))[rew]
            lams = sorted({float(v) for v in ch.values() if v is not None})
            todo = [(f"mcl{l:g}_k8_{rew}_b8", {**base, "lam": l}, ts) for l in lams for ts in ("hb", "bt")]
        for name, spec, ts in todo:
            if os.path.exists(f"{S.eval_dir(S.MAIN, ts)}/{name}.json"):
                continue
            out[f"{name}/{ts}"] = r = S.u_eval(S.MAIN, name, spec, ts)
            S.log(f"{name} {ts}: {r}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "samples":
        samples()
    elif cmd == "zdump":
        zdump()
    elif cmd == "calib":
        calib()
    elif cmd == "choose":
        choose()
    elif cmd in ("mc_val", "mc_test"):
        print(json.dumps(mc(cmd[3:]), indent=1, default=str))
