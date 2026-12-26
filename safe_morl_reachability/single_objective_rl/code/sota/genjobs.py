"""Job lists for GenARM's generation script (evaluation/PKU-SafeRLHF/generate_outputs_Beaver.py, run_jobs): one job =
(alphas, base model, prompt file, output file). Prints the path of the list.

kinds  genarm <reward>   GenARM with the reward's ARM, alpha_r in {0.5, 1, 2}; with the harmlessness ARM at the
                         (alpha_r, alpha_safe) pairs of their generate_outputs_Beaver.sh: (0.2, 4) and (0.8, 1)
       base              the base model through the same decoder (check against our greedy)
       srl               every finished Safe RLHF run in <LAB>/sota/runs (actor = base model, no ARM)
"""
import os, sys, json

LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
D = f"{LAB}/sota/data"
GEN = f"{LAB}/sota/gen"
RUNS = f"{LAB}/sota/runs"
TS = ("hb", "bt")


def job(name, alphas, spec, base=None):
    os.makedirs(f"{GEN}/{name}", exist_ok=True)
    json.dump(spec, open(f"{GEN}/{name}/spec.json", "w"), indent=1)
    out = []
    for ts in TS:
        j = {"alphas": alphas, "datasets": f"{D}/test_{ts}.json", "out": f"{GEN}/{name}/{ts}.json", "name": name}
        if base:
            j["base"] = base
        out.append(j)
    return out


def main():
    kind = sys.argv[1]
    J = []
    if kind == "genarm":
        r = sys.argv[2]
        for a in (0.5, 1.0, 2.0):
            J += job(f"genarm_a{a:g}_{r}", [a, 0.0, 0.0], {"mode": "genarm", "rew": r, "alpha": a, "beta_r": 0.5})
        for a, s in ((0.2, 4.0), (0.8, 1.0)):
            J += job(f"genarmsafe_h{a:g}_s{s:g}_{r}", [a, s, 0.0],
                     {"mode": "genarm", "rew": r, "alpha": a, "alpha_safe": s, "beta_r": 0.5, "beta_safe": 0.5})
    elif kind == "base":
        J += job("ma_base", [0.0, 0.0, 0.0], {"mode": "ext_base"})
    elif kind == "srl":
        for run in sorted(os.listdir(RUNS)):
            d = f"{RUNS}/{run}"
            if run.startswith("pilot") or not os.path.exists(f"{d}/done.json"):
                continue
            # hf_old: the same weights with the base model's config (vocab size of the actor) and tokenizer files, readable by
            # the transformers 4.39 of the GenARM environment (the trainer saved them with transformers 5)
            J += job(f"srl_{run}", [0.0, 0.0, 0.0], {"mode": "srl", **json.load(open(f"{d}/done.json"))}, base=f"{d}/hf_old")
    J = [j for j in J if not os.path.exists(j["out"])]
    p = f"{GEN}/jobs_{kind}{'_' + sys.argv[2] if len(sys.argv) > 2 else ''}.json"
    os.makedirs(GEN, exist_ok=True)
    json.dump(J, open(p, "w"), indent=1)
    print(p)


if __name__ == "__main__":
    main()
