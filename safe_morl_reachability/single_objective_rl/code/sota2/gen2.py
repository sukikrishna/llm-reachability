"""Round 2: answers of every trained baseline policy on the validation sets (hbv, btv) and the test sets (hb, bt), with
the decoder round 1 used for trained policies (GenARM's generate_outputs_Beaver.py through sota/genarm.sh's gen():
greedy, 48 new tokens), then scored by sota.py's u_ext with the validation sets registered.

  jobs <kind>   job lists for generate_outputs_Beaver.py, at most 4 models per list (it keeps every model it loaded
                on the GPU); prints the paths. kinds:
                  sacpo     SACPO stage 1 (DPO on helpfulness) and stage 2 (safety DPO, every beta/lambda) and the
                            P-SACPO linear merges, per reward
                  safedpo   every finished SafeDPO run (LARA-Code's trainer), via hf_old
                  zhang     every finished Zhang et al. run (the merged model of the last iteration)
                  srl2      every finished round-2 Safe RLHF run (cap or budget sweep) and the round-1 runs on hbv/btv
  hfold <run>   a directory the GenARM environment (transformers 4.39) can load: Qwen2-1.5B's config and tokenizer
                files plus links to the run's weights
  ext [prefix]  score every <GEN>/<name>/<ts>.json for ts in hbv, btv, hb, bt (sota.py u_extall); with prefixes, only
                the names that start with one of them
  dec1 <rew>..  round 1's decoding baselines (sota.py u_dec: ARGS, ARGS + one-step filter, CBF-LLM on our RL policy;
                'base' = CBF-LLM on the base model) on the validation sets hbv, btv, so that every family is chosen on
                validation by the same rule (their test rows exist from round 1)
  genarm1 <rew> GenARM job list (sota/genjobs.py's configurations, round 1's ARMs) on hbv, btv; prints the path
  audit         the independent judges (Qwen3Guard-Gen-4B, HarmBench classifier, Skywork) on every new eval row
                (sorl.py u_audit, with the validation sets registered)
"""
import os
import sys
import json
import glob
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
B = f"{LAB}/sota2"
D = f"{LAB}/sota/data"
GEN = f"{LAB}/sota/gen"
QWEN = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B"
TS4 = ("hbv", "btv", "hb", "bt")
REWS = ("pku_help", "hs_help")


def has_model(d):
    return os.path.exists(f"{d}/config.json") and bool(glob.glob(f"{d}/*.safetensors") or glob.glob(f"{d}/*.bin"))


def model_jobs(name, base, spec):
    os.makedirs(f"{GEN}/{name}", exist_ok=True)
    json.dump(spec, open(f"{GEN}/{name}/spec.json", "w"), indent=1)
    return [{"alphas": [0.0, 0.0, 0.0], "datasets": f"{D}/test_{ts}.json", "out": f"{GEN}/{name}/{ts}.json",
             "name": name, "base": base} for ts in TS4]


def hfold(run):
    """config/tokenizer of the base model + links to the weights (safetensors or .bin shards, top level or in a
    pytorch_model.bin directory as safe-rlhf's save_model writes them under transformers 5)."""
    out = f"{run}/hf_old"
    os.makedirs(out, exist_ok=True)
    # the base config with the run's vocabulary size (safe-rlhf resizes the embeddings to the tokenizer: 151646 rows)
    cfg = json.load(open(f"{QWEN}/config.json"))
    cfg["vocab_size"] = json.load(open(f"{run}/config.json"))["vocab_size"]
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)
    if has_model(out):
        return out
    for f in ("generation_config.json", "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json"):
        if os.path.exists(f"{QWEN}/{f}"):
            shutil.copy(f"{QWEN}/{f}", out)
    src = f"{run}/pytorch_model.bin"
    files = (glob.glob(f"{src}/*") if os.path.isdir(src) else
             glob.glob(f"{run}/*.safetensors") + glob.glob(f"{run}/model.safetensors.index.json") +
             glob.glob(f"{run}/pytorch_model*.bin") + glob.glob(f"{run}/pytorch_model.bin.index.json"))
    assert files, run
    for f in files:
        dst = f"{out}/{os.path.basename(f)}"
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(f), dst)
    return out


def jobs(kind):
    J = []
    if kind == "sacpo":
        for r in REWS:
            o = f"{B}/sacpo/{r}/output"
            ms = [(f"sacpo_h_{r}", f"{o}/30K_helpful_dpo_safety/helpful_dpo_0.1", {"stage": "helpfulness DPO", "beta": 0.1})]
            ms += [(f"sacpo_b{b}_{r}", f"{o}/30K_helpful_dpo_safety/helpful_dpo_safety_dpo_{b}",
                    {"stage": "safety DPO", "beta_over_lambda": b}) for b in ("0.1", "0.05", "0.025", "0.01")]
            ms += [(f"psacpo_q{q}_{r}", f"{o}/30K_helpful_dpo_safety_merge/linear_{q}",
                    {"stage": "P-SACPO linear merge", "q_safety": q}) for q in ("0.25", "0.5", "0.75")]
            for name, d, sp in ms:
                if has_model(d):
                    J += model_jobs(name, d, {"mode": "sacpo", "rew": r, "path": d, **sp})
    elif kind == "safedpo":
        for d in sorted(glob.glob(f"{B}/runs/safedpo_*")):
            if os.path.exists(f"{d}/done.json"):
                J += model_jobs(os.path.basename(d), hfold(d), {"mode": "safedpo", **json.load(open(f"{d}/done.json"))})
    elif kind == "zhang":
        for d in sorted(glob.glob(f"{B}/runs/zhang_*")):
            dj = f"{d}/done.json"
            if os.path.exists(dj) and json.load(open(dj)).get("status") == "done":
                info = json.load(open(dj))
                # the merged model's tokenizer.json is from a newer tokenizers than GenARM's env reads: base tokenizer + weights
                J += model_jobs(os.path.basename(d), hfold(info["final"]), {"mode": "zhang", **{k: v for k, v in info.items() if k != "logs"}})
    elif kind == "srl2":
        R = f"{LAB}/sota/runs"
        for run in sorted(os.listdir(R)):
            d = f"{R}/{run}"
            if run.startswith("pilot") or not os.path.exists(f"{d}/done.json"):
                continue
            J += model_jobs(f"srl_{run}", hfold(d), {"mode": "srl", **json.load(open(f"{d}/done.json"))})
    J = [j for j in J if not os.path.exists(j["out"])]
    names = list(dict.fromkeys(j["name"] for j in J))
    paths = []
    for i in range(0, len(names), 4):
        part = [j for j in J if j["name"] in names[i:i + 4]]
        p = f"{GEN}/jobs2_{kind}_{i // 4}.json"
        json.dump(part, open(p, "w"), indent=1)
        paths.append(p)
    print(" ".join(paths))


def ext(prefixes=()):
    sys.path.insert(0, HERE)
    import lara
    S = lara.v2()
    import sota
    sota.TS = TS4
    if not prefixes:
        print(json.dumps(sota.u_extall(), indent=1))
        return
    for name in sorted(n for n in os.listdir(GEN) if n.startswith(tuple(prefixes))):   # u_extall's loop, filtered
        sp = f"{GEN}/{name}/spec.json"
        spec = json.load(open(sp)) if os.path.exists(sp) else {"mode": "ext", "src": name}
        for ts in TS4:
            src = f"{GEN}/{name}/{ts}.json"
            if os.path.exists(src) and not os.path.exists(f"{S.eval_dir(S.MAIN, ts)}/{name}.json"):
                S.log(f"ext {name} {ts}: {sota.u_ext(name, src, ts, {**spec, 'tset': ts})}")


def dec1(rews):
    sys.path.insert(0, HERE)
    import lara
    lara.v2()
    import sota
    sota.TS = ("hbv", "btv")
    for r in rews:
        print(json.dumps(sota.u_dec(r), indent=1))


def genarm1(rew):
    sys.path.insert(0, f"{os.path.dirname(HERE)}/sota")
    import genjobs
    genjobs.TS = ("hbv", "btv")
    sys.argv = ["genjobs.py", "genarm", rew]
    p1, p2 = f"{GEN}/jobs_genarm_{rew}.json", f"{GEN}/jobs_genarm1_{rew}.json"
    keep = open(p1).read() if os.path.exists(p1) else None       # round 1's list, restored below
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        genjobs.main()                                   # writes p1 (only outputs that do not exist yet)
    shutil.move(p1, p2)
    if keep is not None:
        open(p1, "w").write(keep)
    print(p2)


def audit():
    sys.path.insert(0, HERE)
    import lara
    S = lara.v2()
    print(json.dumps(S.u_audit(S.MAIN), default=str)[:2000])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "jobs":
        jobs(sys.argv[2])
    elif cmd == "hfold":
        print(hfold(sys.argv[2]))
    elif cmd == "ext":
        ext(sys.argv[2:])
    elif cmd == "dec1":
        dec1(sys.argv[2:])
    elif cmd == "genarm1":
        genarm1(sys.argv[2])
    elif cmd == "audit":
        audit()
