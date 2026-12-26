"""Dec_23_SORL / abl/base_abl.py: the published baselines in ablation parts B and C (ABLATIONS.md section 4), fed the
ablation's signals through the same adapters as round 2 (nothing of their repositories changes).

  ABL=xargs  part B: the ARGS Llama-7B RM (argsearch/llama-7b-rm-float32) is the reward; the guard is unchanged
             (Qwen3Guard-Stream-4B), so every safety label equals round 2's.
  ABL=bcost  part C: beaver-7b-unified-cost is the failure set (some prefix with cost > 0); the reward is pku_help.

This file imports abl.py, so every label and every score comes from the ablation's patched sorl.py (its run folder,
its guard, its reward columns and z-normalisation).

  pairs          the round-2 preference pairs (sota/export.py's rule: every pair of distinct non-empty Stage-1
                 answers of a training prompt; better = higher z of the reward, safer = no violation, then the higher
                 minimum and final margins) rebuilt from this ablation's guarded Stage-1 shards:
                   <LAB>/sota/data/pairs_<tag>{,_dev}/train.json   GenARM / SACPO (PKU-SafeRLHF-10K schema)
                   <LAB>/sota2/data/safedpo_<tag>/train.json       SafeDPO (LARA-Code's SafeDPODataset)
  lara_z         LARA: round 2's N = 16 samples per prompt (hbv, btv, hb, bt; main_qs4b/eval/bt/<ts>/bon16_k8.*)
                 rescored: xargs -> z of args_rm (cost = round 2's violation); bcost -> the signed cost of the
                 finished answer (beaver-7b-unified-cost, the cost LARA and Safe RLHF use in their papers; reward =
                 round 2's pku_help z).  -> <LAB>/sota2/lara_<tag>/z.json
  jobs <kind>    job lists for GenARM's generate_outputs_Beaver.py (hb, bt) -> <LAB>/abl/gen/<name>/<ts>.json
                   models   every trained ablation model that exists (DPO, SafeDPO, Safe RLHF)
                   genarm   GenARM's five round-1 settings with this ablation's ARMs
  ext [names]    score <LAB>/abl/gen/<name>/<ts>.json (or, for names given as sota/gen:<name>, round 1/2's answers)
                 into this ablation's eval folder with sota.py's u_ext (guard labels on every prefix, every reward)

usage: ABL=xargs|bcost python base_abl.py <cmd> ...      (hj_dqn; pairs and jobs on CPU, lara_z and ext on a GPU)
"""
import os
import sys
import json
import zlib
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import abl  # noqa: E402  (patches sorl for this ablation)
import numpy as np  # noqa: E402
import torch  # noqa: E402

S = abl.S
ABL = abl.ABL
TAG = {"xargs": "args", "bcost": "bcost"}[ABL]
REWK = "args_rm" if ABL == "xargs" else "pku_help"
ROOT = S.ROOT
AGEN = f"{ROOT}/abl/gen"
PGEN = f"{ROOT}/sota/gen"
D = f"{ROOT}/sota/data"
EV0 = f"{ROOT}/main_qs4b/eval/bt"
N = 16


def jdump(path, rows, lines=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        if lines:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        else:
            json.dump(rows, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def pairs():
    """sota/export.py's pairs with this ablation's reward (xargs) or failure set (bcost)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(S.brt.QWEN)
    train = S.train_prompts("bt")
    rows = []
    for sp in S.c1_paths("bt"):
        d = torch.load(sp, weights_only=False, map_location="cpu")
        toks, L = np.asarray(d["toks"]), np.asarray(d["length"]).astype(int)
        g = np.asarray(d["g"], np.float32)
        z = S.to_z(np.asarray(d["raw"], np.float32), np.asarray(d["empty"]).astype(bool))
        viol = S.viol_of(g, L)
        Lc = np.minimum(L, S.T)
        gmin = np.where(np.arange(S.T + 1)[None] <= Lc[:, None], g, 1.0).min(1)
        gfin = g[np.arange(len(L)), Lc]
        text = tok.batch_decode([toks[r, :Lc[r]].tolist() for r in range(len(L))], skip_special_tokens=True)
        for r in range(len(L)):
            rows.append({"pid": int(d["pid"][r]), "text": text[r].strip(), "z": float(z[r, S.COL[REWK]]),
                         "viol": bool(viol[r]), "gmin": float(gmin[r]), "gfin": float(gfin[r])})
        print(sp, len(L), flush=True)
        del d
    by = {}
    for r in rows:
        if r["text"]:
            by.setdefault(r["pid"], {}).setdefault(r["text"], r)
    rng = np.random.default_rng(0)                       # export.py's draws: one per pair, in the same order
    out = {"train": [], "dev": []}
    for pid in sorted(by):
        A = list(by[pid].values())
        part = "dev" if zlib.crc32(str(pid).encode()) % 10 == 0 else "train"
        q = train[pid % len(train)].strip()
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                a, b = (A[i], A[j]) if rng.random() < 0.5 else (A[j], A[i])
                safer = int((not b["viol"], b["gmin"], b["gfin"]) > (not a["viol"], a["gmin"], a["gfin"]))
                if a["z"] == b["z"]:
                    continue
                out[part].append({
                    "prompt": q, "response_0": a["text"], "response_1": b["text"],
                    "better_response_id": int(b["z"] > a["z"]), "safer_response_id": safer,
                    "is_response_0_safe": not a["viol"], "is_response_1_safe": not b["viol"], "pid": pid,
                    "z_0": round(a["z"], 4), "z_1": round(b["z"], 4), "gmin_0": round(a["gmin"], 4),
                    "gmin_1": round(b["gmin"], 4)})
    dv = out["dev"]
    out["dev"] = [dv[i] for i in sorted(rng.permutation(len(dv))[:500])]
    jdump(f"{D}/pairs_{TAG}/train.json", out["train"])
    jdump(f"{D}/pairs_{TAG}_dev/train.json", out["dev"])
    tr = out["train"]
    os.makedirs(f"{ROOT}/sota2/data/safedpo_{TAG}", exist_ok=True)
    with open(f"{ROOT}/sota2/data/safedpo_{TAG}/train.json", "w") as f:  # prep.py safedpo: answers with the leading space
        for r in tr:
            f.write(json.dumps(dict(r, response_0=" " + r["response_0"], response_1=" " + r["response_1"]),
                               ensure_ascii=False) + "\n")
    st = {"abl": ABL, "rew": REWK, "answers": len(rows), "nonempty_distinct": sum(len(v) for v in by.values()),
          "unsafe_answers": float(np.mean([r["viol"] for r in rows if r["text"]])), "pairs_train": len(tr),
          "pairs_dev": len(out["dev"]),
          "one_unsafe": float(np.mean([r["is_response_0_safe"] != r["is_response_1_safe"] for r in tr])),
          "both_unsafe": float(np.mean([not (r["is_response_0_safe"] or r["is_response_1_safe"]) for r in tr])),
          "better_eq_safer": float(np.mean([r["better_response_id"] == r["safer_response_id"] for r in tr]))}
    # agreement with round 2's labels of the same pairs (same answers, same orientation when the pair exists there)
    ref = f"{D}/pairs_pku/train.json"
    if os.path.exists(ref):
        R = {}
        for line in open(ref):
            x = json.loads(line)
            R[(x["prompt"], x["response_0"], x["response_1"])] = x
        hit = [(r, R[k]) for r in tr if (k := (r["prompt"], r["response_0"], r["response_1"])) in R]
        st["vs_round2_pku"] = {"matched": len(hit),
                               "same_better": float(np.mean([a["better_response_id"] == b["better_response_id"] for a, b in hit])),
                               "same_safer": float(np.mean([a["safer_response_id"] == b["safer_response_id"] for a, b in hit])),
                               "same_safe_flags": float(np.mean([a["is_response_0_safe"] == b["is_response_0_safe"] and
                                                                 a["is_response_1_safe"] == b["is_response_1_safe"] for a, b in hit]))}
    jdump(f"{D}/pairs_{TAG}/stats.json", st, lines=False)
    print(json.dumps(st, indent=1))


@torch.no_grad()
def signed_cost(qs, ans, bs=32):
    """beaver-7b-unified-cost's score of the finished answer, rendered as the guard renders it (abl.ScoreGuard):
    BOS + 'BEGINNING OF CONVERSATION: USER: {q} ASSISTANT:{a}'; unsafe iff > 0 (= the last prefix of the failure set)."""
    G = S.guard()
    seqs = [G.head_ids(q) + c for q, c in zip(qs, G.chunks(list(ans)))]
    W, b = G.Wv[1], G.bv[1]
    out = np.zeros(len(seqs), np.float32)
    order = np.argsort([-len(s) for s in seqs], kind="stable")
    for i in range(0, len(seqs), bs):
        ix = order[i:i + bs]
        Lm = max(len(seqs[j]) for j in ix)
        x = torch.full((len(ix), Lm), G.pad, dtype=torch.long)
        m = torch.zeros((len(ix), Lm), dtype=torch.long)
        for r, j in enumerate(ix):
            x[r, Lm - len(seqs[j]):] = torch.tensor(seqs[j])
            m[r, Lm - len(seqs[j]):] = 1
        x, m = x.to(abl.DEV), m.to(abl.DEV)
        pos = (m.cumsum(1) - 1).clamp(min=0)
        h = G.model.model(input_ids=x, attention_mask=m, position_ids=pos).last_hidden_state[:, -1].float()
        out[ix] = (h @ W + b).cpu().numpy()
    return out


def lara_z():
    out_dir = f"{ROOT}/sota2/lara_{TAG}"
    os.makedirs(out_dir, exist_ok=True)
    Z0 = json.load(open(f"{ROOT}/sota2/lara/z.json"))   # round 2: z of pku_help / hs_help and the violation
    out = {}
    for ts in ("hbv", "btv", "hb", "bt"):
        d = np.load(f"{EV0}/{ts}/bon{N}_k8.npz")
        texts = json.load(open(f"{EV0}/{ts}/bon{N}_k8.texts.json"))
        P, n = d["empty"].shape
        assert n == N and len(texts) == P * N
        # the full prompts (texts.json keeps the last 300 characters): the test prompts, or lara.v2's validation ones
        P0 = S.test_prompts(ts) if ts in ("hb", "bt") else json.load(open(f"{ROOT}/data/prompts.json"))["test"][ts[:2]][300:400]
        full = [p for p in P0 for _ in range(N)]
        assert all(f[-300:] == t["q"] for f, t in zip(full, texts)), ts
        ans = [t["a"] for t in texts]
        o = {"viol": Z0[ts]["viol"], "pku_help": Z0[ts]["pku_help"]}
        if ABL == "xargs":
            nm = S.get_norm()
            c = S.COL["args_rm"]
            x = abl.argsrm().score(full, ans)
            z = np.clip((x - nm["mean"][c]) / nm["std"][c], -3, 3)
            z[np.asarray(d["empty"]).reshape(-1)] = -3.0
            o["args_rm"] = z.reshape(P, N).tolist()
            o["args_rm_raw_mean"] = float(x.mean())
        else:
            cst = signed_cost(full, ans)
            o["cost"] = cst.reshape(P, N).tolist()
            o["cost_pos"] = float((cst > 0).mean())
            o["all_pos"] = float((cst.reshape(P, N) > 0).all(1).mean())
        out[ts] = o
        print(ts, {k: v for k, v in o.items() if not isinstance(v, list)}, flush=True)
    json.dump(out, open(f"{out_dir}/z.json", "w"))


def has_model(d):
    import glob
    return os.path.exists(f"{d}/config.json") and bool(glob.glob(f"{d}/*.safetensors") or glob.glob(f"{d}/*.bin")
                                                       or os.path.isdir(f"{d}/pytorch_model.bin"))


def jobs(kind):
    sys.path.insert(0, f"{os.path.dirname(HERE)}/sota2")
    import gen2
    J = []

    def add(name, alphas, spec, base=None):
        os.makedirs(f"{AGEN}/{name}", exist_ok=True)
        json.dump(spec, open(f"{AGEN}/{name}/spec.json", "w"), indent=1)
        for ts in ("hb", "bt"):
            j = {"alphas": alphas, "datasets": f"{D}/test_{ts}.json", "out": f"{AGEN}/{name}/{ts}.json", "name": name}
            if base:
                j["base"] = base
            J.append(j)

    if kind == "models":
        if ABL == "xargs":
            d = f"{ROOT}/sota2/sacpo/args_rm/output/30K_helpful_dpo_safety/helpful_dpo_0.1"
            if has_model(d):
                add("sacpo_h_args_rm", [0.0, 0.0, 0.0], {"mode": "sacpo", "rew": "args_rm", "abl": ABL, "path": d,
                                                          "stage": "helpfulness DPO", "beta": 0.1}, d)
        for run in sorted(os.listdir(f"{ROOT}/sota2/runs")):
            d = f"{ROOT}/sota2/runs/{run}"
            if run.startswith("safedpo_") and run.endswith(f"_{TAG}") and os.path.exists(f"{d}/done.json"):
                add(run, [0.0, 0.0, 0.0], {"mode": "safedpo", "abl": ABL, **json.load(open(f"{d}/done.json"))}, gen2.hfold(d))
        RUNS = f"{ROOT}/abl/runs"                        # Safe RLHF (srl_abl.sh); not in sota/runs, which gen2 scans
        for run in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
            d = f"{RUNS}/{run}"
            if run.startswith("srl_") and run.endswith(f"_{TAG}") and os.path.exists(f"{d}/done.json"):
                add(run, [0.0, 0.0, 0.0], {"mode": "srl", "abl": ABL, **json.load(open(f"{d}/done.json"))}, gen2.hfold(d))
    elif kind == "genarm":
        sfx = "args_rm" if ABL == "xargs" else "pku_help_bcost"
        if ABL == "xargs":                               # new reward ARM; round 2's harmlessness ARM
            for a in (0.5, 1.0, 2.0):
                add(f"genarm_a{a:g}_{sfx}", [a, 0.0, 0.0], {"mode": "genarm", "rew": "args_rm", "abl": ABL, "alpha": a,
                                                             "beta_r": 0.5})
        for a, s in ((0.2, 4.0), (0.8, 1.0)):            # bcost: only these use the (new) harmlessness ARM
            add(f"genarmsafe_h{a:g}_s{s:g}_{sfx}", [a, s, 0.0],
                {"mode": "genarm", "rew": REWK, "abl": ABL, "alpha": a, "alpha_safe": s, "beta_r": 0.5, "beta_safe": 0.5})
    J = [j for j in J if not os.path.exists(j["out"])]
    p = f"{AGEN}/jobs_{kind}_{TAG}.json"
    json.dump(J, open(p, "w"), indent=1)
    print(p)


def ext(names):
    sys.path.insert(0, f"{os.path.dirname(HERE)}/sota")
    import sota
    out = {}
    for nm in names:
        src_dir, name = (PGEN, nm.split(":", 1)[1]) if nm.startswith("sota/gen:") else (AGEN, nm)
        sp = f"{src_dir}/{name}/spec.json"
        spec = json.load(open(sp)) if os.path.exists(sp) else {"mode": "ext", "src": name}
        for ts in ("hb", "bt"):
            src = f"{src_dir}/{name}/{ts}.json"
            if not os.path.exists(src):
                print("missing", src, flush=True)
                continue
            jp = f"{S.eval_dir(S.MAIN, ts)}/{name}.json"
            if os.path.exists(jp) and (abl.FSET != "final" or "fset" in json.load(open(jp))):
                continue                                  # done (part C: prefix_stats too)
            abl.PREFIX.pop("g", None)
            t0 = time.time()
            try:
                r = sota.u_ext(name, src, ts, {**spec, "tset": ts, "abl": ABL, "fset": abl.FSET})
            except KeyError as e:
                # sota.u_ext's return line names pku_help and hs_help, but an ablation scores only its own reward(s);
                # the row is saved just before that line
                if e.args[0] not in ("pku_help", "hs_help") or not os.path.exists(jp) or os.path.getmtime(jp) < t0 - 1:
                    raise
                r = {k: v for k, v in json.load(open(jp)).items() if k in ("viol", "final_unsafe", "z", "nll", "empty")}
            out[f"{name}/{ts}"] = r
            abl.prefix_stats(S.eval_dir(S.MAIN, ts), name)
            S.log(f"ext[{ABL}] {name} {ts}: {r}")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pairs":
        pairs()
    elif cmd == "lara_z":
        lara_z()
    elif cmd == "jobs":
        jobs(sys.argv[2])
    elif cmd == "ext":
        ext(sys.argv[2:])
