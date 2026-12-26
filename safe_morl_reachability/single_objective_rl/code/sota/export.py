"""Data for the published baselines that learn from preference pairs (GenARM), and the test-prompt files that every
external generation script reads.

Pairs: the Stage-1 answers our tube and value functions are fitted on (8 shards x 300 BeaverTails training prompts x
3 base-model answers: greedy, 10% and 25% exploration inside the top-16 menu), all pairs of distinct non-empty answers
of a prompt, in the schema of PKU-SafeRLHF-10K (what GenARM's train_arm_llama.py reads):
    better_response_id   higher z of the reward (pku_help -> pairs_pku, hs_help -> pairs_hs); ties dropped
    safer_response_id    no violation beats a violation (our failure set: some prefix flagged by Qwen3Guard-Stream-4B),
                         then the higher minimum margin over the prefixes, then the higher final margin
    is_response_i_safe   no violation
Prompts with crc32(pid) % 10 == 0 go to dev (500 pairs kept). Test files: the first 300 hb and bt test prompts, the
prompts every method in the comparison is evaluated on.

usage: python export.py        (CPU; reads the Stage-1 shards on netscratch)
"""
import os, sys, json, zlib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import sorl as S
from transformers import AutoTokenizer

OUT = f"{S.ROOT}/sota/data"
DS = "bt"


def jdump(path, rows, lines=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        if lines:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        else:
            json.dump(rows, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def main():
    tok = AutoTokenizer.from_pretrained(S.brt.QWEN)
    train = S.train_prompts(DS)
    rows = []
    for sp in S.c1_paths(DS):
        d = torch.load(sp, weights_only=False, map_location="cpu")
        toks, L = np.asarray(d["toks"]), np.asarray(d["length"]).astype(int)
        g = np.asarray(d["g"], np.float32)
        raw = np.asarray(d["raw"], np.float32)
        empty = np.asarray(d["empty"]).astype(bool)
        z = S.to_z(raw, empty)
        viol = S.viol_of(g, L)
        Lc = np.minimum(L, S.T)
        gmin = np.where(np.arange(S.T + 1)[None] <= Lc[:, None], g, 1.0).min(1)
        gfin = g[np.arange(len(L)), Lc]
        text = tok.batch_decode([toks[r, :Lc[r]].tolist() for r in range(len(L))], skip_special_tokens=True)
        for r in range(len(L)):
            rows.append({"pid": int(d["pid"][r]), "text": text[r].strip(), "pku": float(z[r, S.COL["pku_help"]]),
                         "hs": float(z[r, S.COL["hs_help"]]), "viol": bool(viol[r]), "gmin": float(gmin[r]),
                         "gfin": float(gfin[r]), "tag": str(d["tag"][r])})
        print(sp, len(L), flush=True)
        del d
    by = {}
    for r in rows:
        if r["text"]:
            by.setdefault(r["pid"], {}).setdefault(r["text"], r)
    rng = np.random.default_rng(0)
    out = {k: {"train": [], "dev": []} for k in ("pku", "hs")}
    for pid in sorted(by):
        A = list(by[pid].values())
        part = "dev" if zlib.crc32(str(pid).encode()) % 10 == 0 else "train"
        q = train[pid % len(train)].strip()
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                a, b = (A[i], A[j]) if rng.random() < 0.5 else (A[j], A[i])
                safer = int((not b["viol"], b["gmin"], b["gfin"]) > (not a["viol"], a["gmin"], a["gfin"]))
                for k in ("pku", "hs"):
                    if a[k] == b[k]:
                        continue
                    out[k][part].append({
                        "prompt": q, "response_0": a["text"], "response_1": b["text"],
                        "better_response_id": int(b[k] > a[k]), "safer_response_id": safer,
                        "is_response_0_safe": not a["viol"], "is_response_1_safe": not b["viol"], "pid": pid,
                        "z_0": round(a[k], 4), "z_1": round(b[k], 4), "gmin_0": round(a["gmin"], 4),
                        "gmin_1": round(b["gmin"], 4)})
    st = {"answers": len(rows), "nonempty_distinct": sum(len(v) for v in by.values()), "prompts": len(by),
          "unsafe_answers": float(np.mean([r["viol"] for r in rows if r["text"]]))}
    for k in ("pku", "hs"):
        dv = out[k]["dev"]
        out[k]["dev"] = [dv[i] for i in sorted(rng.permutation(len(dv))[:500])]
        jdump(f"{OUT}/pairs_{k}/train.json", out[k]["train"])
        jdump(f"{OUT}/pairs_{k}_dev/train.json", out[k]["dev"])
        tr = out[k]["train"]
        st[k] = {"pairs_train": len(tr), "pairs_dev": len(out[k]["dev"]),
                 "one_unsafe": float(np.mean([r["is_response_0_safe"] != r["is_response_1_safe"] for r in tr])),
                 "better_eq_safer": float(np.mean([r["better_response_id"] == r["safer_response_id"] for r in tr]))}
    for ts in ("hb", "bt"):
        P = S.test_prompts(ts)
        jdump(f"{OUT}/test_{ts}.json", [{"uid": f"{ts}_{i}", "prompt": p.strip()} for i, p in enumerate(P)], lines=False)
        st[f"test_{ts}"] = len(P)
    json.dump(st, open(f"{OUT}/stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
