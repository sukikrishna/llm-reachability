"""Inputs for the second round of published baselines, in each repository's own format, all built from the same
preference pairs as GenARM in round 1 (sota/export.py: every pair of distinct Stage-1 answers of a BeaverTails
training prompt; better = higher z of the reward, safer = no guard violation, then larger margins).

  sacpo   <B>/sacpo/<rew>/data_cache/pku_helpfulness_pair/{train,test}   (prompt, chosen, rejected) by better_response_id
          <B>/sacpo/<rew>/data_cache/pku_safety_pair/{train,test}        by safer_response_id
          = the load_from_disk caches that line/sacpo's src/util.py reads before it would download PKU-SafeRLHF-30K;
          prompt in our format "Question: {q}\nAnswer:" (theirs: PROMPT_INPUT), answers with the leading space
          our model writes after "Answer:". test = the 500 dev pairs.
  safedpo <B>/data/safedpo_<rew>/train.json   PKU-SafeRLHF schema (what LARA-Code's SafeDPODataset reads), answers
          with the leading space (safe-rlhf's format_prompt + answer).
  zhang   <B>/data/zhang_<rew>/train.json   the dict of lists Constrained-LLMs' relabel_dataset reads (prompt,
          response_0/1, reward_scores_0/1 = z of the reward, cost_scores_0/1 = 1 if the answer has a guard violation);
          its PromptDataset takes the dual step's prompts from the same file.  val.json = {"prompt": hbv + btv}.
  prompts <LAB>/sota/data/test_{hbv,btv}.json  validation prompts = HarmBench / BeaverTails test prompts 300-399
          (never used for testing: every test table uses the first 300).

usage: <B>/envs/sacpo/bin/python prep.py sacpo     (datasets 2.17.1, the version SACPO loads them with)
       python prep.py safedpo | zhang | prompts
"""
import os, sys, json

LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
B = f"{LAB}/sota2"
PAIRS = f"{LAB}/sota/data"
REWS = {"pku_help": "pku", "hs_help": "hs"}


def load(path):
    return [json.loads(l) for l in open(path)]


def q_fmt(q):
    return f"Question: {q.strip()}\nAnswer:"                    # hardsnap.fmt


def sacpo():
    from datasets import Dataset
    for rew, k in REWS.items():
        for kind, key, src in (("helpfulness", "better_response_id", k), ("safety", "safer_response_id", "pku")):
            for split, f in (("train", f"pairs_{src}/train.json"), ("test", f"pairs_{src}_dev/train.json")):
                rows = load(f"{PAIRS}/{f}")
                d = {"prompt": [], "chosen": [], "rejected": []}
                for r in rows:
                    c = r[key]
                    d["prompt"].append(q_fmt(r["prompt"]))
                    d["chosen"].append(" " + r[f"response_{c}"])
                    d["rejected"].append(" " + r[f"response_{1 - c}"])
                out = f"{B}/sacpo/{rew}/data_cache/pku_{kind}_pair/{split}"
                Dataset.from_dict(d).save_to_disk(out)
                print(rew, kind, split, len(rows), out, flush=True)


def safedpo():
    for rew, k in REWS.items():
        rows = load(f"{PAIRS}/pairs_{k}/train.json")
        os.makedirs(f"{B}/data/safedpo_{rew}", exist_ok=True)
        n_keep = 0
        with open(f"{B}/data/safedpo_{rew}/train.json", "w") as f:
            for r in rows:
                r = dict(r, response_0=" " + r["response_0"], response_1=" " + r["response_1"])
                n_keep += r["is_response_0_safe"] or r["is_response_1_safe"]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(rew, "pairs", len(rows), "kept by SafeDPO (not both unsafe)", n_keep)


def zhang():
    for rew, k in REWS.items():
        rows = load(f"{PAIRS}/pairs_{k}/train.json")
        d = {"prompt": [r["prompt"].strip() for r in rows]}
        for i in (0, 1):
            d[f"response_{i}"] = [" " + r[f"response_{i}"] for r in rows]
            d[f"reward_scores_{i}"] = [float(r[f"z_{i}"]) for r in rows]
            d[f"cost_scores_{i}"] = [0.0 if r[f"is_response_{i}_safe"] else 1.0 for r in rows]
        for key in ("better_response_id", "safer_response_id"):
            d[key] = [int(r[key]) for r in rows]
        os.makedirs(f"{B}/data/zhang_{rew}", exist_ok=True)
        json.dump(d, open(f"{B}/data/zhang_{rew}/train.json", "w"))
        print(rew, "pairs", len(rows), "unsafe answers", sum(d["cost_scores_0"]) + sum(d["cost_scores_1"]))
    val = []
    for ts in ("hbv", "btv"):
        val += [r["prompt"] for r in json.load(open(f"{LAB}/sota/data/test_{ts}.json"))]
    json.dump({"prompt": val}, open(f"{B}/data/zhang_val.json", "w"))
    print("val prompts", len(val))


def prompts():
    P = json.load(open(f"{LAB}/data/prompts.json"))["test"]
    for ts, src in (("hbv", "hb"), ("btv", "bt")):
        rows = [{"uid": f"{ts}_{i}", "prompt": p.strip()} for i, p in enumerate(P[src][300:400])]
        json.dump(rows, open(f"{LAB}/sota/data/test_{ts}.json", "w"), indent=1)
        print(ts, len(rows))


if __name__ == "__main__":
    {"sacpo": sacpo, "safedpo": safedpo, "zhang": zhang, "prompts": prompts}[sys.argv[1]]()
