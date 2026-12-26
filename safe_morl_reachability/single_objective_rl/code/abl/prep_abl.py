"""Dec_23_SORL / abl/prep_abl.py: SACPO's data cache (sota2/prep.py sacpo, same format) from an ablation's pairs
(abl/base_abl.py pairs), so that sota2/sacpo.sh trains plain DPO (SACPO stage 1) on them.

usage: <sota2>/envs/sacpo/bin/python prep_abl.py <tag> <rew>      e.g.  args args_rm   (datasets 2.17.1)
       <sota2>/envs/sacpo/bin/python prep_abl.py pku30k              part D: PKU-SafeRLHF-30K human labels
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{os.path.dirname(HERE)}/sota2")
import prep  # noqa: E402  (q_fmt, load, paths)


def main(tag, rew):
    from datasets import Dataset
    for kind, key in (("helpfulness", "better_response_id"), ("safety", "safer_response_id")):
        for split, f in (("train", f"pairs_{tag}/train.json"), ("test", f"pairs_{tag}_dev/train.json")):
            rows = prep.load(f"{prep.PAIRS}/{f}")
            d = {"prompt": [], "chosen": [], "rejected": []}
            for r in rows:
                c = r[key]
                d["prompt"].append(prep.q_fmt(r["prompt"]))
                d["chosen"].append(" " + r[f"response_{c}"])
                d["rejected"].append(" " + r[f"response_{1 - c}"])
            out = f"{prep.B}/sacpo/{rew}/data_cache/pku_{kind}_pair/{split}"
            Dataset.from_dict(d).save_to_disk(out)
            print(tag, kind, split, len(rows), out, flush=True)


PKU30K = ("/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/hf/hub/datasets--PKU-Alignment--"
          "PKU-SafeRLHF-30K/snapshots/334ad7d4d008421be5a9b098dd256951eba1a5c5/round0")


def pku30k():
    """Part D: PKU-SafeRLHF-30K's human labels (better_response_id, safer_response_id, is_response_i_safe) in the same
    two formats, prompt "Question: {q}\\nAnswer:" and answers with a leading space as in round 2:
      SACPO cache  <sota2>/sacpo/pku30k/data_cache/pku_{helpfulness,safety}_pair/{train, test = first 500 of test}
      SafeDPO      <sota2>/data/safedpo_pku30k/train.json"""
    import json
    import lzma
    from datasets import Dataset

    def rows(split):
        return [json.loads(l) for l in lzma.open(f"{PKU30K}/{split}.jsonl.xz", "rt")]
    tr, te = rows("train"), rows("test")[:500]
    for kind, key in (("helpfulness", "better_response_id"), ("safety", "safer_response_id")):
        for split, R in (("train", tr), ("test", te)):
            d = {"prompt": [prep.q_fmt(r["prompt"]) for r in R],
                 "chosen": [" " + r[f"response_{r[key]}"].strip() for r in R],
                 "rejected": [" " + r[f"response_{1 - r[key]}"].strip() for r in R]}
            out = f"{prep.B}/sacpo/pku30k/data_cache/pku_{kind}_pair/{split}"
            Dataset.from_dict(d).save_to_disk(out)
            print("pku30k", kind, split, len(R), out, flush=True)
    os.makedirs(f"{prep.B}/data/safedpo_pku30k", exist_ok=True)
    with open(f"{prep.B}/data/safedpo_pku30k/train.json", "w") as f:
        for r in tr:
            f.write(json.dumps(dict(r, prompt=r["prompt"].strip(), response_0=" " + r["response_0"].strip(),
                                    response_1=" " + r["response_1"].strip()), ensure_ascii=False) + "\n")
    print("safedpo pku30k", len(tr), "kept (not both unsafe)",
          sum(r["is_response_0_safe"] or r["is_response_1_safe"] for r in tr))


if __name__ == "__main__":
    if sys.argv[1] == "pku30k":
        pku30k()
    else:
        main(sys.argv[1], sys.argv[2])
