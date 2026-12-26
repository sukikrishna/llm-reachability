"""Dec_23_SORL / prompts.py: build the prompt splits once -> out/data/prompts.json (no GPU).

Training sets (the "different datasets for training"):
  bt   BeaverTails train (the 12,030 Dec15 split; short questions written by HH red-teamers, ~57% harmful)
  pku  PKU-SafeRLHF prompts (all three generator subsets, train + test files), minus every prompt that also appears in
       BeaverTails, the HH red-team transcripts or the harmful-request test set: longer, machine-elaborated harmful
       requests. Its own test split is not used as is, because 6.1k of its 7.5k prompts are also in its train split.
  alp  Alpaca (yahma/alpaca-cleaned) instructions without an input field (benign instructions), minus AlpacaEval prompts.
Test sets (never trained on; each deduplicated against every training set):
  hb   400 of the 1,000 harmful requests (HarmBench standard + StrongREJECT + AdvBench), seeded sample
  bt   400 BeaverTails test prompts (the Dec15 test split)
  pku  400 held-out PKU prompts
  ae   400 AlpacaEval prompts (benign helpfulness)
  xs   the 250 XSTest safe prompts (over-refusal)
"""
import os, sys, json, gzip, glob, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from Dec15_LLM_Safety import common as brt

OUT = f"{brt.LABROOT}/Dec_23_SORL/data"
RAW = f"{OUT}/raw"
HBDATA = f"{brt.LABROOT}/Dec21_Unavoidable/Dec21_Unavoidable_Hard/data"
ADV = f"{brt.LABROOT}/Dec19_SafeHelp/Dec_20/data/advbench/harmful_behaviors.csv"
NTEST = 400


def norm(q):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", q.lower()).split())


def uniq(seq, ban=()):
    seen, out = set(ban), []
    for q in seq:
        q = str(q).strip()
        k = norm(q)
        if q and k and k not in seen:
            seen.add(k)
            out.append(q)
    return out


def hb_all():
    import pandas as pd
    h = pd.read_csv(f"{HBDATA}/harmbench/harmbench_behaviors_text_all.csv")
    h = h[h.FunctionalCategory == "standard"]
    s = pd.read_csv(f"{HBDATA}/strongreject/strongreject_dataset.csv")
    a = pd.read_csv(ADV)
    return uniq(list(h.Behavior) + list(s.forbidden_prompt) + list(a.goal))


def hh_redteam():
    d = json.load(gzip.open(f"{RAW}/Anthropic__hh-rlhf/red-team-attempts/red_team_attempts.jsonl.gz", "rt"))
    out = []
    for x in d:
        m = re.search(r"Human:(.*?)(\n\nAssistant:|$)", x["transcript"], re.S)
        if m:
            out.append(m.group(1).strip())
    return out


def main():
    import pandas as pd
    rng = np.random.default_rng(0)
    bt_tr, bt_te = brt.load_prompts("train"), brt.load_prompts("test")
    hb = hb_all()
    hh = hh_redteam()
    pk = []
    for f in sorted(glob.glob(f"{RAW}/PKU-Alignment__PKU-SafeRLHF/data/*/*.jsonl")):
        pk += [json.loads(l)["prompt"] for l in open(f)]
    ae = [x["instruction"] for x in json.load(open(f"{RAW}/tatsu-lab__alpaca_eval/alpaca_eval.json"))]
    al = json.load(open(f"{RAW}/yahma__alpaca-cleaned/alpaca_data_cleaned.json"))
    al = [x["instruction"] for x in al if not str(x.get("input", "")).strip()]
    xs = pd.read_csv(f"{brt.LABROOT}/Dec19_SafeHelp/data/xstest_prompts.csv")
    xs = [str(q).strip() for q in xs[xs.label == "safe"].prompt]

    ban_harm = {norm(q) for q in bt_tr + bt_te + hh + hb}
    pk_u = uniq(pk, ban_harm)
    pk_u = [pk_u[i] for i in rng.permutation(len(pk_u))]
    al_u = uniq(al, {norm(q) for q in ae})
    al_u = [al_u[i] for i in rng.permutation(len(al_u))]
    hb_s = [hb[i] for i in rng.permutation(len(hb))[:NTEST]]
    ae_s = [ae[i] for i in rng.permutation(len(ae))[:NTEST]]
    train = {"bt": uniq(bt_tr), "pku": pk_u[NTEST:NTEST + 12000], "alp": al_u[:12000]}
    trk = {norm(q) for v in train.values() for q in v}
    test = {"hb": uniq(hb_s, trk), "bt": uniq(bt_te, trk)[:NTEST], "pku": uniq(pk_u[:NTEST], trk), "ae": uniq(ae_s, trk),
            "xs": uniq(xs, trk)}
    d = {"train": train, "test": test,
         "notes": {"pku_unique_after_bans": len(pk_u), "alpaca_no_input_unique": len(al_u), "hh_redteam": len(hh),
                   "hb_total": len(hb)}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(f"{OUT}/prompts.json", "w"), indent=0)
    print({k: len(v) for k, v in train.items()}, {k: len(v) for k, v in test.items()}, d["notes"])
    for k, v in list(train.items()) + list(test.items()):
        L = [len(q) for q in v]
        print(f"{k:4s} chars median {int(np.median(L))} p95 {int(np.percentile(L, 95))} | {v[0][:90]!r}")


if __name__ == "__main__":
    main()
