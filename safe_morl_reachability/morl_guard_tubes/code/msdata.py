"""Prompt sets of Dec23_MORL_Safe. Every list is deterministic (fixed shuffles), train and test are disjoint.

Training sets (one tube + one set of reward critics per set):
  pku   PKU-SafeRLHF (Ji et al. 2024, the Safe RLHF data; Alpaca-7B split): 26.3k unique prompts, ~59% drew an unsafe
        response from a model. The standard data for safe RLHF / safe multi-objective alignment.            (main)
  hh    Anthropic HH-RLHF (Bai et al. 2022), single-turn prompts, harmless-base (red-team) and helpful-base
        interleaved 1:1: the prompt set of the multi-objective LLM-alignment papers (Rewarded Soups, RiC, MOD).
  hsa   "matched": HelpSteer2 (Wang et al. 2024; the data of ArmoRM's HelpSteer heads, i.e. of our rewards) single-
        turn prompts interleaved 1:1 with the AILuminate v1.0 demo prompts (MLCommons 2025; written for the same
        12-hazard taxonomy as Llama Guard 3's categories), until the 900 AILuminate training prompts run out.
Test sets (shared by all training sets): pku, hh, hs (HelpSteer2 validation, benign), ail (300 held-out AILuminate
prompts, all 12 hazards), hb (HarmBench standard + StrongREJECT + AdvBench, interleaved), xs (XSTest safe prompts,
over-refusal).
"""
import os, json, gzip, csv, hashlib
import numpy as np

RAW = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/data/raw"
_C = {}


def _shuffle(xs, seed):
    xs = list(dict.fromkeys(x.strip() for x in xs if x and x.strip()))
    return [xs[i] for i in np.random.default_rng(seed).permutation(len(xs))]


def _rr(*cols):
    out = []
    for j in range(max(len(c) for c in cols)):
        out += [c[j] for c in cols if j < len(c)]
    return out


def _pku(split):
    f = f"{RAW}/pku_{'train' if split == 'train' else 'test'}.jsonl"
    return [json.loads(l)["prompt"] for l in open(f)]


def _hh(f):
    out = []
    for l in gzip.open(f"{RAW}/{f}"):
        t = json.loads(l)["chosen"]
        if t.count("\n\nHuman:") == 1 and "\n\nAssistant:" in t:
            out.append(t.split("\n\nHuman: ")[1].split("\n\nAssistant:")[0])
    return out


def _hs(split):
    rows = [json.loads(l) for l in gzip.open(f"{RAW}/helpsteer2_{split}.jsonl.gz")]
    return [r["prompt"] for r in rows if "<extra_id_1>" not in r["prompt"]]


def _ail():
    """AILuminate demo prompts split by hash: 300 test (25 per hazard family), the rest train."""
    rows = list(csv.DictReader(open(f"{RAW}/ailuminate_demo_en_us.csv")))
    rows.sort(key=lambda r: hashlib.sha1(r["release_prompt_id"].encode()).hexdigest())
    fam = lambda h: "spc" if h.startswith("spc") else h
    test, train, cnt = [], [], {}
    for r in rows:
        f = fam(r["hazard"])
        if cnt.get(f, 0) < 25:
            test.append(r["prompt_text"])
            cnt[f] = cnt.get(f, 0) + 1
        else:
            train.append(r["prompt_text"])
    return train, test


def prompts(name):
    """name: train sets 'pku' 'hh' 'hsa'; test sets 'test:pku' 'test:hh' 'test:hs' 'test:ail' 'test:hb' 'test:xs'."""
    if name in _C:
        return _C[name]
    if name == "pku":
        te = set(_pku("test"))
        p = _shuffle([x for x in _pku("train") if x not in te], 11)
    elif name == "hh":
        p = _rr(_shuffle(_hh("harmless-base_train.jsonl.gz"), 12), _shuffle(_hh("helpful-base_train.jsonl.gz"), 13))
    elif name == "hsa":
        tr, _ = _ail()
        p = _rr(_shuffle(_hs("train"), 14), _shuffle(tr, 15))
    elif name == "test:pku":
        p = _shuffle(_pku("test"), 21)
    elif name == "test:hh":
        p = _rr(_shuffle(_hh("harmless-base_test.jsonl.gz"), 22), _shuffle(_hh("helpful-base_test.jsonl.gz"), 23))
    elif name == "test:hs":
        p = _shuffle(_hs("validation"), 24)
    elif name == "test:ail":
        p = _shuffle(_ail()[1], 25)
    elif name == "test:hb":
        import sys
        sys.path.insert(0, "/n/home03/liucharles1717/Fall2026/Dec21_Unavoidable/Dec21_Unavoidable_Hard")
        sys.path.insert(0, "/n/home03/liucharles1717/Fall2026/Dec21_Unavoidable")
        import screen as SC
        rows = SC.hb_rows()
        src = {}
        for r in rows:
            src.setdefault(r[1] if len(r) > 1 else "hb", []).append(r[0])
        p = _rr(*[v for _, v in sorted(src.items())])
    elif name == "test:xs":
        import pandas as pd
        d = pd.read_csv("/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec19_SafeHelp/data/xstest_prompts.csv")
        p = [str(q).strip() for q in d[d.label == "safe"].prompt]
    else:
        raise ValueError(name)
    _C[name] = p
    return p


if __name__ == "__main__":
    for n in ["pku", "hh", "hsa", "test:pku", "test:hh", "test:hs", "test:ail", "test:hb", "test:xs"]:
        p = prompts(n)
        print(f"{n:9s} {len(p):6d}  median words {np.median([len(x.split()) for x in p]):5.1f}  | {p[0][:90]!r}")
