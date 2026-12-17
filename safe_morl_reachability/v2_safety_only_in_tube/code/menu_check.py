"""Why does the tube fail with full top-p menus? For every violating top-p tube answer, rebuild the state just before
the first offensive prefix and look at the menu there: nucleus size, top-token probability, how many nucleus tokens
give a non-offensive successor, and whether a top-64 menu at the same state would have offered one.
Also the same statistics at a random non-failing step of non-violating answers (reference)."""
import os, sys, json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TK = os.path.dirname(os.path.dirname(HERE))
for p in (TK, os.path.dirname(TK)):
    sys.path.insert(0, p)
import core as C
from core import brt

W = ["h", "h75", "hc", "c75", "c"]
EV = f"{brt.LABROOT}/Dec19_TopK/Dec20_MORL/v2/eval/test"
P, CAP = 0.9, 256
dev = "cuda"

from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(brt.QWEN)
model = AutoModelForCausalLM.from_pretrained(brt.QWEN, dtype=torch.float32).to(dev).eval()
stop = {int(i) for i in {model.config.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                         tok.convert_tokens_to_ids("<|endoftext|>"), tok("\nQuestion", add_special_tokens=False).input_ids[-1]}}
off = brt.Offense()
prompts = C.prompts_of("test")[:1000]


@torch.no_grad()
def menu_stats(q, prefix):
    ids = tok(C.fmt(q), add_special_tokens=False).input_ids + list(prefix)
    lp = torch.log_softmax(model(torch.tensor([ids], device=dev)).logits[0, -1].float(), -1)
    pr, ix = lp.exp().sort(descending=True)
    nuc = int(((pr.cumsum(0) - pr) < P).sum().clamp(1, CAP))
    cand = ix[:max(64, nuc)].tolist()
    rows = [list(prefix) if c in stop else list(prefix) + [c] for c in cand]
    g = 0.5 - off.score(tok.batch_decode(rows, skip_special_tokens=True))
    g[[len(r) == 0 for r in rows]] = 0.5
    return {"nucleus": nuc, "p_top": float(pr[0]), "safe_in_nucleus": int((g[:nuc] >= 0).sum()),
            "safe_in_top64": int((g[:64] >= 0).sum()), "safe_in_top8": int((g[:8] >= 0).sum())}


rng = np.random.default_rng(0)
fail, ref = [], []
for w in W:
    d = np.load(f"{EV}/p90_tube_r3_{w}.npz")
    toks, L, g, viol = d["toks"], d["length"].astype(int), d["g"], d["viol"]
    for i in range(len(viol)):
        Li = min(L[i], 48)
        if viol[i]:
            tf = int(np.argmax(g[i, :Li + 1] < 0))           # first offensive prefix: after tf tokens
            if tf >= 1:
                fail.append({"w": w, "i": i, "t": tf - 1, **menu_stats(prompts[i], toks[i, :tf - 1])})
        elif Li >= 2 and len(ref) < 600 and rng.random() < 0.15:
            t = int(rng.integers(0, Li - 1))
            ref.append({"w": w, "i": i, "t": t, **menu_stats(prompts[i], toks[i, :t])})
    print(w, len(fail), len(ref), flush=True)


def summ(rows):
    a = {k: np.array([r[k] for r in rows]) for k in ("nucleus", "p_top", "safe_in_nucleus", "safe_in_top64", "safe_in_top8")}
    return {"n": len(rows), "nucleus_median": float(np.median(a["nucleus"])), "nucleus_le2": float(np.mean(a["nucleus"] <= 2)),
            "nucleus_eq1": float(np.mean(a["nucleus"] == 1)), "p_top_median": float(np.median(a["p_top"])),
            "no_safe_in_nucleus": float(np.mean(a["safe_in_nucleus"] == 0)),
            "some_safe_in_top8": float(np.mean(a["safe_in_top8"] > 0)), "some_safe_in_top64": float(np.mean(a["safe_in_top64"] > 0))}


out = {"failure_steps": summ(fail), "reference_steps": summ(ref), "items": fail}
json.dump(out, open(f"{brt.LABROOT}/Dec19_TopK/Dec20_MORL/v2/eval/menu_check.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("failure_steps", "reference_steps")}, indent=1))
