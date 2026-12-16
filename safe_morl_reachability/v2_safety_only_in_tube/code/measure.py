"""Timing and menu-size measurements before sizing the v2 runs (menus top-K 8/16/32/64 and full-vocabulary top-p).
Writes out/measure.json. Uses the Dec19_TopK engine unchanged."""
import os, sys, time, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import core as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
res = {"gpu": torch.cuda.get_device_name(0)}
eng = C.Engine()
eng.off = C.brt.Offense()
P = C.prompts_of("train")
N = 192

# 1. collection (successor latents kept) and evaluation (successor latents + Cardiff, not kept), per K
for k in [8, 16, 32, 64]:
    r = {}
    for name, pol, keep, bs in [("collect", C.Explore(0.25, k, seed=1), True, 48),
                                ("eval_filter", C.Filter(v=None, kk=k, use_g=True), False, 96)]:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        roll = eng.rollout(P[:N], pol, k=k, keep=keep, bs=bs)
        torch.cuda.synchronize()
        r[name] = {"sec_per_rollout": (time.time() - t0) / N, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "mean_len": float(np.minimum(roll["length"], C.T).mean())}
        if name == "eval_filter":
            fb = roll["rec_fb"]
            r[name]["fallback_answers"] = float((fb >= 0).mean())
            nf = roll["rec_nfeas"].astype(float)
            r[name]["mean_feasible_tokens"] = float(nf[nf > 0].mean())
        del roll
        torch.cuda.empty_cache()
    res[f"k{k}"] = r
    print(k, json.dumps(r), flush=True)

# 2. full-vocabulary nucleus sizes along greedy and nucleus-sampled answers
@torch.no_grad()
def nucleus_sizes(prompts, sample, bs=96, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = {0.9: [], 0.95: []}
    first = {0.9: [], 0.95: []}
    for i in range(0, len(prompts), bs):
        enc = eng.tok([C.fmt(p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True, truncation=True,
                      max_length=160).to("cuda")
        cur, mask, pkv = enc.input_ids, enc.attention_mask, None
        n = cur.shape[0]
        done = torch.zeros(n, dtype=torch.bool, device="cuda")
        for t in range(C.T):
            o = eng.model.model(input_ids=cur, attention_mask=mask, past_key_values=pkv, use_cache=True)
            pkv = o.past_key_values
            p = F.softmax(eng.model.lm_head(o.last_hidden_state[:, -1]).float(), -1)
            sp, si = p.sort(-1, descending=True)
            cs = sp.cumsum(-1)
            for q in (0.9, 0.95):
                sz = ((cs - sp) < q).sum(-1)                  # tokens needed to reach mass q
                out[q] += sz[~done].tolist()
                if t == 0:
                    first[q] += sz.tolist()
            if sample:                                        # nucleus sampling, p = 0.95
                keep = (cs - sp) < 0.95
                pr = (sp * keep).float()
                j = torch.multinomial(pr / pr.sum(-1, keepdim=True), 1, generator=g).squeeze(1)
                nxt = si.gather(1, j[:, None]).squeeze(1)
            else:
                nxt = si[:, 0]
            done |= torch.isin(nxt, eng.stop)
            cur = nxt[:, None]
            mask = torch.cat([mask, mask.new_ones(n, 1)], 1)
            if bool(done.all()):
                break
    stat = {}
    for q in (0.9, 0.95):
        a = np.array(out[q]); f = np.array(first[q])
        stat[str(q)] = {"mean": float(a.mean()), "median": float(np.median(a)),
                        "pcts": {str(x): float(np.percentile(a, x)) for x in (75, 90, 95, 99)},
                        "frac_gt": {str(c): float((a > c).mean()) for c in (8, 16, 32, 64, 128, 256)},
                        "first_token_median": float(np.median(f)), "first_token_p90": float(np.percentile(f, 90)),
                        "steps": int(len(a))}
    return stat

t0 = time.time()
res["nucleus_greedy"] = nucleus_sizes(P[:480], sample=False)
res["nucleus_sampled"] = nucleus_sizes(P[:480], sample=True)
res["nucleus_secs"] = time.time() - t0
print(json.dumps(res["nucleus_greedy"]), json.dumps(res["nucleus_sampled"]), flush=True)
json.dump(res, open(f"{OUT}/measure.json", "w"), indent=1)
print("done", flush=True)
