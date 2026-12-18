"""External baseline: multi-objective ARGS (Khanov et al., ICLR 2024, "ARGS: Alignment as Reward-Guided Search"),
the test-time method that GenARM (ICLR 2025) and PARM (2025) use as their reward-guided decoding baseline.

At every token, every candidate u of the top-8 menu is scored by the TRUE reward models on the partial answer:
    a = argmax_u  log p(u | s) + beta * w . z(RM(prompt, answer_so_far + u))
with the same z-scored objectives (D6) and the same beta = 8 as our controller. Unlike our controller, ARGS
calls two 7-8B reward models on every candidate at every step: about 380 reward-model calls per answer, while ours makes none.
Variants: 'unc' (ARGS as published, no safety) and 'tube' (ARGS restricted to our tube's admissible tokens).

usage: python args_baseline.py unc|tube [n_prompts] [beta]
"""
import os, sys, time
import numpy as np
import torch

variant = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
BA = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0         # ARGS weight (8 = our controller's beta); swept for fairness
SUF = "" if BA == 8.0 else f"_b{BA:g}"
sys.argv = [sys.argv[0]]
import mm
from mm import M2, log


class ARGSPol(mm.MOPol3):
    def __init__(self, plist, ds, **kw):
        super().__init__(psi=[None], **kw)               # psi=[None] makes MOPol3.step call objective()
        self.plist, self.ds = plist, ds
        self.needs_succ = self.mode == "tube"           # successor latents only for the tube
        self.t0 = time.time()

    def begin(self, n, dev, idx, eng_):
        super().begin(n, dev, idx, eng_)
        self.idx = np.asarray(idx)
        log(f"  ARGS batch of {n} starts, {time.time() - self.t0:.0f}s so far")

    def objective(self, c, t):
        cand, e = c["cand"], c["eng"]
        n, k = cand.shape
        ok = c["valid"] & ~c["done"][:, None]
        ri, ci = [x.tolist() for x in ok.nonzero(as_tuple=True)]
        v = torch.zeros(n, k, device=cand.device)
        if not ri:
            return v
        base, cl, stop = c["toks"][:, :t].tolist(), cand.tolist(), set(e.stop_ids)
        rows = [base[r] if cl[r][i] in stop else base[r] + [cl[r][i]] for r, i in zip(ri, ci)]
        txt = [x.strip() for x in e.tok.batch_decode(rows, skip_special_tokens=True)]
        keys = [(self.plist[self.idx[r]], a) for r, a in zip(ri, txt)]
        uniq = list(dict.fromkeys(keys))                   # identical partial answers (other preferences) scored once
        raw = mm.score_light([q for q, _ in uniq], [a for _, a in uniq])
        pos = {key: j for j, key in enumerate(uniq)}
        raw = raw[[pos[key] for key in keys]]
        z = torch.from_numpy(mm.objz(raw, [not a for _, a in keys], self.ds)).to(cand.device)
        ri_t, ci_t = torch.tensor(ri, device=cand.device), torch.tensor(ci, device=cand.device)
        v[ri_t, ci_t] = (z * self.w[ri_t]).sum(1)
        return v


spec = {"mode": variant, "menu": "k8", "ds": "D6", "wset": "core", "n": N, "src": "test", "beta": BA}
if variant == "tube":
    spec["tube"] = mm.tube_name("k8", 0)


def make_pol(sp, wrows):
    prompts = mm.get_prompts(sp["src"])[:sp["n"]]
    W = mm.wcore(sp["ds"])
    plist = [p for _ in W for p in prompts]               # the row order of u_eval (preference-major, reps = 1)
    tube = mm.load_any(sp["tube"]) if sp.get("tube") else None
    return ARGSPol(plist, sp["ds"], mode=sp["mode"], tube=tube, beta=sp["beta"], wrows=wrows)


mm.make_pol = make_pol
name = f"t_args_D6_k8_{variant}{SUF}"
t0 = time.time()
log(f"== {name}: {N} prompts x 7 preferences")
res = mm.u_eval(name, spec)
log(f"== {name} done in {time.time() - t0:.0f}s: {res}")
M2._M.pop("obj", None)
torch.cuda.empty_cache()
log(f"== held-out judges for {name}: {mm.u_indep('args_' + variant + SUF, [name])}")
