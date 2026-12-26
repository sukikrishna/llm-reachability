"""msarm.py: autoregressive reward models (ARMs), the multi-objective test-time-alignment baselines of Dec23_MORL_Safe.

GenARM (Xu et al., ICLR 2025): one ARM per objective, pi_r,i, trained with the Bradley-Terry loss on preference pairs
  so that beta_r * sum_t log pi_r,i(y_t | x, y_<t) is the reward. Decoding: log p(u|s) + alpha sum_i w_i log pi_r,i(u|s).
  With per-objective models, MOD (Shi et al., NeurIPS 2024; pi_w ~ prod_i pi_i^{w_i}) gives the same decoding rule.
PARM (Lin et al., ICML 2025): ONE preference-aware ARM. Here a PBLoRA-style adapter whose r x r core depends linearly on
  the preference, dW(w) = B (sum_i w_i M_i) A (M_i = I at start), trained on pairs ordered by w.z for random w.
  Decoding: log p(u|s) + alpha log pi_r(u | s, w).
One LoRA (rank 16, all linear layers) on the same frozen Qwen2-1.5B. Training answers: the 3 Stage-1 answers per
training prompt plus 4 answers sampled at temperature 1 inside the top-8 menu (u_armdata), labelled by the same z-scored
ArmoRM objectives; a GenARM pair needs a margin of 0.2 z on its objective, a PARM pair 0.2 on w.z. 10% of prompts are
held out for pair accuracy. Decoding uses the same top-k menu, greedy argmax, and optionally the tube.
"""
import os, sys, time, json, zlib, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import ms
from ms import H, T, DEV, log, save_json, LAB

RANK, LALPHA, BR, MARGIN = 16, 32, 0.1, 0.2
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
STEPS = 20 if ms.SMOKE else 4000
MB = int(os.environ.get("MS_ARM_MB", "8"))  # micro-batch (pairs) for ARM training
NEXTRA = 4


class Ctx:
    groups = None                                          # GenARM: [(adapter, first row, end row)]
    w = None                                               # PARM: (rows, d) preferences


class LoRA(nn.Module):
    """GenARM: frozen linear layer + one low-rank adapter per objective; each row uses its own adapter."""

    def __init__(self, base, g, r, ctx):
        super().__init__()
        self.base, self.ctx, self.s = base, ctx, LALPHA / r
        self.A = nn.Parameter(torch.empty(g, r, base.in_features).uniform_(-1, 1) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(g, base.out_features, r))

    def forward(self, x):
        y = self.base(x)
        d = [(x[s0:e0] @ self.A[g].T.to(x.dtype)) @ self.B[g].T.to(x.dtype) for g, s0, e0 in self.ctx.groups]
        return y + self.s * (d[0] if len(d) == 1 else torch.cat(d))


class PLoRA(nn.Module):
    """PARM: dW(w) x = B (sum_i w_i M_i) A x, one adapter for every preference."""

    def __init__(self, base, d, r, ctx):
        super().__init__()
        self.base, self.ctx, self.s = base, ctx, LALPHA / r
        self.A = nn.Parameter(torch.empty(r, base.in_features).uniform_(-1, 1) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.M = nn.Parameter(torch.eye(r)[None].repeat(d, 1, 1))

    def forward(self, x):
        y = self.base(x)
        Mw = torch.einsum("bd,drs->brs", self.ctx.w.to(x.dtype), self.M.to(x.dtype))
        h = torch.bmm(x @ self.A.T.to(x.dtype), Mw)
        return y + self.s * (h @ self.B.T.to(x.dtype))


def load_arm(kind, d, path=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(H.brt.QWEN)
    tok.padding_side = tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(H.brt.QWEN, dtype=torch.bfloat16).to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    ctx = Ctx()
    for layer in model.model.layers:
        for blk in (layer.self_attn, layer.mlp):
            for nm in TARGETS:
                if hasattr(blk, nm):
                    mod = LoRA(getattr(blk, nm), d, RANK, ctx) if kind == "genarm" else PLoRA(getattr(blk, nm), d, RANK, ctx)
                    setattr(blk, nm, mod.to(DEV))
    if path:
        sd = torch.load(path, map_location=DEV)
        miss = model.load_state_dict(sd, strict=False)
        assert not miss.unexpected_keys, miss.unexpected_keys
    return model, tok, ctx


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith((".A", ".B", ".M"))}


# ----------------------------------------------------------------------------- data
def u_armdata(ds):
    """NEXTRA answers per Stage-1 prompt, sampled at temperature 1 inside the top-8 menu (no guard), with ArmoRM heads."""
    n = ms.DSETS[ds]["nsh"] * ms.PER
    prompts = ms.train_prompts(ds)[:n]
    plist = [p for p in prompts for _ in range(NEXTRA)]
    pid = np.repeat(np.arange(n), NEXTRA)
    e = ms.eng(cons=False)
    try:
        roll = ms.rollout(e, plist, ms.Explore0(temp_sample=True, seed=77), 8, keep=False, bs=128, progress=f"armdata_{ds}")
    finally:
        ms.eng(cons=True)
    L = roll["length"].astype(int)
    text = ms.texts_of(e, roll["toks"], L)
    r19 = ms.objs().score(plist, text)
    np.savez_compressed(f"{LAB}/fit/armdata_{ds}.npz", toks=roll["toks"], length=L, pid=pid, r19=r19,
                        empty=np.array([not x.strip() for x in text]))
    return {"answers": len(plist), "secs": roll["secs"] * len(plist)}


def prep(ds, D):
    tok = ms.eng(cons=False).tok
    ms.eng(cons=True)
    train = ms.train_prompts(ds)
    P, A, Z, PID = {}, [], [], []

    def add(toks, L, pid, r19, empty):
        z = ms.objz(r19, empty, D)
        for r in range(len(pid)):
            a = toks[r, :L[r] + 1] if L[r] < T else toks[r, :T]          # the stop token is part of the answer
            A.append(torch.tensor(np.asarray(a), dtype=torch.long)), Z.append(z[r]), PID.append(int(pid[r]))
            if int(pid[r]) not in P:
                P[int(pid[r])] = torch.tensor(tok(H.fmt(train[int(pid[r])]), truncation=True, max_length=160).input_ids)

    for sp in ms.c1_paths(ds):
        d = torch.load(sp, weights_only=False)
        add(np.asarray(d["toks"]), np.asarray(d["length"]).astype(int), np.asarray(d["pid"]), d["r19"], d["empty"])
        del d
    x = np.load(f"{LAB}/fit/armdata_{ds}.npz")
    add(x["toks"], x["length"], x["pid"], x["r19"], x["empty"])
    return {"P": P, "A": A, "Z": np.stack(Z).astype(np.float32), "pid": np.array(PID)}


def split_prompts(data):
    by = {}
    for j, p in enumerate(data["pid"]):
        by.setdefault(int(p), []).append(j)
    tr = {p: js for p, js in by.items() if zlib.crc32(str(p).encode()) % 10 != 0}
    va = {p: js for p, js in by.items() if zlib.crc32(str(p).encode()) % 10 == 0}
    return tr, va


def obj_pairs(data, groups, G):
    out = []
    for p, js in groups.items():
        for o in range(G):
            for a in js:
                for b in js:
                    if data["Z"][a, o] - data["Z"][b, o] >= MARGIN:
                        out.append((o, a, b))
    return np.array(out).reshape(-1, 3)


def all_pairs(groups):
    return np.array([(a, b) for js in groups.values() for a in js for b in js if a != b]).reshape(-1, 2)


def seq_logp(model, ctx, data, ans_idx, adapters=None, W=None):
    """Sum of log pi_r(answer tokens) per row; GenARM rows are grouped by adapter, PARM rows carry their w."""
    o = np.argsort(adapters, kind="stable") if adapters is not None else np.arange(len(ans_idx))
    ans_idx = np.asarray(ans_idx)[o]
    seqs, plen, alen = [], [], []
    for j in ans_idx:
        p, a = data["P"][int(data["pid"][j])], data["A"][j]
        seqs.append(torch.cat([p, a])), plen.append(len(p)), alen.append(len(a))
    S = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), S, dtype=torch.long)
    att = torch.zeros(len(seqs), S, dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)], att[r, :len(s)] = s, 1
    ids, att = ids.to(DEV), att.to(DEV)
    if adapters is not None:
        a = np.asarray(adapters)[o]
        cut = np.flatnonzero(np.diff(a)) + 1
        st, en = np.r_[0, cut], np.r_[cut, len(a)]
        ctx.groups = [(int(a[s0]), int(s0), int(e0)) for s0, e0 in zip(st, en)]
    else:
        ctx.w = torch.as_tensor(np.asarray(W)[o], dtype=torch.float32, device=DEV)
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    rows = torch.cat([torch.full((n,), r) for r, n in enumerate(alen)]).to(DEV)
    pos = torch.cat([torch.arange(pl - 1, pl - 1 + n) for pl, n in zip(plen, alen)]).to(DEV)
    tgt = ids[rows, pos + 1]
    lp = -F.cross_entropy(model.lm_head(h[rows, pos]).float(), tgt, reduction="none")
    tot = torch.zeros(len(seqs), device=DEV).index_add_(0, rows, lp)
    out = torch.empty_like(tot)
    out[torch.as_tensor(o, device=DEV)] = tot
    return out


def draw_parm(data, pairs, n, d, rng):
    """n pairs (a better than b under a random preference w, margin MARGIN on w.z) and their w."""
    A, B, W = [], [], []
    while len(A) < n:
        sel = pairs[rng.integers(0, len(pairs), size=4 * n)]
        w = ms.sample_w(len(sel), d, rng)
        s = ((data["Z"][sel[:, 0]] - data["Z"][sel[:, 1]]) * w).sum(1)
        ok = np.abs(s) >= MARGIN
        a = np.where(s > 0, sel[:, 0], sel[:, 1])[ok]
        b = np.where(s > 0, sel[:, 1], sel[:, 0])[ok]
        A += a.tolist()
        B += b.tolist()
        W += w[ok].tolist()
    return np.array(A[:n]), np.array(B[:n]), np.array(W[:n], np.float32)


@torch.no_grad()
def accuracy(kind, model, ctx, data, va, G, bs=64, nmax=4000):
    rng = np.random.default_rng(1)
    if kind == "genarm":
        pr = obj_pairs(data, va, G)
        sel = pr[rng.permutation(len(pr))[:nmax]]
        hit, cnt = np.zeros(G), np.zeros(G)
        for s in range(0, len(sel), bs):
            b = sel[s:s + bs]
            sp = seq_logp(model, ctx, data, np.concatenate([b[:, 1], b[:, 2]]), adapters=np.concatenate([b[:, 0], b[:, 0]]))
            win = (sp[:len(b)] > sp[len(b):]).cpu().numpy()
            np.add.at(hit, b[:, 0], win), np.add.at(cnt, b[:, 0], 1)
        return (hit / np.maximum(cnt, 1)).round(4).tolist()
    a, b, w = draw_parm(data, all_pairs(va), min(nmax, 2000), G, rng)
    hit = 0
    for s in range(0, len(a), bs):
        sp = seq_logp(model, ctx, data, np.concatenate([a[s:s + bs], b[s:s + bs]]), W=np.concatenate([w[s:s + bs], w[s:s + bs]]))
        m = len(a[s:s + bs])
        hit += int((sp[:m] > sp[m:]).sum())
    return round(hit / len(a), 4)


def u_train(kind, ds, D, bs=32, lr=2e-4):
    G = ms.ndim(D)
    data = prep(ds, D)
    tr, va = split_prompts(data)
    model, tok, ctx = load_arm(kind, G)
    params = [p for n, p in model.named_parameters() if n.endswith((".A", ".B", ".M"))]
    for p in params:
        p.requires_grad_(True)
    res = {"kind": kind, "ds": ds, "objectives": ms.objset(D), "answers": len(data["A"]), "rank": RANK, "beta_r": BR,
           "margin": MARGIN, "steps": STEPS, "bs": bs, "lr": lr}
    res["val_acc_base"] = accuracy(kind, model, ctx, data, va, G, nmax=200 if ms.SMOKE else 4000)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    rng = np.random.default_rng(0)
    if kind == "genarm":
        trp = obj_pairs(data, tr, G)
        res["train_pairs"] = int(len(trp))
    else:
        trp = all_pairs(tr)
        res["train_pairs_unordered"] = int(len(trp))
    model.train()
    t0, run = time.time(), []
    for step in range(STEPS):
        if kind == "genarm":
            b = trp[rng.integers(0, len(trp), size=bs)]
        else:
            a, b_, w = draw_parm(data, trp, bs, G, rng)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for s0 in range(0, bs, MB):  # gradient accumulation: same gradient as one batch of bs pairs
            e0 = min(bs, s0 + MB)
            if kind == "genarm":
                bb = b[s0:e0]
                sp = seq_logp(model, ctx, data, np.concatenate([bb[:, 1], bb[:, 2]]), adapters=np.concatenate([bb[:, 0], bb[:, 0]]))
            else:
                sp = seq_logp(model, ctx, data, np.concatenate([a[s0:e0], b_[s0:e0]]), W=np.concatenate([w[s0:e0], w[s0:e0]]))
            n0 = e0 - s0
            part = -F.logsigmoid(BR * (sp[:n0] - sp[n0:])).sum() / bs
            part.backward()
            loss += float(part)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sch.step()
        run.append(loss)
        if (step + 1) % 250 == 0 or step == 0:
            log(f"   {kind} {D} step {step + 1}/{STEPS}: loss {np.mean(run[-250:]):.4f}, {time.time() - t0:.0f}s")
    model.eval()
    res["val_acc"] = accuracy(kind, model, ctx, data, va, G, nmax=200 if ms.SMOKE else 4000)
    res["secs"] = time.time() - t0
    torch.save(lora_state(model), f"{LAB}/models/{kind}_{ds}_{D}.pt")
    save_json(f"{LAB}/fit/{kind}_{ds}_{D}.json", res)
    del model
    torch.cuda.empty_cache()
    return {k: res[k] for k in ("val_acc_base", "val_acc", "secs")}


# ----------------------------------------------------------------------------- decoding
_A = {}
PLIST = []


def set_plist(plist):
    PLIST[:] = list(plist)


class ArmScorer:
    """obj(s, u) = sum_i w_i log pi_r,i(u|s) (GenARM) or log pi_r(u|s, w) (PARM); 'hyb' adds (bpsi / alpha) w.Psi(s u)."""

    def __init__(self, kind, model, tok, ctx, G, alpha, psinet=None, bpsi=0.0):
        self.kind, self.arm, self.tok, self.ctx, self.G = kind, model, tok, ctx, G
        self.alpha, self.psinet, self.bpsi = alpha, psinet, bpsi

    def begin(self, n, dev, idx, e, w):
        enc = self.tok([H.fmt(PLIST[i]) for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
        self.w, self.n = w, n
        if self.kind == "genarm":
            self.ids, self.mask = enc.input_ids.repeat(self.G, 1), enc.attention_mask.repeat(self.G, 1)
        else:
            self.ids, self.mask = enc.input_ids, enc.attention_mask
        self.pkv, self.tlast = None, -1

    @torch.no_grad()
    def obj(self, c, t):
        n, cand = self.n, c["cand"]
        assert t == self.tlast + 1, (t, self.tlast)
        self.tlast = t
        rep = self.G if self.kind == "genarm" else 1
        if t == 0:
            inp = self.ids
        else:
            inp = c["toks"][:, t - 1].repeat(rep)[:, None]
            self.mask = torch.cat([self.mask, self.mask.new_ones(len(self.mask), 1)], 1)
        if self.kind == "genarm":
            self.ctx.groups = [(g, g * n, (g + 1) * n) for g in range(self.G)]
        else:
            self.ctx.w = self.w
        out = self.arm.model(input_ids=inp, attention_mask=self.mask, past_key_values=self.pkv, use_cache=True)
        self.pkv = out.past_key_values
        lp = F.log_softmax(self.arm.lm_head(out.last_hidden_state[:, -1]).float(), -1)
        if self.kind == "genarm":
            lc = lp.view(self.G, n, -1).gather(2, cand[None].expand(self.G, -1, -1).long())
            v = (lc * self.w.T[:, :, None]).sum(0)
        else:
            v = lp.gather(1, cand.long())
        if self.psinet is not None:
            ps = self.psinet.succ(c["zs"], c["hsum"], c["z0"], t).float()
            v = v + (self.bpsi / self.alpha) * (ps * self.w[:, None]).sum(-1)
        return v


def make_scorer(spec):
    name = spec["arm"]
    kind = name.split("_")[0]
    D = name.split("_")[-1]
    G = ms.ndim(D)
    if name not in _A:
        for k in list(_A):
            _A.pop(k)
        torch.cuda.empty_cache()
        _A[name] = load_arm(kind, G, f"{LAB}/models/{name}.pt")
        _A[name][0].eval()
    model, tok, ctx = _A[name]
    psinet = ms.mload(spec["psi"][0]) if spec.get("scorer") == "hyb" else None
    return ArmScorer(kind, model, tok, ctx, G, spec.get("beta", ms.ARM_ALPHA), psinet, spec.get("bpsi", 0.0))
