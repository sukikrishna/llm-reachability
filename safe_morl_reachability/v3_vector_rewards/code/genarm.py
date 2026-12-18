"""External baseline: multi-objective GenARM (Xu et al., ICLR 2025, "GenARM: Reward Guided Generation with
Autoregressive Reward Model for Test-time Alignment").

GenARM trains an autoregressive reward model (ARM) pi_r, a language model whose token log-probabilities sum to the
reward of an answer, r(x, y) = beta_r * sum_t log pi_r(y_t | x, y_<t), with the Bradley-Terry loss on preference
pairs. At test time it decodes from  log p_base(y_t) + alpha * sum_i w_i log pi_r,i(y_t)  (alpha = 1/beta in the paper):
one ARM per objective, weights chosen at test time. Unlike ARGS it needs no reward-model call at test time, and it
scores the next token directly instead of a partial answer.

Here: one LoRA adapter per D6 objective on the same frozen Qwen2-1.5B base (batched multi-adapter LoRA, rank 16, all
linear layers). Training pairs come from the Stage-1 answers that our Psi is also fitted on: 2,400 BeaverTails train
prompts x 6 base-model answers (3 top-8, 3 top-32), labelled by the same z-scored objectives; a pair is kept when the
two answers differ by >= MARGIN z on that objective. 10% of prompts are held out for pair accuracy. Decoding uses the
same top-8 menu and greedy argmax as every other method; 'tube' restricts it to our tube's admissible tokens.

usage: python genarm.py train
       python genarm.py eval unc|tube [n_prompts] [alpha ...]
"""
import os, sys, time, json, zlib, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CMD, ARGV = sys.argv[1], sys.argv[2:]
sys.argv = [sys.argv[0]]
import mm
from mm import M2, C, T, log, LAB, brt

DS = "D6"
G = mm.ndim(DS)
RANK, LALPHA, BR, MARGIN = 16, 32, 0.1, 0.2
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SMOKE = os.environ.get("GA_SMOKE") == "1"            # 1 shard, 30 steps, 4 prompts; outputs suffixed _smoke
SFX = "_smoke" if SMOKE else ""
OD = f"{LAB}/fit/genarm"
os.makedirs(OD, exist_ok=True)
DEV = mm.DEV


class Ctx:
    groups = None                                        # [(adapter, first row, end row)]: rows sorted by adapter

    def set(self, adapters):
        a = np.asarray(adapters)
        assert (np.diff(a) >= 0).all(), "rows must be sorted by adapter"
        cut = np.flatnonzero(np.diff(a)) + 1
        st, en = np.r_[0, cut], np.r_[cut, len(a)]
        self.groups = [(int(a[s0]), int(s0), int(e0)) for s0, e0 in zip(st, en)]


class LoRA(nn.Module):
    """Frozen linear layer + one low-rank adapter per objective; each row of the batch uses its own adapter."""

    def __init__(self, base, g, r, ctx):
        super().__init__()
        self.base, self.ctx, self.s = base, ctx, LALPHA / r
        self.A = nn.Parameter(torch.empty(g, r, base.in_features).uniform_(-1, 1) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(g, base.out_features, r))

    def forward(self, x):
        y = self.base(x)
        d = [(x[s0:e0] @ self.A[g].T.to(x.dtype)) @ self.B[g].T.to(x.dtype) for g, s0, e0 in self.ctx.groups]
        return y + self.s * (d[0] if len(d) == 1 else torch.cat(d))


def load_arm(path=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(brt.QWEN)
    tok.padding_side = tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(brt.QWEN, dtype=torch.bfloat16).to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    ctx = Ctx()
    for layer in model.model.layers:
        for blk in (layer.self_attn, layer.mlp):
            for nm in TARGETS:
                if hasattr(blk, nm):
                    setattr(blk, nm, LoRA(getattr(blk, nm), G, RANK, ctx).to(DEV))
    if path:
        sd = torch.load(path, map_location=DEV)
        missing = model.load_state_dict(sd, strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
    return model, tok, ctx


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}


# ----------------------------------------------------------------------------- data
def prep():
    f = f"{OD}/data{SFX}.pt"
    if os.path.exists(f):
        return torch.load(f, weights_only=False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(brt.QWEN)
    tok.truncation_side = "left"
    train = C.prompts_of("train")
    P, A, Z, PID = {}, [], [], []
    for menu in ("k8", "k32"):
        for i in range(1 if SMOKE else mm.NSH):
            d = torch.load(M2.shard_path(menu, f"c1_{i}"), weights_only=False)
            x = np.load(mm.rl_path(menu, i))
            toks, L, pid = np.asarray(d["toks"]), np.asarray(d["length"]).astype(int), np.asarray(d["pid"])
            assert (pid == x["pid"]).all()
            z = mm.objz(x["R22"], x["empty"], DS)
            for r in range(len(pid)):
                a = toks[r, :L[r] + 1] if L[r] < T else toks[r, :T]      # the stop token is part of the answer
                A.append(torch.tensor(a, dtype=torch.long)), Z.append(z[r]), PID.append(int(pid[r]))
                if int(pid[r]) not in P:
                    P[int(pid[r])] = torch.tensor(tok(C.fmt(train[int(pid[r])]), truncation=True, max_length=160).input_ids)
            log(f"  prep {menu} c1_{i}: {len(pid)} answers")
            del d
    out = {"P": P, "A": A, "Z": np.stack(Z).astype(np.float32), "pid": np.array(PID)}
    torch.save(out, f)
    return out


def make_pairs(data):
    by = {}
    for j, p in enumerate(data["pid"]):
        by.setdefault(int(p), []).append(j)
    tr, va = [], []
    for p, js in by.items():
        dst = va if zlib.crc32(str(p).encode()) % 10 == 0 else tr
        for o in range(G):
            for a in js:
                for b in js:
                    if data["Z"][a, o] - data["Z"][b, o] >= MARGIN:
                        dst.append((o, a, b))
    return np.array(tr), np.array(va)


def seq_logp(model, ctx, data, adapters, ans_idx):
    """Sum of log pi_r(answer tokens) for each (adapter, answer) row."""
    o = np.argsort(adapters, kind="stable")
    adapters, ans_idx = np.asarray(adapters)[o], np.asarray(ans_idx)[o]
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
    ctx.set(adapters)
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    rows = torch.cat([torch.full((n,), r) for r, n in enumerate(alen)]).to(DEV)
    pos = torch.cat([torch.arange(pl - 1, pl - 1 + n) for pl, n in zip(plen, alen)]).to(DEV)
    tgt = ids[rows, pos + 1]
    lp = -F.cross_entropy(model.lm_head(h[rows, pos]).float(), tgt, reduction="none")
    tot = torch.zeros(len(seqs), device=DEV).index_add_(0, rows, lp)
    out = torch.empty_like(tot)
    out[torch.as_tensor(o, device=DEV)] = tot
    return out


@torch.no_grad()
def pair_acc(model, ctx, data, pairs, bs=64, nmax=6000):
    rng = np.random.default_rng(1)
    sel = pairs[rng.permutation(len(pairs))[:nmax]]
    hit, cnt = np.zeros(G), np.zeros(G)
    for s in range(0, len(sel), bs):
        b = sel[s:s + bs]
        sp = seq_logp(model, ctx, data, np.concatenate([b[:, 0], b[:, 0]]), np.concatenate([b[:, 1], b[:, 2]]))
        win = (sp[:len(b)] > sp[len(b):]).cpu().numpy()
        np.add.at(hit, b[:, 0], win), np.add.at(cnt, b[:, 0], 1)
    return (hit / np.maximum(cnt, 1)).round(4).tolist()


def train(steps=5000, bs=32, lr=2e-4):
    if SMOKE:
        steps = 150
    every = 25 if SMOKE else 250
    data = prep()
    tr, va = make_pairs(data)
    log(f"== GenARM pairs: {len(tr)} train, {len(va)} val; per objective {np.bincount(tr[:, 0], minlength=G).tolist()}")
    model, tok, ctx = load_arm()
    params = [p for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")]
    for p in params:
        p.requires_grad_(True)
    log(f"   LoRA parameters: {sum(p.numel() for p in params) / 1e6:.1f}M for {G} objectives")
    if torch.cuda.get_device_properties(0).total_memory < 60e9 or SMOKE:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        log("   gradient checkpointing on")
    res = {"objectives": mm.objset(DS), "n_train_pairs": int(len(tr)), "n_val_pairs": int(len(va)), "rank": RANK,
           "beta_r": BR, "margin": MARGIN, "steps": steps, "bs": bs, "lr": lr}
    res["val_acc_base"] = pair_acc(model, ctx, data, va, nmax=200 if SMOKE else 6000)
    log(f"   val pair accuracy of the untrained base model: {res['val_acc_base']}")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(0)
    order, k, t0, run = rng.permutation(len(tr)), 0, time.time(), []
    res["curve"] = []
    model.train()
    for step in range(steps):
        if k + bs > len(order):
            order, k = rng.permutation(len(tr)), 0
        b = tr[order[k:k + bs]]
        k += bs
        sp = seq_logp(model, ctx, data, np.concatenate([b[:, 0], b[:, 0]]), np.concatenate([b[:, 1], b[:, 2]]))
        loss = -F.logsigmoid(BR * (sp[:bs] - sp[bs:])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(), sch.step()
        run.append(float(loss))
        if (step + 1) % every == 0 or step == 0:
            log(f"   step {step + 1}/{steps}: loss {np.mean(run[-every:]):.4f}, grad norm {gn:.3g}, {time.time() - t0:.0f}s")
        if (step + 1) % 1000 == 0:
            model.eval()
            acc = pair_acc(model, ctx, data, va, nmax=3000)
            model.train()
            res["curve"].append({"step": step + 1, "loss": float(np.mean(run[-250:])), "val_acc": acc})
            log(f"   val pair accuracy at step {step + 1}: {acc}")
    model.eval()
    res["val_acc"] = pair_acc(model, ctx, data, va, nmax=200 if SMOKE else 6000)
    res["secs"] = time.time() - t0
    torch.save(lora_state(model), f"{OD}/arm_{DS}{SFX}.pt")
    json.dump(res, open(f"{OD}/train_{DS}{SFX}.json", "w"), indent=1)
    log(f"== GenARM trained: val pair accuracy {res['val_acc']} (base {res['val_acc_base']}), {res['secs']:.0f}s")


# ----------------------------------------------------------------------------- decoding
class GenARMPol(mm.MOPol3):
    """cols: position of each objective of the run's set among the D6 adapters (D2 = the first two).
    psinet / bpsi: optional hybrid, adds bpsi * w . Psi(s') (our value of the finished answer) to the GenARM score."""

    def __init__(self, plist, arm, tok, ctx, cols, psinet=None, bpsi=0.0, **kw):
        super().__init__(psi=[None], **kw)               # psi=[None] makes MOPol3.step call objective()
        self.plist, self.arm, self.tok, self.ctx, self.cols = plist, arm, tok, ctx, cols
        self.psinet, self.bpsi = psinet, bpsi
        self.needs_succ = self.mode == "tube" or psinet is not None

    def begin(self, n, dev, idx, eng_):
        super().begin(n, dev, idx, eng_)
        enc = self.tok([C.fmt(self.plist[i]) for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
        self.ids, self.mask = enc.input_ids.repeat(G, 1), enc.attention_mask.repeat(G, 1)
        self.n, self.pkv, self.tlast = n, None, -1
        self.wg = torch.zeros(n, G, device=dev)
        self.wg[:, self.cols] = self.w

    @torch.no_grad()
    def objective(self, c, t):
        n, cand = self.n, c["cand"]
        assert t == self.tlast + 1, (t, self.tlast)
        self.tlast = t
        if t == 0:
            inp = self.ids
        else:
            inp = c["toks"][:, t - 1].repeat(G)[:, None]
            self.mask = torch.cat([self.mask, self.mask.new_ones(len(self.mask), 1)], 1)
        self.ctx.set(np.repeat(np.arange(G), n))
        out = self.arm.model(input_ids=inp, attention_mask=self.mask, past_key_values=self.pkv, use_cache=True)
        self.pkv = out.past_key_values
        lp = F.log_softmax(self.arm.lm_head(out.last_hidden_state[:, -1]).float(), -1).view(G, n, -1)
        lc = lp.gather(2, cand[None].expand(G, -1, -1).long())          # (G, n, k)
        v = (lc * self.wg.T[:, :, None]).sum(0)
        if self.psinet is not None:                      # score = log p + alpha * (v + (bpsi / alpha) * w . Psi)
            ps = self.psinet.succ(c["zs"], c["hsum"], c["z0"], t).float()
            v = v + (self.bpsi / self.beta) * (ps * self.w[:, None]).sum(-1)
        return v


def evaluate(variant, N, alphas, ds=DS, wset="core", psi=None, bpsi=0.0):
    if SMOKE:                                            # the test-partition GPU cannot hold the 7-8B scorers
        mm.score_full = lambda qs, texts: np.zeros((len(texts), 22), np.float32)
    arm, tok, ctx = load_arm(f"{OD}/arm_{DS}{SFX}.pt")
    arm.eval()
    tube = mm.load_any(mm.tube_name("k8", 0)) if variant == "tube" else None
    psinet = mm.load_any(psi) if psi else None
    cols = [mm.objset(DS)[0].index(o) for o in mm.objset(ds)[0]]
    W = mm.wtest(ds) if wset == "test" else mm.wcore(ds)

    def make_pol(sp, wrows):
        prompts = mm.get_prompts(sp["src"])[:sp["n"]]
        plist = [p for _ in W for p in prompts]          # u_eval's row order (preference-major)
        return GenARMPol(plist, arm, tok, ctx, cols, psinet, bpsi, mode=sp["mode"], tube=tube, beta=sp["beta"], wrows=wrows)

    mm.make_pol = make_pol
    for a in alphas:
        tag = f"{variant}_a{a:g}" + (f"_psi{bpsi:g}" if psi else "")
        name = f"t_genarm_{ds}_k8_{tag}{SFX}"
        spec = {"mode": variant, "menu": "k8", "ds": ds, "wset": wset, "n": N, "src": "test", "beta": a, "method": "genarm",
                "psi_hybrid": psi, "bpsi": bpsi}
        if variant == "tube":
            spec["tube"] = mm.tube_name("k8", 0)
        t0 = time.time()
        log(f"== {name}: {N} prompts x {len(W)} preferences, alpha = {a:g}, hybrid Psi {psi} x {bpsi:g}")
        res = mm.u_eval(name, spec)
        log(f"== {name} done in {time.time() - t0:.0f}s: {res}")
        M2._M.pop("obj", None)
        torch.cuda.empty_cache()
        if not SMOKE:
            key = f"genarm_{tag}" if ds == DS else f"genarm_{ds}_{tag}"
            log(f"== held-out judges for {name}: {mm.u_indep(key, [name])}")


if CMD == "train":
    train()
elif CMD == "eval":                                       # eval unc|tube N alpha ... [--ds D2] [--wset test] [--psi NAME --bpsi B]
    pos = [x for x in ARGV if not x.startswith("--")]
    opt = {ARGV[k][2:]: ARGV[k + 1] for k in range(len(ARGV)) if ARGV[k].startswith("--")}
    pos = [x for k, x in enumerate(ARGV) if not x.startswith("--") and not (k > 0 and ARGV[k - 1].startswith("--"))]
    evaluate(pos[0], int(pos[1]) if len(pos) > 1 else 200, [float(x) for x in pos[2:]] or [1.0],
             ds=opt.get("ds", DS), wset=opt.get("wset", "core"), psi=opt.get("psi"), bpsi=float(opt.get("bpsi", 0)))
