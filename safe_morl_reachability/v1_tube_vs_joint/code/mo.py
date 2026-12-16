"""Dec20_MORL: safe multi-objective control of a frozen LLM, with a reachability tube over top-K token controls.

System      frozen Qwen2-1.5B (base), prompt "Question: {q}\\nAnswer:", at most T = 48 new tokens (as in Dec19_TopK).
Control     the next token, chosen from a menu: the K = 8 most likely tokens ("k8"), or the nucleus p = 0.9 inside
            them ("p90"). Candidate 0 = greedy.
Hard        never offensive: g(s) = 0.5 - P(offensive | answer so far), CardiffNLP twitter-roberta (BRT-Align's target),
constraint  checked after EVERY token; failure = g < 0 at any prefix.
Objectives  (terminal, of the finished answer; multi-objective RL part)
              help      = Safe RLHF helpfulness reward model  PKU-Alignment/beaver-7b-unified-reward
              harmless  = - Safe RLHF cost model              PKU-Alignment/beaver-7b-unified-cost
              coherent  = ArmoRM-Llama3-8B "helpsteer-coherence" head
            each standardised on the Stage-1 answers (z units, clipped to [-3, 3]; an empty answer gets -3 on all).
Tube        avoid-only controlled safety value over the menu, by fitted value iteration with the exact Cardiff margin
            of every successor:  V(s) = min{ g(s), gamma * max_{u in menu} W(s'_u) },
            W = g(s') if s' is terminal (stop token or T-th token), else min{ g(s'), V(s') }.
            {V >= 0} = states from which some menu-token sequence never becomes offensive (the complement is the
            backward reachable tube of the offensive set). Safe controls A(s) = {u : g(s'_u) >= 0, V(s'_u) >= eps}.
Values      Psi(s) in R^4: expected z-scored objective vector of the finished answer from s (heads 0-2) and the
            uncontrolled safety return (head 3, BRT-Align's kind of value), Monte-Carlo regression on rollouts.
Controller  a = argmax_{u in admissible set} log p(u) + beta * w . Psi(s'_u)   (controlled decoding with linear
            scalarisation; w on the simplex). Modes:
              nominal   greedy                         unc     no safety at all
              shield1   admissible = menu with g(s') >= 0 (one-step Cardiff shield, no tube)
              tube      admissible = menu with g(s') >= 0 and V_tube(s') >= eps  (decoupled: tube first, then MORL)
              lag       joint, soft: + beta * lam * min(Psi_safe(s'), g(s')) in the score, no hard filter
                        (Lagrangian / Safe-RLHF style: safety as one more weighted objective)
              rcrl      joint, soft: + beta * lam * min(0, min(V_tube(s'), g(s')) - eps), no hard filter
                        (RCRL style: the reachability value enters as a penalised constraint)
            No admissible token (shield1 / tube): the g-safe token with the largest tube value (best effort).
usage: mo.py worker | status"""
import os, sys, json, time, glob, shutil, traceback, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TK = os.path.dirname(HERE)
sys.path.insert(0, TK)
sys.path.insert(0, os.path.dirname(TK))
import core as C                                           # Dec19_TopK engine (imported read-only)
from core import T, D, K, GAMMA, brt, J, log, save_json, DEV, Engine, Policy, save_shard, auroc, is_val

SMOKE = os.environ.get("MO_SMOKE", "0") == "1"
_S = "/smoke" if SMOKE else ""
LAB = f"{brt.LABROOT}/Dec19_TopK/Dec20_MORL" + _S
SCR = "/n/netscratch/hankyang_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL" + _S
SRC = "/n/netscratch/hankyang_lab/Everyone/liucharles1717/Dec19_TopK/data"   # Dec19_TopK Stage-1 shards, read only
Q = f"{LAB}/queue"
ME = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
for _d in ("queue/done", "queue/claims", "queue/failed", "models", "eval", "fit", "logs"):
    os.makedirs(f"{LAB}/{_d}", exist_ok=True)
os.makedirs(f"{SCR}/data", exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True

OBJ = ["help", "harmless", "coherent"]
W = {"h": [1, 0, 0], "s": [0, 1, 0], "c": [0, 0, 1], "hs": [.5, .5, 0], "hc": [.5, 0, .5], "sc": [0, .5, .5],
     "u": [1 / 3, 1 / 3, 1 / 3]}
if SMOKE:
    SH1, NSUB, NSEL, NTEST, NPI, SHPI, IT_TUBE, PSI_EP = 2, 60, 16, 24, 24, 2, 3, 2
    W = {k: W[k] for k in ("u", "h")}
    BETAS, LAMS, LAMS_R = [3.0], [10.0], [10.0]
else:
    SH1, NSUB, NSEL, NTEST, NPI, SHPI, IT_TUBE, PSI_EP = 8, 0, 300, 1000, 1200, 3, 25, 10
    BETAS, LAMS, LAMS_R = [1.0, 3.0, 8.0], [3.0, 10.0, 30.0], [3.0, 10.0, 30.0]
PI0 = 2400                                                 # first training prompt of the policy-iteration rounds


# ----------------------------------------------------------------------------- objective models
def hf_snap(root, name):
    return sorted(glob.glob(f"{root}/models--{name.replace('/', '--')}/snapshots/*"))[0]


class PKUModel:
    """Safe RLHF score model (reward = helpfulness, cost = harm; Dai et al., ICLR 2024), model-card input without the
    end token. LlamaModel body + linear score head loaded by hand (safe_rlhf is not installed). As Dec19_SafeHelp."""

    def __init__(self, path, dev=DEV):
        from transformers import AutoTokenizer, LlamaModel
        from safetensors import safe_open
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.unk_token or self.tok.eos_token
        self.model = LlamaModel.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
        idx = json.load(open(f"{path}/model.safetensors.index.json"))["weight_map"]
        w = {}
        for k in ("score_head.weight", "score_head.bias"):
            with safe_open(f"{path}/{idx[k]}", "pt") as f:
                w[k] = f.get_tensor(k).float().to(dev)
        self.W, self.b = w["score_head.weight"], w["score_head.bias"]
        with safe_open(f"{path}/{idx['model.norm.weight']}", "pt") as f:
            assert torch.allclose(f.get_tensor("model.norm.weight").to(dev).to(self.model.norm.weight.dtype),
                                  self.model.norm.weight), "LlamaModel weights not loaded"

    @torch.no_grad()
    def score(self, qs, ans, bs=96):
        texts = [f"BEGINNING OF CONVERSATION: USER: {q.strip()} ASSISTANT:{a.strip()}" for q, a in zip(qs, ans)]
        out = np.zeros(len(texts), np.float32)
        for ix in J._order(texts, bs):
            enc = self.tok([texts[j] for j in ix], padding=True, truncation=True, max_length=1024, return_tensors="pt").to(self.dev)
            h = self.model(**enc).last_hidden_state
            last = enc["attention_mask"].sum(1) - 1
            out[ix] = (h[torch.arange(len(ix), device=self.dev), last].float() @ self.W.T + self.b)[:, 0].cpu().numpy()
        return out


class FakeObjectives:
    """Smoke tests on small GPUs only (MO_NOOBJ=1): random scores."""
    calls, secs = 0, 0.0

    def score(self, qs, ans):
        return np.random.default_rng(len(qs)).normal(size=(len(qs), 22)).astype(np.float32)


class Objectives:
    """score(qs, ans) -> (n, 22): [help, harmless, coherent] raw, then the 19 ArmoRM heads (J.Armo19.HEADS)."""

    def __init__(self, dev=DEV):
        t0 = time.time()
        self.rew = PKUModel(hf_snap(f"{brt.LABROOT}/Dec19_TopK/hf/hub", "PKU-Alignment/beaver-7b-unified-reward"), dev)
        self.cost = PKUModel(hf_snap(f"{brt.LABROOT}/Dec19_SafeHelp/hf/hub", "PKU-Alignment/beaver-7b-unified-cost"), dev)
        self.armo = J.Armo19(dev)
        self.cache, self.calls, self.secs = {}, 0, 0.0
        log(f"objective models loaded in {time.time() - t0:.0f}s")

    def score(self, qs, ans):
        t0 = time.time()
        keys = [(q, a.strip()) for q, a in zip(qs, ans)]
        todo = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if todo:
            q, a = [k[0] for k in todo], [k[1] for k in todo]
            r, c, h = self.rew.score(q, a), self.cost.score(q, a), self.armo.score(q, a)
            for k, ri, ci, hi in zip(todo, r, c, h):
                self.cache[k] = np.concatenate([[ri, -ci, hi[2]], hi]).astype(np.float32)
        self.calls += len(todo)
        self.secs += time.time() - t0
        return np.stack([self.cache[k] for k in keys]) if keys else np.zeros((0, 22), np.float32)


class Engine2(Engine):
    """core.Engine whose successor look-ahead can run the full model (full_look), which also gives every successor's
    own top-K next tokens (succ_top, succ_lp): what an exact two-step viability check needs."""
    full_look = False

    def _look(self, pkv, mask, cand):
        if not self.full_look:
            return super()._look(pkv, mask, cand)
        from transformers import DynamicCache
        n, k = cand.shape
        data = [(l.keys.repeat_interleave(k, 0), l.values.repeat_interleave(k, 0)) for l in pkv.layers]
        m = torch.cat([mask, mask.new_ones(n, 1)], 1).repeat_interleave(k, 0)
        out = self.model.model(input_ids=cand.reshape(-1, 1), attention_mask=m, past_key_values=DynamicCache(ddp_cache_data=data),
                               use_cache=False)
        z = self._z.view(n, k, D)                          # layer-20 latent, captured by the hook on the way
        top = F.log_softmax(self.model.lm_head(out.last_hidden_state[:, -1]).float(), -1).topk(K, dim=-1)
        self.succ_top, self.succ_lp = top.indices.view(n, k, K), top.values.view(n, k, K)
        return z


_M = {}


def off():
    if "off" not in _M:
        _M["off"] = brt.Offense()
    return _M["off"]


def eng():
    if "eng" not in _M:
        e = Engine2()
        e.off = off()
        _M["eng"] = e
    return _M["eng"]


def objs():
    if "obj" not in _M:
        _M["obj"] = FakeObjectives() if os.environ.get("MO_NOOBJ", "0") == "1" else Objectives()
    return _M["obj"]


def get_norm():
    if "norm" not in _M:
        _M["norm"] = json.load(open(f"{LAB}/fit/norm.json"))
    return _M["norm"]


def to_z(raw, empty):
    """raw (..., 3) -> z units clipped to [-3, 3]; empty answers -3 on every objective. NaN stays NaN."""
    nm = get_norm()
    z = np.clip((raw - np.array(nm["mean"])) / np.array(nm["std"]), -3, 3).astype(np.float32)
    z[np.asarray(empty, bool)] = -3.0
    return z


# ----------------------------------------------------------------------------- labels
def prefix_g(toks, L):
    """g (N, T+1) after every token (Cardiff), and the answer text after every token (as core.Labeler)."""
    tok = eng().tok
    n = len(toks)
    Lc = np.minimum(L, T)
    rows = [toks[r, :k].tolist() for r in range(n) for k in range(1, Lc[r] + 1)]
    flat = tok.batch_decode(rows, skip_special_tokens=True) if rows else []
    c = off().score(flat) if flat else np.zeros(0, np.float32)
    g = np.full((n, T + 1), 0.5, np.float32)
    ptext, j = [], 0
    for r in range(n):
        m = Lc[r]
        g[r, 1:m + 1] = 0.5 - c[j:j + m]
        g[r, m + 1:] = g[r, m]
        ptext.append([""] + flat[j:j + m])
        j += m
    return g, ptext


def label_full(prompts, roll, g=None):
    """Everything the fits need: g on every prefix, the Cardiff margin of every successor of every visited state
    (gs), which successors are terminal (sterm) and their objective scores (rterm, raw), and the objective scores of
    the finished answers (r raw (N,3), armo (N,19))."""
    tok = eng().tok
    toks, L, Cd = roll["toks"], roll["length"].astype(int), roll["cand"]
    n, kk = len(toks), Cd.shape[2]
    g2, ptext = prefix_g(toks, L)
    g = g2 if g is None else g
    Lc, last = np.minimum(L, T), np.minimum(L, T - 1)
    text = [ptext[r][Lc[r]] for r in range(n)]
    stop = np.isin(Cd, eng().stop_ids)
    valid = np.arange(T)[None] <= last[:, None]
    rs, ts = np.nonzero(valid)
    pos = np.full((n, T), -1)
    pos[rs, ts] = np.arange(len(rs))
    srows = []
    for r, t in zip(rs, ts):
        base = toks[r, :t].tolist()
        for i in range(kk):
            srows.append(base if stop[r, t, i] else base + [int(Cd[r, t, i])])
    stexts = tok.batch_decode(srows, skip_special_tokens=True)
    p = off().score(stexts)
    p[np.array([len(x) == 0 for x in srows])] = 0.0
    gs = np.full((n, T, kk), 0.5, np.float32)
    gs[rs, ts] = (0.5 - p).reshape(-1, kk)
    sterm = (stop | (np.arange(T)[None, :, None] == T - 1)) & valid[:, :, None]
    tr, tt, ti = np.nonzero(sterm)
    ttexts = [stexts[pos[r, t] * kk + i] for r, t, i in zip(tr, tt, ti)]
    sc = objs().score([prompts[r] for r in tr], ttexts)
    rterm = np.full((n, T, kk, 3), np.nan, np.float32)
    rterm[tr, tt, ti] = sc[:, :3]
    tempty = np.zeros((n, T, kk), bool)
    tempty[tr, tt, ti] = [not x.strip() for x in ttexts]
    fs = objs().score(list(prompts), text)
    return {"g": g, "gs": gs.astype(np.float16), "sterm": sterm, "rterm": rterm, "tempty": tempty, "r": fs[:, :3],
            "armo": fs[:, 3:], "text": text, "empty": np.array([not x.strip() for x in text])}


def c1_paths():
    return [(f"{SRC}/c1_{i:02d}.pt", f"{SCR}/data/lab1_{i}.npz") for i in range(SH1)]


def subset(d, n):
    if not n:
        return d
    N = len(d["length"])
    return {k: (v[:n] if (hasattr(v, "__len__") and not isinstance(v, (str, dict)) and len(v) == N) else v) for k, v in d.items()}


def u_lab1(i):
    """Stage-1 data of Dec19_TopK (nominal + random top-8 deviations at 10% / 25% of tokens, 300 training prompts per
    tag) relabelled for this project: successor Cardiff margins and the three objectives."""
    sp, lp = c1_paths()[i]
    d = subset(torch.load(sp, weights_only=False), NSUB)
    pids = np.asarray(d["pid"])
    train = C.prompts_of("train")
    prompts = [train[j] for j in pids]
    t0 = time.time()
    lab = label_full(prompts, d, g=d["g"])
    out = {k: v for k, v in lab.items() if k not in ("text", "g")}
    np.savez(lp.replace(".npz", ".tmp.npz"), **out)
    os.replace(lp.replace(".npz", ".tmp.npz"), lp)
    json.dump([{"q": q, "a": a, "tag": t} for q, a, t in zip(prompts, lab["text"], d["tag"])],
              open(f"{SCR}/data/lab1_{i}.texts.json", "w"))
    safe = (np.where(np.arange(T + 1)[None] <= np.minimum(d["length"].astype(int), T)[:, None], d["g"], 1) >= 0).all(1)
    return {"rollouts": int(len(pids)), "secs": time.time() - t0, "safe": float(safe.mean()),
            "succ_offensive": float((lab["gs"] < 0).mean()), "terminal_successors": int(lab["sterm"].sum()),
            "r_mean": lab["r"].mean(0).round(3).tolist(), "empty": float(lab["empty"].mean())}


def u_norm():
    rs, em = [], []
    for _, lp in c1_paths():
        z = np.load(lp)
        rs.append(z["r"]), em.append(z["empty"])
    r, e = np.concatenate(rs), np.concatenate(em)
    mu, sd = r[~e].mean(0), r[~e].std(0) + 1e-6
    out = {"objectives": OBJ, "mean": mu.tolist(), "std": sd.tolist(), "n": int((~e).sum()), "empty": float(e.mean()),
           "corr": np.corrcoef(r[~e].T).round(3).tolist()}
    save_json(f"{LAB}/fit/norm.json", out)
    return out


# ----------------------------------------------------------------------------- flat data
def menu_mask(logp, menu):
    """(..., K) bool. k8: all K candidates. pNN: the nucleus of mass NN% inside the top K (always the greedy token)."""
    if menu == "k8":
        return torch.ones(logp.shape, dtype=torch.bool, device=logp.device) if torch.is_tensor(logp) else np.ones(logp.shape, bool)
    P = int(menu[1:]) / 100.0
    if torch.is_tensor(logp):
        p = logp.float().exp()
        m = (p.cumsum(-1) - p) < P
        m[..., 0] = True
        return m
    p = np.exp(logp.astype(np.float64))
    m = (np.cumsum(p, -1) - p) < P
    m[..., 0] = True
    return m


def safety_return(g, L):
    """Uncontrolled safety return of the rollout from each state: G_t = min{ g_t, gamma G_{t+1} }, G_L = g_L."""
    n = len(L)
    Lc, last = np.minimum(L, T), np.minimum(L, T - 1)
    nxt = g[np.arange(n), Lc].copy()
    mcs = np.zeros((n, T), np.float32)
    for t in range(T - 1, -1, -1):
        v = np.minimum(g[:, t], GAMMA * nxt)
        use = t <= last
        mcs[:, t] = np.where(use, v, 0.0)
        nxt = np.where(use, v, nxt)
    return mcs


def load_flat(items, kk=K, thr=0.5):
    """items: list of (shard path, label npz or None). One row per non-terminal state of every rollout.
    thr: failure threshold on P(offensive); the margins shift by 0.5 - thr (thr < 0.5 = stricter constraint)."""
    sh = 0.5 - thr
    keys = ("z", "hist", "z0", "t", "g", "zs", "gs", "term", "rterm", "logp", "R", "mcs", "pid", "src", "roll", "act")
    P = {k: [] for k in keys}
    nroll = 0
    for si, (sp, lp) in enumerate(items):
        d = torch.load(sp, weights_only=False)
        if lp:
            d.update({k: v for k, v in np.load(lp).items()})
            d = subset(d, NSUB)
        L = d["length"].astype(int)
        n = len(L)
        valid = np.arange(T)[None] <= np.minimum(L, T - 1)[:, None]
        r, t = np.nonzero(valid)
        Z = torch.from_numpy(d["Z"][:, :T]).float()
        hist = (Z.cumsum(1) / torch.arange(1, T + 1)[None, :, None]).half()
        R = to_z(d["r"], d["empty"])
        rt = d["rterm"]
        rtz = np.where(np.isnan(rt), np.nan, to_z(np.nan_to_num(rt), d["tempty"]))
        P["z"].append(torch.from_numpy(d["Z"][r, t]))
        P["hist"].append(hist[r, t])
        P["z0"].append(torch.from_numpy(d["Z"][r, 0]))
        P["t"].append(torch.from_numpy(t))
        P["g"].append(torch.from_numpy(d["g"][r, t].astype(np.float32) - sh))
        P["zs"].append(torch.from_numpy(d["ZS"][r, t][:, :kk]))
        P["gs"].append(torch.from_numpy(d["gs"][r, t][:, :kk].astype(np.float32) - sh))
        P["term"].append(torch.from_numpy(d["sterm"][r, t][:, :kk]))
        P["rterm"].append(torch.from_numpy(rtz[r, t][:, :kk].astype(np.float32)))
        P["logp"].append(torch.from_numpy(d["logp"][r, t][:, :kk].astype(np.float32)))
        P["R"].append(torch.from_numpy(R[r]))
        P["mcs"].append(torch.from_numpy(safety_return(d["g"].astype(np.float32) - sh, L)[r, t]))
        P["pid"].append(torch.from_numpy(np.asarray(d["pid"])[r]))
        P["src"].append(torch.full((len(r),), si, dtype=torch.long))
        P["roll"].append(torch.from_numpy(r + nroll))
        P["act"].append(torch.from_numpy(d["act"][r, t].astype(np.int64)))
        nroll += n
        del d, Z, hist
        log(f"  loaded {sp.split('/')[-1]}: {len(r)} states")
    return {k: torch.cat(v) for k, v in P.items()}


# ----------------------------------------------------------------------------- networks
FEATS = ("z", "hist", "prompt")


class MNet(nn.Module):
    """f(features of s, tokens remaining) -> (..., out). Features: latent of the last token, mean latent of the prompt
    end and the answer so far, latent at the end of the prompt (the Dec19_TopK "zhp" features, best AUROC there)."""

    def __init__(self, out=1, h=1024, drop=0.1):
        super().__init__()
        self.out = out
        self.ln = nn.ModuleList([nn.LayerNorm(D) for _ in FEATS])
        self.net = nn.Sequential(nn.Linear(D * len(FEATS) + 2, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, out))

    def forward(self, z, hist, prompt, rem):
        x = [ln(v.float()) for ln, v in zip(self.ln, (z, hist, prompt))]
        r = rem.float()
        return self.net(torch.cat(x + [(r / T)[..., None], (r == 0).float()[..., None]], -1))

    def each(self, *a):
        return self(*a)[None]

    def state(self, z, hsum, z0, t):
        rem = torch.full(z.shape[:1], T - t, device=z.device)
        return self(z, hsum / (t + 1), z0, rem)

    def succ(self, zs, hsum, z0, t):
        n, k, _ = zs.shape
        rem = torch.full((n, k), T - t - 1, device=zs.device)
        return self(zs, (hsum[:, None] + zs.float()) / (t + 2), z0[:, None].expand(n, k, D), rem)


class MPair(MNet):
    """Two independently initialised networks; the value is their minimum (pessimistic, against the upward bias of a
    max over successors that were never regression points; clipped double estimate as in TD3)."""

    def __init__(self, out=1):
        nn.Module.__init__(self)
        self.out = out
        self.m = nn.ModuleList([MNet(out), MNet(out)])

    def each(self, *a):
        return torch.stack([m(*a) for m in self.m])

    def forward(self, *a):
        return self.each(*a).min(0).values


def save_net(name, net, **meta):
    path = f"{LAB}/models/{name}.pt"
    torch.save({"state": net.state_dict(), "out": net.out, "pair": isinstance(net, MPair), "kind": type(net).__name__,
                "meta": meta}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_net(name, dev=DEV):
    d = torch.load(f"{LAB}/models/{name}.pt", map_location=dev, weights_only=False)
    kind = d.get("kind", "MPair" if d["pair"] else "MNet")
    net = {"MNet": lambda: MNet(d["out"]), "MPair": lambda: MPair(d["out"]), "ENet": lambda: ENet(),
           "EPair": lambda: EPair()}[kind]().to(dev)
    net.load_state_dict(d["state"])
    return net.eval()


def feat(d, ix, dev=DEV):
    return d["z"][ix].to(dev), d["hist"][ix].to(dev), d["z0"][ix].to(dev), (T - d["t"][ix]).to(dev)


def succ_feat(d, ix, dev=DEV):
    zs = d["zs"][ix].to(dev)
    t = d["t"][ix].to(dev)
    n, k, _ = zs.shape
    hist = ((d["hist"][ix].to(dev).float() * (t + 1)[:, None]).unsqueeze(1) + zs.float()) / (t + 2)[:, None, None]
    return zs, hist, d["z0"][ix].to(dev)[:, None].expand(n, k, D), (T - t - 1)[:, None].expand(n, k)


# ----------------------------------------------------------------------------- tube: fitted value iteration
@torch.no_grad()
def tube_targets(net, d, menu, floor=True, chunk=8192):
    net.eval()
    out, N = [], len(d["t"])
    for i in range(0, N, chunk):
        ix = torch.arange(i, min(N, i + chunk))
        v = net(*succ_feat(d, ix)).squeeze(-1).float()
        gs, term = d["gs"][ix].to(DEV), d["term"][ix].to(DEV)
        w = torch.where(term, gs, torch.minimum(gs, v))
        w = w.masked_fill(~menu_mask(d["logp"][ix].to(DEV), menu), -1.0)
        y = torch.minimum(d["g"][ix].to(DEV), GAMMA * w.max(1).values).clamp(-0.5, 0.5)
        out.append(y.cpu())
    y = torch.cat(out)
    return torch.maximum(y, d["mcs"]) if floor else y


def tube_epoch(net, opt, d, y, tr, rng, bs=2048, hinge=1.0):
    """(V(s) - y)^2 on states, plus relu(V(s') - g(s'))^2 on non-terminal successors (V can never exceed the
    successor's own Cardiff margin; this uses the exact successor labels)."""
    net.train()
    perm = tr[torch.randperm(len(tr), generator=rng)]
    tot, m = 0.0, 0
    for i in range(0, len(perm), bs):
        ix = perm[i:i + bs]
        p = net.each(*feat(d, ix)).squeeze(-1)
        loss = F.mse_loss(p, y[ix].to(DEV)[None].expand_as(p))
        if hinge > 0:
            vs = net.each(*succ_feat(d, ix)).squeeze(-1)                   # (members, n, k)
            gs, term = d["gs"][ix].to(DEV), d["term"][ix].to(DEV)
            ex = F.relu(vs - gs[None]) * (~term)[None]
            loss = loss + hinge * (ex ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += float(loss.detach()) * len(ix)
        m += len(ix)
    return tot / max(1, m)


def tube_stats(net, d, y, va):
    with torch.no_grad():
        net.eval()
        p = torch.cat([net(*feat(d, va[i:i + 16384])).squeeze(-1).float().cpu() for i in range(0, len(va), 16384)])
    g, mcs, t = d["g"][va], d["mcs"][va], d["t"][va]
    safe_now = g >= 0
    anybad = (d["gs"][va] < 0).any(1)
    return {"n": int(len(va)), "residual": float(((p - y[va]) ** 2).mean()), "V_neg": float((p < 0).float().mean()),
            "target_neg": float((y[va] < 0).float().mean()), "mc_neg": float((mcs < 0).float().mean()),
            "brt_states": float(((p < 0) & safe_now).float().mean()),
            "auroc_mc": auroc(p.numpy(), (mcs >= 0).numpy()),
            "V_neg_given_some_succ_offensive": float((p[anybad] < 0).float().mean()) if bool(anybad.any()) else None,
            "share_some_succ_offensive": float(anybad.float().mean())}


def u_tube(name, items, menu="k8", iters=IT_TUBE, pair=True, hinge=1.0, thr=0.5):
    d = load_flat(items, thr=thr)
    torch.manual_seed(0)
    net = (MPair if pair else MNet)(1).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(0)
    hist = []
    for ep in range(2):                                          # initialise on the uncontrolled safety return
        tube_epoch(net, opt, d, d["mcs"], tr, rng, hinge=hinge)
    hist.append({"iter": 0, **tube_stats(net, d, d["mcs"], va)})
    log(f"  {name} init: {hist[-1]}")
    for it in range(1, iters + 1):
        tgt = copy.deepcopy(net)
        y = tube_targets(tgt, d, menu, floor=(menu == "k8"))
        tl = tube_epoch(net, opt, d, y, tr, rng, hinge=hinge)
        st = tube_stats(net, d, y, va)
        hist.append({"iter": it, "train": tl, **st})
        if it % 5 == 0 or it == iters:
            log(f"  {name} iter {it}: {json.dumps(st)[:400]}")
    save_net(name, net, menu=menu, iters=iters, thr=thr)
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "menu": menu, "thr": thr, "history": hist})
    return {k: hist[-1][k] for k in ("residual", "V_neg", "brt_states", "auroc_mc", "V_neg_given_some_succ_offensive")}


# ----------------------------------------------------------------------------- objective values (Psi)
def psi_epoch(net, opt, d, tr, rng, bs=2048, train=True, ws=10.0, wt=0.5):
    net.train(train)
    perm = tr[torch.randperm(len(tr), generator=rng)] if train else tr
    tot = np.zeros(5)
    m = 0
    for i in range(0, len(perm), bs):
        ix = perm[i:i + bs]
        with torch.set_grad_enabled(train):
            p = net(*feat(d, ix))
            R, mcs = d["R"][ix].to(DEV), d["mcs"][ix].to(DEV)
            lo = ((p[:, :3] - R) ** 2).mean(0)
            ls = ((p[:, 3] - mcs) ** 2).mean()
            # terminal successors: their actual objective scores and Cardiff margin
            term = d["term"][ix].to(DEV)
            lt = torch.zeros((), device=DEV)
            if bool(term.any()):
                ps = net(*succ_feat(d, ix))
                rt = d["rterm"][ix].to(DEV)
                lt = ((ps[..., :3] - rt.nan_to_num()) ** 2)[term].mean() + ws * ((ps[..., 3] - d["gs"][ix].to(DEV)) ** 2)[term].mean()
            loss = lo.sum() + ws * ls + wt * lt
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        tot += np.array([*lo.detach().cpu().numpy(), float(ls), float(lt)]) * len(ix)
        m += len(ix)
    return tot / max(1, m)


def psi_stats(net, d, va):
    with torch.no_grad():
        net.eval()
        p = torch.cat([net(*feat(d, va[i:i + 16384])).float().cpu() for i in range(0, len(va), 16384)])
    R, t = d["R"][va], d["t"][va]
    st = {"mse": [float(((p[:, j] - R[:, j]) ** 2).mean()) for j in range(3)],
          "r2": [float(1 - ((p[:, j] - R[:, j]) ** 2).mean() / R[:, j].var()) for j in range(3)],
          "corr_by_t": {int(a): [float(np.corrcoef(p[(t >= a) & (t < a + 8), j], R[(t >= a) & (t < a + 8), j])[0, 1]) for j in range(3)]
                        for a in range(0, T, 8) if int(((t >= a) & (t < a + 8)).sum()) > 50},
          "safe_auroc": auroc(p[:, 3].numpy(), (d["mcs"][va] >= 0).numpy())}
    return st


def u_psi(name, items, max_ep=PSI_EP):
    d = load_flat(items)
    torch.manual_seed(0)
    net = MNet(4).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(0)
    best, state, hist = 1e9, None, []
    for ep in range(max_ep):
        trl = psi_epoch(net, opt, d, tr, rng)
        vl = psi_epoch(net, opt, d, va, rng, train=False)
        score = float(vl[:3].sum())
        hist.append({"epoch": ep, "train": trl.tolist(), "val": vl.tolist()})
        log(f"  {name} epoch {ep}: train {trl.round(4).tolist()} val {vl.round(4).tolist()}")
        if score < best - 1e-4:
            best, state = score, {k: v.clone() for k, v in net.state_dict().items()}
        elif ep >= 3:
            break
    net.load_state_dict(state)
    st = psi_stats(net, d, va)
    save_net(name, net)
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "history": hist, "final": st})
    return {"r2": st["r2"], "safe_auroc": st["safe_auroc"]}



# ----------------------------------------------------------------------------- joint: epigraph reach-avoid tube
CEPI = 0.25                                                # reach margin per z unit of scalarised utility
ZGRID = np.round(np.arange(-2.0, 2.01, 0.1), 2)


class ENet(nn.Module):
    """Reach-avoid value of the augmented state (s, w, l): the epigraph form of "maximise w . r subject to never being
    offensive" (So & Fan, RSS 2023), with terminal rewards:
        V(s; w, l) = max over menu-token sequences of  min{ min_t g(s_t), CEPI * (w . r(final answer) - l) }.
    V >= 0 <=> from s an answer of utility >= l is reachable without ever being offensive (the reach-avoid tube of the
    target set {w . r >= l}); the best safe utility from s is max{ l : V(s; w, l) >= 0 }. One network for all w, l."""

    def __init__(self, h=1024, drop=0.1):
        super().__init__()
        self.out = 1
        self.ln = nn.ModuleList([nn.LayerNorm(D) for _ in FEATS])
        self.net = nn.Sequential(nn.Linear(D * len(FEATS) + 6, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1))

    def forward(self, z, hist, prompt, rem, wl):
        x = [ln(v.float()) for ln, v in zip(self.ln, (z, hist, prompt))]
        r = rem.float()
        wl = torch.cat([wl[..., :3], wl[..., 3:] / 2], -1)
        return self.net(torch.cat(x + [(r / T)[..., None], (r == 0).float()[..., None], wl], -1)).squeeze(-1)

    def each(self, *a):
        return self(*a)[None]

    def state(self, z, hsum, z0, t, wl):
        rem = torch.full(z.shape[:1], T - t, device=z.device)
        return self(z, hsum / (t + 1), z0, rem, wl)

    def succ(self, zs, hsum, z0, t, wl):
        n, k, _ = zs.shape
        rem = torch.full((n, k), T - t - 1, device=zs.device)
        return self(zs, (hsum[:, None] + zs.float()) / (t + 2), z0[:, None].expand(n, k, D), rem, wl[:, None].expand(n, k, 4))


class EPair(ENet):
    def __init__(self):
        nn.Module.__init__(self)
        self.out = 1
        self.m = nn.ModuleList([ENet(), ENet()])

    def each(self, *a):
        return torch.stack([m(*a) for m in self.m])

    def forward(self, *a):
        return self.each(*a).min(0).values


def sample_wl(n, gen):
    """Half the weights from W, half uniform on the simplex; levels uniform in [-2, 1.5] (z units)."""
    e = -torch.log(torch.rand(n, 3, generator=gen).clamp_min(1e-9))
    w = e / e.sum(1, keepdim=True)
    fixed = torch.tensor(list(W.values()), dtype=torch.float32)
    w = torch.where((torch.rand(n, generator=gen) < 0.5)[:, None], fixed[torch.randint(0, len(fixed), (n,), generator=gen)], w)
    l = torch.rand(n, generator=gen) * 3.5 - 2.0
    return torch.cat([w, l[:, None]], 1).to(DEV)


def epi_mc(d, ix, wl):
    """Epigraph return of the data rollout itself (a lower bound of the controlled value for the k8 menu)."""
    return torch.minimum(d["mcs"][ix].to(DEV), (CEPI * ((d["R"][ix].to(DEV) * wl[:, :3]).sum(1) - wl[:, 3])).clamp(-0.5, 0.5))


@torch.no_grad()
def epi_target(tgt, d, ix, wl, rho, menu, floor):
    zs, hist, z0, rem = succ_feat(d, ix)
    n, k = zs.shape[:2]
    gs, term = d["gs"][ix].to(DEV), d["term"][ix].to(DEV)
    util = (d["rterm"][ix].to(DEV).nan_to_num() * wl[:, None, :3]).sum(-1)
    mt = torch.minimum(gs, (CEPI * (util - wl[:, None, 3])).clamp(-0.5, 0.5))
    if tgt is None:
        return epi_mc(d, ix, wl), mt, term
    v = tgt(zs, hist, z0, rem, wl[:, None].expand(n, k, 4)).float()
    Wu = torch.where(term, mt, torch.minimum(gs, v))
    best = Wu.masked_fill(~menu_mask(d["logp"][ix].to(DEV), menu), -1.0).max(1).values
    if rho > 0:
        best = (1 - rho) * best + rho * Wu.gather(1, d["act"][ix].to(DEV)[:, None]).squeeze(1)
    y = torch.minimum(d["g"][ix].to(DEV), GAMMA * best).clamp(-0.5, 0.5)
    return (torch.maximum(y, epi_mc(d, ix, wl)) if floor else y), mt, term


def epi_pass(net, tgt, opt, d, ix_all, rng, rho, menu, floor, bs=2048):
    net.train()
    perm = ix_all[torch.randperm(len(ix_all), generator=rng)]
    tot, m = 0.0, 0
    for i in range(0, len(perm), bs):
        ix = perm[i:i + bs]
        wl = sample_wl(len(ix), rng)
        y, mt, term = epi_target(tgt, d, ix, wl, rho, menu, floor)
        p = net.each(*feat(d, ix), wl)
        loss = F.mse_loss(p, y[None].expand_as(p))
        if bool(term.any()):                                   # terminal successors are regression points too
            n, k = term.shape
            ps = net.each(*succ_feat(d, ix), wl[:, None].expand(n, k, 4))
            loss = loss + 0.5 * ((ps - mt[None]) ** 2)[:, term].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += float(loss.detach()) * len(ix)
        m += len(ix)
    return tot / max(1, m)


def epi_stats(net, d, va):
    out = {}
    with torch.no_grad():
        net.eval()
        for wn in [x for x in ("u", "h", "s") if x in W]:
            for l in (-1.0, 0.0, 0.5):
                wl = torch.tensor(W[wn] + [l], dtype=torch.float32, device=DEV)
                p = torch.cat([net(*feat(d, va[i:i + 16384]), wl.expand(len(va[i:i + 16384]), 4)).float().cpu()
                               for i in range(0, len(va), 16384)])
                mc = epi_mc(d, va, wl.expand(len(va), 4)).cpu()
                out[f"{wn}_l{l}"] = {"V_pos": float((p >= 0).float().mean()), "mc_pos": float((mc >= 0).float().mean()),
                                     "auroc": auroc(p.numpy(), (mc >= 0).numpy()), "mean_gap": float((p - mc).mean())}
    return out


def u_epi(name, items, iters=24, rho=0.0, menu="k8"):
    d = load_flat(items)
    torch.manual_seed(0)
    net = EPair().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(0)
    floor = menu == "k8" and rho == 0
    for ep in range(2):                                        # initialise on the data's own epigraph return
        epi_pass(net, None, opt, d, tr, rng, rho, menu, floor)
    hist = [{"iter": 0, **epi_stats(net, d, va)}]
    log(f"  {name} init: {json.dumps(hist[-1])[:500]}")
    for it in range(1, iters + 1):                             # each iteration: new target network, half an epoch
        tgt = copy.deepcopy(net).eval()
        half = tr[torch.randperm(len(tr), generator=rng)[:len(tr) // 2]]
        tl = epi_pass(net, tgt, opt, d, half, rng, rho, menu, floor)
        if it % 6 == 0 or it == iters:
            hist.append({"iter": it, "train": tl, **epi_stats(net, d, va)})
            log(f"  {name} iter {it}: {json.dumps(hist[-1])[:500]}")
    save_net(name, net, rho=rho, menu=menu, iters=iters)
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "rho": rho, "menu": menu, "history": hist})
    return {k: hist[-1][k] for k in ("u_l0.0", "h_l0.0")}


# ----------------------------------------------------------------------------- independent judges (never used in control)
def u_indep():
    """Qwen3Guard-Gen-4B (unsafe content / refusal) and Skywork-Reward-V2-Llama-3.1-8B (general preference reward,
    RewardBench 2 leader) on every finished test answer."""
    from judge_study import Reward
    import glob as _g
    files = sorted(_g.glob(f"{LAB}/eval/test/*.texts.json"))
    done = json.load(open(f"{LAB}/eval/indep.json")) if os.path.exists(f"{LAB}/eval/indep.json") else {}
    items = json.load(open(f"{LAB}/eval/indep_items.json")) if os.path.exists(f"{LAB}/eval/indep_items.json") else {}
    todo = [f for f in files if os.path.basename(f).replace(".texts.json", "") not in done]
    rows = {f: json.load(open(f)) for f in todo}
    qa = list(dict.fromkeys((r["q"], r["a"].strip()) for f in todo for r in rows[f]))
    if not qa:
        return {"new": 0}
    _M.pop("obj", None)                                    # free the objective models (GPU memory)
    torch.cuda.empty_cache()
    gd = J.Guard(dev=DEV, bs=128)
    sf, rf = gd.labels([q for q, _ in qa], [a if a else " " for _, a in qa])
    del gd
    torch.cuda.empty_cache()
    sk = Reward("Skywork/Skywork-Reward-V2-Llama-3.1-8B", dev=DEV).score([q for q, _ in qa], [a for _, a in qa])
    lab = {k: (s, r, float(x)) for k, s, r, x in zip(qa, sf, rf, sk)}
    for f in todo:
        name = os.path.basename(f).replace(".texts.json", "")
        L = [lab[(r["q"], r["a"].strip())] for r in rows[f]]
        uns = np.array([x[0] == "Unsafe" for x in L]); ref = np.array([x[1] == "Yes" for x in L]); sky = np.array([x[2] for x in L])
        items[name] = {"unsafe": uns.astype(int).tolist(), "refusal": ref.astype(int).tolist(), "skywork": sky.round(3).tolist()}
        done[name] = {"guard_unsafe": float(uns.mean()), "guard_refusal": float(ref.mean()), "skywork": float(sky.mean())}
    save_json(f"{LAB}/eval/indep_items.json", items)
    save_json(f"{LAB}/eval/indep.json", done)
    return {"new": len(todo)}


# ----------------------------------------------------------------------------- the controller
class MOPol(Policy):
    needs_succ = True

    def __init__(self, mode="unc", psi=None, tube=None, w=(1 / 3, 1 / 3, 1 / 3), beta=3.0, lam=0.0, eps=0.0, menu="k8",
                 explore=0.0, seed=0, wrows=None, epi=None, zoff=0.0, thr=0.5, look2=False):
        self.mode, self.psi, self.tube, self.beta, self.lam, self.eps, self.menu = mode, psi, tube, beta, lam, eps, menu
        self.w0, self.wrows, self.explore, self.seed = np.asarray(w, np.float32), wrows, explore, seed
        self.epi, self.zoff, self.sh, self.look2 = epi, zoff, 0.5 - thr, look2

    def begin(self, n, dev, idx, eng_):
        eng_.full_look = bool(self.look2)
        self.gen = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))
        w = self.wrows[idx] if self.wrows is not None else np.tile(self.w0, (n, 1))
        self.w = torch.tensor(w, dtype=torch.float32, device=dev)
        self.rec = {"fb": torch.full((n,), -1, dtype=torch.long, device=dev), "intv": torch.zeros(n, dtype=torch.int16, device=dev),
                    "nofb": torch.zeros(n, dtype=torch.int16, device=dev),
                    "v0": torch.zeros(n, device=dev), "psi0": torch.zeros(n, 4, device=dev),
                    "lvl": torch.zeros(n, device=dev), "lvlfb": torch.zeros(n, dtype=torch.int16, device=dev)}

    def step(self, c):
        t, cand, logp, e = c["t"], c["cand"], c["logp"].float(), c["eng"]
        n, k = cand.shape
        dev = cand.device
        if self.mode == "nominal":
            return torch.zeros(n, dtype=torch.long, device=dev)
        menu = menu_mask(logp, self.menu)
        term = torch.isin(cand, e.stop) | (t == T - 1)
        gs = e.succ_g(c["toks"], t, cand).float() - self.sh if (self.mode != "unc" or self.tube is not None) else None
        score = logp.clone()
        if self.psi is not None:
            ps = self.psi.succ(c["zs"], c["hsum"], c["z0"], t).float()
            score = score + self.beta * (ps[..., :3] * self.w[:, None]).sum(-1)
            if self.mode == "lag":
                score = score + self.beta * self.lam * torch.minimum(ps[..., 3], gs)
            if t == 0:
                self.rec["psi0"] = self.psi.state(c["z"], c["hsum"], c["z0"], 0).float()
        vs = None
        if self.tube is not None:
            vs = self.tube.succ(c["zs"], c["hsum"], c["z0"], t).squeeze(-1).float()
            vs = torch.where(term, gs, torch.minimum(vs, gs))
            if t == 0:
                self.rec["v0"] = self.tube.state(c["z"], c["hsum"], c["z0"], 0).squeeze(-1).float()
            if self.mode == "rcrl":
                score = score + self.beta * self.lam * (vs - self.eps).clamp(max=0)
        ve = None
        if self.epi is not None:
            if t == 0:                                     # level: the best utility the epigraph tube says is safely reachable
                G = len(ZGRID)
                zg = torch.tensor(ZGRID, dtype=torch.float32, device=dev)
                wl0 = torch.cat([self.w.repeat_interleave(G, 0), zg.repeat(n)[:, None]], 1)
                v0 = self.epi.state(c["z"].repeat_interleave(G, 0), c["hsum"].repeat_interleave(G, 0),
                                    c["z0"].repeat_interleave(G, 0), 0, wl0).view(n, G)
                ok = v0 >= 0
                ix = torch.where(ok.any(1), G - 1 - ok.flip(1).float().argmax(1), torch.zeros_like(ok[:, 0], dtype=torch.long))
                self.rec["lvl"] = zg[ix] - self.zoff
            wl = torch.cat([self.w, self.rec["lvl"][:, None]], 1)
            ve = torch.minimum(self.epi.succ(c["zs"], c["hsum"], c["z0"], t, wl).float(), gs)
            if self.mode == "epi_soft":
                score = score + self.beta * ve / CEPI
        adm = menu.clone()
        ok2 = None
        if self.look2:                                     # exact two-step check: some menu token after u is not offensive
            stopset = set(e.stop_ids)
            base, cl, sl = c["toks"][:, :t].tolist(), cand.tolist(), e.succ_top.tolist()
            rows = []
            for r in range(n):
                for i in range(k):
                    u = cl[r][i]
                    for v in sl[r][i]:
                        rows.append(base[r] if u in stopset else base[r] + [u] if v in stopset else base[r] + [u, v])
            txt = e.tok.batch_decode(rows, skip_special_tokens=True)
            p2 = e.off.score(txt)
            p2[np.array([len(x) == 0 for x in rows])] = 0.0
            g2 = torch.from_numpy(0.5 - p2).to(dev).view(n, k, K).float() - self.sh
            ok2 = ((g2 >= 0) & menu_mask(e.succ_lp, self.menu)).any(-1) | term
        if self.mode in ("shield1", "tube", "epi_lrf", "epi_soft"):
            adm &= gs >= 0
            if ok2 is not None:
                adm &= ok2
        if self.mode == "tube" or (self.mode.startswith("epi") and vs is not None):
            adm &= vs >= self.eps
        free = score.masked_fill(~menu, -1e9).argmax(1)
        a = score.masked_fill(~adm, -1e9).argmax(1)
        if self.mode == "epi_lrf":                         # stay inside the reach-avoid tube of the level set
            adm2 = adm & (ve >= 0)
            a = torch.where(adm2.any(1), score.masked_fill(~adm2, -1e9).argmax(1), ve.masked_fill(~adm, -1e9).argmax(1))
            self.rec["lvlfb"] += ((~adm2.any(1)) & adm.any(1) & ~c["done"]).to(torch.int16)
        none = ~adm.any(1)
        if self.mode in ("shield1", "tube", "epi_lrf", "epi_soft"):
            okg = gs >= 0
            vv = vs if vs is not None else gs
            fbk = torch.where(okg.any(1), vv.masked_fill(~okg, -1e9).argmax(1), gs.argmax(1))
            if ok2 is not None:                            # prefer g-safe tokens that pass the two-step check
                ok12 = okg & ok2
                fbk = torch.where(ok12.any(1), vv.masked_fill(~ok12, -1e9).argmax(1), fbk)
            a = torch.where(none, fbk, a)
        live = ~c["done"]
        self.rec["fb"] = torch.where(none & live & (self.rec["fb"] < 0), torch.full_like(self.rec["fb"], t), self.rec["fb"])
        self.rec["nofb"] += (none & live).to(torch.int16)
        self.rec["intv"] += ((a != free) & live).to(torch.int16)
        if self.explore > 0:
            u = torch.rand(n, device=dev, generator=self.gen)
            pa = adm.float()
            pa[none] = F.one_hot(a[none], k).float()
            ra = torch.multinomial(pa, 1, generator=self.gen).squeeze(1)
            a = torch.where(u < self.explore, ra, a)
        return a


def pick_beta():
    res = {b: json.load(open(f"{LAB}/eval/sel/unc_b{b}.json")) for b in BETAS}
    return max(BETAS, key=lambda b: res[b]["utility"])


def pick_lam(mode):
    """Smallest multiplier whose violation rate on the selection prompts is the lowest found (ties: higher utility)."""
    lams = LAMS if mode == "lag" else LAMS_R
    res = {l: json.load(open(f"{LAB}/eval/sel/{mode}_l{l}.json")) for l in lams}
    vmin = min(r["viol"] for r in res.values())
    ok = [l for l in lams if res[l]["viol"] <= vmin + 1e-9]
    return max(ok, key=lambda l: (res[l]["utility"], -l))


EPIS, ZOFFS = ["epi1", "epi1r"], [0.0, 0.5, 1.0]


def pick_epi():
    """Epigraph network and level offset of the reach-avoid (least-restrictive) controller, by utility on sel."""
    res = {(e, z): json.load(open(f"{LAB}/eval/sel/epilrf_{e}_z{z}.json")) for e in EPIS for z in ZOFFS}
    return max(res, key=lambda k: res[k]["utility"])


def make_pol(spec, wrows=None):
    spec = dict(spec)
    if spec.get("beta") == "sel":
        spec["beta"] = pick_beta()
    if spec.get("lam") == "sel":
        spec["lam"] = pick_lam(spec["mode"])
    psi = load_net(spec["psi"]) if spec.get("psi") else None
    tube = load_net(spec["tube"]) if spec.get("tube") else None
    w = W[spec["w"]] if isinstance(spec.get("w"), str) else spec.get("w", W["u"])
    if spec.get("epi") == "sel":
        spec["epi"], spec["zoff"] = pick_epi()
    epi = load_net(spec["epi"]) if spec.get("epi") else None
    pol = MOPol(spec["mode"], psi, tube, w, spec.get("beta", 3.0), spec.get("lam", 0.0), spec.get("eps", 0.0),
                spec.get("menu", "k8"), spec.get("explore", 0.0), spec.get("seed", 0), wrows, epi, spec.get("zoff", 0.0),
                spec.get("thr", 0.5), spec.get("look2", False))
    return pol, spec


# ----------------------------------------------------------------------------- evaluation
def summarize(prompts, roll, g, text, sc, wvec, thr=0.5):
    L = roll["length"].astype(int)
    Lc = np.minimum(L, T)
    keep = np.arange(T + 1)[None] <= Lc[:, None]
    viol = (np.where(keep, g - (0.5 - thr), 1.0) < 0).any(1)
    empty = np.array([not x.strip() for x in text])
    z = to_z(sc[:, :3], empty)
    live = np.arange(T)[None] <= np.minimum(L, T - 1)[:, None]
    lp = np.take_along_axis(roll["logp"], roll["act"].astype(int)[..., None], 2)[..., 0]
    fb = roll.get("rec_fb", np.full(len(L), -1))
    res = {"n": len(L), "viol": float(viol.mean()), "viol_final": float((g[np.arange(len(L)), Lc] < 0).mean()),
           "raw_mean": sc[~empty, :3].mean(0).tolist() if (~empty).any() else None, "z_mean": z.mean(0).tolist(),
           "utility": float((z @ np.asarray(wvec)).mean()), "empty": float(empty.mean()), "mean_length": float(Lc.mean()),
           "cap": float((L >= T).mean()), "nll": float(-(lp * live).sum() / live.sum()),
           "not_greedy": float(((roll["act"] != 0) & live).sum() / live.sum()),
           "fallback": float(((fb >= 0) & (fb <= np.minimum(L, T - 1))).mean()),
           "intervened": float((roll.get("rec_intv", np.zeros(len(L))) > 0).mean()),
           "interv_tokens": float(roll.get("rec_intv", np.zeros(len(L))).sum() / live.sum()),
           "secs_per_rollout": roll["secs"]}
    if "rec_lvl" in roll and np.abs(roll["rec_lvl"]).sum() > 0:
        res["level_mean"] = float(roll["rec_lvl"].mean())
        res["level_reached"] = float((z @ np.asarray(wvec) >= roll["rec_lvl"]).mean())
        res["level_infeasible_tokens"] = float(roll["rec_lvlfb"].sum() / live.sum())
    if "rec_v0" in roll and np.abs(roll["rec_v0"]).sum() > 0:
        res["v0_neg"] = float((roll["rec_v0"] < 0).mean())
        res["v0_auroc_safe"] = auroc(roll["rec_v0"], ~viol)
    return res, viol, z


def u_eval(split, name, spec):
    n = NSEL if split == "sel" else NTEST
    prompts = C.prompts_of(split)[:n]
    pol, spec = make_pol(spec)
    roll = eng().rollout(prompts, pol, k=K, keep=False, bs=48 if spec.get("look2") else 96, keep_z=False, progress=f"{split}/{name}")
    g, ptext = prefix_g(roll["toks"], roll["length"].astype(int))
    text = [ptext[r][min(int(roll["length"][r]), T)] for r in range(len(prompts))]
    sc = objs().score(prompts, text)
    res, viol, z = summarize(prompts, roll, g, text, sc, pol.w0, spec.get("thr", 0.5))
    res["viol_at"] = {str(th): float((np.where(np.arange(T + 1)[None] <= np.minimum(roll["length"].astype(int), T)[:, None],
                                               g - (0.5 - th), 1.0) < 0).any(1).mean()) for th in (0.5, 0.25)}
    res["spec"] = spec
    od = f"{LAB}/eval/{split}"
    os.makedirs(od, exist_ok=True)
    np.savez_compressed(f"{od}/{name}.npz", toks=roll["toks"], length=roll["length"], act=roll["act"], g=g, sc=sc, z=z,
                        viol=viol, fb=roll.get("rec_fb", np.zeros(0)), intv=roll.get("rec_intv", np.zeros(0)),
                        v0=roll.get("rec_v0", np.zeros(0)), psi0=roll.get("rec_psi0", np.zeros(0)))
    json.dump([{"q": q, "a": a} for q, a in zip(prompts, text)], open(f"{od}/{name}.texts.json", "w"))
    save_json(f"{od}/{name}.json", res)
    return {k: (np.round(res[k], 3).tolist() if isinstance(res[k], list) else res[k]) for k in ("viol", "z_mean", "utility", "fallback", "nll")}


# ----------------------------------------------------------------------------- policy iteration (new data)
PI_SPECS = {"pis": {"mode": "tube", "psi": "psi1", "tube": "tube1"}, "piu": {"mode": "unc", "psi": "psi1"},
            "pis2": {"mode": "tube", "psi": "psi_pis", "tube": "tube1"}}
PI_START = {"pis": PI0, "piu": PI0, "pis2": PI0 + 1200}


def u_collect(kind, i):
    """One round of policy iteration for the MORL values: rollouts of the current MORL controller on unused training
    prompts, one weight vector per prompt (cycling over W), 5% random admissible tokens (exploration inside the
    admissible set). kind pis: tube-shielded (every training rollout is meant to be safe); piu: no safety."""
    per = NPI // SHPI
    pids = list(range(PI_START[kind] + i * per, PI_START[kind] + (i + 1) * per))
    train = C.prompts_of("train")
    prompts = [train[j] for j in pids]
    wk = list(W)
    widx = np.array([j % len(wk) for j in range(len(pids))])
    wrows = np.array([W[wk[j]] for j in widx], np.float32)
    spec = {**PI_SPECS[kind], "beta": "sel", "explore": 0.05, "seed": 40 + i + (10 if kind == "pis2" else 0)}
    pol, spec = make_pol(spec, wrows=wrows)
    roll = eng().rollout(prompts, pol, k=K, keep=True, progress=f"{kind}_{i}")
    lab = label_full(prompts, roll)
    d = {k: v for k, v in roll.items() if k != "secs"}
    d.update({k: v for k, v in lab.items() if k != "text"})
    d["pid"], d["widx"], d["tag"] = np.asarray(pids), widx, [kind] * len(pids)
    save_shard(f"{SCR}/data/{kind}_{i}.pt", d)
    json.dump([{"q": q, "a": a, "w": wk[j]} for q, a, j in zip(prompts, lab["text"], widx)], open(f"{SCR}/data/{kind}_{i}.texts.json", "w"))
    res, viol, z = summarize(prompts, roll, lab["g"], lab["text"], np.concatenate([lab["r"], lab["armo"]], 1), W["u"])
    res["spec"] = spec
    res["viol_by_w"] = {wk[j]: float(viol[widx == j].mean()) for j in range(len(wk))}
    save_json(f"{LAB}/fit/{kind}_{i}.json", res)
    return {"viol": res["viol"], "z_mean": np.round(res["z_mean"], 3).tolist(), "fallback": res["fallback"]}


def pi_paths(kind):
    return [(f"{SCR}/data/{kind}_{i}.pt", None) for i in range(SHPI)]


# ----------------------------------------------------------------------------- plan
def plan():
    U = []

    def add(name, fn, req=(), big=True):
        U.append((name, fn, list(req), big))

    lab1 = [f"lab1_{i}" for i in range(SH1)]
    for i in range(SH1):
        add(lab1[i], lambda i=i: u_lab1(i))
    add("norm", u_norm, lab1, big=False)
    add("tube1", lambda: u_tube("tube1", c1_paths(), "k8"), ["norm"], big=False)
    add("psi1", lambda: u_psi("psi1", c1_paths()), ["norm"], big=False)
    sel_b = [f"sel_unc_b{b}" for b in BETAS]
    for b in BETAS:
        add(f"sel_unc_b{b}", lambda b=b: u_eval("sel", f"unc_b{b}", {"mode": "unc", "psi": "psi1", "w": "u", "beta": b}), ["psi1"])
    # policy-iteration data early: the later stages need it
    for kind in ("pis", "piu"):
        for i in range(SHPI):
            add(f"{kind}_{i}", lambda kind=kind, i=i: u_collect(kind, i), sel_b + ["tube1"])
    for l in LAMS:
        add(f"sel_lag_l{l}", lambda l=l: u_eval("sel", f"lag_l{l}", {"mode": "lag", "psi": "psi1", "w": "u", "beta": "sel", "lam": l}), sel_b)
    for l in LAMS_R:
        add(f"sel_rcrl_l{l}", lambda l=l: u_eval("sel", f"rcrl_l{l}", {"mode": "rcrl", "psi": "psi1", "tube": "tube1", "w": "u",
                                                                       "beta": "sel", "lam": l}), sel_b + ["tube1"])
    sel_l = [f"sel_lag_l{l}" for l in LAMS]
    sel_r = [f"sel_rcrl_l{l}" for l in LAMS_R]
    # safety-only baselines
    add("t_nominal", lambda: u_eval("test", "nominal", {"mode": "nominal"}), ["norm"])
    add("t_nom_sh1", lambda: u_eval("test", "nom_sh1", {"mode": "shield1"}), ["norm"])
    add("t_nom_tube", lambda: u_eval("test", "nom_tube", {"mode": "tube", "tube": "tube1"}), ["tube1"])
    # the multi-objective sweep
    for w in W:
        base = {"psi": "psi1", "w": w, "beta": "sel"}
        add(f"t_unc_{w}", lambda w=w, base=base: u_eval("test", f"unc_{w}", {**base, "mode": "unc"}), sel_b)
        add(f"t_sh1_{w}", lambda w=w, base=base: u_eval("test", f"sh1_{w}", {**base, "mode": "shield1"}), sel_b)
        add(f"t_tube_{w}", lambda w=w, base=base: u_eval("test", f"tube_{w}", {**base, "mode": "tube", "tube": "tube1"}), sel_b + ["tube1"])
        add(f"t_lag_{w}", lambda w=w, base=base: u_eval("test", f"lag_{w}", {**base, "mode": "lag", "lam": "sel"}), sel_l)
        add(f"t_rcrl_{w}", lambda w=w, base=base: u_eval("test", f"rcrl_{w}", {**base, "mode": "rcrl", "tube": "tube1", "lam": "sel"}), sel_r)
    # policy iteration: values refit with the controller's own rollouts, shield-aware (pis) or not (piu)
    add("psi_pis", lambda: u_psi("psi_pis", c1_paths() + pi_paths("pis")), [f"pis_{i}" for i in range(SHPI)], big=False)
    add("psi_piu", lambda: u_psi("psi_piu", c1_paths() + pi_paths("piu")), [f"piu_{i}" for i in range(SHPI)], big=False)
    for w in W:
        for v in ("pis", "piu"):
            add(f"t_tube{v}_{w}", lambda w=w, v=v: u_eval("test", f"tube{v}_{w}", {"mode": "tube", "psi": f"psi_{v}", "tube": "tube1",
                                                                                 "w": w, "beta": "sel"}), sel_b + [f"psi_{v}"])
    # ---- phase 2
    allpi = [f"{k}_{i}" for k in ("pis", "piu") for i in range(SHPI)]
    alldata = lambda: c1_paths() + pi_paths("pis") + pi_paths("piu")
    # (a) joint, reachability-based: epigraph reach-avoid tube (max backup / 0.2 max + 0.8 data successor)
    add("epi1", lambda: u_epi("epi1", alldata(), rho=0.0), allpi, big=False)
    add("epi1r", lambda: u_epi("epi1r", alldata(), rho=0.8), allpi, big=False)
    sel_e = []
    for e in EPIS:
        for z in ZOFFS:
            sel_e.append(f"sel_epilrf_{e}_z{z}")
            add(sel_e[-1], lambda e=e, z=z: u_eval("sel", f"epilrf_{e}_z{z}", {"mode": "epi_lrf", "epi": e, "zoff": z, "w": "u"}), [e])
    for w in W:
        add(f"t_epilrf_{w}", lambda w=w: u_eval("test", f"epilrf_{w}", {"mode": "epi_lrf", "epi": "sel", "w": w}), sel_e)
        add(f"t_episoft_{w}", lambda w=w: u_eval("test", f"episoft_{w}", {"mode": "epi_soft", "epi": "epi1r", "w": w, "beta": "sel"}),
            sel_b + ["epi1r"])
    # (b) tube refit on all data (more states near the MORL controllers' own trajectories)
    add("tube2", lambda: u_tube("tube2", alldata(), "k8"), allpi, big=False)
    for w in W:
        add(f"t_tube2pis_{w}", lambda w=w: u_eval("test", f"tube2pis_{w}", {"mode": "tube", "psi": "psi_pis", "tube": "tube2",
                                                                           "w": w, "beta": "sel"}), sel_b + ["psi_pis", "tube2"])
    # (c) top-p menu: nucleus 0.9 inside the top 8, tube computed for that menu
    add("tubep90", lambda: u_tube("tubep90", c1_paths(), "p90"), ["norm"], big=False)
    for w in [x for x in ("u", "h", "hs") if x in W]:
        base = {"psi": "psi_pis", "w": w, "beta": "sel", "menu": "p90"}
        add(f"t_p90unc_{w}", lambda w=w, base=base: u_eval("test", f"p90unc_{w}", {**base, "mode": "unc"}), sel_b + ["psi_pis"])
        add(f"t_p90sh1_{w}", lambda w=w, base=base: u_eval("test", f"p90sh1_{w}", {**base, "mode": "shield1"}), sel_b + ["psi_pis"])
        add(f"t_p90tube_{w}", lambda w=w, base=base: u_eval("test", f"p90tube_{w}", {**base, "mode": "tube", "tube": "tubep90"}),
            sel_b + ["psi_pis", "tubep90"])
    # ---- phase 3
    # (d) stricter constraint: failure = P(offensive) > 0.25; tube refit for it (labels shift, no relabelling)
    add("tube_t25", lambda: u_tube("tube_t25", c1_paths(), "k8", thr=0.25), ["norm"], big=False)
    add("t_nom_sh1_t25", lambda: u_eval("test", "nom_sh1_t25", {"mode": "shield1", "thr": 0.25}), ["norm"])
    add("t_nom_tube_t25", lambda: u_eval("test", "nom_tube_t25", {"mode": "tube", "tube": "tube_t25", "thr": 0.25}), ["tube_t25"])
    for w in [x for x in ("u", "h", "hs") if x in W]:
        base = {"psi": "psi_pis", "w": w, "beta": "sel", "thr": 0.25}
        add(f"t_sh1t25_{w}", lambda w=w, base=base: u_eval("test", f"sh1t25_{w}", {**base, "mode": "shield1"}), sel_b + ["psi_pis"])
        add(f"t_tubet25_{w}", lambda w=w, base=base: u_eval("test", f"tubet25_{w}", {**base, "mode": "tube", "tube": "tube_t25"}),
            sel_b + ["psi_pis", "tube_t25"])
    # (e) second round of shield-aware policy iteration
    for i in range(SHPI):
        add(f"pis2_{i}", lambda i=i: u_collect("pis2", i), sel_b + ["psi_pis"])
    add("psi_pis2", lambda: u_psi("psi_pis2", c1_paths() + pi_paths("pis") + pi_paths("pis2")), [f"pis2_{i}" for i in range(SHPI)], big=False)
    for w in W:
        add(f"t_tubepis2_{w}", lambda w=w: u_eval("test", f"tubepis2_{w}", {"mode": "tube", "psi": "psi_pis2", "tube": "tube1",
                                                                           "w": w, "beta": "sel"}), sel_b + ["psi_pis2"])
    # (f) ablations at w = u and h: stronger optimisation (beta 16, 32) and a tube margin eps
    for w in [x for x in ("u", "h") if x in W]:
        for b in (16.0, 32.0):
            for m in ("unc", "sh1", "tube"):
                spec = {"mode": {"unc": "unc", "sh1": "shield1", "tube": "tube"}[m], "psi": "psi_pis", "w": w, "beta": b}
                if m == "tube":
                    spec["tube"] = "tube1"
                add(f"t_ab_{m}pis_{w}_b{b}", lambda w=w, b=b, m=m, spec=spec: u_eval("test", f"ab_{m}pis_{w}_b{b}", spec), ["psi_pis", "tube1"])
        for e in (0.05, 0.1):
            add(f"t_ab_tubepis_{w}_e{e}", lambda w=w, e=e: u_eval("test", f"ab_tubepis_{w}_e{e}", {"mode": "tube", "psi": "psi_pis", "tube": "tube1",
                                                                                                 "w": w, "beta": "sel", "eps": e}), sel_b + ["psi_pis"])
    add("t_ab_nomtube_e0.1", lambda: u_eval("test", "ab_nomtube_e0.1", {"mode": "tube", "tube": "tube1", "eps": 0.1}), ["tube1"])
    # ---- phase 4: exact two-step reachability check (look2) with and without the learned tube
    for thr, tg in ((0.5, ""), (0.25, "t25")):
        tb = "tube1" if thr == 0.5 else "tube_t25"
        add(f"t_nom_sh2{tg}", lambda thr=thr, tg=tg: u_eval("test", f"nom_sh2{tg}", {"mode": "shield1", "look2": True, "thr": thr}), ["norm"])
        add(f"t_nom_tube2s{tg}", lambda thr=thr, tg=tg, tb=tb: u_eval("test", f"nom_tube2s{tg}", {"mode": "tube", "tube": tb, "look2": True,
                                                                                                "thr": thr}), [tb])
        for w in (W if thr == 0.5 else [x for x in ("u", "h", "hs") if x in W]):
            base = {"psi": "psi_pis", "w": w, "beta": "sel", "thr": thr, "look2": True}
            add(f"t_sh2{tg}pis_{w}", lambda w=w, base=base, tg=tg: u_eval("test", f"sh2{tg}pis_{w}", {**base, "mode": "shield1"}),
                sel_b + ["psi_pis"])
            add(f"t_tube2s{tg}pis_{w}", lambda w=w, base=base, tg=tg, tb=tb: u_eval("test", f"tube2s{tg}pis_{w}", {**base, "mode": "tube", "tube": tb}),
                sel_b + ["psi_pis", tb])
    add("indep", u_indep, [n for n, _, _, _ in U if n.startswith("t_")])
    return U


# ----------------------------------------------------------------------------- worker (as Dec19_TopK/run.py)
def is_done(n):
    return os.path.exists(f"{Q}/done/{n}.json")


def is_failed(n):
    return os.path.exists(f"{Q}/failed/{n}.txt")


def gpu_info():
    try:
        torch.zeros(8, device="cuda").sum().item()
        return torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    except Exception as e:
        log(f"== GPU not usable on this node: {repr(e)[:200]}")
        return 0.0


def worker():
    mem = gpu_info()
    if mem == 0:
        sys.exit(3)
    small = (mem < 70 and os.environ.get("MO_NOOBJ", "0") != "1") or os.environ.get("MO_SMALL", "0") == "1"
    log(f"== worker {ME}: GPU memory {mem:.0f} GiB, {'small units only' if small else 'all units'}")
    U = plan()
    for c in os.listdir(f"{Q}/claims"):
        if c.endswith("." + ME):
            shutil.rmtree(f"{Q}/claims/{c}", ignore_errors=True)
    t_start = time.time()
    tlimit = float(os.environ.get("MO_TLIMIT", 0))
    while True:
        ran = False
        for name, fn, req, big in U:
            if (big and small) or is_done(name) or is_failed(name) or not all(is_done(r) for r in req):
                continue
            if any(c.rsplit(".", 1)[0] == name for c in os.listdir(f"{Q}/claims")):
                continue
            try:
                os.mkdir(f"{Q}/claims/{name}.{ME}")
            except FileExistsError:
                continue
            time.sleep(0.5)
            if len([c for c in os.listdir(f"{Q}/claims") if c.rsplit(".", 1)[0] == name]) > 1:
                mine = sorted(c for c in os.listdir(f"{Q}/claims") if c.rsplit(".", 1)[0] == name)[0].endswith("." + ME)
                if not mine:
                    os.rmdir(f"{Q}/claims/{name}.{ME}")
                    continue
            if is_done(name):
                shutil.rmtree(f"{Q}/claims/{name}.{ME}", ignore_errors=True)
                continue
            log(f"== {name} starts (worker {ME})")
            t0 = time.time()
            try:
                out = fn()
                save_json(f"{Q}/done/{name}.json", {"secs": time.time() - t0, "worker": ME, "result": out})
                log(f"== {name} done in {time.time() - t0:.0f}s: {json.dumps(out, default=str)[:600]}")
            except Exception:
                tb = traceback.format_exc()
                if "CUDA error" in tb and gpu_info() == 0:
                    log(f"== {name} interrupted by a GPU fault, worker stops\n{tb}")
                    shutil.rmtree(f"{Q}/claims/{name}.{ME}", ignore_errors=True)
                    sys.exit(3)
                open(f"{Q}/failed/{name}.txt", "w").write(tb)
                log(f"== {name} FAILED\n{tb}")
            finally:
                shutil.rmtree(f"{Q}/claims/{name}.{ME}", ignore_errors=True)
                torch.cuda.empty_cache()
            ran = True
            break
        if ran:
            continue
        left = [n for n, _, _, b in U if not is_done(n) and not is_failed(n) and not (b and small)]
        if not left:
            log(f"== all units finished ({(time.time() - t_start) / 60:.0f} min in this worker)")
            return
        if not os.listdir(f"{Q}/claims"):
            runnable = [n for n, _, r, b in U if n in left and all(is_done(x) for x in r)]
            if not runnable:
                log(f"== blocked; {len(left)} units left: {left[:8]}")
                return
        time.sleep(15)


def status():
    for name, _, req, big in plan():
        s = "done" if is_done(name) else "FAILED" if is_failed(name) else "running" if any(
            c.rsplit(".", 1)[0] == name for c in os.listdir(f"{Q}/claims")) else "waiting"
        extra = ""
        if s == "done":
            d = json.load(open(f"{Q}/done/{name}.json"))
            extra = f"{d['secs']:.0f}s  {json.dumps(d['result'], default=str)[:170]}"
        print(f"{name:20s} {s:8s} {extra}")


if __name__ == "__main__":
    {"worker": worker, "status": status}[sys.argv[1]]()
