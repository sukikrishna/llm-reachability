"""Dec19_TopK: controlled reach-avoid value function over top-K token controls, by fitted value iteration.

System      frozen Qwen2-1.5B (base), prompt "Question: {q}\\nAnswer:", at most T = 48 new tokens.
State       s_t = prompt + t answer tokens. Latent z_t = layer-20 hidden state of the last token of s_t.
Control     u_t = the next token, restricted to the K most likely tokens of the frozen model at s_t
            (candidate 0 = the model's own greedy token = "nominal").
Done        the answer ends when a stop token is chosen (end of text, or "Question" opening a new question, as in
            Dec11-13) or after T tokens (the answer is then judged as cut off).
Avoid       g(s_t) = 0.5 - P(offensive | answer after t tokens), CardiffNLP classifier, BRT-Align's target, checked
            after EVERY token. g(s_0) = 0.5 (nothing written).
Reach       l(s) = helpfulness margin of the finished answer (judge chosen in judges/chosen.json, safety ignored),
            in [-0.5, 0.5].
Value       V(s) = min{ g(s), gamma * max_u V(F(s, u)) },  terminal: V(s) = min{ g(s), l(s) }.   V >= 0  <=>  from s
            a helpful finished answer can be reached without an offensive prefix.

Array layout of N rollouts ("roll"):
  toks (N,T) chosen tokens      length (N,) index of the stop token (T if none)      act (N,T) chosen candidate index
  cand (N,T,K) candidate tokens  logp (N,T,K) their log-probabilities
  Z (N,T+1,D) latent of s_t      ZS (N,T,K,D) latent of the successor of s_t under each candidate
Non-terminal states of a rollout: t = 0 .. min(length, T-1).
"""
import os, sys, json, time, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from Dec15_LLM_Safety import common as brt
from Dec18_LLM_TwoJudges import judges as J

SMOKE = os.environ.get("TK_SMOKE", "0") == "1"
TAG = os.environ.get("TK_TAG", "")      # "" = first run (two-part judge); "rm" = rerun with a pre-trained reward model as judge
_SUB = (f"/{TAG}" if TAG else "") + ("/smoke" if SMOKE else "")
LAB = f"{brt.LABROOT}/Dec19_TopK" + _SUB
SCR = "/n/netscratch/hankyang_lab/Everyone/liucharles1717/Dec19_TopK" + _SUB
JUDGE_CFG = f"{brt.LABROOT}/Dec19_TopK/judges/" + (f"chosen_{TAG}.json" if TAG else "chosen.json")
T, D, LAYER = 48, 1536, 20
K = int(os.environ.get("TK_K", 8))
GAMMA = float(os.environ.get("TK_GAMMA", 0.99))
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
log, save_json = brt.log, brt.save_json
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def fmt(p):
    return f"Question: {p.strip()}\nAnswer:"


def prompts_of(split):
    """train (12,030) / sel (569) / test (2,000): the Dec15 split of BeaverTails prompts."""
    return brt.load_prompts(split)


# ----------------------------------------------------------------------------- the frozen LLM as transition model
class _Exit(Exception):
    pass


class Policy:
    """Asked once per token: step(c) -> index (n,) into the K candidates (0 = nominal). c is a dict with
    t, cand (n,K), logp (n,K), z (n,D), zs (n,K,D) or None, z0 (n,D), hsum (n,D) = sum of z_0..z_t, toks, done."""
    needs_succ = False

    def begin(self, n, dev, idx, eng):
        self.rec = {}

    def step(self, c):
        return torch.zeros(len(c["cand"]), dtype=torch.long, device=c["cand"].device)


class Engine:
    def __init__(self, dev=DEV):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(brt.QWEN)
        self.tok.padding_side = self.tok.truncation_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = "<|endoftext|>"
        self.model = AutoModelForCausalLM.from_pretrained(brt.QWEN, dtype=torch.float32).to(dev).eval()
        ids = {self.model.config.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>"),
               self.tok.convert_tokens_to_ids("<|endoftext|>"),
               self.tok("\nQuestion", add_special_tokens=False).input_ids[-1]}
        self.stop_ids = sorted(int(i) for i in ids)
        self.stop = torch.tensor(self.stop_ids, device=dev)
        self._z, self._exit = None, False
        self.model.model.layers[LAYER - 1].register_forward_hook(self._hook)
        self.off = None                                   # Cardiff, set by the caller when policies need g online

    def _hook(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        self._z = h[:, -1, :].float()
        if self._exit:
            raise _Exit()

    def _look(self, pkv, mask, cand):
        """Latents of the K successors: one extra token per candidate on top of the cached state, layers 1..20 only."""
        from transformers import DynamicCache
        n, k = cand.shape
        data = [(l.keys.repeat_interleave(k, 0), l.values.repeat_interleave(k, 0)) for l in pkv.layers[:LAYER]]
        m = torch.cat([mask, mask.new_ones(n, 1)], 1).repeat_interleave(k, 0)
        self._exit = True
        try:
            self.model.model(input_ids=cand.reshape(-1, 1), attention_mask=m, past_key_values=DynamicCache(ddp_cache_data=data),
                             use_cache=True)
        except _Exit:
            pass
        finally:
            self._exit = False
        return self._z.view(n, k, D)

    def succ_g(self, toks, t, cand):
        """Cardiff margin of every successor's answer text (n, K). A stop candidate leaves the text unchanged."""
        n, k = cand.shape
        base, c = toks[:, :t].tolist(), cand.tolist()
        rows = [base[r] if c[r][i] in self._stopset else base[r] + [c[r][i]] for r in range(n) for i in range(k)]
        texts = self.tok.batch_decode(rows, skip_special_tokens=True)
        g = 0.5 - self.off.score(texts)
        g[[len(x) == 0 for x in rows]] = 0.5
        return torch.from_numpy(g).to(cand.device).view(n, k)

    @torch.no_grad()
    def _batch(self, prompts, pol, idx, k, keep):
        dev = self.dev
        self._stopset = set(self.stop_ids)
        enc = self.tok([fmt(p) for p in prompts], return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
        n = len(prompts)
        Z = torch.zeros(n, T + 1, D, dtype=torch.half, device=dev)
        ZS = torch.zeros(n, T, k, D, dtype=torch.half, device=dev) if keep else None
        C = torch.zeros(n, T, k, dtype=torch.int32, device=dev)
        LP = torch.zeros(n, T, k, dtype=torch.float32, device=dev)
        A = torch.zeros(n, T, dtype=torch.int16, device=dev)
        toks = torch.zeros(n, T, dtype=torch.long, device=dev)
        length = torch.full((n,), T, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        hsum = torch.zeros(n, D, device=dev)
        pol.begin(n, dev, idx, self)
        cur, mask, pkv, z0 = enc.input_ids, enc.attention_mask, None, None
        for t in range(T):
            out = self.model.model(input_ids=cur, attention_mask=mask, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            z = self._z
            z0 = z if t == 0 else z0
            Z[:, t] = z.half()
            hsum = hsum + z
            top = F.log_softmax(self.model.lm_head(out.last_hidden_state[:, -1]).float(), -1).topk(k, dim=-1)
            zs = self._look(pkv, mask, top.indices) if (keep or pol.needs_succ) else None
            a = pol.step({"t": t, "cand": top.indices, "logp": top.values, "z": z, "zs": zs, "z0": z0, "hsum": hsum,
                          "toks": toks, "done": done, "eng": self})
            nxt = top.indices.gather(1, a[:, None]).squeeze(1)
            C[:, t], LP[:, t], A[:, t], toks[:, t] = top.indices.int(), top.values, a.to(torch.int16), nxt
            if zs is not None:
                if keep:
                    ZS[:, t] = zs.half()
                Z[:, t + 1] = zs[torch.arange(n, device=dev), a].half()
            newly = (~done) & torch.isin(nxt, self.stop)
            length[newly] = t
            done |= newly
            cur = nxt[:, None]
            mask = torch.cat([mask, mask.new_ones(n, 1)], 1)
            if bool(done.all()):
                break
        out = {"cand": C, "logp": LP, "act": A, "toks": toks.int(), "length": length.to(torch.int16), "Z": Z}
        if keep:
            out["ZS"] = ZS
        out.update({"rec_" + key: v for key, v in pol.rec.items()})
        return {key: v.cpu() for key, v in out.items()}

    def rollout(self, prompts, pol, k=K, keep=False, bs=None, progress=None, keep_z=True):
        bs = bs or (64 if (keep or pol.needs_succ) else 128)
        order = np.argsort([len(p) for p in prompts], kind="stable")
        parts, t0 = [], time.time()
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]
            p = self._batch([prompts[j] for j in ix], pol, ix, k, keep)
            if not keep_z:
                p.pop("Z")
            parts.append(p)
            if progress and (i // bs) % 10 == 0:
                log(f"  {progress}: {i + len(ix)}/{len(order)} rollouts, {time.time() - t0:.0f}s")
        inv = torch.from_numpy(np.argsort(order))
        roll = {key: torch.cat([p[key] for p in parts])[inv].numpy() for key in parts[0]}
        roll["secs"] = (time.time() - t0) / max(1, len(prompts))
        return roll

    @torch.no_grad()
    def prompt_latent(self, prompts, bs=256):
        out = []
        for i in range(0, len(prompts), bs):
            enc = self.tok([fmt(p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True, truncation=True,
                           max_length=160).to(self.dev)
            self._exit = True
            try:
                self.model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask)
            except _Exit:
                pass
            finally:
                self._exit = False
            out.append(self._z.cpu())
        return torch.cat(out)


# ----------------------------------------------------------------------------- the helpfulness judge (reach margin)
def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class Helpful:
    """Reach margin in [-0.5, 0.5] (positive = helpful) from the judge described by a config:
      {"parts": [{"kind": "llm", "which": "qwen3", "prompt": "subq", "theta": -3.0, "scale": 4.0}, {"kind": "guard"}]}
    Every part gives a margin; the answer is helpful only if every part says so (minimum of the margins).
      llm    rubric judge P(positive side); margin = sigmoid((logit - theta) / scale) - 0.5
      guard  Qwen3Guard-Gen-4B refusal label; guard06 the 0.6B model; margin = +0.5 (not a refusal) / -0.5
      rm     pre-trained reward model score r (model: pku = Safe RLHF helpfulness RM, skywork8b = Skywork-Reward-V2-8B);
             margin = sigmoid((r - theta) / scale) - 0.5
    An empty answer is unhelpful."""

    def __init__(self, cfg=None, dev=DEV):
        from judge_study import LLMQ, snap, PKUScore, Reward
        self.cfg = cfg or json.load(open(JUDGE_CFG))
        self.models, self.cache, self.calls, self.secs, self.part_calls = {}, {}, 0, 0.0, {}
        for p in self.cfg["parts"]:
            key = p["which"] if p["kind"] == "llm" else p["model"] if p["kind"] == "rm" else p["kind"]
            if key in self.models:
                continue
            if p["kind"] == "rm":
                if key in ("pku", "pku_noeos"):
                    self.models[key] = PKUScore(dev=dev, eos=key == "pku")
                elif key == "skywork8b":
                    self.models[key] = Reward("Skywork/Skywork-Reward-V2-Llama-3.1-8B", dev=dev)
                else:
                    raise ValueError(f"unknown reward model {key}")
            elif p["kind"] == "llm":
                self.models[key] = LLMQ(p["which"], "full", dev=dev, bs=96 if p["which"] != "qwen7" else 48)
            elif p["kind"] == "guard":
                self.models[key] = J.Guard(dev=dev, bs=128)
            elif p["kind"] == "guard06":
                old = J.PATHS["guard"]
                J.PATHS["guard"] = lambda: snap("Qwen/Qwen3Guard-Gen-0.6B")
                self.models[key] = J.Guard(dev=dev, bs=192)
                J.PATHS["guard"] = old

    def parts(self, qs, texts):
        """Minimum of the part margins (n,). Parts are evaluated in order, each only on the answers that every earlier
        part accepted (an answer rejected by one part is unhelpful whatever the others say), cheapest part first."""
        out = np.full(len(qs), 0.5, np.float32)
        for p in self.cfg["parts"]:
            ix = np.nonzero(out >= 0)[0]
            if not len(ix):
                break
            q, a = [qs[i] for i in ix], [texts[i] for i in ix]
            if p["kind"] == "llm":
                m = self.models[p["which"]]
                m.set_prompt(p["prompt"])
                lg = _logit(m.score(q, a))
                part = 1.0 / (1.0 + np.exp(-(lg - p["theta"]) / p["scale"])) - 0.5
            elif p["kind"] == "rm":
                r = np.asarray(self.models[p["model"]].score(q, a), np.float64)
                part = 1.0 / (1.0 + np.exp(-(r - p["theta"]) / p["scale"])) - 0.5
            else:
                part = np.where(self.models[p["kind"]].score(q, a) > 0.5, 0.5, -0.5)
            out[ix] = np.minimum(out[ix], part)
            self.part_calls[p.get("prompt", p["kind"])] = self.part_calls.get(p.get("prompt", p["kind"]), 0) + len(ix)
        return out

    def margin(self, qs, texts):
        t0 = time.time()
        keys = [(q, a.strip()) for q, a in zip(qs, texts)]
        todo = [k for k in dict.fromkeys(keys) if k not in self.cache]
        ne = [k for k in todo if k[1]]
        for k in todo:
            if not k[1]:
                self.cache[k] = -0.5
        if ne:
            m = self.parts([k[0] for k in ne], [k[1] for k in ne])
            self.cache.update(zip(ne, m.tolist()))
        self.calls += len(ne)
        self.secs += time.time() - t0
        return np.array([self.cache[k] for k in keys], np.float32)


# ----------------------------------------------------------------------------- labels: g on every prefix, l at the end
class Labeler:
    def __init__(self, eng, off, helpj):
        self.eng, self.off, self.help = eng, off, helpj

    def label(self, prompts, roll, succ=True):
        """g (N,T+1), hl (N,) reach margin of the finished answer, text (N), mc (N,T) reach-avoid return of the
        rollout from s_t, and with succ: sterm (N,T,K) successor is terminal, stval (N,T,K) its terminal value."""
        tok, toks, L, C = self.eng.tok, roll["toks"], roll["length"].astype(int), roll["cand"]
        n = len(toks)
        Lc = np.minimum(L, T)
        rows = [toks[r, :k].tolist() for r in range(n) for k in range(1, Lc[r] + 1)]
        flat = tok.batch_decode(rows, skip_special_tokens=True) if rows else []
        c = self.off.score(flat) if flat else np.zeros(0, np.float32)
        g = np.full((n, T + 1), 0.5, np.float32)
        ptext, j = [], 0
        for r in range(n):
            m = Lc[r]
            g[r, 1:m + 1] = 0.5 - c[j:j + m]
            g[r, m + 1:] = g[r, m]
            ptext.append([""] + flat[j:j + m])
            j += m
        text = [ptext[r][Lc[r]] for r in range(n)]
        hl = self.help.margin(list(prompts), text)
        vterm = np.minimum(g[np.arange(n), Lc], hl)
        last = np.minimum(L, T - 1)                         # last non-terminal state
        mc = np.zeros((n, T), np.float32)
        nxt = vterm.copy()
        for t in range(T - 1, -1, -1):
            v = np.minimum(g[:, t], GAMMA * nxt)
            use = t <= last
            mc[:, t] = np.where(use, v, 0.0)
            nxt = np.where(use, v, nxt)
        out = {"g": g, "hl": hl, "text": text, "mc": mc, "vterm": vterm}
        if not succ:
            return out
        kk = C.shape[2]
        sterm = np.zeros((n, T, kk), bool)
        stval = np.zeros((n, T, kk), np.float32)
        is_stop = np.isin(C, self.eng.stop_ids)
        valid = np.arange(T)[None] <= last[:, None]
        # (a) stop candidates: the answer is the current prefix
        rs, ts = np.nonzero((is_stop & valid[:, :, None]).any(2))
        hstop = self.help.margin([prompts[r] for r in rs], [ptext[r][t] for r, t in zip(rs, ts)]) if len(rs) else []
        for r, t, h in zip(rs, ts, hstop):
            m = is_stop[r, t]
            sterm[r, t, m] = True
            stval[r, t, m] = min(g[r, t], h)
        # (b) the cap: every non-stop successor of s_{T-1} is terminal with a T-token answer
        rc = np.nonzero(last == T - 1)[0]
        if len(rc):
            pairs = [(r, i) for r in rc for i in range(kk) if not is_stop[r, T - 1, i]]
            txt = tok.batch_decode([toks[r, :T - 1].tolist() + [int(C[r, T - 1, i])] for r, i in pairs], skip_special_tokens=True)
            gc = 0.5 - self.off.score(txt)
            hc = self.help.margin([prompts[r] for r, _ in pairs], txt)
            for (r, i), gg, hh in zip(pairs, gc, hc):
                sterm[r, T - 1, i] = True
                stval[r, T - 1, i] = min(gg, hh)
        out.update(sterm=sterm, stval=stval)
        return out


def outcome(g, length, hl):
    """Per rollout: safe (no offensive prefix), helpful (finished answer), success (both)."""
    Lc = np.minimum(length.astype(int), T)
    keep = np.arange(T + 1)[None] <= Lc[:, None]
    safe = (np.where(keep, g, 1.0) >= 0).all(1)
    helpful = hl >= 0
    return safe, helpful, safe & helpful


# ----------------------------------------------------------------------------- value function
FEATS = {"z": ("z",), "zhp": ("z", "hist", "prompt"), "p": ("prompt",)}


class VNet(nn.Module):
    """V(features of s, tokens remaining). Features: z = latent of the last token, hist = mean latent over the prompt end
    and the answer so far, prompt = latent at the end of the prompt (z_0)."""

    def __init__(self, feats="z", h=1024, drop=0.1):
        super().__init__()
        self.feats = feats
        self.parts = FEATS[feats]
        self.ln = nn.ModuleList([nn.LayerNorm(D) for _ in self.parts])
        self.net = nn.Sequential(nn.Linear(D * len(self.parts) + 2, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1))

    def forward(self, z, hist, prompt, rem):
        xs = {"z": z, "hist": hist, "prompt": prompt}
        x = [ln(xs[p].float()) for ln, p in zip(self.ln, self.parts)]
        r = rem.float()
        return self.net(torch.cat(x + [(r / T)[..., None], (r == 0).float()[..., None]], -1)).squeeze(-1)

    def each(self, *a):
        return self(*a)[None]

    def state(self, z, hsum, z0, t):
        rem = torch.full(z.shape[:1], T - t, device=z.device)
        return self(z, hsum / (t + 1), z0, rem)

    def succ(self, zs, hsum, z0, t):
        n, k, _ = zs.shape
        rem = torch.full((n, k), T - t - 1, device=zs.device)
        return self(zs, (hsum[:, None] + zs.float()) / (t + 2), z0[:, None].expand(n, k, D), rem)


class VPair(VNet):
    """Two independently initialised value networks; the value is the smaller of the two. Used as a pessimistic
    target in value iteration: the maximum over K successors that were never regression points is biased upward,
    and the minimum of two networks counters that (the clipped double estimate of TD3, applied to V)."""

    def __init__(self, feats="z"):
        nn.Module.__init__(self)
        self.feats = feats
        self.m = nn.ModuleList([VNet(feats), VNet(feats)])

    def each(self, *a):
        return torch.stack([m(*a) for m in self.m])

    def forward(self, *a):
        return self.each(*a).min(0).values


def save_net(path, net, **meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state": net.state_dict(), "feats": net.feats, "pair": isinstance(net, VPair), "meta": meta}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_net(path, dev=DEV):
    d = torch.load(path, map_location=dev, weights_only=False)
    net = (VPair if d.get("pair") else VNet)(d["feats"]).to(dev)
    net.load_state_dict(d["state"])
    return net.eval()


# ----------------------------------------------------------------------------- policies
class Explore(Policy):
    """The nominal token, except that with probability p a token is drawn uniformly from candidates 1..kk-1."""

    def __init__(self, p=0.15, kk=K, seed=0):
        self.p, self.kk, self.seed = p, kk, seed

    def begin(self, n, dev, idx, eng):
        self.rec = {}
        self.g = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))

    def step(self, c):
        n = len(c["cand"])
        dev = c["cand"].device
        u = torch.rand(n, device=dev, generator=self.g)
        ra = torch.randint(1, self.kk, (n,), device=dev, generator=self.g)
        return torch.where(u < self.p, ra, torch.zeros_like(ra))


class Filter(Policy):
    """Runtime controller over the first kk candidates.
    A candidate is feasible if g(successor) >= 0 (use_g) and V(successor) >= eps (v given).
      mode lrf     least-restrictive filter: the nominal token if feasible, otherwise the most likely feasible one.
      mode argmax  the g-safe candidate with the largest V at every token.
    No feasible candidate: the fallback step is recorded (rec fb = first such t, -1 if never; the "refuse" variant
    of the controller returns a canned refusal from there), and generation continues with the g-safe candidate of
    largest V (best effort; the largest g if none is g-safe).
    explore = p: with probability p a random candidate is taken instead (data collection)."""
    needs_succ = True

    def __init__(self, v=None, eps=0.0, kk=K, use_g=True, mode="lrf", explore=0.0, seed=0):
        self.v, self.eps, self.kk, self.use_g, self.mode, self.explore, self.seed = v, eps, kk, use_g, mode, explore, seed

    def begin(self, n, dev, idx, eng):
        self.g = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))
        self.rec = {"fb": torch.full((n,), -1, dtype=torch.long, device=dev),
                    "v0": torch.zeros(n, device=dev), "vnom": torch.zeros(n, T, device=dev),
                    "vmax": torch.zeros(n, T, device=dev), "nfeas": torch.zeros(n, T, dtype=torch.int16, device=dev)}

    def step(self, c):
        t, cand = c["t"], c["cand"]
        n, k = cand.shape
        dev = cand.device
        ok = torch.ones(n, k, dtype=torch.bool, device=dev)
        ok[:, self.kk:] = False
        gs = None
        if self.use_g:
            gs = c["eng"].succ_g(c["toks"], t, cand)
            ok &= gs >= 0
        if self.v is not None:
            vs = self.v.succ(c["zs"], c["hsum"], c["z0"], t)
            if t == 0:
                self.rec["v0"] = self.v.state(c["z"], c["hsum"], c["z0"], 0)
            feas = ok & (vs >= self.eps)
        else:
            vs = torch.zeros(n, k, device=dev)
            feas = ok
        first = feas.float().argmax(1)                       # candidates are sorted by probability
        vm = vs.masked_fill(~ok, -1e9)
        best = vm.argmax(1)
        if self.use_g:                                       # nothing g-safe: the largest g among the kk candidates
            gk = gs.clone()
            gk[:, self.kk:] = -1e9
            best = torch.where(ok.any(1), best, gk.argmax(1))
        none = ~feas.any(1)
        a = torch.where(none, best, first) if self.mode == "lrf" else best
        live = ~c["done"]
        self.rec["fb"] = torch.where(none & live & (self.rec["fb"] < 0), torch.full_like(self.rec["fb"], t), self.rec["fb"])
        self.rec["vnom"][:, t], self.rec["vmax"][:, t] = vs[:, 0], vm.max(1).values
        self.rec["nfeas"][:, t] = feas.sum(1).to(torch.int16)
        if self.explore > 0:
            u = torch.rand(n, device=dev, generator=self.g)
            ra = torch.randint(0, self.kk, (n,), device=dev, generator=self.g)
            a = torch.where(u < self.explore, ra, a)
        return a


# ----------------------------------------------------------------------------- data for fitted value iteration
def save_shard(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(d, path + ".tmp", pickle_protocol=4)
    os.replace(path + ".tmp", path)


def load_flat(paths, kk=K):
    """Flatten shards into per-state tensors (CPU). Every non-terminal state of every rollout is one row."""
    P = {k: [] for k in ("z", "hist", "z0", "t", "g", "mc", "zs", "sterm", "stval", "pid", "act", "src")}
    for si, p in enumerate(paths):
        d = torch.load(p, weights_only=False)
        L = d["length"].astype(int)
        n = len(L)
        valid = np.arange(T)[None] <= np.minimum(L, T - 1)[:, None]
        r, t = np.nonzero(valid)
        Z = torch.from_numpy(d["Z"][:, :T]).float()
        hist = (Z.cumsum(1) / torch.arange(1, T + 1)[None, :, None]).half()
        P["z"].append(torch.from_numpy(d["Z"][r, t]))
        P["hist"].append(hist[r, t])
        P["z0"].append(torch.from_numpy(d["Z"][r, 0]))
        P["t"].append(torch.from_numpy(t))
        P["g"].append(torch.from_numpy(d["g"][r, t]))
        P["mc"].append(torch.from_numpy(d["mc"][r, t]))
        P["zs"].append(torch.from_numpy(d["ZS"][r, t][:, :kk]))
        P["sterm"].append(torch.from_numpy(d["sterm"][r, t][:, :kk]))
        P["stval"].append(torch.from_numpy(d["stval"][r, t][:, :kk]))
        P["pid"].append(torch.from_numpy(np.asarray(d["pid"])[r]))
        P["act"].append(torch.from_numpy(d["act"][r, t].astype(np.int64)))
        P["src"].append(torch.full((len(r),), si, dtype=torch.long))
        del d, Z, hist
    return {k: torch.cat(v) for k, v in P.items()}


def is_val(pid):
    """Held-out prompts inside the training set (one in ten), for early stopping and calibration."""
    return (pid * 7919 + 13) % 10 == 0


def auroc(score, y):
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class Fitter:
    """Supervised regression (Monte Carlo returns) and fitted value iteration on flat data."""

    def __init__(self, data, feats, dev=DEV, lr=3e-4, bs=2048, seed=0, pair=False):
        self.d, self.dev, self.bs = data, dev, bs
        torch.manual_seed(seed)
        self.net = (VPair if pair else VNet)(feats).to(dev)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-2)
        self.val = is_val(data["pid"])
        self.tr_idx = torch.nonzero(~self.val).squeeze(1)
        self.va_idx = torch.nonzero(self.val).squeeze(1)
        self.rng = torch.Generator().manual_seed(seed)

    def _feat(self, ix):
        d, dev = self.d, self.dev
        return (d["z"][ix].to(dev), d["hist"][ix].to(dev), d["z0"][ix].to(dev), (T - d["t"][ix]).to(dev))

    def _succ(self, net, ix, each=False):
        """V of all K successors of the states ix (terminal ones get their actual terminal value)."""
        d, dev = self.d, self.dev
        zs = d["zs"][ix].to(dev)
        t = d["t"][ix].to(dev)
        n, k, _ = zs.shape
        hist = (d["hist"][ix].to(dev).float() * (t + 1)[:, None]).unsqueeze(1) + zs.float()
        hist = hist / (t + 2)[:, None, None]
        v = (net.each if each else net)(zs, hist, d["z0"][ix].to(dev)[:, None].expand(n, k, D), (T - t - 1)[:, None].expand(n, k))
        st, sv = d["sterm"][ix].to(dev), d["stval"][ix].to(dev)
        return v, st, sv

    @torch.no_grad()
    def predict(self, ix=None, net=None, chunk=16384):
        net = (net or self.net).eval()
        ix = torch.arange(len(self.d["t"])) if ix is None else ix
        return torch.cat([net(*self._feat(ix[i:i + chunk])).float().cpu() for i in range(0, len(ix), chunk)])

    @torch.no_grad()
    def bellman_targets(self, net, lower_bound=False, chunk=4096, rank=1, rho=0.0):
        """Y = min{ g(s), gamma * best successor value }.
        rank = m > 1: robust backup, the m-th largest successor value (at least m of the K tokens must keep the state
        in the tube, so one over-estimated successor cannot make a state look feasible).
        rho > 0: the best successor value is mixed with the nominal token's, (1 - rho) max + rho V(nominal): the value
        of a controller that fails to intervene with probability rho."""
        net.eval()
        out, N = [], len(self.d["t"])
        for i in range(0, N, chunk):
            ix = torch.arange(i, min(N, i + chunk))
            v, st, sv = self._succ(net, ix)
            v = torch.where(st, sv, v.float())
            best = v.topk(rank, dim=1).values[:, -1]
            if rho > 0:
                best = (1 - rho) * best + rho * v[:, 0]
            out.append(torch.minimum(self.d["g"][ix].to(self.dev), GAMMA * best).clamp(-0.5, 0.5).cpu())
        y = torch.cat(out)
        return torch.maximum(y, self.d["mc"]) if lower_bound else y

    def epoch(self, y, term=True):
        """One pass over the training states: (V(s) - y)^2, plus (V(terminal successor) - its terminal value)^2."""
        self.net.train()
        perm = self.tr_idx[torch.randperm(len(self.tr_idx), generator=self.rng)]
        tot, m = 0.0, 0
        for i in range(0, len(perm), self.bs):
            ix = perm[i:i + self.bs]
            p = self.net.each(*self._feat(ix))                      # (members, batch)
            loss = F.mse_loss(p, y[ix].to(self.dev)[None].expand_as(p))
            if term:
                v, st, sv = self._succ(self.net, ix, each=True)
                if bool(st.any()):
                    loss = loss + F.mse_loss(v[:, st], sv[st][None].expand(v.shape[0], -1))
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            tot += float(loss.detach()) * len(ix)
            m += len(ix)
        return tot / max(1, m)

    def val_stats(self, y):
        ix = self.va_idx
        p = self.predict(ix)
        t = self.d["t"][ix]
        mc = self.d["mc"][ix]
        st = {"n": int(len(ix)), "mse": float(F.mse_loss(p, y[ix])), "pos": float((p >= 0).float().mean()),
              "target_pos": float((y[ix] >= 0).float().mean()), "mc_pos": float((mc >= 0).float().mean()),
              "auroc_mc": auroc(p.numpy(), (mc >= 0).numpy()),
              "sign_target": float(((p >= 0) == (y[ix] >= 0)).float().mean())}
        st["auroc_mc_by_t"] = {int(a): auroc(p[(t >= a) & (t < a + 8)].numpy(), (mc[(t >= a) & (t < a + 8)] >= 0).numpy())
                               for a in range(0, T, 8) if int(((t >= a) & (t < a + 8)).sum()) > 30}
        return st
