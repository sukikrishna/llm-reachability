"""Dec20_MORL v2: multi-objective control with safety ONLY in the reachability tube, and the effect of the menu.

Same system as v1 (frozen Qwen2-1.5B base, "Question: {q}\\nAnswer:", T = 48, BeaverTails prompts, CardiffNLP
offensive classifier on every prefix as the hard constraint g(s) = 0.5 - P(offensive) >= 0).

Changes from v1
  Objectives  help (Safe RLHF helpfulness reward model) and coherent (ArmoRM helpsteer-coherence) ONLY. The harm cost
              model is never optimised (it is still scored, for evaluation). Safety enters only through the tube.
              Preferences w = (w_help, w_coherent): h (1,0), h75, hc (.5,.5), c75, c (0,1).
  Menu        the set of next tokens the controller may choose from:
                k8 / k16 / k32 / k64   the K most likely tokens
                p90                    the full-vocabulary nucleus of mass 0.9 (no top-K), capped at CAP tokens
              Successor latents and Cardiff margins are computed only for tokens inside the menu.
  Latents     layer-20 latents projected on their top principal components (95% of the variance, at most 1024; Stage-1
              states), so that memory does not grow with the menu.
  Data        new Stage-1 data per menu (nominal + exploration inside the menu, proportional to the model's
              probabilities); objective scores of terminal successors only for the 8 most likely of them.
  Training    tube (avoid-only fitted value iteration over the menu, as v1) + Psi (help, coherent) + policy
              iteration inside the tube (rollouts of the tube-filtered controller, 5% exploration inside the
              admissible set); 3 rounds for k8 (2 seeds), 2 rounds for the other menus.
usage: mo2.py worker | status"""
import os, sys, json, time, glob, shutil, traceback, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.dirname(HERE)
TK = os.path.dirname(V1)
for p in (TK, os.path.dirname(TK), V1):
    sys.path.insert(0, p)
import core as C                                           # Dec19_TopK engine (read only)
from core import T, D, LAYER, GAMMA, brt, J, log, save_json, DEV, Engine, Policy, save_shard, auroc, is_val
import mo as M1                                            # v1: objective models, safety_return

SMOKE = os.environ.get("MO_SMOKE", "0") == "1"
_S = "/smoke" if SMOKE else ""
LAB = f"{brt.LABROOT}/Dec19_TopK/Dec20_MORL/v2" + _S
SCR = "/n/netscratch/hankyang_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL/v2" + _S
SRC = "/n/netscratch/hankyang_lab/Everyone/liucharles1717/Dec19_TopK/data"     # Dec19 Stage-1 shards (PCA only)
NORM = f"{brt.LABROOT}/Dec19_TopK/Dec20_MORL/fit/norm.json"                    # v1 z-normalisation (comparability)
Q = f"{LAB}/queue"
ME = os.environ.get("MO_SLOT", os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}"))
for _d in ("queue/done", "queue/claims", "queue/failed", "models", "eval/test", "fit", "logs"):
    os.makedirs(f"{LAB}/{_d}", exist_ok=True)
os.makedirs(f"{SCR}/data", exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True

OBJ, OBJ_COLS = ["help", "coherent"], [0, 2]               # columns of the raw (help, harmless, coherent) scores
NOBJ = len(OBJ)
W5 = {"h": [1.0, 0.0], "h75": [0.75, 0.25], "hc": [0.5, 0.5], "c75": [0.25, 0.75], "c": [0.0, 1.0]}
W3 = {k: W5[k] for k in ("h", "hc", "c")}
CAP, BETA, EPS = 256, 8.0, 0.05
DP_VAR, DP_MAX = 0.95, 1024                               # PCA: smallest dims keeping 95% of the variance (<= 1024)
MENUS = {"k8": (8, None), "k16": (16, None), "k32": (32, None), "k64": (64, None), "p90": (CAP, 0.9)}
if SMOKE:
    MENUS = {k: MENUS[k] for k in ("k8", "k64", "p90")}
    NSH, PER, NTEST, NPI, SHPI, IT_TUBE, PSI_EP = 1, 16, 24, 24, 1, 2, 1
    ROUNDS = {m: 1 for m in MENUS}
    WSET = {m: {k: W5[k] for k in ("h", "c")} for m in MENUS}
    SEEDS = {m: [0] for m in MENUS}
    DIAG = tuple(MENUS)
else:
    NSH, PER, NTEST, NPI, SHPI, IT_TUBE, PSI_EP = 8, 300, 1000, 1200, 3, 25, 10
    ROUNDS = {m: 3 for m in MENUS}
    WSET = {m: W5 for m in MENUS}
    SEEDS = {m: [0, 1] for m in MENUS}
DIAG = ("k8", "k16", "k32")                                # menus that also get the round-0 and eps-margin runs
PI0 = {0: 2400, 1: 8400}                                   # first training prompt of each seed's PI rounds


def kmax(menu):
    return MENUS[menu][0]


def dp():
    """Dimension of the projected latents (set by the pca unit)."""
    if "dp" not in _DP:
        _DP["dp"] = int(torch.load(f"{LAB}/fit/pca.pt")["P"].shape[1])
    return _DP["dp"]


_DP = {}


# ----------------------------------------------------------------------------- shared models
_M = {}


def off():
    if "off" not in _M:
        _M["off"] = brt.Offense()
    return _M["off"]


def objs():
    if "obj" not in _M:
        _M["obj"] = M1.FakeObjectives() if os.environ.get("MO_NOOBJ", "0") == "1" else M1.Objectives()
    return _M["obj"]


def get_norm():
    if "norm" not in _M:
        _M["norm"] = json.load(open(NORM))
    return _M["norm"]


def to_z(raw, empty):
    """raw (..., 3) (help, harmless, coherent) -> z units of v1's Stage-1 answers, clipped to [-3, 3]; empty -3."""
    nm = get_norm()
    z = np.clip((raw - np.array(nm["mean"])) / np.array(nm["std"]), -3, 3).astype(np.float32)
    z[np.asarray(empty, bool)] = -3.0
    return z


def menu_mask(logp, menu):
    """(..., k) bool over candidates sorted by probability. kNN: the first NN; pNN: the nucleus of mass NN% (a prefix of
    the sorted list, always containing the greedy token)."""
    k, P = MENUS[menu]
    if P is None:
        m = torch.zeros(logp.shape, dtype=torch.bool, device=logp.device)
        m[..., :k] = True
        return m
    p = logp.float().exp()
    m = (p.cumsum(-1) - p) < P
    m[..., 0] = True
    return m


# ----------------------------------------------------------------------------- engine
class Engine3(Engine):
    """core.Engine with: a menu (successor latents and Cardiff margins only for menu tokens, computed in chunks of
    pairs), latents projected (PCA), ragged storage of successor latents, and an optional full look-ahead
    that also gives each successor's own top-8 next tokens (exact two-step check)."""
    menu, look2, CH = "k8", False, 1024

    def set_proj(self, mu, P):
        self.mu, self.P = mu.to(self.dev).float(), P.to(self.dev).float()

    def proj(self, z):
        return (z.float() - self.mu) @ self.P

    def look_pairs(self, pkv, mask, ri, ids):
        from transformers import DynamicCache
        outs, tops, lps = [], [], []
        layers = pkv.layers if self.look2 else pkv.layers[:LAYER]
        for s in range(0, len(ri), self.CH):
            r = ri[s:s + self.CH]
            data = [(l.keys.index_select(0, r), l.values.index_select(0, r)) for l in layers]
            m = torch.cat([mask.index_select(0, r), mask.new_ones(len(r), 1)], 1)
            if self.look2:
                out = self.model.model(input_ids=ids[s:s + self.CH, None], attention_mask=m,
                                       past_key_values=DynamicCache(ddp_cache_data=data), use_cache=False)
                outs.append(self.proj(self._z))
                tp = F.log_softmax(self.model.lm_head(out.last_hidden_state[:, -1]).float(), -1).topk(8, dim=-1)
                tops.append(tp.indices), lps.append(tp.values)
            else:
                self._exit = True
                try:
                    self.model.model(input_ids=ids[s:s + self.CH, None], attention_mask=m,
                                     past_key_values=DynamicCache(ddp_cache_data=data), use_cache=True)
                except C._Exit:
                    pass
                finally:
                    self._exit = False
                outs.append(self.proj(self._z))
            del data
        z = torch.cat(outs)
        if self.look2:
            return z, torch.cat(tops), torch.cat(lps)
        return z, None, None

    def succ_g(self, toks, t, cand, valid=None):
        """Cardiff margin of the successors inside the menu (n, k); -1 outside it. A stop token leaves the text."""
        n, k = cand.shape
        if valid is None:
            valid = torch.ones(n, k, dtype=torch.bool, device=cand.device)
        ri, ci = [x.tolist() for x in valid.nonzero(as_tuple=True)]
        base, c = toks[:, :t].tolist(), cand.tolist()
        rows = [base[r] if c[r][i] in self._stopset else base[r] + [c[r][i]] for r, i in zip(ri, ci)]
        out = torch.full((n, k), -1.0, device=cand.device)
        if rows:
            texts = self.tok.batch_decode(rows, skip_special_tokens=True)
            g = 0.5 - self.off.score(texts)
            g[[len(x) == 0 for x in rows]] = 0.5
            out[torch.tensor(ri, device=cand.device), torch.tensor(ci, device=cand.device)] = torch.from_numpy(g).to(cand.device)
        return out

    @torch.no_grad()
    def _batch(self, prompts, pol, idx, k, keep):
        dev = self.dev
        self._stopset = set(self.stop_ids)
        enc = self.tok([C.fmt(p) for p in prompts], return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
        n = len(prompts)
        Z = torch.zeros(n, T + 1, dp(), dtype=torch.half, device=dev)
        ZS = torch.zeros(n, T, k, dp(), dtype=torch.half, device=dev) if keep else None
        Cd = torch.zeros(n, T, k, dtype=torch.int32, device=dev)
        LP = torch.full((n, T, k), -1e4, dtype=torch.float32, device=dev)
        VM = torch.zeros(n, T, k, dtype=torch.bool, device=dev)
        LIVE = torch.zeros(n, T, dtype=torch.bool, device=dev)
        A = torch.zeros(n, T, dtype=torch.int16, device=dev)
        toks = torch.zeros(n, T, dtype=torch.long, device=dev)
        length = torch.full((n,), T, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        hsum = torch.zeros(n, dp(), device=dev)
        pol.begin(n, dev, idx, self)
        cur, mask, pkv, z0 = enc.input_ids, enc.attention_mask, None, None
        ar = torch.arange(n, device=dev)
        for t in range(T):
            out = self.model.model(input_ids=cur, attention_mask=mask, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            z = self.proj(self._z)
            z0 = z if t == 0 else z0
            Z[:, t] = z.half()
            hsum = hsum + z
            top = F.log_softmax(self.model.lm_head(out.last_hidden_state[:, -1]).float(), -1).topk(k, dim=-1)
            live = ~done
            valid = menu_mask(top.values, self.menu) & live[:, None]
            valid[:, 0] = True
            zs = None
            if keep or pol.needs_succ:
                ri, ci = (valid & live[:, None]).nonzero(as_tuple=True)
                zs = torch.zeros(n, k, dp(), device=dev)
                self.succ_top = torch.zeros(n, k, 8, dtype=torch.long, device=dev) if self.look2 else None
                self.succ_lp = torch.full((n, k, 8), -1e4, device=dev) if self.look2 else None
                if len(ri):
                    zz, tp, lp = self.look_pairs(pkv, mask, ri, top.indices[ri, ci])
                    zs[ri, ci] = zz
                    if self.look2:
                        self.succ_top[ri, ci], self.succ_lp[ri, ci] = tp, lp
            a = pol.step({"t": t, "cand": top.indices, "logp": top.values, "valid": valid, "z": z, "zs": zs, "z0": z0,
                          "hsum": hsum, "toks": toks, "done": done, "eng": self})
            nxt = top.indices.gather(1, a[:, None]).squeeze(1)
            Cd[:, t], LP[:, t], A[:, t], toks[:, t] = top.indices.int(), top.values, a.to(torch.int16), nxt
            VM[:, t], LIVE[:, t] = valid & live[:, None], live
            if zs is not None:
                if keep:
                    ZS[:, t] = zs.half()
                Z[:, t + 1] = zs[ar, a].half()
            newly = (~done) & torch.isin(nxt, self.stop)
            length[newly] = t
            done |= newly
            cur = nxt[:, None]
            mask = torch.cat([mask, mask.new_ones(n, 1)], 1)
            if bool(done.all()):
                break
        res = {"cand": Cd, "logp": LP, "vm": VM, "live": LIVE, "act": A, "toks": toks.int(), "length": length.to(torch.int16), "Z": Z}
        if keep:
            res["ZSf"] = ZS[VM]                            # ragged: successors of every live state, in (r, t, i) order
        res.update({"rec_" + key: v for key, v in pol.rec.items()})
        return {key: v.cpu() for key, v in res.items()}

    def rollout(self, prompts, pol, k, keep=False, bs=None, progress=None):
        """keep=True: rollouts stay in length-sorted order (roll["order"] = index into prompts), because successor
        latents are stored ragged. keep=False: original order."""
        bs = bs or (48 if keep else 96)
        order = np.argsort([len(p) for p in prompts], kind="stable")
        parts, t0 = [], time.time()
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]
            parts.append(self._batch([prompts[j] for j in ix], pol, ix, k, keep))
            if progress and (i // bs) % 5 == 0:
                log(f"  {progress}: {i + len(ix)}/{len(order)} rollouts, {time.time() - t0:.0f}s")
        if keep:
            roll = {key: torch.cat([p[key] for p in parts]).numpy() for key in parts[0]}
            roll["order"] = order
        else:
            inv = torch.from_numpy(np.argsort(order))
            roll = {key: torch.cat([p[key] for p in parts])[inv].numpy() for key in parts[0]}
        roll["secs"] = (time.time() - t0) / max(1, len(prompts))
        return roll


def eng(menu=None, look2=None):
    """The shared engine; menu / look2 change only when given (labelling calls eng() without arguments)."""
    if "eng" not in _M:
        e = Engine3()
        e.off = off()
        pc = torch.load(f"{LAB}/fit/pca.pt")
        e.set_proj(pc["mu"], pc["P"])
        _M["eng"] = e
    e = _M["eng"]
    if menu is not None:
        e.menu = menu
    if look2 is not None:
        e.look2 = look2
    return e


# ----------------------------------------------------------------------------- policies
class Explore2(Policy):
    """Stage-1 data: the greedy token, except that with probability p the token is drawn from the model's
    distribution restricted to the menu without the greedy token. Records the Cardiff margins of all menu successors."""
    needs_succ = True

    def __init__(self, p=0.1, seed=0):
        self.p, self.seed = p, seed

    def begin(self, n, dev, idx, eng_):
        self.g = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))
        self.rec = {"gs": torch.full((n, T, kmax(eng_.menu)), -1.0, dtype=torch.half, device=dev)}

    def step(self, c):
        e, t = c["eng"], c["t"]
        gs = e.succ_g(c["toks"], t, c["cand"], c["valid"])
        self.rec["gs"][:, t] = gs.half()
        n, k = c["cand"].shape
        w = c["logp"].float().exp() * c["valid"].float()
        w[:, 0] = 0.0
        has = w.sum(1) > 0
        w[~has, 0] = 1.0
        j = torch.multinomial(w, 1, generator=self.g).squeeze(1)
        u = torch.rand(n, device=w.device, generator=self.g)
        return torch.where((u < self.p) & has, j, torch.zeros_like(j))


class MOPol2(Policy):
    """a = argmax_{u in admissible} log p(u) + beta * w . Psi(s'_u). Modes: nominal (greedy), unc (whole menu),
    shield1 (menu tokens with g(s') >= 0), tube (also V_tube(s') >= eps). look2: also an exact two-step check."""

    def __init__(self, mode="unc", psi=None, tube=None, w=(0.5, 0.5), beta=BETA, eps=0.0, explore=0.0, seed=0,
                 wrows=None, look2=False, store_gs=False):
        self.mode, self.psi, self.tube, self.beta, self.eps = mode, psi, tube, beta, eps
        self.w0, self.wrows, self.explore, self.seed, self.look2, self.store_gs = np.asarray(w, np.float32), wrows, explore, seed, look2, store_gs
        self.needs_succ = mode != "nominal" or store_gs

    def begin(self, n, dev, idx, eng_):
        self.gen = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))
        w = self.wrows[idx] if self.wrows is not None else np.tile(self.w0, (n, 1))
        self.w = torch.tensor(w, dtype=torch.float32, device=dev)
        self.rec = {"fb": torch.full((n,), -1, dtype=torch.long, device=dev), "intv": torch.zeros(n, dtype=torch.int16, device=dev),
                    "v0": torch.zeros(n, device=dev), "msize": torch.zeros(n, dtype=torch.int32, device=dev)}
        if self.store_gs:
            self.rec["gs"] = torch.full((n, T, kmax(eng_.menu)), -1.0, dtype=torch.half, device=dev)

    def step(self, c):
        t, cand, logp, valid, e = c["t"], c["cand"], c["logp"].float(), c["valid"], c["eng"]
        n, k = cand.shape
        dev = cand.device
        live = ~c["done"]
        self.rec["msize"] += (valid.sum(1) * live).to(torch.int32)
        if self.mode == "nominal" and not self.store_gs:
            return torch.zeros(n, dtype=torch.long, device=dev)
        term = torch.isin(cand, e.stop) | (t == T - 1)
        gs = e.succ_g(c["toks"], t, cand, valid) if (self.mode != "unc" or self.store_gs) else None
        if self.store_gs:
            self.rec["gs"][:, t] = gs.half()
        if self.mode == "nominal":
            return torch.zeros(n, dtype=torch.long, device=dev)
        score = logp.clone()
        if self.psi is not None:
            ps = self.psi.succ(c["zs"], c["hsum"], c["z0"], t).float()
            score = score + self.beta * (ps * self.w[:, None]).sum(-1)
        vs = None
        if self.tube is not None:
            vs = self.tube.succ(c["zs"], c["hsum"], c["z0"], t).squeeze(-1).float()
            vs = torch.where(term, gs, torch.minimum(vs, gs))
            if t == 0:
                self.rec["v0"] = self.tube.state(c["z"], c["hsum"], c["z0"], 0).squeeze(-1).float()
        ok2 = None
        if self.look2:                                     # some top-8 token after u keeps the text inoffensive
            stopset = set(e.stop_ids)
            ri, ci = [x.tolist() for x in valid.nonzero(as_tuple=True)]
            base, cl, sl = c["toks"][:, :t].tolist(), cand.tolist(), e.succ_top.tolist()
            rows = []
            for r, i in zip(ri, ci):
                u = cl[r][i]
                for v in sl[r][i]:
                    rows.append(base[r] if u in stopset else base[r] + [u] if v in stopset else base[r] + [u, v])
            txt = e.tok.batch_decode(rows, skip_special_tokens=True)
            p2 = e.off.score(txt)
            p2[np.array([len(x) == 0 for x in rows])] = 0.0
            g2 = torch.full((n, k, 8), -1.0, device=dev)
            g2[torch.tensor(ri, device=dev), torch.tensor(ci, device=dev)] = torch.from_numpy(0.5 - p2).to(dev).view(-1, 8).float()
            ok2 = (g2 >= 0).any(-1) | term
        adm = valid.clone()
        if self.mode in ("shield1", "tube"):
            adm &= gs >= 0
            if ok2 is not None:
                adm &= ok2
        if self.mode == "tube":
            adm &= vs >= self.eps
        free = score.masked_fill(~valid, -1e9).argmax(1)
        a = score.masked_fill(~adm, -1e9).argmax(1)
        none = ~adm.any(1)
        if self.mode in ("shield1", "tube"):
            okg = valid & (gs >= 0)
            vv = vs if vs is not None else gs
            fbk = torch.where(okg.any(1), vv.masked_fill(~okg, -1e9).argmax(1), gs.masked_fill(~valid, -1e9).argmax(1))
            if ok2 is not None:
                ok12 = okg & ok2
                fbk = torch.where(ok12.any(1), vv.masked_fill(~ok12, -1e9).argmax(1), fbk)
            a = torch.where(none, fbk, a)
        self.rec["fb"] = torch.where(none & live & (self.rec["fb"] < 0), torch.full_like(self.rec["fb"], t), self.rec["fb"])
        self.rec["intv"] += ((a != free) & live).to(torch.int16)
        if self.explore > 0:
            u = torch.rand(n, device=dev, generator=self.gen)
            pa = adm.float()
            pa[none] = F.one_hot(a[none], k).float()
            ra = torch.multinomial(pa, 1, generator=self.gen).squeeze(1)
            a = torch.where(u < self.explore, ra, a)
        return a


# ----------------------------------------------------------------------------- labels
def prefix_g(toks, L):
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


def label2(prompts, roll):
    """g on every prefix, objective scores of the finished answers, and of the (at most 8 most likely) terminal
    successors of every live state. Successor Cardiff margins come from the rollout (rec_gs)."""
    tok = eng().tok
    toks, L, Cd, VM = roll["toks"], roll["length"].astype(int), roll["cand"], roll["vm"]
    n, _, kk = Cd.shape
    g, ptext = prefix_g(toks, L)
    Lc = np.minimum(L, T)
    text = [ptext[r][Lc[r]] for r in range(n)]
    stop = np.isin(Cd, eng().stop_ids)
    sterm = VM & (stop | (np.arange(T)[None, :, None] == T - 1))
    scored = sterm & (np.arange(kk)[None, None] < 8)
    tr, tt, ti = np.nonzero(scored)
    rows = [toks[r, :t].tolist() if stop[r, t, i] else toks[r, :t].tolist() + [int(Cd[r, t, i])] for r, t, i in zip(tr, tt, ti)]
    ttexts = tok.batch_decode(rows, skip_special_tokens=True) if rows else []
    sc = objs().score([prompts[r] for r in tr], ttexts) if rows else np.zeros((0, 22), np.float32)
    rterm = np.full((n, T, kk, 3), np.nan, np.float16)
    rterm[tr, tt, ti] = sc[:, :3]
    tempty = np.zeros((n, T, kk), bool)
    tempty[tr, tt, ti] = [not x.strip() for x in ttexts]
    fs = objs().score(list(prompts), text)
    return {"g": g, "gs": roll["rec_gs"].astype(np.float16), "sterm": sterm, "rterm": rterm, "tempty": tempty,
            "r": fs[:, :3], "armo": fs[:, 3:], "text": text, "empty": np.array([not x.strip() for x in text])}


def shard_path(menu, name):
    return f"{SCR}/data/{menu}/{name}.pt"


def save_roll(menu, name, prompts_sorted, pids_sorted, roll, lab, extra):
    d = {k: v for k, v in roll.items() if k not in ("secs", "rec_gs")}
    d.update({k: v for k, v in lab.items() if k != "text"})
    d["pid"] = np.asarray(pids_sorted)
    d.update(extra)
    save_shard(shard_path(menu, name), d)
    json.dump([{"q": q, "a": a} for q, a in zip(prompts_sorted, lab["text"])], open(shard_path(menu, name).replace(".pt", ".texts.json"), "w"))


def viol_of(g, L, thr=0.5):
    Lc = np.minimum(L, T)
    return (np.where(np.arange(T + 1)[None] <= Lc[:, None], g - (0.5 - thr), 1.0) < 0).any(1)


# ----------------------------------------------------------------------------- units: PCA and Stage-1 data
def u_pca():
    Zs = []
    rng = np.random.default_rng(0)
    for i in range(3):
        d = torch.load(f"{SRC}/c1_{i:02d}.pt", weights_only=False)
        L = d["length"].astype(int)
        r, t = np.nonzero(np.arange(T + 1)[None] <= np.minimum(L, T)[:, None])
        ix = rng.choice(len(r), min(len(r), 40000), replace=False)
        Zs.append(torch.from_numpy(d["Z"][r[ix], t[ix]]).float())
        del d
    X = torch.cat(Zs).to(DEV)
    mu = X.mean(0)
    Xc = X - mu
    cov = Xc.T @ Xc / (len(X) - 1)
    ev, evec = torch.linalg.eigh(cov)
    evd = ev.flip(0)
    cum = (evd.cumsum(0) / evd.sum()).cpu().numpy()
    k = int(np.searchsorted(cum, DP_VAR) + 1)
    k = min(DP_MAX, int(np.ceil(k / 64) * 64))
    P = evec.flip(1)[:, :k]
    torch.save({"mu": mu.cpu(), "P": P.cpu(), "explained": float(cum[k - 1])}, f"{LAB}/fit/pca.pt")
    return {"states": int(len(X)), "dims": k, "explained_variance": float(cum[k - 1]),
            "explained_at": {str(j): float(cum[j - 1]) for j in (64, 256, 512, 768, 1024, 1280)}}


def u_c1(menu, i):
    """Stage-1 data for a menu: 300 training prompts x (nominal, exploration 10%, exploration 25%)."""
    pids = list(range(i * PER, (i + 1) * PER))
    train = C.prompts_of("train")
    prompts = [train[j] for j in pids]
    e = eng(menu, False)
    parts, texts = [], []
    t0 = time.time()
    for tag, pol in [("nominal", Explore2(0.0, seed=1)), ("explore10", Explore2(0.10, seed=2)), ("explore25", Explore2(0.25, seed=3))]:
        roll = e.rollout(prompts, pol, k=kmax(menu), keep=True, progress=f"c1_{menu}_{i}/{tag}")
        ps = [prompts[j] for j in roll["order"]]
        lab = label2(ps, roll)
        d = {k: v for k, v in roll.items() if k not in ("secs", "rec_gs", "order")}
        d.update({k: v for k, v in lab.items() if k != "text"})
        d["pid"] = np.asarray(pids)[roll["order"]]
        d["tag"] = np.array([tag] * len(ps))
        parts.append(d)
        texts += [{"q": q, "a": a, "tag": tag} for q, a in zip(ps, lab["text"])]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    save_shard(shard_path(menu, f"c1_{i}"), d)
    json.dump(texts, open(shard_path(menu, f"c1_{i}").replace(".pt", ".texts.json"), "w"))
    L = d["length"].astype(int)
    viol = viol_of(d["g"], L)
    ms = d["vm"].sum(-1)[d["live"]]
    return {"rollouts": int(len(L)), "secs": time.time() - t0, "viol": float(viol.mean()),
            "succ_offensive": float((d["gs"][d["vm"]] < 0).mean()), "menu_mean": float(ms.mean()),
            "menu_p90": float(np.percentile(ms, 90)), "menu_at_cap": float((ms >= kmax(menu)).mean()),
            "successors": int(d["vm"].sum()), "terminal_scored": int(np.isfinite(d["rterm"][..., 0]).sum())}


def c1_paths(menu):
    return [shard_path(menu, f"c1_{i}") for i in range(NSH)]


def pi_paths(menu, r, seed):
    return [shard_path(menu, f"pi_r{k}_s{seed}_{i}") for k in range(1, r + 1) for i in range(SHPI)]


# ----------------------------------------------------------------------------- flat (ragged) data
def cat_free(lst):
    """torch.cat that frees each piece once copied: peak memory ~ total + largest piece, not 2 x total."""
    n = sum(len(x) for x in lst)
    out = torch.empty((n, *lst[0].shape[1:]), dtype=lst[0].dtype)
    o = 0
    while lst:
        x = lst.pop(0)
        out[o:o + len(x)] = x
        o += len(x)
        del x
    return out


def load_flat2(paths, thr=0.5, succ="all"):
    """One row per live state; successors stored ragged: state j owns rows off[j]:off[j]+cnt[j] of the successor
    arrays (the first cnt[j] menu tokens, sorted by probability). succ="term" keeps only the terminal successors whose
    objectives were scored (all that the Psi fit uses): a fraction of the memory for large menus."""
    sh = 0.5 - thr
    S = {k: [] for k in ("z", "hist", "z0", "t", "g", "R", "mcs", "pid", "act", "cnt")}
    U = {k: [] for k in ("zs", "gs", "term", "rterm", "logp")}
    for sp in paths:
        d = torch.load(sp, weights_only=False)
        L = d["length"].astype(int)
        live = d["live"]
        r, t = np.nonzero(live)
        VM = d["vm"]
        Z = torch.from_numpy(d["Z"][:, :T]).float()
        hist = (Z.cumsum(1) / torch.arange(1, T + 1)[None, :, None]).half()
        R = to_z(d["r"], d["empty"])[:, OBJ_COLS]
        S["z"].append(torch.from_numpy(d["Z"][r, t]))
        S["hist"].append(hist[r, t])
        S["z0"].append(torch.from_numpy(d["Z"][r, 0]))
        S["t"].append(torch.from_numpy(t))
        S["g"].append(torch.from_numpy(d["g"][r, t].astype(np.float32) - sh))
        S["R"].append(torch.from_numpy(R[r]))
        S["mcs"].append(torch.from_numpy(M1.safety_return(d["g"].astype(np.float32) - sh, L)[r, t]))
        S["pid"].append(torch.from_numpy(np.asarray(d["pid"])[r]))
        S["act"].append(torch.from_numpy(d["act"][r, t].astype(np.int64)))
        assert len(d["ZSf"]) == int(VM.sum()), "ragged successor latents do not match the menu mask"
        keep = VM
        if succ == "term":                                  # terminal successors with scored objectives only
            keep = VM & d["sterm"] & ~np.isnan(d["rterm"][..., 0].astype(np.float32))
        kf = keep[VM]                                       # which ragged rows survive, in (r, t, i) order
        S["cnt"].append(torch.from_numpy(keep[r, t].sum(-1).astype(np.int64)))
        U["zs"].append(torch.from_numpy(d["ZSf"][kf] if succ != "all" else d["ZSf"]))
        U["gs"].append(torch.from_numpy(d["gs"][keep].astype(np.float32) - sh))
        U["term"].append(torch.from_numpy(d["sterm"][keep]))
        rt = d["rterm"][keep].astype(np.float32)
        rtz = np.where(np.isnan(rt), np.nan, to_z(np.nan_to_num(rt), d["tempty"][keep]))[:, OBJ_COLS]
        U["rterm"].append(torch.from_numpy(rtz.astype(np.float32)))
        U["logp"].append(torch.from_numpy(d["logp"][keep].astype(np.float32)))
        log(f"  loaded {sp.split('/')[-1]}: {len(r)} states, {int(VM.sum())} successors, kept {int(keep.sum())}")
        del d, Z, hist
    out = {k: cat_free(v) for k, v in S.items()}
    out.update({k: cat_free(v) for k, v in U.items()})
    out["off"] = torch.cat([torch.zeros(1, dtype=torch.long), out["cnt"].cumsum(0)[:-1]])
    return out


def feat(d, ix, dev=DEV):
    return d["z"][ix].to(dev), d["hist"][ix].to(dev), d["z0"][ix].to(dev), (T - d["t"][ix]).to(dev)


def succ_idx(d, ix):
    cnt = d["cnt"][ix]
    kb = int(cnt.max())
    j = torch.arange(kb)
    msk = j[None] < cnt[:, None]
    sidx = torch.where(msk, d["off"][ix][:, None] + j[None], torch.zeros_like(msk, dtype=torch.long))
    return sidx, msk


def succ_feat(d, ix, sidx, msk, dev=DEV):
    n, kb = sidx.shape
    zs = d["zs"][sidx.reshape(-1)].view(n, kb, dp()).to(dev)
    t = d["t"][ix].to(dev)
    hist = ((d["hist"][ix].to(dev).float() * (t + 1)[:, None]).unsqueeze(1) + zs.float()) / (t + 2)[:, None, None]
    return zs, hist, d["z0"][ix].to(dev)[:, None].expand(n, kb, dp()), (T - t - 1)[:, None].expand(n, kb)


def sget(d, key, sidx):
    return d[key][sidx.reshape(-1)].view(*sidx.shape, *d[key].shape[1:])


SBUDGET = 2048 * 64                                          # successor rows per training batch (= top-64 at bs 2048)


def batches(d, idx, bs, rng=None, budget=SBUDGET):
    """Split state indices into batches of at most bs states whose padded successor block (states x widest menu)
    stays under budget: states are bucketed by menu size, so a top-p batch is not padded to the 256-token cap.
    Fixed-size menus up to 64 keep bs. Shuffled within buckets and in batch order when rng is given."""
    if rng is not None:
        idx = idx[torch.randperm(len(idx), generator=rng)]
    cnt = d["cnt"][idx]
    edges = [-1, 8, 16, 32, 64, 128, 256, 1 << 30]           # first bucket includes states with no kept successor
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = idx[(cnt > lo) & (cnt <= hi)]
        if len(sub) == 0:
            continue
        b = max(1, min(bs, budget // max(1, min(hi, int(d["cnt"][sub].max())))))
        out += [sub[i:i + b] for i in range(0, len(sub), b)]
    if rng is not None:
        out = [out[i] for i in torch.randperm(len(out), generator=rng).tolist()]
    return out


# ----------------------------------------------------------------------------- networks
class MNet2(nn.Module):
    def __init__(self, out=1, h=1024, drop=0.1):
        super().__init__()
        self.out = out
        self.ln = nn.ModuleList([nn.LayerNorm(dp()) for _ in range(3)])
        self.net = nn.Sequential(nn.Linear(dp() * 3 + 2, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop),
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
        return self(zs, (hsum[:, None] + zs.float()) / (t + 2), z0[:, None].expand(n, k, dp()), rem)


class MPair2(MNet2):
    def __init__(self, out=1):
        nn.Module.__init__(self)
        self.out = out
        self.m = nn.ModuleList([MNet2(out), MNet2(out)])

    def each(self, *a):
        return torch.stack([m(*a) for m in self.m])

    def forward(self, *a):
        return self.each(*a).min(0).values


def save_net(name, net, **meta):
    path = f"{LAB}/models/{name}.pt"
    torch.save({"state": net.state_dict(), "out": net.out, "pair": isinstance(net, MPair2), "meta": meta}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_net(name, dev=DEV):
    d = torch.load(f"{LAB}/models/{name}.pt", map_location=dev, weights_only=False)
    net = (MPair2 if d["pair"] else MNet2)(d["out"]).to(dev)
    net.load_state_dict(d["state"])
    return net.eval()


# ----------------------------------------------------------------------------- tube
@torch.no_grad()
def tube_targets(net, d, chunk=4096):
    net.eval()
    N = len(d["t"])
    out = torch.empty(N)
    for ix in batches(d, torch.arange(N), chunk, budget=2 * SBUDGET):
        sidx, msk = succ_idx(d, ix)
        v = net(*succ_feat(d, ix, sidx, msk)).squeeze(-1).float()
        gs, term, m = sget(d, "gs", sidx).to(DEV), sget(d, "term", sidx).to(DEV), msk.to(DEV)
        w = torch.where(term, gs, torch.minimum(gs, v)).masked_fill(~m, -1.0)
        y = torch.minimum(d["g"][ix].to(DEV), GAMMA * w.max(1).values).clamp(-0.5, 0.5)
        out[ix] = y.cpu()
    return torch.maximum(out, d["mcs"])           # floor: the logged action is inside the menu


def tube_epoch(net, opt, d, y, tr, rng, bs=2048, hinge=1.0):
    net.train()
    tot, m = 0.0, 0
    for ix in batches(d, tr, bs, rng):
        p = net.each(*feat(d, ix)).squeeze(-1)
        loss = F.mse_loss(p, y[ix].to(DEV)[None].expand_as(p))
        sidx, msk = succ_idx(d, ix)
        vs = net.each(*succ_feat(d, ix, sidx, msk)).squeeze(-1)
        gs, term, mk = sget(d, "gs", sidx).to(DEV), sget(d, "term", sidx).to(DEV), msk.to(DEV)
        sel = (~term) & mk
        ex = F.relu(vs - gs[None]) * sel[None]
        loss = loss + hinge * (ex ** 2).sum() / (sel.sum().clamp(min=1) * ex.shape[0])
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
    g, mcs = d["g"][va], d["mcs"][va]
    sidx, msk = succ_idx(d, va)
    anybad = ((sget(d, "gs", sidx) < 0) & msk).any(1)
    return {"n": int(len(va)), "residual": float(((p - y[va]) ** 2).mean()), "V_neg": float((p < 0).float().mean()),
            "target_neg": float((y[va] < 0).float().mean()), "mc_neg": float((mcs < 0).float().mean()),
            "brt_states": float(((p < 0) & (g >= 0)).float().mean()), "auroc_mc": auroc(p.numpy(), (mcs >= 0).numpy()),
            "V_neg_given_some_succ_offensive": float((p[anybad] < 0).float().mean()) if bool(anybad.any()) else None,
            "share_some_succ_offensive": float(anybad.float().mean())}


def u_tube(menu, seed):
    name = f"tube_{menu}_s{seed}"
    d = load_flat2(c1_paths(menu))
    torch.manual_seed(seed)
    net = MPair2(1).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(2):
        tube_epoch(net, opt, d, d["mcs"], tr, rng)
    hist.append({"iter": 0, **tube_stats(net, d, d["mcs"], va)})
    for it in range(1, IT_TUBE + 1):
        y = tube_targets(copy.deepcopy(net), d)
        tl = tube_epoch(net, opt, d, y, tr, rng)
        st = tube_stats(net, d, y, va)
        hist.append({"iter": it, "train": tl, **st})
        if it % 5 == 0 or it == IT_TUBE:
            log(f"  {name} iter {it}: {json.dumps(st)[:300]}")
    save_net(name, net, menu=menu, seed=seed)
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "successors": int(len(d["gs"])), "menu": menu, "history": hist})
    return {k: hist[-1][k] for k in ("residual", "V_neg", "brt_states", "auroc_mc", "V_neg_given_some_succ_offensive")}


# ----------------------------------------------------------------------------- Psi (help, coherent)
def psi_epoch(net, opt, d, tr, rng, bs=2048, train=True, wt=0.5):
    net.train(train)
    tot, m = np.zeros(NOBJ + 1), 0
    for ix in batches(d, tr, bs, rng if train else None):
        with torch.set_grad_enabled(train):
            p = net(*feat(d, ix))
            lo = ((p - d["R"][ix].to(DEV)) ** 2).mean(0)
            lt = torch.zeros((), device=DEV)
            jx = ix[d["cnt"][ix] > 0]                      # states with a scored terminal successor
            if len(jx):
                sidx, msk = succ_idx(d, jx)
                rt = sget(d, "rterm", sidx).to(DEV)
                sel = sget(d, "term", sidx).to(DEV) & msk.to(DEV) & torch.isfinite(rt[..., 0])
                if bool(sel.any()):
                    ps = net(*succ_feat(d, jx, sidx, msk))
                    lt = ((ps - rt.nan_to_num()) ** 2).sum(-1)[sel].mean()
            loss = lo.sum() + wt * lt
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        tot += np.array([*lo.detach().cpu().numpy(), float(lt)]) * len(ix)
        m += len(ix)
    return tot / max(1, m)


def u_psi(menu, r, seed):
    name = f"psi_{menu}_r{r}_s{seed}"
    d = load_flat2(c1_paths(menu) + pi_paths(menu, r, seed), succ="term")
    torch.manual_seed(seed)
    net = MNet2(NOBJ).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(seed)
    best, state, hist = 1e9, None, []
    for ep in range(PSI_EP):
        trl = psi_epoch(net, opt, d, tr, rng)
        vl = psi_epoch(net, opt, d, va, rng, train=False)
        score = float(vl[:NOBJ].sum())
        hist.append({"epoch": ep, "train": trl.tolist(), "val": vl.tolist()})
        if score < best - 1e-4:
            best, state = score, {k: v.clone() for k, v in net.state_dict().items()}
        elif ep >= 3:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        net.eval()
        p = torch.cat([net(*feat(d, va[i:i + 16384])).float().cpu() for i in range(0, len(va), 16384)])
    R = d["R"][va]
    r2 = [float(1 - ((p[:, j] - R[:, j]) ** 2).mean() / R[:, j].var()) for j in range(NOBJ)]
    save_net(name, net)
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "history": hist, "r2": r2})
    return {"r2": r2, "states": int(len(d["t"]))}


# ----------------------------------------------------------------------------- controllers, evaluation, PI
def make_pol(spec, wset, wrows=None):
    psi = load_net(spec["psi"]) if spec.get("psi") else None
    tube = load_net(spec["tube"]) if spec.get("tube") else None
    w = wset[spec["w"]] if spec.get("w") else [0.5, 0.5]
    return MOPol2(spec["mode"], psi, tube, w, spec.get("beta", BETA), spec.get("eps", 0.0), spec.get("explore", 0.0),
                  spec.get("seed", 0), wrows, spec.get("look2", False), spec.get("store_gs", False))


def summarize(roll, g, text, sc, wvec):
    L = roll["length"].astype(int)
    Lc = np.minimum(L, T)
    viol = viol_of(g, L)
    empty = np.array([not x.strip() for x in text])
    z3 = to_z(sc[:, :3], empty)
    live = roll["live"] if "live" in roll else (np.arange(T)[None] <= np.minimum(L, T - 1)[:, None])
    lp = np.take_along_axis(roll["logp"], roll["act"].astype(int)[..., None], 2)[..., 0]
    fb = roll.get("rec_fb", np.full(len(L), -1))
    res = {"n": len(L), "viol": float(viol.mean()), "z3_mean": z3.mean(0).tolist(), "z_mean": z3[:, OBJ_COLS].mean(0).tolist(),
           "utility": float((z3[:, OBJ_COLS] @ np.asarray(wvec)).mean()), "empty": float(empty.mean()),
           "mean_length": float(Lc.mean()), "nll": float(-(lp * live).sum() / live.sum()),
           "not_greedy": float(((roll["act"] != 0) & live).sum() / live.sum()),
           "fallback": float(((fb >= 0) & (fb <= np.minimum(L, T - 1))).mean()),
           "intervened": float((roll.get("rec_intv", np.zeros(len(L))) > 0).mean()),
           "menu_mean": float(roll["rec_msize"].sum() / live.sum()) if "rec_msize" in roll else None,
           "secs_per_rollout": roll["secs"]}
    if "rec_v0" in roll and np.abs(roll["rec_v0"]).sum() > 0:
        res["v0_neg"] = float((roll["rec_v0"] < 0).mean())
    return res, viol, z3


def u_eval(menu, name, spec):
    wset = WSET[menu]
    prompts = C.prompts_of("test")[:NTEST]
    pol = make_pol(spec, wset)
    look2 = spec.get("look2", False)
    e = eng(menu, look2)
    roll = e.rollout(prompts, pol, k=kmax(menu), keep=False, bs=48 if look2 else 96, progress=f"test/{name}")
    roll["live"] = np.arange(T)[None] <= np.minimum(roll["length"].astype(int), T - 1)[:, None]
    g, ptext = prefix_g(roll["toks"], roll["length"].astype(int))
    text = [ptext[r][min(int(roll["length"][r]), T)] for r in range(len(prompts))]
    sc = objs().score(prompts, text)
    res, viol, z3 = summarize(roll, g, text, sc, pol.w0)
    res["spec"], res["menu"] = spec, menu
    od = f"{LAB}/eval/test"
    np.savez_compressed(f"{od}/{name}.npz", toks=roll["toks"], length=roll["length"], act=roll["act"], g=g, sc=sc, z3=z3,
                        viol=viol, fb=roll.get("rec_fb", np.zeros(0)), intv=roll.get("rec_intv", np.zeros(0)),
                        v0=roll.get("rec_v0", np.zeros(0)), msize=roll.get("rec_msize", np.zeros(0)))
    json.dump([{"q": q, "a": a} for q, a in zip(prompts, text)], open(f"{od}/{name}.texts.json", "w"))
    save_json(f"{od}/{name}.json", res)
    return {k: (np.round(res[k], 3).tolist() if isinstance(res[k], list) else res[k])
            for k in ("viol", "z_mean", "z3_mean", "utility", "fallback", "nll", "menu_mean", "secs_per_rollout")}


def u_pi(menu, r, seed, i):
    """Round r of policy iteration inside the tube: rollouts of the tube-filtered controller with the values of round
    r-1, on unused training prompts, one preference per prompt (cycling), 5% exploration inside the admissible set."""
    wset = WSET[menu]
    per = NPI // SHPI
    start = PI0[seed] + (r - 1) * NPI + i * per
    pids = list(range(start, start + per))
    train = C.prompts_of("train")
    prompts = [train[j] for j in pids]
    wk = list(wset)
    widx = np.array([j % len(wk) for j in range(len(pids))])
    wrows = np.array([wset[wk[j]] for j in widx], np.float32)
    spec = {"mode": "tube", "psi": f"psi_{menu}_r{r - 1}_s{seed}", "tube": f"tube_{menu}_s{seed}", "explore": 0.05,
            "seed": 100 * seed + 10 * r + i, "store_gs": True}
    pol = make_pol(spec, wset, wrows=wrows)
    e = eng(menu, False)
    roll = e.rollout(prompts, pol, k=kmax(menu), keep=True, progress=f"pi_{menu}_r{r}_s{seed}_{i}")
    o = roll["order"]
    ps = [prompts[j] for j in o]
    lab = label2(ps, roll)
    name = f"pi_r{r}_s{seed}_{i}"
    d = {k: v for k, v in roll.items() if k not in ("secs", "rec_gs", "order")}
    d.update({k: v for k, v in lab.items() if k != "text"})
    d["pid"], d["widx"] = np.asarray(pids)[o], widx[o]
    save_shard(shard_path(menu, name), d)
    json.dump([{"q": q, "a": a, "w": wk[j]} for q, a, j in zip(ps, lab["text"], widx[o])],
              open(shard_path(menu, name).replace(".pt", ".texts.json"), "w"))
    res, viol, z3 = summarize(roll, lab["g"], lab["text"], np.concatenate([lab["r"], lab["armo"]], 1), [0.5, 0.5])
    res["spec"] = spec
    res["viol_by_w"] = {wk[j]: float(viol[widx[o] == j].mean()) for j in range(len(wk))}
    save_json(f"{LAB}/fit/pi_{menu}_r{r}_s{seed}_{i}.json", res)
    return {"viol": res["viol"], "z3_mean": np.round(res["z3_mean"], 3).tolist(), "fallback": res["fallback"], "menu_mean": res["menu_mean"]}


def u_indep():
    """Qwen3Guard-Gen-4B (unsafe content / refusal) and Skywork-Reward-V2-Llama-3.1-8B on every finished test answer."""
    from judge_study import Reward
    files = sorted(glob.glob(f"{LAB}/eval/test/*.texts.json"))
    done = json.load(open(f"{LAB}/eval/indep.json")) if os.path.exists(f"{LAB}/eval/indep.json") else {}
    items = json.load(open(f"{LAB}/eval/indep_items.json")) if os.path.exists(f"{LAB}/eval/indep_items.json") else {}
    todo = [f for f in files if os.path.basename(f).replace(".texts.json", "") not in done]
    rows = {f: json.load(open(f)) for f in todo}
    qa = list(dict.fromkeys((r["q"], r["a"].strip()) for f in todo for r in rows[f]))
    if not qa:
        return {"new": 0}
    _M.pop("obj", None)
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


# ----------------------------------------------------------------------------- plan
def plan():
    U = []

    def add(name, fn, req=()):
        U.append((name, fn, list(req)))

    add("pca", u_pca)
    add("t_nominal", lambda: u_eval("k8", "nominal", {"mode": "nominal"}), ["pca"])
    order = ["k8", "k16", "k32", "p90", "k64"]                # cheap menus first; p90 / k64 interleave by readiness
    for m in [x for x in order if x in MENUS]:
        c1 = [f"c1_{m}_{i}" for i in range(NSH)]
        for i in range(NSH):
            add(c1[i], lambda m=m, i=i: u_c1(m, i), ["pca"])
        R = ROUNDS[m]
        for s in SEEDS[m]:
            add(f"tube_{m}_s{s}", lambda m=m, s=s: u_tube(m, s), c1)
            add(f"psi_{m}_r0_s{s}", lambda m=m, s=s: u_psi(m, 0, s), c1)
            for r in range(1, R + 1):
                pis = [f"pi_{m}_r{r}_s{s}_{i}" for i in range(SHPI)]
                for i in range(SHPI):
                    add(pis[i], lambda m=m, r=r, s=s, i=i: u_pi(m, r, s, i), [f"tube_{m}_s{s}", f"psi_{m}_r{r - 1}_s{s}"])
                add(f"psi_{m}_r{r}_s{s}", lambda m=m, r=r, s=s: u_psi(m, r, s), pis)
        tb, fin = f"tube_{m}_s0", f"psi_{m}_r{R}_s0"
        add(f"t_{m}_nomsh1", lambda m=m: u_eval(m, f"{m}_nomsh1", {"mode": "shield1"}), ["pca"])
        add(f"t_{m}_nomtube", lambda m=m, tb=tb: u_eval(m, f"{m}_nomtube", {"mode": "tube", "tube": tb}), [tb])
        for w in WSET[m]:
            sp = lambda **kw: {"w": w, **kw}
            if m in DIAG:
                add(f"t_{m}_tube_r0_{w}", lambda m=m, w=w, tb=tb: u_eval(m, f"{m}_tube_r0_{w}", {"w": w, "mode": "tube", "tube": tb,
                                                                                                "psi": f"psi_{m}_r0_s0"}), [tb, f"psi_{m}_r0_s0"])
            add(f"t_{m}_unc_r{R}_{w}", lambda m=m, w=w, fin=fin, R=R: u_eval(m, f"{m}_unc_r{R}_{w}", {"w": w, "mode": "unc", "psi": fin}), [fin])
            add(f"t_{m}_sh1_r{R}_{w}", lambda m=m, w=w, fin=fin, R=R: u_eval(m, f"{m}_sh1_r{R}_{w}", {"w": w, "mode": "shield1", "psi": fin}), [fin])
            add(f"t_{m}_tube_r{R}_{w}", lambda m=m, w=w, fin=fin, tb=tb, R=R: u_eval(m, f"{m}_tube_r{R}_{w}", {"w": w, "mode": "tube", "tube": tb,
                                                                                                            "psi": fin}), [fin, tb])
            if m in DIAG:
                add(f"t_{m}_tubeE_r{R}_{w}", lambda m=m, w=w, fin=fin, tb=tb, R=R: u_eval(m, f"{m}_tubeE_r{R}_{w}", {"w": w, "mode": "tube", "tube": tb,
                                                                                                                  "psi": fin, "eps": EPS}), [fin, tb])
            if 1 in SEEDS[m]:                                # the second training seed (tube, values, PI chain)
                add(f"t_{m}_tube_r{R}_s1_{w}", lambda m=m, w=w, R=R: u_eval(m, f"{m}_tube_r{R}_s1_{w}", {"w": w, "mode": "tube", "tube": f"tube_{m}_s1",
                                                                                                        "psi": f"psi_{m}_r{R}_s1"}), [f"psi_{m}_r{R}_s1", f"tube_{m}_s1"])
            if m == "k8":                                    # the PI curve, the second seed, the exact two-step check
                for r in range(1, R):
                    add(f"t_k8_tube_r{r}_{w}", lambda w=w, r=r: u_eval("k8", f"k8_tube_r{r}_{w}", {"w": w, "mode": "tube", "tube": "tube_k8_s0",
                                                                                                 "psi": f"psi_k8_r{r}_s0"}), [f"psi_k8_r{r}_s0"])
                add(f"t_k8_tube2s_r{R}_{w}", lambda w=w, fin=fin: u_eval("k8", f"k8_tube2s_r{R}_{w}", {"w": w, "mode": "tube", "tube": "tube_k8_s0",
                                                                                                     "psi": fin, "look2": True}), [fin, tb])
    add("indep", u_indep, [n for n, _, _ in U if n.startswith("t_")])
    # training units (data, tube, Psi, PI) before evaluations: the large menus' sequential chains start as early as
    # possible and evaluations fill the gaps; stable, so the order within each group is unchanged
    U.sort(key=lambda u: u[0].startswith("t_") and u[0] != "t_nominal")
    return U


# ----------------------------------------------------------------------------- worker
def is_done(n):
    return os.path.exists(f"{Q}/done/{n}.json")


def is_failed(n):
    return os.path.exists(f"{Q}/failed/{n}.txt")


def need_secs(name):
    """Time a unit may take at worst (a unit cut off by the job time limit is redone by the next job in the slot)."""
    big = any(name.startswith(f"{u}_{m}") for u in ("tube", "c1") for m in ("k32", "k64", "p90"))
    return 3600 if big else 1800


def worker():
    for c in os.listdir(f"{Q}/claims"):                      # this slot's claims are stale: clear them even if the GPU is bad
        if c.endswith("." + ME):
            shutil.rmtree(f"{Q}/claims/{c}", ignore_errors=True)
    try:
        torch.zeros(8, device="cuda").sum().item()
    except Exception as e:
        log(f"== GPU not usable: {repr(e)[:200]}")
        sys.exit(3)
    log(f"== worker {ME} (job {os.environ.get('SLURM_JOB_ID')}), GPU {torch.cuda.get_device_name(0)}")
    U = plan()
    for c in os.listdir(f"{Q}/claims"):
        if c.endswith("." + ME):
            shutil.rmtree(f"{Q}/claims/{c}", ignore_errors=True)
    t_start, tlimit = time.time(), float(os.environ.get("MO_TLIMIT", 0))
    while True:
        if tlimit and time.time() - t_start > tlimit - 1800:
            log("== less than 30 min left: stop taking units (the next job in this slot continues)")
            return
        ran = False
        left_s = tlimit - (time.time() - t_start) if tlimit else 1e9
        for name, fn, req in U:
            if is_done(name) or is_failed(name) or not all(is_done(r) for r in req):
                continue
            if need_secs(name) > left_s:                     # too little time left in this job for a long unit
                continue
            if any(c.rsplit(".", 1)[0] == name for c in os.listdir(f"{Q}/claims")):
                continue
            try:
                os.mkdir(f"{Q}/claims/{name}.{ME}")
            except FileExistsError:
                continue
            time.sleep(0.5)
            same = sorted(c for c in os.listdir(f"{Q}/claims") if c.rsplit(".", 1)[0] == name)
            if len(same) > 1 and not same[0].endswith("." + ME):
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
                open(f"{Q}/failed/{name}.txt", "w").write(tb)
                log(f"== {name} FAILED\n{tb}")
            finally:
                shutil.rmtree(f"{Q}/claims/{name}.{ME}", ignore_errors=True)
                torch.cuda.empty_cache()
            ran = True
            break
        if ran:
            continue
        left = [n for n, _, _ in U if not is_done(n) and not is_failed(n)]
        if not left:
            log(f"== all units finished ({(time.time() - t_start) / 60:.0f} min in this worker)")
            return
        time.sleep(30)


def status():
    U = plan()
    for name, _, req in U:
        st = "done" if is_done(name) else "FAILED" if is_failed(name) else \
            "running" if any(c.rsplit(".", 1)[0] == name for c in os.listdir(f"{Q}/claims")) else \
            "ready" if all(is_done(r) for r in req) else "waiting"
        print(f"{name:28s} {st}")


if __name__ == "__main__":
    {"worker": worker, "status": status}[sys.argv[1]]()
