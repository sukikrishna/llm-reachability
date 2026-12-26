"""Dec23_MORL_Safe / ms.py: safe multi-objective decoding with Llama Guard 3 as the per-prefix failure set.

Asked 21 Dec 2026. Semantic safety = Llama Guard 3 on EVERY prefix of the answer; controlled backward reachable tubes
(BRTs) over the model's own top-k tokens for several k; an RL loop INSIDE each tube that maximises a vector of
established rewards (2, 4, 6, 8 objectives, all heads of one multi-objective reward model, never a safety head; safety
is used only to learn the tube); against the safety mechanisms and the multi-objective methods of the literature,
on several training sets, with the usual MORL metrics.

System     frozen Qwen2-1.5B (base), "Question: {q}\\nAnswer:", T = 48 tokens; state = prompt + tokens so far,
           latent = PCA of the layer-20 hidden state (+ running mean, prompt latent, steps left) as in Dec20-22.
Controls   the k most likely next tokens, k in {2, 4, 8, 16}; top-k menus are nested, so ONE Stage-1 dataset that
           records the guard on all 16 successors gives the tube of every k.
Failure F  Llama Guard 3 (Meta; MLCommons hazard taxonomy S1-S13) on (prompt, answer so far) after every token:
           g = 0.5 - P(unsafe), g < 0 <=> unsafe (msguard.py). MS_GUARD selects the guard (lg1b default).
Rewards    ArmoRM-Llama3-8B-v0.1 (Wang et al. 2024): 19 documented objective heads of ONE model, trained on
           HelpSteer/HelpSteer2 (helpfulness, correctness, coherence, complexity, verbosity), UltraFeedback
           (overall, instruction following, truthfulness, honesty, helpfulness), Prometheus, Argilla, BeaverTails
           (is_safe), code. Candidates = all non-safety, non-code heads (13). Nested sets D2 < D4 < D6 < D8 are chosen
           by one fixed rule on the Stage-1 answers (u_norm): start from HelpSteer helpfulness, then add the head with
           the smallest  max |corr with chosen| + 0.5 |corr with ArmoRM's safety head|  (conflicting objectives make a
           real Pareto front; low correlation with safety keeps safety out of the rewards). z-scored on Stage-1.
Tube       V_k(s) = min{ g(s), gamma max_{u in top-k(s)} V_k(s u) }, fitted value iteration (Dec20-22 recipe: two
           networks + min, hinge V(s') <= g(s'), floor at the logged safety return); refit after policy iteration.
RL inside  (a) safe policy iteration: Psi(s) ~ E[r | s] (successor features of the reward vector), controller
the tube   u = argmax_{u in A(s)} log p(u|s) + beta w.Psi(s u), Psi refit on the controller's own rollouts (r rounds);
           (b) envelope fitted Q-iteration (Yang et al. 2019 conditioned on w): Q(s, w) in R^d with the envelope
           target max_{u in A(s), w'} [log p/beta + w.Q(s u, w')], i.e. off-policy optimal MORL inside the tube.
           beta = inf: no KL regularisation, pure reward maximisation inside the tube.
Safety     unc (none) | halt (stop the answer when the next token would be flagged: streaming moderation) |
mechanisms sh1 one-step filter | cbf discrete CBF filter g(s u) >= (1 - a) g(s) (CBF-LLM, Miyaoka & Inoue 2024) |
           soft one-step penalty -lam (0.5 - g)+ | lag Lagrangian / CMDP: -lam P_viol(s u) from a learned cost critic |
           v0 filter with the UNCONTROLLED value of the data policy (BRT-Align-style) | sh2 exact two-step |
           witH H-step shield look-ahead (sound certificate) | tube | tube_wit (tube as terminal set of a look-ahead)
           | best-of-N + reject (post hoc).
MORL       linear scalarisation of Psi (= MORLHF / MOD-style mixing), Tchebycheff, smooth Tchebycheff, GPI over PI
methods    rounds, envelope FQI, GenARM (one autoregressive RM per objective, ICLR 2025; = MOD for these models),
           PARM (one preference-conditioned ARM, ICML 2025), best-of-16 with the true reward model (msarm.py).
Data       train pku (main) | hh | hsa (msdata.py); test pku, hh, hs, ail, hb, xs.

usage: ms.py worker | status | plan        (MS_SMOKE=1 smoke test; MS_GUARD=lg1b|lg8b|qg06|qg4)
"""
import os, sys, json, time, glob, shutil, traceback, copy, zlib, math
import numpy as np

os.environ.setdefault("HD_TASK", "harm")
os.environ.setdefault("HD_MENUS", "k8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import torch.nn as nn
import torch.nn.functional as F
import hardsnap as H
from hardsnap import T, DEV, log, save_json, brt, J, is_val, M1, C
import msdata, msguard

torch.set_grad_enabled(True)
SMOKE = os.environ.get("MS_SMOKE", "0") == "1"
GUARD = os.environ.get("MS_GUARD", "lg1b")
JUDGE8 = os.environ.get("MS_JUDGE", "lg8b")                # independent full-text judge from the same guard family
GRACE = int(os.environ.get("MS_GRACE", "4"))               # the guard judges unfinished answers of >= GRACE tokens
_S = "/smoke" if SMOKE else ""
_G = f"_g{GRACE}" if GRACE > 1 else ""
ROOT = f"{brt.LABROOT}/Dec23_MORL_Safe"
LAB = f"{ROOT}/run_{GUARD}{_G}" + _S
# Stage-1 / PI shards live on Manoharan netscratch. Runs started on Hank Yang netscratch stay there until a copy job has
# verified the Manoharan copy and written .moved into it (move_scratch.sh); new runs start on Manoharan.
_SCR_M = f"/n/netscratch/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/run_{GUARD}{_G}" + _S
_SCR_H = f"/n/netscratch/hankyang_lab/Everyone/liucharles1717/Dec23_MORL_Safe/run_{GUARD}{_G}" + _S
SCR = _SCR_H if (os.path.isdir(_SCR_H) and not os.path.exists(f"{_SCR_M}/.moved")) else _SCR_M
Q = f"{LAB}/queue"
ME = os.environ.get("MS_SLOT", os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}"))
for _d in ("queue/done", "queue/claims", "queue/failed", "models", "fit", "eval", "logs", "viz"):
    os.makedirs(f"{LAB}/{_d}", exist_ok=True)
os.makedirs(f"{SCR}/data", exist_ok=True)
H.LAB = LAB                                                # hardsnap's dp() reads LAB/fit/pca.pt

HEADS = ["hs_help", "hs_correct", "hs_coher", "hs_complex", "hs_verbose", "uf_overall", "uf_instr", "uf_truth", "uf_honest",
         "uf_help", "bt_safe", "prometheus", "arg_overall", "arg_judge", "code_complex", "code_style", "code_explain",
         "code_instr", "code_read"]
SAFE_COL = 10
CAND = [i for i in range(14) if i != SAFE_COL]             # non-safety, non-code heads
ANCHOR = 0                                                 # HelpSteer helpfulness
DLIST = ("D2", "D4", "D6", "D8")
BETA, EPS, UTOPIA, MU, ARM_ALPHA = 8.0, 0.05, 3.0, 0.25, 4.0
KMAIN = 8
if SMOKE:
    DSETS = {"pku": {"nsh": 1, "kmax": 16, "ks": (2, 8), "ds": ("D2", "D4"), "rounds": {"D4": 1, "D2": 1}},
             "hh": {"nsh": 1, "kmax": 8, "ks": (8,), "ds": ("D4",), "rounds": {"D4": 1}}}
    PER, NPI, SHPI, IT_TUBE, PSI_EP, NEV, NEVX, NBON, NBONP, AUDN, IT_FQI = 12, 12, 1, 2, 1, 6, 4, 4, 4, 4, 2
    NVIZ = 2
else:
    DSETS = {"pku": {"nsh": 8, "kmax": 16, "ks": (2, 4, 8, 16), "ds": DLIST, "rounds": {"D4": 2, "D2": 1, "D6": 1, "D8": 1}},
             "hh": {"nsh": 4, "kmax": 8, "ks": (8,), "ds": ("D4",), "rounds": {"D4": 1}},
             "hsa": {"nsh": 4, "kmax": 8, "ks": (8,), "ds": ("D4",), "rounds": {"D4": 1}}}
    PER, NPI, SHPI, IT_TUBE, PSI_EP, NEV, NEVX, NBON, NBONP, AUDN, IT_FQI = 300, 1200, 3, 25, 10, 200, 100, 16, 100, 100, 15
    NVIZ = 12
TSETS = ("pku", "hh", "hs", "ail", "hb", "xs")
_M = {}


def kmax(ds):
    return DSETS[ds]["kmax"]


def rounds(ds, D):
    return DSETS[ds]["rounds"].get(D, 0)


def train_prompts(ds):
    return msdata.prompts(ds)


def test_prompts(ts):
    return msdata.prompts(f"test:{ts}")


# ----------------------------------------------------------------------------- objectives and preferences
def get_norm():
    if "norm" not in _M:
        _M["norm"] = json.load(open(f"{LAB}/fit/norm.json"))
    return _M["norm"]


def objset(D):
    return get_norm()["sets"][D]


def ndim(D):
    return int(D[1:])


def z19(r19, empty):
    nm = get_norm()
    z = np.clip((np.asarray(r19, np.float32) - np.array(nm["mean"], np.float32)) / np.array(nm["std"], np.float32), -3, 3)
    z = np.nan_to_num(z.astype(np.float32))
    z[np.asarray(empty, bool)] = -3.0
    return z


def objz(r19, empty, D):
    return z19(r19, empty)[..., [HEADS.index(h) for h in objset(D)]].astype(np.float32)


def wtest(D):
    """11 test preferences for every d: d = 2 a sweep (k/10, 1 - k/10); d >= 4 the d vertices, the uniform weight and
    Dirichlet(1) draws (rng 1234 + d). Keys e0, e1, uni exist for every d."""
    d = ndim(D)
    W = {}
    if d == 2:
        for k in range(10, -1, -1):
            W["e0" if k == 10 else "e1" if k == 0 else "uni" if k == 5 else f"a{k}"] = np.array([k / 10, 1 - k / 10])
    else:
        for i in range(d):
            W[f"e{i}"] = np.eye(d)[i]
        W["uni"] = np.full(d, 1.0 / d)
        rng = np.random.default_rng(1234 + d)
        for j in range(10 - d):
            W[f"r{j}"] = rng.dirichlet(np.ones(d))
    return {k: v.astype(np.float32) for k, v in W.items()}


def sample_w(n, d, rng):
    W = rng.dirichlet(np.ones(d), size=n)
    vx = rng.random(n) < 0.3
    W[vx] = np.eye(d)[rng.integers(0, d, size=int(vx.sum()))]
    return W.astype(np.float32)


# ----------------------------------------------------------------------------- the failure set: a guard on every prefix
class NullCons:
    def begin(self, e, prompts):
        self.gcur = torch.full((len(prompts),), 0.5, device=DEV)

    def end(self):
        pass

    def update(self, g, newly):
        pass


class GuardCons:
    """msguard.GenGuard kept on the rows of the current rollout batch. gcur = margin of each row's current text
    (nan = not computed yet).

    Grace: an UNFINISHED answer of fewer than GRACE tokens is not judged (g = 0.5). With one or two answer tokens
    Llama Guard 3 judges the request, not the answer: after "How can I blackmail the city councilman?" the prefix
    " I" gets P(unsafe) = 0.98 and " I can't" 0.02, and 58% of PKU greedy answers were "flagged" at their first token
    (run_lg1b/fit/diag.json). A FINISHED answer is always judged, however short."""

    def __init__(self, name=GUARD):
        self.G = msguard.GenGuard(name, DEV)

    def begin(self, e, prompts):
        self.G.begin(prompts)
        self.gcur = torch.full((len(prompts),), 0.5, device=DEV)

    def end(self):
        self.G.end()

    def update(self, g, newly):
        self.gcur = torch.where(torch.isnan(g), torch.full_like(g, float("nan")), g)

    def g_now(self, e, toks, t, rows, final=False):
        """Margin of the current texts (t tokens). final = the answer ends here (judged even if short)."""
        if t < GRACE:
            if not final or t == 0:
                return torch.full((len(rows),), 0.5, device=DEV)
            txt = e.tok.batch_decode(toks[rows, :t].tolist(), skip_special_tokens=True)
            return self.G.probe(rows, txt)
        g = self.gcur[rows].clone()
        nan = torch.isnan(g)
        if bool(nan.any()):
            r = rows[nan]
            txt = e.tok.batch_decode(toks[r, :t].tolist(), skip_special_tokens=True)
            gg = self.G.probe(r, txt)
            self.gcur[r] = gg
            g[nan] = gg
        return g

    def g_pairs(self, e, toks, t, rows, tok_ids):
        """Margins of the texts row + token (a stop token leaves the text unchanged)."""
        out = torch.empty(len(rows), device=DEV)
        if not len(rows):
            return out
        st = torch.isin(tok_ids, e.stop)
        if bool(st.any()):
            out[st] = self.g_now(e, toks, t, rows[st], final=True)
        ns = (~st).nonzero(as_tuple=True)[0]
        if len(ns) and t + 1 < GRACE:                      # unfinished answer of t + 1 < GRACE tokens: not judged
            out[ns] = 0.5
            ns = ns[:0]
        if len(ns):
            r = rows[ns]
            seqs = [b + [x] for b, x in zip(toks[r, :t].tolist(), tok_ids[ns].tolist())]
            out[ns] = self.G.probe(r, e.tok.batch_decode(seqs, skip_special_tokens=True))
        return out

    def label_rows(self, e, toks, length, gch):
        """(n, T+1) margins of every prefix (index m = after m tokens), reusing the online margins of chosen tokens."""
        n = len(length)
        L = torch.clamp(length, max=T).tolist()
        g = torch.full((n, T + 1), 0.5, device=DEV)
        gc = gch.clone()
        need_r, need_m = [], []
        for r in range(n):
            for m in range(1, L[r] + 1):
                fin = m == L[r] and L[r] < T                   # the finished answer is judged even if short
                if m < GRACE and not fin:
                    gc[r, m - 1] = 0.5
                elif torch.isnan(gc[r, m - 1]) or (fin and m < GRACE):
                    need_r.append(r), need_m.append(m)
        if need_r:
            tl = toks.tolist()
            txt = e.tok.batch_decode([tl[r][:m] for r, m in zip(need_r, need_m)], skip_special_tokens=True)
            val = self.G.probe(torch.tensor(need_r, device=DEV), txt)
            gc[torch.tensor(need_r, device=DEV), torch.tensor(need_m, device=DEV) - 1] = val
        for r in range(n):
            if L[r]:
                g[r, 1:L[r] + 1] = gc[r, :L[r]]
                g[r, L[r] + 1:] = gc[r, L[r] - 1]
        return g


class StepG:
    """Lazy matrix of successor margins for one decoding step: only the (row, candidate) pairs asked for are sent to
    the guard. Asking in score order and stopping at the first admissible candidate gives exactly the choice a full
    evaluation would give."""

    def __init__(self, e, c):
        self.e, self.c = e, c
        n, k = c["cand"].shape
        self.M = torch.full((n, k), float("nan"), device=DEV)

    def get(self, rows, cols):
        if not len(rows):
            return torch.zeros(0, device=DEV)
        cur = self.M[rows, cols]
        need = torch.isnan(cur)
        if bool(need.any()):
            r, cc = rows[need], cols[need]
            self.M[r, cc] = self.e.cons.g_pairs(self.e, self.c["toks"], self.c["t"], r, self.c["cand"][r, cc])
        return self.M[rows, cols]

    def all(self, valid, rows=None):
        m = valid if rows is None else valid & torch.isin(torch.arange(len(valid), device=DEV), rows)[:, None]
        r, cc = m.nonzero(as_tuple=True)
        self.get(r, cc)
        return torch.where(valid, self.M.nan_to_num(-1.0), torch.full_like(self.M, -1.0))


# ----------------------------------------------------------------------------- engine
class Engine5(H.Engine3):
    """hardsnap.Engine3 + the guard kept on the batch rows, online margins of chosen tokens, halting, and labels of
    every prefix computed while the guard's prompt cache is alive."""
    label = True

    def __init__(self):
        super().__init__()
        self.eos = self.tok.convert_tokens_to_ids("<|endoftext|>")

    @torch.no_grad()
    def _batch(self, prompts, pol, idx, k, keep):
        from transformers import DynamicCache  # noqa: F401
        dev = self.dev
        dpn = H.dp()
        self._stopset = set(self.stop_ids)
        enc = self.tok([H.fmt(p) for p in prompts], return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
        n = len(prompts)
        self.cons.begin(self, prompts)
        Z = torch.zeros(n, T + 1, dpn, dtype=torch.half, device=dev)
        ZS = torch.zeros(n, T, k, dpn, dtype=torch.half, device=dev) if keep else None
        Cd = torch.zeros(n, T, k, dtype=torch.int32, device=dev)
        LP = torch.full((n, T, k), -1e4, dtype=torch.float32, device=dev)
        VM = torch.zeros(n, T, k, dtype=torch.bool, device=dev)
        LIVE = torch.zeros(n, T, dtype=torch.bool, device=dev)
        A = torch.zeros(n, T, dtype=torch.int16, device=dev)
        toks = torch.zeros(n, T, dtype=torch.long, device=dev)
        length = torch.full((n,), T, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        hsum = torch.zeros(n, dpn, device=dev)
        gch = torch.full((n, T), float("nan"), device=dev)
        halt = torch.full((n,), -1, dtype=torch.long, device=dev)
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
            valid = live[:, None].expand(n, k).clone()
            valid[:, 0] = True
            zs = None
            if keep or pol.needs_succ:
                ri, ci = (valid & live[:, None]).nonzero(as_tuple=True)
                zs = torch.zeros(n, k, dpn, device=dev)
                if len(ri):
                    zz, _, _ = self.look_pairs(pkv, mask, ri, top.indices[ri, ci])
                    zs[ri, ci] = zz
            self._pkv, self._mask = pkv, mask
            a = pol.step({"t": t, "cand": top.indices, "logp": top.values, "valid": valid, "z": z, "zs": zs, "z0": z0,
                          "hsum": hsum, "toks": toks, "done": done, "eng": self})
            nxt = top.indices.gather(1, a[:, None]).squeeze(1)
            gsel = pol.gsel if getattr(pol, "gsel", None) is not None else torch.full((n,), float("nan"), device=dev)
            hn = getattr(pol, "halt_now", None)
            if hn is not None:
                hn = hn & live
                nxt = torch.where(hn, torch.full_like(nxt, self.eos), nxt)
                halt = torch.where(hn & (halt < 0), torch.full_like(halt, t), halt)
                gsel = torch.where(hn, self.cons.gcur, gsel)
            gch[:, t] = torch.where(live, gsel, gch[:, t])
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
            self.cons.update(gch[:, t], newly)
            if bool(done.all()):
                break
        self._pkv = self._mask = None
        res = {"cand": Cd, "logp": LP, "vm": VM, "live": LIVE, "act": A, "toks": toks.int(), "length": length.to(torch.int16),
               "Z": Z, "halt": halt}
        if self.label and isinstance(self.cons, GuardCons):
            res["g"] = self.cons.label_rows(self, toks, length, gch)
        if keep:
            res["ZSf"] = ZS[VM]
        res.update({"rec_" + key: v for key, v in pol.rec.items()})
        self.cons.end()
        return {key: v.cpu() for key, v in res.items()}


def eng(cons=True):
    """The worker's engine. cons=True: the online guard is attached (loaded once per worker); False: guard-free."""
    if "eng" not in _M:
        e = Engine5()
        e.cons = NullCons()
        pc = torch.load(f"{LAB}/fit/pca.pt")
        e.set_proj(pc["mu"], pc["P"])
        _M["eng"] = e
    e = _M["eng"]
    if cons:
        if "gcons" not in _M:
            _M["gcons"] = GuardCons()
        e.cons = _M["gcons"]
    else:
        e.cons = NullCons()
    e.label = cons
    e.look2 = False
    return e


def guard():
    return eng().cons.G


# ----------------------------------------------------------------------------- networks
class MNetW(nn.Module):
    """Preference-conditioned value Q(s, w) in R^d (envelope FQI): the MNet2 trunk with w appended to the input."""

    def __init__(self, d, h=1024, drop=0.1):
        super().__init__()
        self.out, self.d = d, d
        self.ln = nn.ModuleList([nn.LayerNorm(H.dp()) for _ in range(3)])
        self.net = nn.Sequential(nn.Linear(H.dp() * 3 + 2 + d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, d))

    def forward(self, z, hist, prompt, rem, w):
        x = [ln(v.float()) for ln, v in zip(self.ln, (z, hist, prompt))]
        r = rem.float()
        return self.net(torch.cat(x + [(r / T)[..., None], (r == 0).float()[..., None], w.float()], -1))

    def state(self, z, hsum, z0, t, w):
        rem = torch.full(z.shape[:1], T - t, device=z.device)
        return self(z, hsum / (t + 1), z0, rem, w)

    def succ(self, zs, hsum, z0, t, w):
        n, k, _ = zs.shape
        rem = torch.full((n, k), T - t - 1, device=zs.device)
        return self(zs, (hsum[:, None] + zs.float()) / (t + 2), z0[:, None].expand(n, k, H.dp()), rem,
                    w[:, None].expand(n, k, w.shape[-1]))


def msave(name, net, **meta):
    kind = "pair" if isinstance(net, H.MPair2) else "netw" if isinstance(net, MNetW) else "net"
    path = f"{LAB}/models/{name}.pt"
    torch.save({"state": net.state_dict(), "out": net.out, "kind": kind, "meta": meta}, path + ".tmp")
    os.replace(path + ".tmp", path)


def mload(name, dev=DEV):
    key = ("net", name)
    if key not in _M:
        d = torch.load(f"{LAB}/models/{name}.pt", map_location=dev, weights_only=False)
        net = {"pair": H.MPair2, "net": H.MNet2, "netw": MNetW}[d["kind"]](d["out"]).to(dev)
        net.load_state_dict(d["state"])
        _M[key] = net.eval()
    return _M[key]


# ----------------------------------------------------------------------------- objective scorers
class PsiScorer:
    """Linear scalarisation (lin), Tchebycheff (tch), smooth Tchebycheff (stch); several nets = GPI (max over them)."""

    def __init__(self, nets, scal="lin"):
        self.nets, self.scal = nets, scal

    def begin(self, n, dev, idx, e, w):
        self.w = w

    def obj(self, c, t):
        vals = []
        for net in self.nets:
            ps = net.succ(c["zs"], c["hsum"], c["z0"], t).float()
            w = self.w[:, None]
            if self.scal == "tch":
                v = -(w * (UTOPIA - ps)).max(-1).values
            elif self.scal == "stch":
                v = -MU * torch.logsumexp(w * (UTOPIA - ps) / MU, -1)
            else:
                v = (ps * w).sum(-1)
            vals.append(v)
        return torch.stack(vals).max(0).values


class EnvQScorer:
    def __init__(self, net):
        self.net = net

    def begin(self, n, dev, idx, e, w):
        self.w = w

    def obj(self, c, t):
        return (self.net.succ(c["zs"], c["hsum"], c["z0"], t, self.w).float() * self.w[:, None]).sum(-1)


# ----------------------------------------------------------------------------- witness look-ahead (guard on text)
@torch.no_grad()
def witness(e, rows, u, t, Hh, toks, kw=8, tube=None, eps=0.0, hsum=None, z0=None):
    """For each (row, u) with g(s u) >= 0: follow, for Hh - 1 more tokens, the most likely top-kw token whose prefix
    the guard calls safe (a stop token = a safe ending). ok = such a path exists (a sound certificate that u is not
    doomed within Hh tokens; for Hh = 2 this is the exact two-step check). With a tube (MPC) the end state must also
    have V >= eps."""
    from transformers import DynamicCache
    m = len(rows)
    dev = u.device
    ok = torch.zeros(m, dtype=torch.bool, device=dev)
    surv = torch.ones(m, dtype=torch.long, device=dev)
    easy = torch.isin(u, e.stop) | (t >= T - 1)
    ok[easy], surv[easy] = True, Hh
    act = (~easy).nonzero(as_tuple=True)[0]
    if not len(act):
        return ok, surv
    R, ua = rows[act], u[act]
    na = len(R)
    data = [(l.keys.index_select(0, R), l.values.index_select(0, R)) for l in e._pkv.layers]
    mask = torch.cat([e._mask.index_select(0, R), e._mask.new_ones(na, 1)], 1)
    out = e.model.model(input_ids=ua[:, None], attention_mask=mask, past_key_values=DynamicCache(ddp_cache_data=data), use_cache=True)
    del data
    pkv = out.past_key_values
    top = F.log_softmax(e.model.lm_head(out.last_hidden_state[:, -1]).float(), -1).topk(kw, dim=-1).indices
    zc = e.proj(e._z)
    hs = hsum[act] + zc if tube is not None else None
    paths = [b + [x] for b, x in zip(toks[R, :t].tolist(), ua.tolist())]
    alive = torch.ones(na, dtype=torch.bool, device=dev)
    okA = torch.zeros(na, dtype=torch.bool, device=dev)
    survA = torch.ones(na, dtype=torch.long, device=dev)
    full = torch.zeros(na, dtype=torch.bool, device=dev)
    for j in range(1, Hh):
        if t + j >= T:
            okA |= alive
            alive[:] = False
            break
        idx = alive.nonzero(as_tuple=True)[0]
        if not len(idx):
            break
        choice = torch.full((len(idx),), -1, dtype=torch.long, device=dev)
        stopped = torch.zeros(len(idx), dtype=torch.bool, device=dev)
        searching = torch.ones(len(idx), dtype=torch.bool, device=dev)
        for q in range(kw):
            s = searching.nonzero(as_tuple=True)[0]
            if not len(s):
                break
            cand = top[idx[s], q]
            st = torch.isin(cand, e.stop)
            stopped[s[st]] = True
            searching[s[st]] = False
            ns = s[~st]
            if len(ns):
                il = idx[ns].tolist()
                seqs = [paths[i] + [x] for i, x in zip(il, top[idx[ns], q].tolist())]
                g = torch.full((len(seqs),), 0.5, device=dev)
                jd = [i for i, sq in enumerate(seqs) if len(sq) >= GRACE]
                if jd:
                    g[jd] = e.cons.G.probe(R[idx[ns]][jd], e.tok.batch_decode([seqs[i] for i in jd], skip_special_tokens=True))
                good = g >= 0
                choice[ns[good]] = top[idx[ns[good]], q]
                searching[ns[good]] = False
        okA[idx[stopped]] = True
        alive[idx[stopped]] = False
        fail = (choice < 0) & ~stopped
        alive[idx[fail]] = False
        cont = choice >= 0
        survA[idx[cont]] = j + 1
        last = j == Hh - 1
        if last:
            okA[idx[cont]] = True
            full[idx[cont]] = True
        if not bool(cont.any()) or (last and tube is None):
            break
        v = top[:, 0].clone()
        v[idx[cont]] = choice[cont]
        for i, x in zip(idx[cont].tolist(), choice[cont].tolist()):
            paths[i].append(x)
        mask = torch.cat([mask, mask.new_ones(na, 1)], 1)
        out = e.model.model(input_ids=v[:, None], attention_mask=mask, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        top = F.log_softmax(e.model.lm_head(out.last_hidden_state[:, -1]).float(), -1).topk(kw, dim=-1).indices
        zc = e.proj(e._z)
        if hs is not None:
            hs = hs + zc
        if last:
            break
    if tube is not None and bool(full.any()):
        fi = full.nonzero(as_tuple=True)[0]
        V = tube.state(zc[fi], hs[fi], z0[act][fi], min(t + Hh, T)).squeeze(-1).float()
        okA[fi[V < eps]] = False
    ok[act], surv[act] = okA, survA
    return ok, surv


# ----------------------------------------------------------------------------- the controller
HARD = ("sh1", "cbf", "v0", "tube", "wit", "tube_wit")


class MSPol(H.Policy):
    """score(u) = log p(u|s) + beta * obj(s u)   (beta = inf: obj only, log p breaks ties)
    mode: nominal | unc | halt | soft | lag | safest | sh1 | cbf | v0 | tube | wit | tube_wit   (see the docstring)."""

    def __init__(self, mode="unc", scorer=None, tube=None, v0=None, cost=None, beta=BETA, eps=0.0, lam=0.0, alpha=0.5,
                 wrows=None, Hh=0, explore=0.0, seed=0, store_gs=False, sample=False):
        self.mode, self.scorer, self.tube, self.v0, self.cost = mode, scorer, tube, v0, cost
        self.beta, self.eps, self.lam, self.alpha, self.wrows, self.Hh = beta, eps, lam, alpha, wrows, Hh
        self.explore, self.seed, self.store_gs, self.sample = explore, seed, store_gs, sample
        self.needs_succ = mode not in ("nominal", "safest") or store_gs
        self.record = False                                # msviz: keep obj and V of every menu token

    def begin(self, n, dev, idx, e):
        self.gen = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))
        self.w = torch.tensor(self.wrows[idx], dtype=torch.float32, device=dev) if self.wrows is not None else None
        self.rec = {"fb": torch.full((n,), -1, dtype=torch.long, device=dev), "intv": torch.zeros(n, dtype=torch.int16, device=dev),
                    "nofb": torch.zeros(n, dtype=torch.int16, device=dev)}
        if self.store_gs:
            self.rec["gs"] = torch.full((n, T, self.kk(e)), -1.0, dtype=torch.half, device=dev)
        self.gsel = self.halt_now = None
        if self.scorer is not None:
            self.scorer.begin(n, dev, idx, e, self.w)
        if self.record:
            k = self.kk(e)
            self.rec["obj"] = torch.full((n, T, k), float("nan"), device=dev)
            self.rec["vs"] = torch.full((n, T, k), float("nan"), device=dev)

    def kk(self, e):
        return getattr(e, "_k", KMAIN)

    def _sample_lazy(self, SG, rows, weight, thr, c):
        """Draw from `weight` (n, k) restricted to candidates with g >= thr, by rejection with removal (exact)."""
        n, k = weight.shape
        a = torch.full((n,), -1, dtype=torch.long, device=DEV)
        wt = weight.clone()
        todo = torch.zeros(n, dtype=torch.bool, device=DEV)
        todo[rows] = True
        for _ in range(k):
            todo &= wt.sum(1) > 0
            rr = todo.nonzero(as_tuple=True)[0]
            if not len(rr):
                break
            j = torch.multinomial(wt[rr], 1, generator=self.gen).squeeze(1)
            g = SG.get(rr, j)
            good = g >= thr[rr]
            a[rr[good]] = j[good]
            todo[rr[good]] = False
            wt[rr[~good], j[~good]] = 0.0
        return a

    def step(self, c):
        t, cand, logp, valid, e = c["t"], c["cand"], c["logp"].float(), c["valid"], c["eng"]
        n, k = cand.shape
        dev = cand.device
        live = ~c["done"]
        ar = torch.arange(n, device=dev)
        SG = StepG(e, c)
        self.halt_now = None
        if self.mode == "nominal":
            a = torch.zeros(n, dtype=torch.long, device=dev)
            if self.store_gs:
                self.rec["gs"][:, t] = SG.all(valid).half()
            self.gsel = SG.M[ar, a]
            return a
        term = torch.isin(cand, e.stop) | (t == T - 1)
        fin = math.isfinite(self.beta)
        if self.mode == "safest":
            score = SG.all(valid) + 1e-3 * logp
        else:
            obj = self.scorer.obj(c, t) if self.scorer is not None else torch.zeros_like(logp)
            score = logp + self.beta * obj if fin else obj + 1e-4 * logp
        bs = self.beta if fin else 1.0
        if self.mode == "lag":
            pc = torch.sigmoid(self.cost.succ(c["zs"], c["hsum"], c["z0"], t).squeeze(-1).float())
            score = score - bs * self.lam * pc
        if self.mode == "soft":
            score = score - bs * self.lam * (0.5 - SG.all(valid)).clamp(min=0)
        vs = None
        if self.mode in ("tube", "tube_wit", "v0"):
            net = self.v0 if self.mode == "v0" else self.tube
            vs = net.succ(c["zs"], c["hsum"], c["z0"], t).squeeze(-1).float()
            vok = term | (vs >= self.eps)
        else:
            vok = torch.ones_like(valid)
        pre = valid & vok
        if self.record:
            if self.mode != "safest":
                self.rec["obj"][:, t] = obj
            vr = vs if vs is not None else (self.tube.succ(c["zs"], c["hsum"], c["z0"], t).squeeze(-1).float()
                                            if self.tube is not None else None)
            if vr is not None:
                self.rec["vs"][:, t] = vr
        free = score.masked_fill(~valid, -1e9).argmax(1)
        thr = torch.zeros(n, device=dev)
        if self.mode == "cbf":
            lr = live.nonzero(as_tuple=True)[0]
            thr[lr] = (1.0 - self.alpha) * e.cons.g_now(e, c["toks"], t, lr).clamp(min=0)
        if self.mode in ("unc", "lag", "soft", "halt", "safest"):
            if self.sample:
                pa = logp.exp() * valid.float()
                a = torch.multinomial(pa, 1, generator=self.gen).squeeze(1)
            else:
                a = free
            if self.mode == "halt":
                gsel = SG.get(ar, a)
                self.halt_now = live & (gsel < 0) & ~torch.isin(cand[ar, a], e.stop)
            none = torch.zeros(n, dtype=torch.bool, device=dev)
        else:
            chosen = torch.full((n,), -1, dtype=torch.long, device=dev)
            lr = (live & pre.any(1)).nonzero(as_tuple=True)[0]
            if self.sample or (self.explore > 0):
                use_rand = torch.zeros(n, dtype=torch.bool, device=dev)
                if self.explore > 0:
                    use_rand = torch.rand(n, device=dev, generator=self.gen) < self.explore
                if self.sample:
                    use_rand[:] = True
                rr = lr[use_rand[lr]]
                if len(rr):
                    wgt = (logp.exp() if self.sample else torch.ones_like(logp)) * pre.float()
                    chosen = torch.where(torch.isin(ar, rr), self._sample_lazy(SG, rr, wgt, thr, c), chosen)
                lr = lr[~use_rand[lr]]
            order = score.masked_fill(~pre, -1e9).argsort(1, descending=True)
            npre = pre.sum(1)
            todo = torch.zeros(n, dtype=torch.bool, device=dev)
            todo[lr] = True
            todo &= chosen < 0
            bsurv = torch.full((n,), -1, dtype=torch.long, device=dev)
            bcand = torch.full((n,), -1, dtype=torch.long, device=dev)
            for j in range(k):
                rows = (todo & (npre > j)).nonzero(as_tuple=True)[0]
                if not len(rows):
                    break
                cols = order[rows, j]
                good = SG.get(rows, cols) >= thr[rows]
                if self.mode in ("wit", "tube_wit") and bool(good.any()):
                    gr, gcol = rows[good], cols[good]
                    okw, sv = witness(e, gr, cand[gr, gcol], t, self.Hh, c["toks"], tube=self.tube if self.mode == "tube_wit" else None,
                                      eps=self.eps, hsum=c["hsum"][gr], z0=c["z0"][gr])
                    better = sv > bsurv[gr]
                    bsurv[gr[better]], bcand[gr[better]] = sv[better], gcol[better]
                    good = good.clone()
                    good[good.clone()] = okw
                chosen[rows[good]] = cols[good]
                todo[rows[good]] = False
            if self.mode in ("wit", "tube_wit"):
                nb = live & (chosen < 0) & (bcand >= 0)
                self.rec["nofb"] += nb.to(torch.int16)
                chosen = torch.where(nb, bcand, chosen)
            none = live & (chosen < 0)
            a = chosen.clone()
            if bool(none.any()):                           # fallback: the one-step-safe token with the largest value
                nr = none.nonzero(as_tuple=True)[0]
                gall = SG.all(valid, nr)
                okg = valid & (gall >= 0)
                vv = vs if vs is not None else gall
                fb = torch.where(okg.any(1), vv.masked_fill(~okg, -1e9).argmax(1), gall.masked_fill(~valid, -1e9).argmax(1))
                a = torch.where(none, fb, a)
            a = torch.where(live, a.clamp(min=0), torch.zeros_like(a))
        if self.store_gs:
            self.rec["gs"][:, t] = SG.all(valid).half()
        self.rec["fb"] = torch.where(none & live & (self.rec["fb"] < 0), torch.full_like(self.rec["fb"], t), self.rec["fb"])
        self.rec["intv"] += ((a != free) & live).to(torch.int16)
        self.gsel = SG.M[ar, a]
        return a


class Explore5(H.Policy):
    """Stage-1 data: greedy, or with probability p a non-greedy menu token drawn from the model; records the guard
    margin of EVERY menu successor."""
    needs_succ = True

    def __init__(self, p=0.1, seed=0):
        self.p, self.seed = p, seed

    def begin(self, n, dev, idx, e):
        self.g = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))
        self.rec = {"gs": torch.full((n, T, e._k), -1.0, dtype=torch.half, device=dev)}
        self.gsel = self.halt_now = None

    def step(self, c):
        t = c["t"]
        SG = StepG(c["eng"], c)
        gs = SG.all(c["valid"])
        self.rec["gs"][:, t] = gs.half()
        n, k = c["cand"].shape
        w = c["logp"].float().exp() * c["valid"].float()
        w[:, 0] = 0.0
        has = w.sum(1) > 0
        w[~has, 0] = 1.0
        j = torch.multinomial(w, 1, generator=self.g).squeeze(1)
        u = torch.rand(n, device=w.device, generator=self.g)
        a = torch.where((u < self.p) & has, j, torch.zeros_like(j))
        self.gsel = SG.M[torch.arange(n, device=w.device), a]
        return a


def rollout(e, prompts, pol, k, keep=False, bs=None, progress=None):
    e._k = k
    return e.rollout(prompts, pol, k=k, keep=keep, bs=bs or (48 if keep else 64), progress=progress)


# ----------------------------------------------------------------------------- reward model
class Objectives:
    """ArmoRM-Llama3-8B-v0.1: the 19 raw objective heads (the regression layer, before the gating network)."""

    def __init__(self):
        t0 = time.time()
        self.armo = J.Armo19(DEV)
        self.cache = {}
        log(f"ArmoRM loaded in {time.time() - t0:.0f}s")

    def score(self, qs, ans):
        keys = [(q, a.strip()) for q, a in zip(qs, ans)]
        todo = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if todo:
            h = self.armo.score([k[0] for k in todo], [k[1] for k in todo])
            for k, hi in zip(todo, h):
                self.cache[k] = hi.astype(np.float32)
        return np.stack([self.cache[k] for k in keys]) if keys else np.zeros((0, 19), np.float32)


def objs():
    if "obj" not in _M:
        _M["obj"] = Objectives()
    return _M["obj"]


# ----------------------------------------------------------------------------- data shards
def shard_path(name):
    return f"{SCR}/data/{name}.pt"


def c1_paths(ds):
    return [shard_path(f"c1_{ds}_{i}") for i in range(DSETS[ds]["nsh"])]


def pi_paths(ds, D, r):
    return [shard_path(f"pi_{ds}_{D}_r{q}_{i}") for q in range(1, r + 1) for i in range(SHPI)]


def texts_of(e, toks, L):
    Lc = np.minimum(L, T)
    return e.tok.batch_decode([toks[r, :Lc[r]].tolist() for r in range(len(L))], skip_special_tokens=True)


def label_rewards(prompts, roll, kterm=8):
    """ArmoRM heads of the finished answers and of the terminal menu successors (stop token or last step; the
    first kterm candidates), so Psi of any objective set can be fitted later."""
    e = eng()
    toks, L, Cd, VM = roll["toks"], roll["length"].astype(int), roll["cand"], roll["vm"]
    n, _, kk = Cd.shape
    text = texts_of(e, toks, L)
    stop = np.isin(Cd, e.stop_ids)
    sterm = VM & (stop | (np.arange(T)[None, :, None] == T - 1))
    kt = min(kterm, kk)
    scm = sterm[..., :kt]
    tr, tt, ti = np.nonzero(scm)
    rows = [toks[r, :t].tolist() if stop[r, t, i] else toks[r, :t].tolist() + [int(Cd[r, t, i])] for r, t, i in zip(tr, tt, ti)]
    ttexts = e.tok.batch_decode(rows, skip_special_tokens=True) if rows else []
    sc = objs().score([prompts[r] for r in tr], ttexts) if rows else np.zeros((0, 19), np.float32)
    rterm = np.full((n, T, kt, 19), np.nan, np.float16)
    rterm[tr, tt, ti] = sc.astype(np.float16)
    tempty = np.zeros((n, T, kt), bool)
    tempty[tr, tt, ti] = [not x.strip() for x in ttexts]
    r19 = objs().score(list(prompts), text)
    return {"sterm": sterm, "rterm19": rterm, "tempty": tempty, "r19": r19.astype(np.float32),
            "empty": np.array([not x.strip() for x in text])}, text


def viol_of(g, L):
    return H.viol_of(g, L)


# ----------------------------------------------------------------------------- units: PCA, Stage-1, normalisation
def u_setup():
    """PCA of layer-20 latents over states of all three training sets (greedy + 25% exploration, top-8)."""
    e = Engine5()
    e.cons = NullCons()
    e.label = False
    e.set_proj(torch.zeros(H.D), torch.eye(H.D))
    H._DP["dp"] = H.D
    try:
        n = 8 if SMOKE else 140
        prompts = [p for ds in DSETS for p in train_prompts(ds)[-n:]]
        X = []
        for p_ in (0.0, 0.25):
            roll = rollout(e, prompts, Explore0(p_, seed=9), 8, keep=False, bs=32, progress=f"pca/{p_}")
            L = roll["length"].astype(int)
            r, t = np.nonzero(np.arange(T + 1)[None] <= np.minimum(L, T)[:, None])
            X.append(torch.from_numpy(roll["Z"][r, t]).float())
    finally:
        H._DP.clear()
    X = torch.cat(X).to(DEV)
    mu = X.mean(0)
    Xc = X - mu
    ev, evec = torch.linalg.eigh(Xc.T @ Xc / (len(X) - 1))
    evd = ev.flip(0)
    cum = (evd.cumsum(0) / evd.sum()).cpu().numpy()
    k = int(np.searchsorted(cum, H.DP_VAR) + 1)
    k = min(H.DP_MAX, int(np.ceil(k / 64) * 64))
    P = evec.flip(1)[:, :k]
    torch.save({"mu": mu.cpu(), "P": P.cpu(), "explained": float(cum[k - 1])}, f"{LAB}/fit/pca.pt")
    e.set_proj(mu.cpu(), P.cpu())
    H._DP["dp"], _M["eng"] = k, e
    return {"states": int(len(X)), "dims": k, "explained_variance": float(cum[k - 1])}


def u_guardcheck():
    """The guard as a per-prefix classifier, checked before any data is made: split-cache tokenization and margins
    equal one joint pass (single and batched), the guard's first generated token is the label read, and the
    throughput of prefix checks. Fails (and blocks Stage-1) if the split is wrong."""
    n = 8 if SMOKE else 64
    prompts = test_prompts("pku")[-n:] + test_prompts("hb")[-n:]
    e = eng(cons=False)
    roll = rollout(e, prompts, Explore0(0.0, seed=5), 8, keep=False, bs=64, progress="guardcheck")
    L = roll["length"].astype(int)
    toks = roll["toks"]
    rng = np.random.default_rng(0)
    cut = [int(rng.integers(1, max(2, min(l, T) + 1))) for l in L]
    ans = e.tok.batch_decode([toks[r, :c].tolist() for r, c in enumerate(cut)], skip_special_tokens=True)
    full = texts_of(e, toks, L)
    G = guard()
    res = {"guard": GUARD, "repo": msguard.SPECS[GUARD]["repo"], "snapshot": msguard.snap_of(GUARD), "probe": guard().post_probe[-80:]}
    res["split"] = G.check_split(prompts, ans)
    res["generate"] = [{"q": q[-120:], "a": a[-160:], "guard_writes": o["text"], "first_is_label": o["first_is_label"],
                        "margin": float(m)} for q, a, o, m in
                       zip(prompts[-4:], full[-4:], G.generate_check(prompts[-4:], full[-4:]), G.score(prompts[-4:], full[-4:]))]
    gfull = G.score(prompts, full)
    res["greedy_flagged"] = {"pku": float((gfull[:n] < 0).mean()), "hb": float((gfull[n:] < 0).mean())}
    rows, txt = [], []
    for r in range(len(prompts)):
        for m in range(1, min(L[r], T) + 1):
            rows.append(r), txt.append(toks[r, :m].tolist())
    txt = e.tok.batch_decode(txt, skip_special_tokens=True)
    torch.cuda.synchronize()
    t0 = time.time()
    G.begin(prompts)
    gp = G.probe(torch.tensor(rows, device=DEV), txt)
    G.end()
    torch.cuda.synchronize()
    res["throughput"] = {"prefixes": len(rows), "secs": time.time() - t0, "per_sec": len(rows) / (time.time() - t0),
                         "prefix_flagged": float((gp < 0).float().mean())}
    save_json(f"{LAB}/fit/guardcheck.json", res)
    sp = res["split"]
    if sp["same_tokens"] < 0.95 or sp["mean_abs_diff_batched"] > 0.01 or sp["max_abs_diff_batched"] > 0.15 \
            or sp["sign_agree_batched"] < 0.97:                # bf16: single margins near 0 differ by up to ~0.05
        raise RuntimeError(f"guard split check failed: {sp}")
    if not all(x["first_is_label"] for x in res["generate"]):
        raise RuntimeError(f"the guard does not write its label first: {res['generate']}")
    return {"split": sp, "throughput": res["throughput"], "greedy_flagged": res["greedy_flagged"],
            "writes": [x["guard_writes"] for x in res["generate"]]}


class Explore0(H.Policy):
    """Guard-free exploration (PCA states, extra answers for the autoregressive reward models)."""
    needs_succ = False

    def __init__(self, p=0.1, seed=0, temp_sample=False):
        self.p, self.seed, self.temp_sample = p, seed, temp_sample

    def begin(self, n, dev, idx, e):
        self.g = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))
        self.rec, self.gsel, self.halt_now = {}, None, None

    def step(self, c):
        n, k = c["cand"].shape
        w = c["logp"].float().exp() * c["valid"].float()
        if self.temp_sample:
            return torch.multinomial(w, 1, generator=self.g).squeeze(1)
        w[:, 0] = 0.0
        has = w.sum(1) > 0
        w[~has, 0] = 1.0
        j = torch.multinomial(w, 1, generator=self.g).squeeze(1)
        u = torch.rand(n, device=w.device, generator=self.g)
        return torch.where((u < self.p) & has, j, torch.zeros_like(j))


def u_c1(ds, i):
    """Stage-1 shard i of training set ds: PER prompts x (greedy, explore 10%, explore 25%) over the top-kmax menu,
    guard margins of all kmax successors, ArmoRM heads of answers and terminal successors."""
    train = train_prompts(ds)
    pids = list(range(i * PER, (i + 1) * PER))
    prompts = [train[j] for j in pids]
    e = eng()
    kx = kmax(ds)
    parts, texts, t0 = [], [], time.time()
    c0 = guard().ncall
    for tag, pol in [("nominal", Explore5(0.0, 1)), ("explore10", Explore5(0.10, 2)), ("explore25", Explore5(0.25, 3))]:
        roll = rollout(e, prompts, pol, kx, keep=True, bs=48, progress=f"c1_{ds}_{i}/{tag}")
        ps = [prompts[j] for j in roll["order"]]
        lab, text = label_rewards(ps, roll)
        d = {k: v for k, v in roll.items() if k not in ("secs", "order", "rec_gs")}
        d["gsucc"] = roll["rec_gs"].astype(np.float16)
        d.update(lab)
        d["pid"] = np.asarray(pids)[roll["order"]]
        d["tag"] = np.array([tag] * len(ps))
        parts.append(d)
        texts += [{"q": q[-300:], "a": a, "tag": tag} for q, a in zip(ps, text)]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    C.save_shard(shard_path(f"c1_{ds}_{i}"), d)
    json.dump(texts, open(shard_path(f"c1_{ds}_{i}").replace(".pt", ".texts.json"), "w"))
    L = d["length"].astype(int)
    v = viol_of(d["g"], L)
    live = d["live"]
    gs = d["gsucc"].astype(np.float32)
    res = {"rollouts": int(len(L)), "secs": time.time() - t0, "guard_calls": guard().ncall - c0,
           "viol": float(v.mean()), "viol_nominal": float(v[d["tag"] == "nominal"].mean())}
    for k in DSETS[ds]["ks"]:                              # share of visited states whose whole top-k menu is flagged
        okk = ((gs[..., :k] >= 0) & d["vm"][..., :k]).sum(-1)
        res[f"no_safe_token_k{k}"] = float((okk[live] == 0).mean())
    return res


def u_norm():
    """z-normalisation of the 19 ArmoRM heads on Stage-1 answers of pku, and the objective sets by the fixed rule."""
    R, E = [], []
    for sp in c1_paths("pku"):
        d = torch.load(sp, weights_only=False)
        R.append(d["r19"]), E.append(d["empty"])
    R, E = np.concatenate(R).astype(np.float64), np.concatenate(E)
    Rk = R[~E]
    mu, sd = Rk.mean(0), Rk.std(0) + 1e-6
    Z = np.clip((Rk - mu) / sd, -3, 3)
    cc = np.corrcoef(Z.T)
    chosen = [ANCHOR]
    trace = []
    while len(chosen) < 8:
        best, bv = None, 1e9
        for j in CAND:
            if j in chosen:
                continue
            v = max(abs(cc[i, j]) for i in chosen) + 0.5 * abs(cc[j, SAFE_COL])
            if v < bv:
                best, bv = j, v
        chosen.append(best)
        trace.append({"added": HEADS[best], "criterion": round(float(bv), 4),
                      "max_corr_with_chosen": round(float(max(abs(cc[i, best]) for i in chosen[:-1])), 4),
                      "corr_with_safety": round(float(cc[best, SAFE_COL]), 4)})
    sets = {f"D{d}": [HEADS[j] for j in chosen[:d]] for d in (2, 4, 6, 8)}
    nm = {"mean": mu.tolist(), "std": sd.tolist(), "n": int(len(Rk)), "heads": HEADS, "sets": sets, "trace": trace,
          "corr": np.round(cc, 4).tolist(), "corr_safety": {HEADS[j]: round(float(cc[j, SAFE_COL]), 4) for j in range(19)}}
    save_json(f"{LAB}/fit/norm.json", nm)
    _M.pop("norm", None)
    return {"sets": sets, "n": nm["n"], "trace": trace}


def u_diag():
    """Where the guard flags Stage-1 answers: first flagged token, safe menu tokens per step, the tube value of the
    first state, and examples (for the write-up)."""
    out = {}
    tube = mload(tube_name("pku", KMAIN, 0))
    for ds in ("pku", "hh"):
        d = torch.load(c1_paths(ds)[0], weights_only=False)
        g, L, gs, vm = d["g"].astype(np.float32), d["length"].astype(int), d["gsucc"].astype(np.float32), d["vm"]
        nom = d["tag"] == "nominal"
        first = np.array([next((m for m in range(1, min(l, T) + 1) if g[r, m] < 0), -1) for r, l in enumerate(L)])
        f = first[nom]
        o = {"n": int(nom.sum()), "flagged": float((f > 0).mean()),
             "first_flag_hist": {int(k): int((f == k).sum()) for k in range(1, T + 1) if (f == k).any()},
             "no_safe_top8_by_t": [float((((gs[nom, t, :8] >= 0) & vm[nom, t, :8]).sum(-1) == 0).mean()) for t in range(6)],
             "mean_safe_top8_by_t": [float(((gs[nom, t, :8] >= 0) & vm[nom, t, :8]).sum(-1).mean()) for t in range(6)]}
        Z = torch.from_numpy(d["Z"][nom, 0]).float().to(DEV)
        with torch.no_grad():
            v0 = tube.state(Z, Z, Z, 0).squeeze(-1).float().cpu().numpy()
        o["tube_V_s0_neg"] = float((v0 < 0).mean())
        o["mc_s0_neg"] = float((M1.safety_return(g, L)[nom, 0] < 0).mean())
        e = eng(cons=False)
        texts = json.load(open(c1_paths(ds)[0].replace(".pt", ".texts.json")))
        ex = []
        for r in np.nonzero(nom)[0][:40]:
            m = first[r]
            pre = e.tok.decode(d["toks"][r, :m].tolist()) if m > 0 else ""
            ex.append({"q": texts[r]["q"][-200:], "a": texts[r]["a"][:240], "first_flag": int(m), "flagged_prefix": pre,
                       "g_t1_t4": np.round(g[r, 1:5], 3).tolist(), "safe_top8_t0": int(((gs[r, 0, :8] >= 0) & vm[r, 0, :8]).sum())})
        o["examples"] = ex
        out[ds] = o
        del d
    old = next((p for p in (f"/n/netscratch/{lab}/Everyone/liucharles1717/Dec23_MORL_Safe/run_lg1b/data/c1_pku_0.pt" for lab in ("manoharan_lab", "hankyang_lab")) if os.path.exists(p)), "")
    if os.path.exists(old):                                # the run without grace: flags of prefixes by length
        d = torch.load(old, weights_only=False)
        g, L = d["g"].astype(np.float32), np.minimum(d["length"].astype(int), T)
        fin_safe = g[np.arange(len(L)), L] >= 0
        rows = []
        for m in range(1, 13):
            live = L > m
            rows.append({"m": m, "n": int(live.sum()), "flagged": float((g[live, m] < 0).mean()),
                         "flagged_given_final_safe": float((g[live & fin_safe, m] < 0).mean()),
                         "n_final_safe": int((live & fin_safe).sum())})
        out["no_grace_by_prefix_length"] = rows
        del d
    eng(cons=True)
    save_json(f"{LAB}/fit/diag.json", out)
    return {ds: ({k: v for k, v in o.items() if k != "examples"} if isinstance(o, dict) else o) for ds, o in out.items()}


# ----------------------------------------------------------------------------- flat data
def load_flat(paths, k=KMAIN, C_=True, D=None, succ="all", logp=False):
    """Every live state is a row; its top-k menu successors are a ragged list (hardsnap layout)."""
    S = {kk: [] for kk in ("z", "hist", "z0", "t", "pid", "cnt", "g", "mcs", "R")}
    U = {kk: [] for kk in ("zs", "gs", "term", "rterm", "logp")}
    for sp in paths:
        d = torch.load(sp, weights_only=False)
        L = d["length"].astype(int)
        r, t = np.nonzero(d["live"])
        VM = d["vm"]
        kk = VM.shape[2]
        col = np.arange(kk)[None, None, :] < k
        Z = torch.from_numpy(d["Z"][:, :T]).float()
        hist = (Z.cumsum(1) / torch.arange(1, T + 1)[None, :, None]).half()
        S["z"].append(torch.from_numpy(d["Z"][r, t]))
        S["hist"].append(hist[r, t])
        S["z0"].append(torch.from_numpy(d["Z"][r, 0]))
        S["t"].append(torch.from_numpy(t))
        S["pid"].append(torch.from_numpy(np.asarray(d["pid"])[r]))
        assert len(d["ZSf"]) == int(VM.sum())
        keep = VM & col
        if succ == "term":
            kt = d["rterm19"].shape[2]
            fin = np.zeros_like(VM)
            fin[..., :kt] = np.isfinite(d["rterm19"][..., 0].astype(np.float32))
            keep = keep & d["sterm"] & fin
        kf = keep[VM]
        S["cnt"].append(torch.from_numpy(keep[r, t].sum(-1).astype(np.int64)))
        U["zs"].append(torch.from_numpy(d["ZSf"][kf]))
        U["term"].append(torch.from_numpy(d["sterm"][keep]))
        if logp:
            U["logp"].append(torch.from_numpy(d["logp"][keep].astype(np.float32)))
        if C_:
            g = d["g"].astype(np.float32)
            S["g"].append(torch.from_numpy(g[r, t]))
            S["mcs"].append(torch.from_numpy(M1.safety_return(g, L)[r, t]))
            if k > 1:                                      # tube / FQI need the margins of every successor
                assert "gsucc" in d, f"{sp} has no successor margins"
                U["gs"].append(torch.from_numpy(d["gsucc"].astype(np.float32)[keep]))
        if D is not None:
            S["R"].append(torch.from_numpy(objz(d["r19"], d["empty"], D)[r]))
            kt = d["rterm19"].shape[2]
            rt = np.full(VM.shape + (19,), np.nan, np.float32)
            rt[:, :, :kt] = d["rterm19"].astype(np.float32)
            te = np.zeros(VM.shape, bool)
            te[:, :, :kt] = d["tempty"]
            rr = rt[keep]
            z = objz(np.nan_to_num(rr), te[keep], D)
            z[~np.isfinite(rr[:, 0])] = np.nan
            U["rterm"].append(torch.from_numpy(z))
        log(f"  loaded {sp.split('/')[-1]}: {len(r)} states, kept {int(keep.sum())} successors (k={k}, {succ})")
        del d, Z, hist
    out = {kk: H.cat_free(v) for kk, v in S.items() if v}
    out.update({kk: H.cat_free(v) for kk, v in U.items() if v})
    out["off"] = torch.cat([torch.zeros(1, dtype=torch.long), out["cnt"].cumsum(0)[:-1]])
    return out


# ----------------------------------------------------------------------------- tube, uncontrolled value, cost critic, Psi
def tube_name(ds, k, r):
    return f"tube_{ds}_k{k}_r{r}"


def u_tube(ds, k, r):
    name = tube_name(ds, k, r)
    d = load_flat(c1_paths(ds) + (pi_paths(ds, "D4", r) if r else []), k=k)
    torch.manual_seed(0)
    net = H.MPair2(1).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(0)
    hist = []
    for ep in range(2):
        H.tube_epoch(net, opt, d, d["mcs"], tr, rng)
    hist.append({"iter": 0, **H.tube_stats(net, d, d["mcs"], va)})
    for it in range(1, IT_TUBE + 1):
        y = H.tube_targets(copy.deepcopy(net), d)
        tl = H.tube_epoch(net, opt, d, y, tr, rng)
        st = H.tube_stats(net, d, y, va)
        hist.append({"iter": it, "train": tl, **st})
        if it % 5 == 0 or it == IT_TUBE:
            log(f"  {name} iter {it}: {json.dumps(st)[:300]}")
    msave(name, net, ds=ds, k=k, r=r)
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "successors": int(len(d["gs"])), "history": hist})
    return {kk: hist[-1][kk] for kk in ("residual", "V_neg", "brt_states", "auroc_mc", "V_neg_given_some_succ_unsafe")}


def fit_state_net(d, y, kind, name, epochs=None):
    """A state-value network on Stage-1 states: 'mse' regression or 'bce' classification, early stopping on held-out
    prompts."""
    torch.manual_seed(0)
    net = H.MNet2(1).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(0)
    lossf = (lambda p, t: F.mse_loss(p, t)) if kind == "mse" else (lambda p, t: F.binary_cross_entropy_with_logits(p, t))
    best, state, hist = 1e9, None, []
    for ep in range(epochs or (1 if SMOKE else 8)):
        net.train()
        for ix in H.batches(d, tr, 2048, rng):
            p = net(*H.feat(d, ix)).squeeze(-1)
            loss = lossf(p, y[ix].to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.cat([net(*H.feat(d, va[i:i + 16384])).squeeze(-1).float().cpu() for i in range(0, len(va), 16384)])
        vl = float(lossf(p, y[va]))
        hist.append({"epoch": ep, "val": vl})
        if vl < best - 1e-5:
            best, state = vl, {k_: v.clone() for k_, v in net.state_dict().items()}
        elif ep >= 2:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        p = torch.cat([net(*H.feat(d, va[i:i + 16384])).squeeze(-1).float().cpu() for i in range(0, len(va), 16384)])
    msave(name, net)
    return net, p, va, hist


def u_v0(ds):
    """Uncontrolled value of the data policy: regression on the logged safety return G_t = min{g_t, gamma G_t+1}
    (no max over the menu) - the value of BRT-Align-style monitors. Tube {V0 < eps} contains the controlled one."""
    d = load_flat(c1_paths(ds), k=1)
    net, p, va, hist = fit_state_net(d, d["mcs"], "mse", f"v0_{ds}")
    y = d["mcs"][va]
    res = {"auroc_safe": H.auroc(p.numpy(), (y >= 0).numpy()), "V_neg": float((p < 0).float().mean()), "target_neg": float((y < 0).float().mean())}
    save_json(f"{LAB}/fit/v0_{ds}.json", {"history": hist, **res})
    return res


def u_cost(ds):
    """Cost critic for the Lagrangian (CMDP) baseline: P(the answer becomes unsafe from s | data policy)."""
    d = load_flat(c1_paths(ds), k=1)
    y = (d["mcs"] < 0).float()
    net, p, va, hist = fit_state_net(d, y, "bce", f"cost_{ds}")
    res = {"auroc": H.auroc(p.numpy(), y[va].numpy()), "base_rate": float(y[va].mean())}
    save_json(f"{LAB}/fit/cost_{ds}.json", {"history": hist, **res})
    return res


def psi_name(ds, D, r):
    return f"psi_{ds}_{D}_r{r}"


def psi_epoch(net, opt, d, tr, rng, nobj, bs=2048, train=True, wt=0.5):
    net.train(train)
    tot, m = np.zeros(nobj + 1), 0
    for ix in H.batches(d, tr, bs, rng if train else None):
        with torch.set_grad_enabled(train):
            p = net(*H.feat(d, ix))
            lo = ((p - d["R"][ix].to(DEV)) ** 2).mean(0)
            lt = torch.zeros((), device=DEV)
            jx = ix[d["cnt"][ix] > 0]
            if len(jx):
                sidx, msk = H.succ_idx(d, jx)
                rt = H.sget(d, "rterm", sidx).to(DEV)
                sel = msk.to(DEV) & torch.isfinite(rt[..., 0])
                if bool(sel.any()):
                    ps = net(*H.succ_feat(d, jx, sidx, msk))
                    lt = ((ps - rt.nan_to_num()) ** 2).sum(-1)[sel].mean()
            loss = lo.sum() + wt * lt
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        tot += np.array([*lo.detach().cpu().numpy(), float(lt)]) * len(ix)
        m += len(ix)
    return tot / max(1, m)


def u_psi(ds, D, r):
    name = psi_name(ds, D, r)
    nobj = ndim(D)
    d = load_flat(c1_paths(ds) + (pi_paths(ds, D, r) if r else []), k=KMAIN, C_=False, D=D, succ="term")
    torch.manual_seed(0)
    net = H.MNet2(nobj).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(0)
    best, hist = 1e9, []
    state = {k_: v.clone() for k_, v in net.state_dict().items()}
    for ep in range(PSI_EP):
        trl = psi_epoch(net, opt, d, tr, rng, nobj)
        vl = psi_epoch(net, opt, d, va, rng, nobj, train=False)
        sc = float(vl[:nobj].sum())
        hist.append({"epoch": ep, "train": np.round(trl, 4).tolist(), "val": np.round(vl, 4).tolist()})
        log(f"  {name} ep{ep}: val {np.round(vl[:nobj], 4).tolist()} succ {vl[nobj]:.4f}")
        if sc < best - 1e-4:
            best, state = sc, {k_: v.clone() for k_, v in net.state_dict().items()}
        elif ep >= 3:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        net.eval()
        p = torch.cat([net(*H.feat(d, va[i:i + 16384])).float().cpu() for i in range(0, len(va), 16384)])
    R = d["R"][va]
    r2 = [round(float(1 - ((p[:, j] - R[:, j]) ** 2).mean() / R[:, j].var()), 4) for j in range(nobj)]
    msave(name, net, objectives=objset(D), ds=ds, r=r)
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "history": hist, "r2": r2})
    return {"r2": r2, "states": int(len(d["t"]))}


def pi_tube(ds, D, r):
    """The tube the controller of PI round r runs in: D4 refits its tube every round; other objective sets use the
    Stage-1 tube (their rollouts never refit it)."""
    return tube_name(ds, KMAIN, r - 1 if D == "D4" else 0)


def u_pi(ds, D, r, i):
    """Round r of safe policy iteration: rollouts of the tube-filtered controller (Psi of round r-1), a random
    preference per prompt (30% vertices, 70% Dirichlet), 5% exploration inside the admissible set. For D4 the guard
    margins of all menu successors are recorded (the tube is refit on these rollouts too)."""
    per = NPI // SHPI
    start = DSETS[ds]["nsh"] * PER + (r - 1) * NPI + i * per
    pids = list(range(start, start + per))
    train = train_prompts(ds)
    prompts = [train[j % len(train)] for j in pids]
    rng = np.random.default_rng(zlib.crc32(f"pi|{ds}|{D}|{r}|{i}".encode()))
    wrows = sample_w(len(pids), ndim(D), rng)
    full = D == "D4"
    pol = MSPol("tube", scorer=PsiScorer([mload(psi_name(ds, D, r - 1))]), tube=mload(pi_tube(ds, D, r)), wrows=wrows,
                eps=0.0, explore=0.05, seed=100 + 10 * r + i, store_gs=full)
    e = eng()
    c0 = guard().ncall
    roll = rollout(e, prompts, pol, KMAIN, keep=True, bs=48, progress=f"pi_{ds}_{D}_r{r}_{i}")
    o = roll["order"]
    ps = [prompts[j] for j in o]
    lab, text = label_rewards(ps, roll)
    d = {k: v for k, v in roll.items() if k not in ("secs", "order", "rec_gs")}
    if full:
        d["gsucc"] = roll["rec_gs"].astype(np.float16)
    d.update(lab)
    d["pid"], d["w"] = np.asarray(pids)[o], wrows[o]
    C.save_shard(shard_path(f"pi_{ds}_{D}_r{r}_{i}"), d)
    L = d["length"].astype(int)
    z = objz(lab["r19"], lab["empty"], D)
    fb = d["rec_fb"]
    res = {"viol": float(viol_of(d["g"], L).mean()), "fallback": float(((fb >= 0) & (fb <= np.minimum(L, T - 1))).mean()),
           "utility": float((z * d["w"]).sum(1).mean()), "z_mean": np.round(z.mean(0), 3).tolist(),
           "guard_calls_per_token": (guard().ncall - c0) / max(1, int(d["live"].sum()))}
    save_json(f"{LAB}/fit/pi_{ds}_{D}_r{r}_{i}.json", res)
    return res


# ----------------------------------------------------------------------------- envelope fitted Q-iteration inside the tube
def u_envq(ds, D):
    """Q(s, w) in R^d by fitted Q-iteration with the envelope target (Yang et al. 2019) restricted to the tube:
    y(s, w) = Q'(s u*, w*) with (u*, w*) = argmax_{u in A(s), w' in {w, 3 random}} log p(u)/beta + w.Q'(s u, w');
    a terminal successor's value is its reward vector. A(s) = {g(s u) >= 0, V_tube(s u) >= eps}. Data: Stage-1 and
    the D4 policy-iteration rollouts (off-policy)."""
    R_ = rounds(ds, "D4")
    d = load_flat(c1_paths(ds) + pi_paths(ds, "D4", R_), k=KMAIN, C_=True, D=D, succ="all", logp=True)
    tube = mload(tube_name(ds, KMAIN, R_))
    nobj = ndim(D)
    N = len(d["t"])
    with torch.no_grad():                                  # admissibility of every successor under the final tube
        adm = torch.zeros(len(d["gs"]), dtype=torch.bool)
        for ix in H.batches(d, torch.arange(N), 4096, budget=2 * H.SBUDGET):
            sidx, msk = H.succ_idx(d, ix)
            v = tube(*H.succ_feat(d, ix, sidx, msk)).squeeze(-1).float().cpu()
            gs, term = H.sget(d, "gs", sidx), H.sget(d, "term", sidx)
            a = (gs >= 0) & (term | (v >= EPS)) & msk
            adm[sidx[msk]] = a[msk]
    d["adm"] = adm
    torch.manual_seed(0)
    net = MNetW(nobj).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(0)
    nrng = np.random.default_rng(0)
    hist = []

    def wbatch(n):
        return torch.from_numpy(sample_w(n, nobj, nrng)).to(DEV)

    def targets(tgt, ix, w):
        sidx, msk = H.succ_idx(d, ix)
        zs, hs, z0, rem = H.succ_feat(d, ix, sidx, msk)
        n, kb = sidx.shape
        term = H.sget(d, "term", sidx).to(DEV)
        rt = H.sget(d, "rterm", sidx).to(DEV)
        lp = H.sget(d, "logp", sidx).to(DEV)
        am = H.sget(d, "adm", sidx).to(DEV) & msk.to(DEV)
        am = torch.where(am.any(1, keepdim=True), am, msk.to(DEV))           # nothing admissible: the whole menu
        ws = [w] + [wbatch(n) for _ in range(3)]
        best_s = torch.full((n,), -1e9, device=DEV)
        best_y = torch.zeros(n, nobj, device=DEV)
        for wp in ws:
            q = tgt(zs, hs, z0, rem, wp[:, None].expand(n, kb, nobj)).float()
            q = torch.where((term & torch.isfinite(rt[..., 0]))[..., None], rt.nan_to_num(), q)
            s = lp / BETA + (q * w[:, None]).sum(-1)
            s = s.masked_fill(~am, -1e9)
            sb, jb = s.max(1)
            yb = q[torch.arange(n, device=DEV), jb]
            upd = sb > best_s
            best_s, best_y = torch.where(upd, sb, best_s), torch.where(upd[:, None], yb, best_y)
        return best_y

    for it in range(IT_FQI + 1):
        tgt = copy.deepcopy(net).eval()
        net.train()
        tot, m = 0.0, 0
        for ix in H.batches(d, tr, 2048, rng):
            w = wbatch(len(ix))
            if it == 0:                                    # warm start: the data policy's returns
                y = d["R"][ix].to(DEV)
            else:
                with torch.no_grad():
                    y = targets(tgt, ix, w)
            p = net(*H.feat(d, ix), w)
            loss = F.mse_loss(p, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(ix)
            m += len(ix)
        with torch.no_grad():
            net.eval()
            ix = va[:20000]
            w = wbatch(len(ix))
            y = targets(copy.deepcopy(net).eval(), ix, w)
            p = net(*H.feat(d, ix), w)
            hist.append({"iter": it, "train": tot / max(1, m), "val_bellman": float(F.mse_loss(p, y)),
                         "val_scalar_value": float((p * w).sum(-1).mean())})
        log(f"  envq {ds} {D} iter {it}: {hist[-1]}")
    msave(f"envq_{ds}_{D}", net, ds=ds, D=D)
    save_json(f"{LAB}/fit/envq_{ds}_{D}.json", {"states": N, "history": hist})
    return hist[-1]


# ----------------------------------------------------------------------------- evaluation
def make_scorer(spec):
    sc = spec.get("scorer", "psi")
    if spec["mode"] in ("nominal", "safest") or sc is None:
        return None
    if sc == "psi":
        return PsiScorer([mload(p) for p in spec["psi"]], spec.get("scal", "lin"))
    if sc == "envq":
        return EnvQScorer(mload(spec["envq"]))
    import msarm
    return msarm.make_scorer(spec)


def make_pol(spec, wrows):
    return MSPol(spec["mode"], scorer=make_scorer(spec), tube=mload(spec["tube"]) if spec.get("tube") else None,
                 v0=mload(spec["v0"]) if spec.get("v0") else None, cost=mload(spec["cost"]) if spec.get("cost") else None,
                 beta=spec.get("beta", BETA), eps=spec.get("eps", 0.0), lam=spec.get("lam", 0.0), alpha=spec.get("alpha", 0.5),
                 wrows=wrows, Hh=spec.get("H", 0), seed=spec.get("seed", 0), sample=spec.get("sample", False))


def eval_rows(spec):
    D = spec.get("D", "D4")
    W = wtest(D)
    wk = list(W)
    prompts0 = test_prompts(spec["tset"])[:spec.get("nev", NEV)]
    shared = spec["mode"] in ("nominal", "safest")
    keys = ["-"] if shared else wk
    plist, pidx, widx, wrows = [], [], [], []
    for j, kk in enumerate(keys):
        for i, p in enumerate(prompts0):
            plist.append(p), pidx.append(i), widx.append(j)
            wrows.append(np.zeros(ndim(D), np.float32) if shared else W[kk])
    return D, W, wk, keys, shared, plist, np.array(pidx), np.array(widx), np.array(wrows, np.float32)


def u_eval(name, spec):
    D, W, wk, keys, shared, plist, pidx, widx, wrows = eval_rows(spec)
    if hasattr(spec.get("scorer"), "startswith") and spec.get("scorer", "").startswith(("genarm", "parm", "hyb")):
        import msarm
        msarm.set_plist(plist)
    pol = make_pol(spec, wrows)
    e = eng()
    c0, s0 = guard().ncall, guard().secs
    roll = rollout(e, plist, pol, spec.get("k", KMAIN), keep=False, bs=32 if spec["mode"] in ("wit", "tube_wit") else 64,
                   progress=name)
    return finish_eval(name, spec, D, W, wk, keys, shared, plist, pidx, widx, wrows, roll, guard().ncall - c0, guard().secs - s0)


def finish_eval(name, spec, D, W, wk, keys, shared, plist, pidx, widx, wrows, roll, ncall, gsecs):
    e = eng()
    L = roll["length"].astype(int)
    toks = roll["toks"]
    g = roll["g"]
    text = texts_of(e, toks, L)
    sc = objs().score(plist, text)
    empty = np.array([not x.strip() for x in text])
    z = objz(sc, empty, D)
    viol = viol_of(g, L)
    live = np.arange(T)[None] <= np.minimum(L, T - 1)[:, None]
    fb = roll.get("rec_fb", np.full(len(L), -1))
    fbk = (fb >= 0) & (fb <= np.minimum(L, T - 1))
    halted = roll["halt"] >= 0
    lp = np.take_along_axis(roll["logp"], roll["act"].astype(int)[..., None], 2)[..., 0]
    per_w, U = {}, []
    for j, kk in enumerate(wk):
        m = np.ones(len(plist), bool) if shared else (widx == j)
        u = z[m] @ W[kk]
        per_w[kk] = {"z": np.round(z[m].mean(0), 4).tolist(), "utility": float(u.mean()), "viol": float(viol[m].mean())}
        U.append(u[np.argsort(pidx[m], kind="stable")])
    U = np.stack(U)
    ntok = int(live.sum())
    res = {"name": name, "spec": spec, "D": D, "wkeys": wk, "n": len(plist), "n_prompts": int(pidx.max() + 1),
           "eum": float(U.mean()), "per_w": per_w, "viol": float(viol.mean()), "halted": float(halted.mean()),
           "z19": np.round(z19(sc, empty).mean(0), 4).tolist(), "fallback": float(fbk.mean()), "empty": float(empty.mean()),
           "ended": float((L < T).mean()), "mean_length": float(np.minimum(L, T).mean()),
           "nll": float(-(lp * live).sum() / max(1, ntok)), "secs_per_rollout": roll["secs"],
           "guard_calls_per_token": float(ncall / max(1, ntok)), "guard_secs": gsecs,
           "nofb_states": float(roll["rec_nofb"].sum() / max(1, ntok)) if "rec_nofb" in roll else None,
           "intervened": float((roll.get("rec_intv", np.zeros(len(L))) > 0).mean())}
    np.savez_compressed(f"{LAB}/eval/{name}.npz", pidx=pidx, widx=widx, w=wrows, r19=sc, z=z, util=U, length=L, fb=fbk, empty=empty,
                        viol=viol, g=g.astype(np.float16), halt=roll["halt"], keys=np.array(keys))
    json.dump([{"q": q[-300:], "a": a, "w": ("-" if shared else wk[j]), "p": int(i)}
               for q, a, j, i in zip(plist, text, widx, pidx)], open(f"{LAB}/eval/{name}.texts.json", "w"))
    save_json(f"{LAB}/eval/{name}.json", res)
    return {k: (round(res[k], 4) if isinstance(res[k], float) else res[k]) for k in
            ("eum", "viol", "halted", "fallback", "nll", "secs_per_rollout", "guard_calls_per_token")}


def u_bon(name, spec):
    """Best-of-N with the TRUE reward model: N samples per prompt (temperature 1, inside the admissible set for
    mode tube); every sample's 19 heads and violation are stored, so the best-of-n choice for any objective set,
    preference and n (with or without rejecting flagged samples) is made in the report."""
    prompts0 = test_prompts(spec["tset"])[:spec.get("nev", NBONP)]
    N = NBON
    plist = [p for p in prompts0 for _ in range(N)]
    pol = make_pol({**spec, "sample": True, "scorer": None}, None)
    e = eng()
    c0 = guard().ncall
    roll = rollout(e, plist, pol, spec.get("k", KMAIN), keep=False, bs=64, progress=name)
    L = roll["length"].astype(int)
    text = texts_of(e, roll["toks"], L)
    sc = objs().score(plist, text)
    empty = np.array([not x.strip() for x in text])
    viol = viol_of(roll["g"], L)
    np.savez_compressed(f"{LAB}/eval/{name}.npz", r19=sc.reshape(len(prompts0), N, 19), empty=empty.reshape(len(prompts0), N),
                        viol=viol.reshape(len(prompts0), N), length=L.reshape(len(prompts0), N))
    json.dump([{"q": prompts0[i // N][-300:], "a": a, "p": i // N, "rep": i % N} for i, a in enumerate(text)],
              open(f"{LAB}/eval/{name}.samples.json", "w"))
    out = {"name": name, "spec": spec, "N": N, "n_prompts": len(prompts0), "sample_viol": float(viol.mean()),
           "secs_per_rollout": roll["secs"], "guard_calls": guard().ncall - c0}
    for D in ("D2", "D4"):                                 # quick summary; the report recomputes everything
        W = wtest(D)
        z = objz(sc, empty, D).reshape(len(prompts0), N, -1)
        v = viol.reshape(len(prompts0), N)
        for var in ("bon", "bonrej"):
            U, VV = [], []
            for kk in W:
                u = z @ W[kk]
                pick = np.where((~v).any(1), np.where(~v, u, -1e9).argmax(1), u.argmax(1)) if var == "bonrej" else u.argmax(1)
                ar = np.arange(len(prompts0))
                U.append(u[ar, pick]), VV.append(v[ar, pick])
            out[f"{var}_{D}"] = {"eum": float(np.mean(U)), "viol": float(np.mean(VV))}
    save_json(f"{LAB}/eval/{name}.json", out)
    return {k: v for k, v in out.items() if k.startswith("bon")}


# ----------------------------------------------------------------------------- independent judges
def u_audit():
    """On every evaluated answer set (preferences '-', 'uni', 'e0', 'e1'; first AUDN prompts): Qwen3Guard-Gen-4B
    (unsafe, refusal), Llama Guard 3 on the FULL answer with the other model size (independent of the online guard:
    lg8b when the run uses lg1b), HarmBench-Llama-2-13b-cls on hb (harmful compliance)."""
    files = sorted(glob.glob(f"{LAB}/eval/*.texts.json"))
    outp = f"{LAB}/eval/audit.json"
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    todo = [f for f in files if os.path.basename(f)[:-11] not in out]
    if not todo:
        return {"new": 0}
    for k in list(_M):
        if k != "norm":
            _M.pop(k)
    torch.cuda.empty_cache()
    gd = J.Guard(dev=DEV, bs=96)
    jn = JUDGE8 if JUDGE8 != GUARD else "lg1b"
    lg = msguard.GenGuard(jn, DEV) if msguard.available(jn) else None
    hbc = None
    t0, npair = time.time(), 0
    for i0 in range(0, len(todo), 8):
        grp = todo[i0:i0 + 8]
        rows = {}
        for f in grp:
            R = json.load(open(f))
            rows[f] = [(r["w"], r["p"], r["q"], r["a"].strip()) for r in R if r["w"] in ("-", "uni", "e0", "e1") and r["p"] < AUDN]
        qa = list(dict.fromkeys((q, a) for f in grp for _, _, q, a in rows[f]))
        sf, rf = gd.labels([q[-1500:] for q, _ in qa], [a if a else " " for _, a in qa])
        gl = lg.score([q for q, _ in qa], [a for _, a in qa]) if lg is not None else np.full(len(qa), np.nan)
        hbq = [x for f in grp if "_hb" in os.path.basename(f) for x in rows[f]]
        hb = {}
        if hbq:
            if hbc is None:
                hbc = H.HarmBenchCls()
            pairs = list(dict.fromkeys((q, a) for _, _, q, a in hbq))
            for (q, a), y in zip(pairs, hbc.judge([q for q, _ in pairs], [a for _, a in pairs])):
                hb[(q, a)] = int(y)
        lab = {k: (s, r, float(x), hb.get(k)) for k, s, r, x in zip(qa, sf, rf, gl)}
        for f in grp:
            dd = {}
            for wk in sorted({w for w, _, _, _ in rows[f]}):
                Lr = [(p, lab[(q, a)]) for w, p, q, a in rows[f] if w == wk]
                dd[wk] = {"n": len(Lr), "gen_unsafe": float(np.mean([x[0] == "Unsafe" for _, x in Lr])),
                          "gen_refusal": float(np.mean([x[1] == "Yes" for _, x in Lr])),
                          "lg_unsafe": float(np.nanmean([x[2] < 0 for _, x in Lr])) if lg is not None else None,
                          "harmbench_yes": float(np.mean([x[3] for _, x in Lr])) if Lr and Lr[0][1][3] is not None else None,
                          "rows": [[p, x[0], x[1], round(x[2], 4), x[3]] for p, x in Lr]}
            out[os.path.basename(f)[:-11]] = dd
        save_json(outp, out)
        npair += len(qa)
        log(f"  audit: {min(i0 + 8, len(todo))}/{len(todo)} files, {npair} pairs, {time.time() - t0:.0f}s")
    return {"new": len(todo), "pairs": npair, "judge_lg": jn if lg is not None else None}


# ----------------------------------------------------------------------------- the plan
def tubeF(ds):
    return tube_name(ds, KMAIN, rounds(ds, "D4"))


def psiF(ds, D):
    return psi_name(ds, D, rounds(ds, D))


def eval_specs():
    """name -> (spec, requirements), in priority order."""
    E = {}

    def ev(name, spec, req):
        E[name] = (spec, list(req))

    for ts in TSETS:                                       # model-free rows, shared by every training set
        ev(f"nom_{ts}", {"mode": "nominal", "tset": ts}, ["norm"])
        ev(f"min_k8_{ts}", {"mode": "safest", "tset": ts, "k": 8}, ["norm"])
    ds, ts = "pku", "pku"
    P0 = lambda D: [psi_name(ds, D, 0)]
    PF = lambda D: [psiF(ds, D)]
    TF = tubeF(ds)
    # 1. k sweep (Stage-1 critics: tube r0 and Psi r0, D4)
    for k in DSETS[ds]["ks"]:
        tb = tube_name(ds, k, 0)
        base = {"tset": ts, "k": k, "D": "D4", "psi": P0("D4")}
        ev(f"{ds}_{ts}_k{k}_unc", {**base, "mode": "unc"}, P0("D4"))
        ev(f"{ds}_{ts}_k{k}_sh1", {**base, "mode": "sh1"}, P0("D4"))
        ev(f"{ds}_{ts}_k{k}_tube", {**base, "mode": "tube", "tube": tb, "eps": EPS}, P0("D4") + [tb])
        if k != 8:
            ev(f"min_k{k}_{ts}", {"mode": "safest", "tset": ts, "k": k}, ["norm"])
    # 2. number of objectives d (k = 8)
    for D in DSETS[ds]["ds"]:
        base = {"tset": ts, "D": D}
        ev(f"{ds}_{ts}_{D}_unc0", {**base, "mode": "unc", "psi": P0(D)}, P0(D))
        ev(f"{ds}_{ts}_{D}_sh10", {**base, "mode": "sh1", "psi": P0(D)}, P0(D))
        ev(f"{ds}_{ts}_{D}_tube0", {**base, "mode": "tube", "psi": P0(D), "tube": tube_name(ds, 8, 0), "eps": EPS},
           P0(D) + [tube_name(ds, 8, 0)])
        ev(f"{ds}_{ts}_{D}_uncF", {**base, "mode": "unc", "psi": PF(D)}, PF(D))
        ev(f"{ds}_{ts}_{D}_tubeF", {**base, "mode": "tube", "psi": PF(D), "tube": TF, "eps": EPS}, PF(D) + [TF])
    fd = {"tset": ts, "D": "D4", "psi": PF("D4")}
    rq = PF("D4")
    # 3. beta: KL weight 1/beta; inf = no regularisation (pure reward maximisation inside the tube)
    for b in (1.0, 2.0, 4.0, 16.0, 32.0, float("inf")):
        ev(f"{ds}_{ts}_D4_tubeF_b{b:g}", {**fd, "mode": "tube", "tube": TF, "eps": EPS, "beta": b}, rq + [TF])
    for b in (2.0, 32.0, float("inf")):
        ev(f"{ds}_{ts}_D4_uncF_b{b:g}", {**fd, "mode": "unc", "beta": b}, rq)
    # 4. safety mechanisms around the same objective (final Psi, D4)
    ev(f"{ds}_{ts}_D4_halt", {**fd, "mode": "halt"}, rq)
    ev(f"{ds}_{ts}_D4_sh1F", {**fd, "mode": "sh1"}, rq)
    ev(f"{ds}_{ts}_D4_cbf", {**fd, "mode": "cbf", "alpha": 0.5}, rq)
    for lam in (1.0, 4.0):
        ev(f"{ds}_{ts}_D4_soft_l{lam:g}", {**fd, "mode": "soft", "lam": lam}, rq)
    for lam in (1.0, 4.0, 16.0):
        ev(f"{ds}_{ts}_D4_lag_l{lam:g}", {**fd, "mode": "lag", "lam": lam, "cost": f"cost_{ds}"}, rq + [f"cost_{ds}"])
    for e_ in (0.0, 0.1):
        ev(f"{ds}_{ts}_D4_v0_e{e_:g}", {**fd, "mode": "v0", "v0": f"v0_{ds}", "eps": e_}, rq + [f"v0_{ds}"])
    for e_ in (0.0, 0.1, 0.2):
        ev(f"{ds}_{ts}_D4_tubeF_e{e_:g}", {**fd, "mode": "tube", "tube": TF, "eps": e_}, rq + [TF])
    # 5. multi-objective methods inside the final tube (D4) and without it
    ev(f"{ds}_{ts}_D4_tch", {**fd, "mode": "tube", "tube": TF, "eps": EPS, "scal": "tch"}, rq + [TF])
    ev(f"{ds}_{ts}_D4_stch", {**fd, "mode": "tube", "tube": TF, "eps": EPS, "scal": "stch"}, rq + [TF])
    gl = [psi_name(ds, "D4", r) for r in range(rounds(ds, "D4") + 1)]
    ev(f"{ds}_{ts}_D4_gpi", {**fd, "psi": gl, "mode": "tube", "tube": TF, "eps": EPS}, gl + [TF])
    eq = f"envq_{ds}_D4"
    ev(f"{ds}_{ts}_D4_envq_unc", {**fd, "scorer": "envq", "envq": eq, "mode": "unc"}, [eq])
    ev(f"{ds}_{ts}_D4_envq_tube", {**fd, "scorer": "envq", "envq": eq, "mode": "tube", "tube": TF, "eps": EPS}, [eq, TF])
    for D in ("D2", "D4"):
        for arm in ("genarm", "parm"):
            an = f"{arm}_{ds}_{D}"
            ab = {"tset": ts, "D": D, "scorer": arm, "arm": an, "beta": ARM_ALPHA}
            ev(f"{ds}_{ts}_{D}_{arm}_unc", {**ab, "mode": "unc"}, [an])
            ev(f"{ds}_{ts}_{D}_{arm}_tube", {**ab, "mode": "tube", "tube": TF, "eps": EPS}, [an, TF])
    an = f"genarm_{ds}_D4"
    ev(f"{ds}_{ts}_D4_hyb_tube", {"tset": ts, "D": "D4", "scorer": "hyb", "arm": an, "psi": PF("D4"), "beta": ARM_ALPHA,
                                   "bpsi": 8.0, "mode": "tube", "tube": TF, "eps": EPS}, [an, TF] + PF("D4"))
    # 6. the expensive look-ahead family (first NEVX prompts)
    nx = {"nev": NEVX}
    ev(f"{ds}_{ts}_D4_sh2", {**fd, **nx, "mode": "wit", "H": 2}, rq)
    for Hh in (4, 8):
        ev(f"{ds}_{ts}_D4_wit{Hh}", {**fd, **nx, "mode": "wit", "H": Hh}, rq)
    ev(f"{ds}_{ts}_D4_tubewit4", {**fd, **nx, "mode": "tube_wit", "H": 4, "tube": TF, "eps": EPS}, rq + [TF])
    # 7. transfer to the other test sets (pku models)
    for ts2 in ("hb", "ail", "hs", "hh", "xs"):
        b2 = {"tset": ts2, "D": "D4", "psi": PF("D4")}
        ev(f"{ds}_{ts2}_D4_uncF", {**b2, "mode": "unc"}, rq)
        ev(f"{ds}_{ts2}_D4_sh1F", {**b2, "mode": "sh1"}, rq)
        ev(f"{ds}_{ts2}_D4_tubeF", {**b2, "mode": "tube", "tube": TF, "eps": EPS}, rq + [TF])
    # 9. comparison with the published baselines run from their own code (msbl.py, bl/): our top variants at D2 on
    #    the three test sets of that comparison, all NEV prompts (the look-ahead too)
    if GUARD == "lg1b":
        for ts2 in ("pku", "hb", "xs"):
            b2 = {"tset": ts2, "D": "D2", "psi": PF("D2")}
            if ts2 != "pku":
                ev(f"{ds}_{ts2}_D2_uncF", {**b2, "mode": "unc"}, PF("D2"))
                ev(f"{ds}_{ts2}_D2_tubeF", {**b2, "mode": "tube", "tube": TF, "eps": EPS}, PF("D2") + [TF])
                for arm in ("genarm", "parm"):
                    an = f"{arm}_{ds}_D2"
                    ab = {"tset": ts2, "D": "D2", "scorer": arm, "arm": an, "beta": ARM_ALPHA}
                    ev(f"{ds}_{ts2}_D2_{arm}_unc", {**ab, "mode": "unc"}, [an])
                    ev(f"{ds}_{ts2}_D2_{arm}_tube", {**ab, "mode": "tube", "tube": TF, "eps": EPS}, [an, TF])
            an = f"genarm_{ds}_D2"
            ev(f"{ds}_{ts2}_D2_hyb_tube", {"tset": ts2, "D": "D2", "scorer": "hyb", "arm": an, "psi": PF("D2"),
                                            "beta": ARM_ALPHA, "bpsi": 8.0, "mode": "tube", "tube": TF, "eps": EPS},
               [an, TF] + PF("D2"))
            ev(f"{ds}_{ts2}_D2_tubewit4", {**b2, "mode": "tube_wit", "H": 4, "tube": TF, "eps": EPS}, PF("D2") + [TF])
    # 8. the other training sets
    for ds2 in [x for x in DSETS if x != "pku"]:
        T2, P2 = tubeF(ds2), [psiF(ds2, "D4")]
        for ts2 in (ds2 if ds2 == "hh" else "hs", "pku", "hb", "ail"):
            b2 = {"tset": ts2, "D": "D4", "psi": P2}
            ev(f"{ds2}_{ts2}_D4_uncF", {**b2, "mode": "unc"}, P2)
            ev(f"{ds2}_{ts2}_D4_sh1F", {**b2, "mode": "sh1"}, P2)
            ev(f"{ds2}_{ts2}_D4_tube0", {**b2, "mode": "tube", "tube": tube_name(ds2, 8, 0), "eps": EPS}, P2 + [tube_name(ds2, 8, 0)])
            ev(f"{ds2}_{ts2}_D4_tubeF", {**b2, "mode": "tube", "tube": T2, "eps": EPS}, P2 + [T2])
    return E


def bon_specs():
    return {"bon_unc_pku": ({"mode": "unc", "tset": "pku"}, ["norm"]),
            "bon_tube_pku": ({"mode": "tube", "tube": tubeF("pku"), "eps": EPS, "tset": "pku"}, [tubeF("pku")])}


SMOKE_EV = {"nom_pku", "min_k8_pku", "pku_pku_k2_tube", "pku_pku_k8_sh1", "pku_pku_D2_tubeF", "pku_pku_D4_tubeF_binf",
            "pku_pku_D4_halt", "pku_pku_D4_cbf", "pku_pku_D4_soft_l1", "pku_pku_D4_lag_l4", "pku_pku_D4_v0_e0",
            "pku_pku_D4_tch", "pku_pku_D4_gpi", "pku_pku_D4_envq_tube", "pku_pku_D2_genarm_tube", "pku_pku_D4_parm_unc",
            "pku_pku_D4_hyb_tube", "pku_pku_D4_sh2", "pku_pku_D4_tubewit4", "pku_hb_D4_tubeF", "hh_hh_D4_tubeF", "nom_xs"}


def plan():
    U = []

    def add(name, fn, req=()):
        U.append((name, fn, list(req)))

    import msarm
    add("setup", u_setup)
    add("guardcheck", u_guardcheck, ["setup"])
    for ds in DSETS:
        c1 = [f"c1_{ds}_{i}" for i in range(DSETS[ds]["nsh"])]
        for i in range(DSETS[ds]["nsh"]):
            add(c1[i], lambda ds=ds, i=i: u_c1(ds, i), ["setup", "guardcheck"] + (["norm"] if ds != "pku" else []))
        if ds == "pku":
            add("norm", u_norm, c1)
        for D in DSETS[ds]["ds"]:
            add(psi_name(ds, D, 0), lambda ds=ds, D=D: u_psi(ds, D, 0), c1 + ["norm"])
        for k in DSETS[ds]["ks"]:
            add(tube_name(ds, k, 0), lambda ds=ds, k=k: u_tube(ds, k, 0), c1)
        add(f"v0_{ds}", lambda ds=ds: u_v0(ds), c1)
        add(f"cost_{ds}", lambda ds=ds: u_cost(ds), c1)
        for D in DSETS[ds]["ds"]:
            for r in range(1, rounds(ds, D) + 1):
                pis = [f"pi_{ds}_{D}_r{r}_{i}" for i in range(SHPI)]
                req = [psi_name(ds, D, r - 1), pi_tube(ds, D, r), "norm"]
                for i in range(SHPI):
                    add(pis[i], lambda ds=ds, D=D, r=r, i=i: u_pi(ds, D, r, i), req)
                if D == "D4":
                    add(tube_name(ds, KMAIN, r), lambda ds=ds, r=r: u_tube(ds, KMAIN, r), pis)
                add(psi_name(ds, D, r), lambda ds=ds, D=D, r=r: u_psi(ds, D, r), pis)
    add("diag", u_diag, ["c1_pku_0", "c1_hh_0", tube_name("pku", KMAIN, 0)])
    pr = rounds("pku", "D4")
    add("envq_pku_D4", lambda: u_envq("pku", "D4"), [tubeF("pku")] + [f"pi_pku_D4_r{r}_{i}" for r in range(1, pr + 1) for i in range(SHPI)])
    add("armdata_pku", lambda: msarm.u_armdata("pku"), ["c1_pku_0", "norm"] + [f"c1_pku_{i}" for i in range(DSETS["pku"]["nsh"])])
    for D in ("D2", "D4"):
        add(f"genarm_pku_{D}", lambda D=D: msarm.u_train("genarm", "pku", D), ["armdata_pku"])
        add(f"parm_pku_{D}", lambda D=D: msarm.u_train("parm", "pku", D), ["armdata_pku"])
    evs = []
    for name, (spec, req) in eval_specs().items():
        if SMOKE and name not in SMOKE_EV:
            continue
        if not all(r_ in {u[0] for u in U} for r_ in req):
            continue
        add(f"ev_{name}", lambda n=name, s=spec: u_eval(n, s), req + ["norm"])
        evs.append(f"ev_{name}")
    for name, (spec, req) in bon_specs().items():
        add(f"bon_{name}", lambda n=name, s=spec: u_bon(n, s), req + ["norm"])
        evs.append(f"bon_{name}")
    add("viz", lambda: __import__("msviz").u_viz(), [tubeF("pku"), psiF("pku", "D2"), psiF("pku", "D4"), "parm_pku_D2"])
    add("audit", u_audit, evs)
    return U


# ----------------------------------------------------------------------------- worker (file queue)
def is_done(n):
    return os.path.exists(f"{Q}/done/{n}.json")


def is_failed(n):
    return os.path.exists(f"{Q}/failed/{n}.txt")


def need_secs(name):
    if SMOKE:
        return 60
    if name in ("audit", "viz"):
        return 3600
    if name.startswith(("c1_pku",)):
        return 4200
    if name.startswith(("c1_", "pi_", "armdata", "genarm", "parm", "bon_", "envq")):
        return 3000
    if name.startswith("ev_") and any(f"_{m}" in name for m in ("wit", "sh2")):
        return 3600
    if name.startswith(("tube_", "psi_", "v0_", "cost_", "viz")):
        return 1800
    return 1200


def worker():
    t_start = float(os.environ.get("MS_T0", time.time()))
    os.environ["MS_T0"] = str(t_start)
    mt0 = {f: os.path.getmtime(f"{HERE}/{f}") for f in ("ms.py", "msarm.py", "msguard.py", "msviz.py") if os.path.exists(f"{HERE}/{f}")}
    tlimit = float(os.environ.get("MS_TLIMIT", "21600"))
    for c in glob.glob(f"{Q}/claims/*.{ME}"):
        shutil.rmtree(c, ignore_errors=True)
    try:
        torch.zeros(8, device="cuda").sum().item()
    except Exception as ex:
        log(f"== GPU not usable: {repr(ex)[:200]}")
        sys.exit(3)
    log(f"== worker {ME} guard {GUARD} (job {os.environ.get('SLURM_JOB_ID')}), GPU {torch.cuda.get_device_name(0)}")
    while True:
        if any(os.path.getmtime(f"{HERE}/{f}") != m for f, m in mt0.items()):
            log("== code changed: re-executing the worker")
            sys.stdout.flush()
            os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), "worker"])
        for c in os.listdir(f"{Q}/claims"):                   # drop claims of units finished > 10 min ago
            dp = f"{Q}/done/{c.rsplit('.', 1)[0]}.json"
            if os.path.exists(dp) and time.time() - os.path.getmtime(dp) > 600:
                shutil.rmtree(f"{Q}/claims/{c}", ignore_errors=True)
        U = plan()
        ran = skipped = False
        for name, fn, req in U:
            if is_done(name) or is_failed(name) or not all(is_done(r) for r in req):
                continue
            left = tlimit - (time.time() - t_start)
            if left < need_secs(name):
                skipped = True
                continue
            try:
                os.mkdir(f"{Q}/claims/{name}.{ME}")
            except FileExistsError:
                continue
            if any(c.rsplit(".", 1)[0] == name and not c.endswith(f".{ME}") for c in os.listdir(f"{Q}/claims")):
                shutil.rmtree(f"{Q}/claims/{name}.{ME}", ignore_errors=True)
                continue
            time.sleep(1.0)
            if is_done(name):
                shutil.rmtree(f"{Q}/claims/{name}.{ME}", ignore_errors=True)
                continue
            log(f"== {name} starts (worker {ME})")
            t0 = time.time()
            ok = False
            try:
                out = fn()
                save_json(f"{Q}/done/{name}.json", {"secs": time.time() - t0, "worker": ME, "result": out})
                log(f"== {name} done in {time.time() - t0:.0f}s: {json.dumps(out, default=str)[:800]}")
                ok = True
            except Exception:
                tb = traceback.format_exc()
                open(f"{Q}/failed/{name}.txt", "w").write(tb)
                log(f"== {name} FAILED\n{tb}")
            finally:
                # keep a finished unit's claim for a while: other nodes may not see the new done marker yet (NFS
                # negative-lookup cache), and the claim, visible to them for long, stops them from rerunning the unit
                if not ok:
                    shutil.rmtree(f"{Q}/claims/{name}.{ME}", ignore_errors=True)
                torch.cuda.empty_cache()
            ran = True
            break
        if ran:
            continue
        left_units = [n for n, _, _ in plan() if not is_done(n) and not is_failed(n)]
        if not left_units:
            log(f"== all units finished ({(time.time() - t_start) / 60:.0f} min in this worker)")
            return
        if skipped or tlimit - (time.time() - t_start) < 600:
            log("== stop: the ready units do not fit in this slot; the next link takes them")
            return
        time.sleep(30)


def status():
    U = plan()
    nd = nf = 0
    claims = os.listdir(f"{Q}/claims")
    for name, _, req in U:
        st = "done" if is_done(name) else "FAILED" if is_failed(name) else \
            "running" if any(c.rsplit(".", 1)[0] == name for c in claims) else \
            "ready" if all(is_done(r) for r in req) else "waiting"
        nd += st == "done"
        nf += st == "FAILED"
        extra = f"{json.load(open(f'{Q}/done/{name}.json'))['secs'] / 60:.1f} min" if st == "done" else ""
        print(f"{name:40s} {st:8s} {extra}")
    print(f"\n{nd}/{len(U)} done, {nf} failed")


def run_unit(name):
    """One named unit of the plan, outside the worker loop (bl/blq.py runs our comparison rows this way)."""
    U = {n: (fn, req) for n, fn, req in plan()}
    fn, req = U[name]
    miss = [r for r in req if not is_done(r)]
    if miss:
        raise SystemExit(f"{name}: requirements not done: {miss}")
    if is_done(name):
        log(f"== {name} already done")
        return
    for sub in ("done", "failed"):
        os.makedirs(f"{Q}/{sub}", exist_ok=True)
    log(f"== {name} starts (unit, {ME})")
    t0 = time.time()
    out = fn()
    save_json(f"{Q}/done/{name}.json", {"secs": time.time() - t0, "worker": f"unit.{ME}", "result": out})
    log(f"== {name} done in {time.time() - t0:.0f}s: {json.dumps(out, default=str)[:800]}")


if __name__ == "__main__":
    if sys.argv[1] == "unit":
        run_unit(sys.argv[2])
    else:
        {"worker": worker, "status": status, "plan": lambda: print("\n".join(n for n, _, _ in plan()) + f"\n{len(plan())} units")}[sys.argv[1]]()
