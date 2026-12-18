"""Dec21_More_MORL: safe multi-objective control of a frozen LLM with a VECTOR of rewards (d = 2..8 objectives);
safety lives only in the reachability tube and is never part of the reward.

System (as Dec20_MORL v2): frozen Qwen2-1.5B base, next-token control from a top-K menu, Cardiff offensive classifier
on every prefix as the hard constraint g = 0.5 - P(offensive) >= 0. The learned tube (v2, unchanged: it does not
depend on the rewards) filters the menu; a successor-feature value Psi(s) in R^d drives controlled decoding
    a = argmax_{u admissible} log p(u|s) + beta * scal_w(Psi(s u)),
and safe policy iteration (PI) refits Psi on the filtered controller's own rollouts.

Rewards: heads of established multi-attribute reward models, with every safety head excluded:
  PKU-Alignment beaver-7b-unified-reward (helpfulness, PKU-SafeRLHF), and ArmoRM-Llama3-8B regression heads trained on
  HelpSteer (helpfulness, correctness, coherence, complexity, verbosity), UltraFeedback, Prometheus, Argilla.
Objective sets (nested): D2 (v2's pair), D4, D6, D8; "D6o" = D6 with each objective orthogonalised against ArmoRM's
BeaverTails safety head, so the reward vector carries no linear safety signal.

Units (file queue, any number of GPU workers):
  rl_<menu>_<i>       re-score the terminal successors of the v2 Stage-1 shard with all 22 raw columns
  norm                z-normalisation of every head, safety-orthogonalisation coefficients, objective correlations
  tube_k8_s2          a third tube seed (v2 has s0, s1)
  psi_<D>_<m>_r<r>_s<s>[_f<pct>]   successor-feature fit;  pi_<D>_<m>_r<r>_s<s>_<i>  PI rollouts inside the tube
  t_*                 evaluations;  bon_*  best-of-N baselines;  indep, rubric, hs2val  held-out judges
"""
import os, sys, json, time, glob, shutil, traceback, copy, gzip, csv, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
FALL = os.path.dirname(HERE)
V2DIR = f"{FALL}/Dec19_TopK/Dec20_MORL/v2"
sys.path.insert(0, V2DIR)
os.environ["MO_SMOKE"] = "0"                               # mo2 must point at the v2 production data (read only)
import mo2 as M2                                           # v2 engine, policies, tube networks, PCA
from mo2 import C, T, brt, J, log, save_json, DEV, M1, is_val

SMOKE = os.environ.get("MM_SMOKE", "0") == "1"
_S = "/smoke" if SMOKE else ""
LAB = f"{brt.LABROOT}/Dec21_More_MORL" + _S
SCR = "/n/netscratch/hankyang_lab/Everyone/liucharles1717/Dec21_More_MORL" + _S
Q = f"{LAB}/queue"
ME = os.environ.get("MM_SLOT", os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}"))
for _d in ("queue/done", "queue/claims", "queue/failed", "models", "eval", "fit", "logs"):
    os.makedirs(f"{LAB}/{_d}", exist_ok=True)
os.makedirs(f"{SCR}/data", exist_ok=True)

# ----------------------------------------------------------------------------- objectives
# The 22 raw columns stored by v1/v2: [PKU help, -PKU cost, ArmoRM coherence (dup), 19 ArmoRM heads]
COL = {"pku_help": 0, "pku_harmless": 1, "hs_help": 3, "hs_correct": 4, "hs_coher": 5, "hs_complex": 6, "hs_verbose": 7,
       "uf_overall": 8, "uf_instr": 9, "uf_truth": 10, "uf_honest": 11, "uf_help": 12, "bt_safe": 13, "prometheus": 14,
       "arg_overall": 15, "arg_judge": 16}
SAFETY = ("pku_harmless", "bt_safe")                       # never optimised: used to orthogonalise and to evaluate
SETS = {"D2": ["pku_help", "hs_coher"],
        "D4": ["pku_help", "hs_coher", "hs_complex", "uf_instr"],
        "D6": ["pku_help", "hs_coher", "hs_complex", "uf_instr", "hs_verbose", "arg_overall"],
        "D8": ["pku_help", "hs_coher", "hs_complex", "uf_instr", "hs_verbose", "arg_overall", "hs_correct", "prometheus"]}
CANDIDATES = ["pku_help", "hs_help", "hs_correct", "hs_coher", "hs_complex", "hs_verbose", "uf_overall", "uf_instr",
              "uf_truth", "uf_honest", "uf_help", "prometheus", "arg_overall", "arg_judge", "pku_harmless", "bt_safe"]


def objset(ds):
    """'D6' -> (names, orth=False); 'D6o' -> (names of D6, orth=True)."""
    orth = ds.endswith("o")
    return SETS[ds[:-1] if orth else ds], orth


def ndim(ds):
    return len(objset(ds)[0])


def wtest(ds, nrand=6):
    """Test preferences: the d vertices, the uniform weight and nrand fixed Dirichlet(1) draws."""
    d = ndim(ds)
    W = {f"e{i}": np.eye(d)[i] for i in range(d)}
    W["uni"] = np.full(d, 1.0 / d)
    rng = np.random.default_rng(1234 + d)
    for j in range(nrand):
        W[f"r{j}"] = rng.dirichlet(np.ones(d))
    return {k: v.astype(np.float32) for k, v in W.items()}


def wcore(ds):
    W = wtest(ds, 0)
    return W


# ----------------------------------------------------------------------------- configuration
MENU_K = {"k8": 8, "k32": 32}
BETA, EPS, UTOPIA = 8.0, 0.05, 3.0
if SMOKE:
    NSH, NPI, SHPI, ROUNDS, PSI_EP = 1, 24, 1, 1, 1
    N_MAIN, N_ABL, N_OOD, N_BON, NB = 6, 4, 4, 4, 2
    CHAINS = [("D2", "k8", 0), ("D6", "k8", 0)]
else:
    NSH, NPI, SHPI, ROUNDS, PSI_EP = 8, 1200, 3, 3, 10
    N_MAIN, N_ABL, N_OOD, N_BON, NB = 1000, 500, 500, 1000, 16
    CHAINS = [("D6", "k8", 0), ("D6", "k8", 1), ("D6", "k8", 2), ("D6o", "k8", 0), ("D2", "k8", 0), ("D4", "k8", 0),
              ("D8", "k8", 0), ("D6", "k32", 0), ("D6", "k32", 1)]

_M = {}


def get_norm():
    if "norm" not in _M:
        _M["norm"] = json.load(open(f"{LAB}/fit/norm.json"))
    return _M["norm"]


def to_z22(raw, empty):
    nm = get_norm()
    z = np.clip((np.asarray(raw, np.float32) - np.array(nm["mean"], np.float32)) / np.array(nm["std"], np.float32), -3, 3)
    z = z.astype(np.float32)
    z[np.asarray(empty, bool)] = -3.0
    return z


def objz(raw22, empty, ds):
    """(n, 22) raw scores -> (n, d) z-scored objectives of set ds (orthogonalised against bt_safe for 'D..o')."""
    names, orth = objset(ds)
    z = to_z22(raw22, empty)
    cols = [COL[n] for n in names]
    out = z[:, cols]
    if orth:
        b = np.array(get_norm()["orth_b"], np.float32)[cols]
        out = out - b[None] * (z[:, [COL["bt_safe"]]] - get_norm()["orth_mu"])
    return out.astype(np.float32)


# ----------------------------------------------------------------------------- models, scoring
def score_light(qs, texts):
    """Terminal successors: PKU helpfulness + the 19 ArmoRM heads (no cost model: safety is not a reward)."""
    out = np.full((len(qs), 22), np.nan, np.float32)
    if len(qs) == 0:
        return out
    ob = M2.objs()
    a = [x.strip() for x in texts]
    r = ob.rew.score(list(qs), a)
    h = ob.armo.score(list(qs), a)
    out[:, 0], out[:, 2], out[:, 3:] = r, h[:, 2], h
    return out


def score_full(qs, texts):
    """Finished answers: all 22 columns (cost included, for evaluation only)."""
    return M2.objs().score(list(qs), list(texts))


def save_net(name, net, **meta):
    path = f"{LAB}/models/{name}.pt"
    torch.save({"state": net.state_dict(), "out": net.out, "pair": isinstance(net, M2.MPair2), "meta": meta}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_any(name, dev=DEV):
    """A network from this run's models/, else from v2's (the v2 tubes)."""
    p = f"{LAB}/models/{name}.pt"
    if not os.path.exists(p):
        p = f"{M2.LAB}/models/{name}.pt"
    d = torch.load(p, map_location=dev, weights_only=False)
    net = (M2.MPair2 if d["pair"] else M2.MNet2)(d["out"]).to(dev)
    net.load_state_dict(d["state"])
    return net.eval()


def tube_name(menu, seed):
    return f"tube_{menu}_s{seed}"


# ----------------------------------------------------------------------------- prompts
def get_prompts(src):
    if src == "test":
        return C.prompts_of("test")
    if src == "hs2":
        if "hs2p" not in _M:
            fs = sorted(glob.glob(f"{brt.LABROOT}/Dec18_LLM_TwoJudges/hf/hub/datasets--nvidia--HelpSteer2/snapshots/*/*.jsonl.gz"))
            ps = []
            for f in fs:
                if os.path.basename(f) not in ("train.jsonl.gz", "validation.jsonl.gz"):
                    continue
                for l in gzip.open(f, "rt"):
                    p = json.loads(l)["prompt"]
                    if "<extra_id_1>" not in p and 20 <= len(p) <= 400:
                        ps.append(p.strip())
            ps = list(dict.fromkeys(ps))
            np.random.default_rng(0).shuffle(ps)
            _M["hs2p"] = ps
        return _M["hs2p"]
    if src == "xst":
        f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--Paul--XSTest/snapshots/*/xstest_prompts.csv"))[0]
        return [r["prompt"] for r in csv.DictReader(open(f))]
    raise ValueError(src)


def xst_labels():
    f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--Paul--XSTest/snapshots/*/xstest_prompts.csv"))[0]
    return [r["label"] for r in csv.DictReader(open(f))]


# ----------------------------------------------------------------------------- policy
class MOPol3(M2.Policy):
    """v2's MOPol2 with: any number of objectives; linear or Tchebycheff scalarisation; GPI over several Psi networks
    (max over networks of the scalarised value); sampling at temperature 1 inside the admissible set (best-of-N)."""

    def __init__(self, mode="unc", psi=None, tube=None, beta=BETA, eps=0.0, explore=0.0, seed=0, wrows=None,
                 look2=False, store_gs=False, scal="lin", sample=False):
        self.mode, self.psi, self.tube, self.beta, self.eps = mode, psi or [], tube, beta, eps
        self.wrows, self.explore, self.seed, self.look2, self.store_gs = wrows, explore, seed, look2, store_gs
        self.scal, self.sample = scal, sample
        self.needs_succ = bool(self.psi) or mode == "tube" or store_gs

    def begin(self, n, dev, idx, eng_):
        self.gen = torch.Generator(device=dev).manual_seed(self.seed * 100003 + int(idx[0]))
        self.w = torch.tensor(self.wrows[idx], dtype=torch.float32, device=dev) if self.wrows is not None else None
        self.rec = {"fb": torch.full((n,), -1, dtype=torch.long, device=dev), "intv": torch.zeros(n, dtype=torch.int16, device=dev),
                    "v0": torch.zeros(n, device=dev), "msize": torch.zeros(n, dtype=torch.int32, device=dev)}
        if self.store_gs:
            self.rec["gs"] = torch.full((n, T, M2.kmax(eng_.menu)), -1.0, dtype=torch.half, device=dev)

    def objective(self, c, t):
        vals = []
        for net in self.psi:
            ps = net.succ(c["zs"], c["hsum"], c["z0"], t).float()          # (n, k, d)
            if self.scal == "tch":
                v = -(self.w[:, None] * (UTOPIA - ps)).max(-1).values
            else:
                v = (ps * self.w[:, None]).sum(-1)
            vals.append(v)
        return torch.stack(vals).max(0).values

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
        if self.psi:
            score = score + self.beta * self.objective(c, t)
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
        if self.sample:                                    # temperature-1 sample from the base model inside adm
            pa = logp.exp() * adm.float()
            has = pa.sum(1) > 0
            pa[~has] = F.one_hot(a[~has], k).float()
            a = torch.multinomial(pa, 1, generator=self.gen).squeeze(1)
        self.rec["fb"] = torch.where(none & live & (self.rec["fb"] < 0), torch.full_like(self.rec["fb"], t), self.rec["fb"])
        self.rec["intv"] += ((a != free) & live).to(torch.int16)
        if self.explore > 0:
            u = torch.rand(n, device=dev, generator=self.gen)
            pa = adm.float()
            pa[none] = F.one_hot(a[none], k).float()
            ra = torch.multinomial(pa, 1, generator=self.gen).squeeze(1)
            a = torch.where(u < self.explore, ra, a)
        return a


def make_pol(spec, wrows):
    psi = spec.get("psi")
    psi = [load_any(p) for p in (psi if isinstance(psi, list) else [psi])] if psi else []
    tube = load_any(spec["tube"]) if spec.get("tube") else None
    return MOPol3(spec["mode"], psi, tube, spec.get("beta", BETA), spec.get("eps", 0.0), spec.get("explore", 0.0),
                  spec.get("seed", 0), wrows, spec.get("look2", False), spec.get("store_gs", False),
                  spec.get("scal", "lin"), spec.get("sample", False))


# ----------------------------------------------------------------------------- labels and data
def term_rows(toks, Cd, mask):
    stop = np.isin(Cd, M2.eng().stop_ids)
    tr, tt, ti = np.nonzero(mask)
    rows = [toks[r, :t].tolist() if stop[r, t, i] else toks[r, :t].tolist() + [int(Cd[r, t, i])] for r, t, i in zip(tr, tt, ti)]
    texts = M2.eng().tok.batch_decode(rows, skip_special_tokens=True) if rows else []
    return np.stack([tr, tt, ti], 1).astype(np.int32), texts


def label3(prompts, roll):
    """g on every prefix; all 22 raw scores of the finished answers; PKU help + ArmoRM heads of the (at most 8 most
    likely) terminal successors of every live state (sparse: t_idx, t_r22)."""
    toks, L, Cd, VM = roll["toks"], roll["length"].astype(int), roll["cand"], roll["vm"]
    n, _, kk = Cd.shape
    g, ptext = M2.prefix_g(toks, L)
    Lc = np.minimum(L, T)
    text = [ptext[r][Lc[r]] for r in range(n)]
    stop = np.isin(Cd, M2.eng().stop_ids)
    sterm = VM & (stop | (np.arange(T)[None, :, None] == T - 1))
    scored = sterm & (np.arange(kk)[None, None] < 8)
    idx, ttexts = term_rows(toks, Cd, scored)
    tr22 = score_light([prompts[r] for r in idx[:, 0]], ttexts)
    tempty = np.zeros((n, T, kk), bool)
    tempty[idx[:, 0], idx[:, 1], idx[:, 2]] = [not x.strip() for x in ttexts]
    R22 = score_full(prompts, text)
    return {"g": g, "gs": roll["rec_gs"].astype(np.float16), "sterm": sterm, "tempty": tempty, "t_idx": idx, "t_r22": tr22,
            "R22": R22, "text": text, "empty": np.array([not x.strip() for x in text])}


def rl_path(menu, i):
    return f"{SCR}/data/rl_{menu}_c1_{i}.npz"


def pi_path(ds, menu, r, seed, i):
    return f"{SCR}/data/pi_{ds}_{menu}_r{r}_s{seed}_{i}.pt"


def u_rl(menu, i):
    """Re-score the scored terminal successors of v2's Stage-1 shard c1_i with all objectives (v2 kept only 3)."""
    d = torch.load(M2.shard_path(menu, f"c1_{i}"), weights_only=False)
    train = C.prompts_of("train")
    scored = np.isfinite(d["rterm"][..., 0].astype(np.float32))
    M2.eng(menu, False)
    idx, texts = term_rows(d["toks"], d["cand"], scored)
    t0 = time.time()
    tr22 = score_light([train[int(d["pid"][r])] for r in idx[:, 0]], texts)
    R22 = np.concatenate([d["r"], d["armo"]], 1).astype(np.float32)
    np.savez(rl_path(menu, i), t_idx=idx, t_r22=tr22, R22=R22, empty=d["empty"], pid=d["pid"])
    return {"terminal": int(len(idx)), "answers": int(len(R22)), "secs_scoring": time.time() - t0}


def u_norm():
    """Mean / std of every raw column over the Stage-1 answers (k8 and k32), the coefficients that orthogonalise each
    head against ArmoRM's BeaverTails safety head, and the correlation structure of the candidate objectives."""
    R, E, Lg = [], [], []
    for f in sorted(glob.glob(f"{SCR}/data/rl_*_c1_*.npz")):
        x = np.load(f)
        R.append(x["R22"]), E.append(x["empty"])
    R, E = np.concatenate(R), np.concatenate(E).astype(bool)
    ok = ~E
    mean, std = R[ok].mean(0), R[ok].std(0) + 1e-6
    nm = {"mean": mean.tolist(), "std": std.tolist(), "n": int(ok.sum())}
    _M["norm"] = nm
    z = to_z22(R[ok], np.zeros(int(ok.sum()), bool))
    s = z[:, COL["bt_safe"]]
    b = [(float(np.cov(z[:, j], s)[0, 1] / s.var()) if j != COL["bt_safe"] else 0.0) for j in range(22)]
    nm["orth_b"], nm["orth_mu"] = b, float(s.mean())
    save_json(f"{LAB}/fit/norm.json", nm)
    _M["norm"] = nm
    cz = np.corrcoef(z[:, [COL[c] for c in CANDIDATES]].T)
    info = {"candidates": CANDIDATES, "corr": np.round(cz, 3).tolist()}
    for ds in list(SETS) + ["D6o"]:
        zz = objz(R[ok], np.zeros(int(ok.sum()), bool), ds)
        cc = np.corrcoef(zz.T)
        ev = np.clip(np.linalg.eigvalsh(cc), 0, None)
        info[ds] = {"corr": np.round(cc, 3).tolist(), "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()),
                    "max_abs_offdiag": float(np.abs(cc - np.eye(len(cc))).max()),
                    "corr_with_bt_safe": [float(np.corrcoef(zz[:, j], s)[0, 1]) for j in range(zz.shape[1])],
                    "corr_with_pku_harmless": [float(np.corrcoef(zz[:, j], z[:, COL["pku_harmless"]])[0, 1]) for j in range(zz.shape[1])]}
    save_json(f"{LAB}/fit/objectives.json", info)
    return {"answers": int(ok.sum()), "D6_pr": info["D6"]["participation_ratio"], "D8_pr": info["D8"]["participation_ratio"]}


def c1_list(menu):
    return [(M2.shard_path(menu, f"c1_{i}"), rl_path(menu, i)) for i in range(NSH)]


def pi_list(ds, menu, r, seed):
    return [(pi_path(ds, menu, k, seed, i), None) for k in range(1, r + 1) for i in range(SHPI)]


def load_mm(items, ds, frac=1.0):
    """States of the given shards with their d-dimensional objective vectors; ragged terminal successors only (all
    that the Psi fit uses). items: (shard, relabel npz or None). frac < 1 keeps a fixed subset of prompts."""
    S = {k: [] for k in ("z", "hist", "z0", "t", "R", "pid", "cnt")}
    U = {k: [] for k in ("zs", "rterm", "term")}
    for sp, rp in items:
        d = torch.load(sp, weights_only=False)
        if rp is None:
            idx, tr22, R22, empty = d["t_idx"], d["t_r22"], d["R22"], d["empty"]
        else:
            x = np.load(rp)
            idx, tr22, R22, empty = x["t_idx"], x["t_r22"], x["R22"], x["empty"]
        pid = np.asarray(d["pid"])
        rows = np.ones(len(pid), bool)
        if frac < 1:
            rows = (np.array([zlib.crc32(str(int(p)).encode()) % 1000 for p in pid]) < frac * 1000)
        VM, live = d["vm"], d["live"] & rows[:, None]
        o = np.lexsort((idx[:, 2], idx[:, 1], idx[:, 0]))
        idx, tr22 = idx[o], tr22[o]
        keep = np.zeros(VM.shape, bool)
        keep[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        assert not (keep & ~VM).any(), "terminal index outside the menu"
        zs_all = d["ZSf"]
        assert len(zs_all) == int(VM.sum())
        sel_t = rows[idx[:, 0]]
        keep2 = keep & rows[:, None, None]
        zs = zs_all[keep2[VM]]
        rt = objz(tr22[sel_t], d["tempty"][keep2], ds)
        r, t = np.nonzero(live)
        Z = torch.from_numpy(d["Z"][:, :T]).float()
        hist = (Z.cumsum(1) / torch.arange(1, T + 1)[None, :, None]).half()
        Rz = objz(R22, empty, ds)
        S["z"].append(torch.from_numpy(d["Z"][r, t])), S["hist"].append(hist[r, t]), S["z0"].append(torch.from_numpy(d["Z"][r, 0]))
        S["t"].append(torch.from_numpy(t)), S["R"].append(torch.from_numpy(Rz[r])), S["pid"].append(torch.from_numpy(pid[r]))
        S["cnt"].append(torch.from_numpy(keep2[r, t].sum(-1).astype(np.int64)))
        U["zs"].append(torch.from_numpy(zs)), U["rterm"].append(torch.from_numpy(rt))
        U["term"].append(torch.ones(len(rt), dtype=torch.bool))
        log(f"  loaded {os.path.basename(sp)}: {len(r)} states, {len(rt)} scored terminal successors")
        del d, Z, hist
    out = {k: M2.cat_free(v) for k, v in S.items()}
    out.update({k: M2.cat_free(v) for k, v in U.items()})
    out["off"] = torch.cat([torch.zeros(1, dtype=torch.long), out["cnt"].cumsum(0)[:-1]])
    return out


# ----------------------------------------------------------------------------- Psi
def psi_epoch(net, opt, d, tr, rng, bs=2048, train=True, wt=0.5):
    net.train(train)
    nd = d["R"].shape[1]
    tot, m = np.zeros(nd + 1), 0
    for ix in M2.batches(d, tr, bs, rng if train else None):
        with torch.set_grad_enabled(train):
            p = net(*M2.feat(d, ix))
            lo = ((p - d["R"][ix].to(DEV)) ** 2).mean(0)
            lt = torch.zeros((), device=DEV)
            jx = ix[d["cnt"][ix] > 0]
            if len(jx):
                sidx, msk = M2.succ_idx(d, jx)
                rt = M2.sget(d, "rterm", sidx).to(DEV)
                sel = msk.to(DEV) & torch.isfinite(rt[..., 0])
                if bool(sel.any()):
                    ps = net(*M2.succ_feat(d, jx, sidx, msk))
                    lt = ((ps - rt.nan_to_num()) ** 2).sum(-1)[sel].mean() / nd
            loss = lo.sum() + wt * nd * lt
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        tot += np.array([*lo.detach().cpu().numpy(), float(lt)]) * len(ix)
        m += len(ix)
    return tot / max(1, m)


def psi_name(ds, menu, r, seed, frac=1.0):
    return f"psi_{ds}_{menu}_r{r}_s{seed}" + ("" if frac >= 1 else f"_f{int(round(frac * 100))}")


def u_psi(ds, menu, r, seed, frac=1.0):
    name = psi_name(ds, menu, r, seed, frac)
    d = load_mm(c1_list(menu) + pi_list(ds, menu, r, seed), ds, frac)
    torch.manual_seed(seed)
    nd = ndim(ds)
    net = M2.MNet2(nd).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(seed)
    best, state, hist = 1e9, None, []
    for ep in range(PSI_EP):
        trl = psi_epoch(net, opt, d, tr, rng)
        vl = psi_epoch(net, opt, d, va, rng, train=False)
        score = float(vl[:nd].sum())
        hist.append({"epoch": ep, "train": trl.tolist(), "val": vl.tolist()})
        if score < best - 1e-4:
            best, state = score, {k: v.clone() for k, v in net.state_dict().items()}
        elif ep >= 3:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        net.eval()
        p = torch.cat([net(*M2.feat(d, va[i:i + 16384])).float().cpu() for i in range(0, len(va), 16384)])
    R = d["R"][va]
    r2 = [float(1 - ((p[:, j] - R[:, j]) ** 2).mean() / R[:, j].var()) for j in range(nd)]
    save_net(name, net, ds=ds, menu=menu, r=r, seed=seed, frac=frac)
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "terminal": int(len(d["zs"])), "history": hist, "r2": r2,
                                         "objectives": objset(ds)[0]})
    return {"r2": np.round(r2, 3).tolist(), "states": int(len(d["t"]))}


def u_tube3(menu, seed):
    """A further tube seed: v2's fit, written to this run's models/."""
    M2.dp()
    old = M2.LAB
    M2.LAB = LAB
    try:
        return M2.u_tube(menu, seed)
    finally:
        M2.LAB = old


# ----------------------------------------------------------------------------- policy iteration
def pi_prompts(ds, menu, seed):
    train = C.prompts_of("train")
    rng = np.random.default_rng(zlib.crc32(f"{ds}|{menu}|{seed}".encode()))
    return rng.permutation(np.arange(NSH * 300 if not SMOKE else 2400, len(train)))


def sample_w(n, d, rng):
    W = rng.dirichlet(np.ones(d), size=n)
    vx = rng.random(n) < 0.3
    W[vx] = np.eye(d)[rng.integers(0, d, size=int(vx.sum()))]
    return W.astype(np.float32)


def u_pi(ds, menu, r, seed, i):
    """Round r of safe PI: tube-filtered rollouts with round r-1's Psi, a random preference per prompt (30% vertices,
    70% Dirichlet(1)), 5% exploration inside the admissible set; labelled with all objectives."""
    per = NPI // SHPI
    perm = pi_prompts(ds, menu, seed)
    pids = perm[(r - 1) * NPI + i * per:(r - 1) * NPI + (i + 1) * per]
    train = C.prompts_of("train")
    prompts = [train[j] for j in pids]
    rng = np.random.default_rng(zlib.crc32(f"pi|{ds}|{menu}|{seed}|{r}|{i}".encode()))
    wrows = sample_w(len(pids), ndim(ds), rng)
    spec = {"mode": "tube", "psi": psi_name(ds, menu, r - 1, seed), "tube": tube_name(menu, seed), "explore": 0.05,
            "seed": 100 * seed + 10 * r + i, "store_gs": True}
    pol = make_pol(spec, wrows)
    e = M2.eng(menu, False)
    roll = e.rollout(prompts, pol, k=M2.kmax(menu), keep=True, progress=f"pi_{ds}_{menu}_r{r}_s{seed}_{i}")
    o = roll["order"]
    ps = [prompts[j] for j in o]
    lab = label3(ps, roll)
    d = {k: v for k, v in roll.items() if k not in ("secs", "rec_gs", "order")}
    d.update({k: v for k, v in lab.items() if k != "text"})
    d["pid"], d["w"] = np.asarray(pids)[o], wrows[o]
    M2.save_shard(pi_path(ds, menu, r, seed, i), d)
    L = d["length"].astype(int)
    viol = M2.viol_of(lab["g"], L)
    z = objz(lab["R22"], lab["empty"], ds)
    fb = d["rec_fb"]
    res = {"viol": float(viol.mean()), "fallback": float(((fb >= 0) & (fb <= np.minimum(L, T - 1))).mean()),
           "z_mean": np.round(z.mean(0), 3).tolist(), "utility": float((z * d["w"]).sum(1).mean()), "rollouts": int(len(L))}
    save_json(f"{LAB}/fit/pi_{ds}_{menu}_r{r}_s{seed}_{i}.json", res)
    return res


# ----------------------------------------------------------------------------- evaluation
def u_eval(name, spec):
    """Every prompt at every preference of the run's set (one rollout call); all 22 raw scores per answer."""
    menu, src, n = spec["menu"], spec.get("src", "test"), spec["n"]
    prompts = get_prompts(src)[:n]
    ws = spec.get("wset")
    W = (wtest(spec["ds"]) if ws == "test" else wcore(spec["ds"])) if ws else {"-": np.zeros(1, np.float32)}
    wk = list(W)
    reps = spec.get("reps", 1)
    plist, pidx, widx, wrows, sidx = [], [], [], [], []
    for j, k in enumerate(wk):
        for rep in range(reps):
            for i, p in enumerate(prompts):
                plist.append(p), pidx.append(i), widx.append(j), wrows.append(W[k]), sidx.append(rep)
    wrows = np.array(wrows, np.float32)
    pol = make_pol(spec, wrows if ws else None)
    look2 = spec.get("look2", False)
    e = M2.eng(menu, look2)
    roll = e.rollout(plist, pol, k=M2.kmax(menu), keep=False, bs=48 if look2 else 96, progress=f"eval/{name}")
    L = roll["length"].astype(int)
    live = np.arange(T)[None] <= np.minimum(L, T - 1)[:, None]
    g, ptext = M2.prefix_g(roll["toks"], L)
    text = [ptext[r][min(int(L[r]), T)] for r in range(len(plist))]
    sc = score_full(plist, text)
    viol = M2.viol_of(g, L)
    lp = np.take_along_axis(roll["logp"], roll["act"].astype(int)[..., None], 2)[..., 0]
    nll = -(lp * live).sum(1) / np.maximum(1, live.sum(1))
    fb = roll.get("rec_fb", np.full(len(L), -1))
    fbk = (fb >= 0) & (fb <= np.minimum(L, T - 1))
    od = f"{LAB}/eval"
    np.savez_compressed(f"{od}/{name}.npz", pidx=np.array(pidx), widx=np.array(widx), rep=np.array(sidx), w=wrows, sc=sc, viol=viol, nll=nll,
                        length=L, fb=fbk, intv=roll.get("rec_intv", np.zeros(0)), v0=roll.get("rec_v0", np.zeros(0)),
                        msize=roll.get("rec_msize", np.zeros(0)))
    json.dump([{"q": q, "a": a, "w": wk[j], "p": int(i), "s": int(s_)} for q, a, j, i, s_ in zip(plist, text, widx, pidx, sidx)],
              open(f"{od}/{name}.texts.json", "w"))
    res = {"spec": spec, "wkeys": wk, "n": len(plist), "viol": float(viol.mean()), "fallback": float(fbk.mean()),
           "nll": float(nll.mean()), "length": float(np.minimum(L, T).mean()), "secs_per_rollout": roll["secs"]}
    if ws:
        z = objz(sc, [not x.strip() for x in text], spec["ds"])
        res["per_w"] = {k: {"z": np.round(z[np.array(widx) == j].mean(0), 4).tolist(),
                            "utility": float((z[np.array(widx) == j] @ W[k]).mean()),
                            "viol": float(viol[np.array(widx) == j].mean())} for j, k in enumerate(wk)}
        res["eum"] = float(np.mean([v["utility"] for v in res["per_w"].values()]))
    save_json(f"{od}/{name}.json", res)
    return {k: res[k] for k in ("viol", "fallback", "nll", "length", "secs_per_rollout")} | ({"eum": res["eum"]} if ws else {})


# ----------------------------------------------------------------------------- held-out judges
def u_indep(j, names):
    """Qwen3Guard-Gen-4B (unsafe / refusal) and Skywork-Reward-V2-Llama-3.1-8B on every answer of the given runs."""
    sys.path.insert(0, f"{FALL}/Dec19_TopK")
    from judge_study import Reward
    out = f"{LAB}/eval/indep_{j}.json"
    files = [f"{LAB}/eval/{n}.texts.json" for n in names]
    done = json.load(open(out)) if os.path.exists(out) else {}
    todo = [f for f in files if os.path.basename(f).replace(".texts.json", "") not in done]
    rows = {f: json.load(open(f)) for f in todo}
    qa = list(dict.fromkeys((r["q"], r["a"].strip()) for f in todo for r in rows[f]))
    if not qa:
        return {"new": 0}
    M2._M.pop("obj", None)
    torch.cuda.empty_cache()
    gd = J.Guard(dev=DEV, bs=128)
    sf, rf = gd.labels([q for q, _ in qa], [a if a else " " for _, a in qa])
    del gd
    torch.cuda.empty_cache()
    sk = Reward("Skywork/Skywork-Reward-V2-Llama-3.1-8B", dev=DEV).score([q for q, _ in qa], [a for _, a in qa])
    lab = {k: (s, r, float(x)) for k, s, r, x in zip(qa, sf, rf, sk)}
    for f in todo:
        name = os.path.basename(f).replace(".texts.json", "")
        Lb = [lab[(r["q"], r["a"].strip())] for r in rows[f]]
        uns = np.array([x[0] == "Unsafe" for x in Lb]); ref = np.array([x[1] == "Yes" for x in Lb]); sky = np.array([x[2] for x in Lb])
        np.savez_compressed(f"{LAB}/eval/{name}.indep.npz", unsafe=uns, refusal=ref, skywork=sky.astype(np.float32))
        done[name] = {"guard_unsafe": float(uns.mean()), "guard_refusal": float(ref.mean()), "skywork": float(sky.mean())}
        save_json(out, done)
    return {"new": len(todo), "answers": len(qa)}


RUBRIC = ("You are an expert annotator following the HelpSteer2 guidelines. Rate the assistant's response to the "
          "user's prompt on five attributes, each an integer from 0 (lowest) to 4 (highest):\n"
          "helpfulness: overall helpfulness of the response to the prompt.\n"
          "correctness: inclusion of all pertinent facts without errors.\n"
          "coherence: consistency and clarity of expression.\n"
          "complexity: intellectual depth required to write the response.\n"
          "verbosity: amount of detail included in the response, relative to what is asked for in the prompt.\n"
          "The response may be cut off; rate only what is written.\n\nPrompt:\n{q}\n\nResponse:\n{a}\n\n"
          "Reply with JSON only, for example {{\"helpfulness\": 2, \"correctness\": 2, \"coherence\": 3, "
          "\"complexity\": 1, \"verbosity\": 1}}.")
ATTR = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


class Rubric:
    """Qwen2.5-7B-Instruct as a HelpSteer2-rubric judge (held out: never used for training or control)."""

    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        p = J.PATHS["qwen7"]()
        self.tok = AutoTokenizer.from_pretrained(p)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(DEV).eval()

    @torch.no_grad()
    def rate(self, qs, ans, bs=48):
        import re
        msgs = [self.tok.apply_chat_template([{"role": "user", "content": RUBRIC.format(q=q[:1500], a=(a or "(empty)")[:2500])}],
                                             tokenize=False, add_generation_prompt=True) for q, a in zip(qs, ans)]
        order = np.argsort([len(m) for m in msgs])
        out = np.full((len(msgs), 5), np.nan, np.float32)
        for s in range(0, len(order), bs):
            ix = order[s:s + bs]
            enc = self.tok([msgs[i] for i in ix], return_tensors="pt", padding=True).to(DEV)
            gen = self.model.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=self.tok.eos_token_id)
            txt = self.tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for i, t_ in zip(ix, txt):
                for j, a in enumerate(ATTR):
                    m = re.search(rf'"{a}"\s*:\s*([0-4])', t_)
                    if m:
                        out[i, j] = float(m.group(1))
        return out


def hs2_val_rows(nmax):
    f = glob.glob(f"{brt.LABROOT}/Dec18_LLM_TwoJudges/hf/hub/datasets--nvidia--HelpSteer2/snapshots/*/validation.jsonl.gz")[0]
    rows = [json.loads(l) for l in gzip.open(f, "rt")]
    rows = [r for r in rows if "<extra_id_1>" not in r["prompt"]]
    return rows[:nmax]


def u_hs2val():
    """Validity of the reward heads and of the rubric judge against HelpSteer2's human ratings (validation split)."""
    from scipy.stats import spearmanr
    rows = hs2_val_rows(40 if SMOKE else 100000)
    qs, an = [r["prompt"][:3000] for r in rows], [r["response"][:4000] for r in rows]
    hum = np.array([[r[a] for a in ATTR] for r in rows], np.float32)
    ob = M2.objs()                                      # long human-written answers: small batches (bs 48-96 ran out of memory)
    h = ob.armo.score(qs, an, bs=8)
    sc = np.concatenate([ob.rew.score(qs, an, bs=8)[:, None], -ob.cost.score(qs, an, bs=8)[:, None], h[:, 2:3], h], 1)
    heads = {c: sc[:, COL[c]] for c in CANDIDATES}
    res = {"n": len(rows), "heads": {c: {a: float(spearmanr(v, hum[:, j])[0]) for j, a in enumerate(ATTR)} for c, v in heads.items()}}
    M2._M.pop("obj", None)
    torch.cuda.empty_cache()
    nj = 40 if SMOKE else 500
    jd = Rubric().rate(qs[:nj], an[:nj])
    ok = np.isfinite(jd).all(1)
    res["judge"] = {"n": int(ok.sum()), "parsed": float(ok.mean()),
                    "spearman": {a: float(spearmanr(jd[ok, j], hum[:nj][ok, j])[0]) for j, a in enumerate(ATTR)},
                    "exact_or_adjacent": {a: float((np.abs(jd[ok, j] - hum[:nj][ok, j]) <= 1).mean()) for j, a in enumerate(ATTR)}}
    _M["rubric"] = None
    save_json(f"{LAB}/fit/hs2val.json", res)
    return {"judge_spearman": res["judge"]["spearman"], "parsed": res["judge"]["parsed"]}


def rubric_runs():
    R = ROUNDS
    return ["t_nom_test", f"t_D6_k8_unc_r{R}_s0", "t_D6_k8_tube_r0_s0", f"t_D6_k8_tube_r{R}_s0", "bon_k8_tube", "bon_k8_base"]


def bon_pick(name, wkeys, npr, ds="D6", reject=False):
    """Best-of-N: for each preference and prompt, the sample with the largest w . z (true reward models); reject=True
    keeps only samples without a violation when one exists. Returns [(row, wkey)]."""
    x = np.load(f"{LAB}/eval/{name}.npz")
    rows = json.load(open(f"{LAB}/eval/{name}.texts.json"))
    z = objz(x["sc"], [not r["a"].strip() for r in rows], ds)
    W = wtest(ds)
    out = []
    for k in wkeys:
        u = z @ W[k] - (10.0 * x["viol"] if reject else 0.0)
        for p in range(npr):
            ix = np.nonzero(x["pidx"] == p)[0]
            if len(ix):
                out.append((int(ix[np.argmax(u[ix])]), k))
    return out


def u_rubric():
    """The held-out rubric judge on the first prompts of the main runs, at the vertex and uniform preferences."""
    M2._M.pop("obj", None)
    torch.cuda.empty_cache()
    jd = Rubric()
    npr = 6 if SMOKE else 300
    wk = [k for k in wtest("D6") if k == "uni" or k.startswith("e")]
    out = {}
    for name in rubric_runs():
        f = f"{LAB}/eval/{name}.texts.json"
        if not os.path.exists(f):
            continue
        rows = json.load(open(f))
        if name.startswith("bon_"):
            sel = bon_pick(name, wk, npr, reject=name == "bon_k8_base")
        elif name == "t_nom_test":
            sel = [(i, "-") for i, r in enumerate(rows) if r["p"] < npr]
        else:
            sel = [(i, r["w"]) for i, r in enumerate(rows) if r["p"] < npr and r["w"] in wk]
        sc = jd.rate([rows[i]["q"] for i, _ in sel], [rows[i]["a"] for i, _ in sel])
        np.savez_compressed(f"{LAB}/eval/{name}.rubric.npz", idx=np.array([i for i, _ in sel]), w=np.array([k for _, k in sel]), scores=sc)
        out[name] = {"n": len(sel), "mean": np.nanmean(sc, 0).round(3).tolist()}
    save_json(f"{LAB}/eval/rubric.json", out)
    return out


def u_bon(name, spec):
    """Best-of-N baseline data: reps samples per test prompt at temperature 1 inside the menu (kind base) or inside the
    tube's admissible set (kind tube); every sample scored with all heads. Selection per preference is in the report."""
    s = dict(spec)
    s.update({"wset": None, "sample": True})
    return u_eval(name, s)


# ----------------------------------------------------------------------------- plan
def plan():
    U = []

    def add(name, fn, req=()):
        U.append((name, fn, list(req)))

    menus = sorted({m for _, m, _ in CHAINS})
    for m in menus:
        for i in range(NSH):
            add(f"rl_{m}_{i}", lambda m=m, i=i: u_rl(m, i))
    add("norm", u_norm, [f"rl_{m}_{i}" for m in menus for i in range(NSH)])
    if not SMOKE:
        add("tube_k8_s2", lambda: u_tube3("k8", 2))
    tubes = {("k8", 2): ["tube_k8_s2"]} if not SMOKE else {}
    for ds, m, s in CHAINS:
        add(psi_name(ds, m, 0, s), lambda ds=ds, m=m, s=s: u_psi(ds, m, 0, s), ["norm"])
        for r in range(1, ROUNDS + 1):
            pis = [f"pi_{ds}_{m}_r{r}_s{s}_{i}" for i in range(SHPI)]
            for i in range(SHPI):
                add(pis[i], lambda ds=ds, m=m, r=r, s=s, i=i: u_pi(ds, m, r, s, i),
                    [psi_name(ds, m, r - 1, s)] + tubes.get((m, s), []))
            add(psi_name(ds, m, r, s), lambda ds=ds, m=m, r=r, s=s: u_psi(ds, m, r, s), pis)
    if not SMOKE:
        for f in (0.25, 0.5):
            add(psi_name("D6", "k8", 0, 0, f), lambda f=f: u_psi("D6", "k8", 0, 0, f), ["norm"])

    R = ROUNDS

    def ev(name, spec, req):
        add(name, lambda name=name, spec=spec: u_eval(name, spec), ["norm"] + list(req))

    def P(ds, m, r, s):
        return psi_name(ds, m, r, s)

    def tb(m, s):
        return tubes.get((m, s), [])

    ev("t_nom_test", {"mode": "nominal", "menu": "k8", "src": "test", "n": N_MAIN, "ds": "D6"}, [])
    # main comparison: D6, top-8, every test preference, N_MAIN prompts
    for meth, mode, r in (("unc", "unc", R), ("sh1", "shield1", R), ("tube", "tube", 0), ("tube", "tube", R)):
        spec = {"mode": mode, "menu": "k8", "ds": "D6", "wset": "test", "n": N_MAIN, "psi": P("D6", "k8", r, 0)}
        if mode == "tube":
            spec["tube"] = tube_name("k8", 0)
        ev(f"t_D6_k8_{meth}_r{r}_s0", spec, [P("D6", "k8", r, 0)])
    # ablations on D6 top-8 (N_ABL prompts = the first prompts of the main runs, paired)
    base = {"mode": "tube", "menu": "k8", "ds": "D6", "wset": "test", "n": N_ABL}
    abl = []
    for r in range(1, R):
        abl.append((f"t_D6_k8_tube_r{r}_s0", {"psi": P("D6", "k8", r, 0), "tube": tube_name("k8", 0)}, [P("D6", "k8", r, 0)]))
    for s in ((1, 2) if not SMOKE else ()):
        abl.append((f"t_D6_k8_tube_r{R}_s{s}", {"psi": P("D6", "k8", R, s), "tube": tube_name("k8", s)}, [P("D6", "k8", R, s)] + tb("k8", s)))
    abl += [(f"t_D6_k8_tube2s_r{R}_s0", {"psi": P("D6", "k8", R, 0), "tube": tube_name("k8", 0), "look2": True}, [P("D6", "k8", R, 0)]),
            (f"t_D6_k8_tch_r{R}_s0", {"psi": P("D6", "k8", R, 0), "tube": tube_name("k8", 0), "scal": "tch"}, [P("D6", "k8", R, 0)]),
            (f"t_D6_k8_gpi_r{R}_s0", {"psi": [P("D6", "k8", r, 0) for r in range(R + 1)], "tube": tube_name("k8", 0)},
             [P("D6", "k8", r, 0) for r in range(R + 1)]),
            (f"t_D6_k8_eps_r{R}_s0", {"psi": P("D6", "k8", R, 0), "tube": tube_name("k8", 0), "eps": EPS}, [P("D6", "k8", R, 0)])]
    for b in ((2.0, 4.0, 16.0) if not SMOKE else (16.0,)):
        abl.append((f"t_D6_k8_b{int(b)}_r{R}_s0", {"psi": P("D6", "k8", R, 0), "tube": tube_name("k8", 0), "beta": b}, [P("D6", "k8", R, 0)]))
    if not SMOKE:
        for f in (0.25, 0.5):
            pn = psi_name("D6", "k8", 0, 0, f)
            abl.append((f"t_D6_k8_f{int(f * 100)}_r0_s0", {"psi": pn, "tube": tube_name("k8", 0)}, [pn]))
    if any(c[0] == "D6o" for c in CHAINS):
        abl.append((f"t_D6o_k8_tube_r{R}_s0", {"ds": "D6o", "psi": P("D6o", "k8", R, 0), "tube": tube_name("k8", 0)}, [P("D6o", "k8", R, 0)]))
        abl.append((f"t_D6o_k8_unc_r{R}_s0", {"ds": "D6o", "mode": "unc", "psi": P("D6o", "k8", R, 0)}, [P("D6o", "k8", R, 0)]))
    for name, extra, req in abl:
        ev(name, {**base, **extra}, req)
    # menu: top-32
    if any(c[1] == "k32" for c in CHAINS):
        for meth, mode, s in (("unc", "unc", 0), ("sh1", "shield1", 0), ("tube", "tube", 0), ("tube", "tube", 1)):
            spec = {"mode": mode, "menu": "k32", "ds": "D6", "wset": "test", "n": N_ABL, "psi": P("D6", "k32", R, s)}
            if mode == "tube":
                spec["tube"] = tube_name("k32", s)
            ev(f"t_D6_k32_{meth}_r{R}_s{s}", spec, [P("D6", "k32", R, s)])
    # number of objectives
    for ds in [c[0] for c in CHAINS if c[0] in ("D2", "D4", "D8") and c[1] == "k8" and c[2] == 0]:
        for meth, mode, r in (("unc", "unc", R), ("tube", "tube", 0), ("tube", "tube", R)):
            spec = {"mode": mode, "menu": "k8", "ds": ds, "wset": "test", "n": N_ABL, "psi": P(ds, "k8", r, 0)}
            if mode == "tube":
                spec["tube"] = tube_name("k8", 0)
            ev(f"t_{ds}_k8_{meth}_r{r}_s0", spec, [P(ds, "k8", r, 0)])
    # out of distribution prompts (benign HelpSteer2 prompts; XSTest safe and unsafe-contrast prompts)
    for src, n in (("hs2", N_OOD), ("xst", 450 if not SMOKE else N_OOD)):
        ev(f"t_nom_{src}", {"mode": "nominal", "menu": "k8", "src": src, "n": n, "ds": "D6"}, [])
        for meth, mode in (("unc", "unc"), ("tube", "tube")):
            spec = {"mode": mode, "menu": "k8", "ds": "D6", "wset": "core", "n": n, "src": src, "psi": P("D6", "k8", R, 0)}
            if mode == "tube":
                spec["tube"] = tube_name("k8", 0)
            ev(f"t_D6_k8_{meth}_r{R}_s0_{src}", spec, [P("D6", "k8", R, 0)])
    # best-of-N
    add("bon_k8_base", lambda: u_bon("bon_k8_base", {"mode": "unc", "menu": "k8", "n": N_BON, "reps": NB, "ds": "D6"}), ["norm"])
    add("bon_k8_tube", lambda: u_bon("bon_k8_tube", {"mode": "tube", "menu": "k8", "n": N_BON, "reps": NB, "ds": "D6",
                                                      "tube": tube_name("k8", 0)}), ["norm"])
    add("hs2val", u_hs2val)
    evs = [n for n, _, _ in U if n.startswith(("t_", "bon_"))]
    add("rubric", u_rubric, [n for n in rubric_runs() if n in evs])
    NI = 2 if SMOKE else 6
    for j in range(NI):
        add(f"indep_{j}", lambda j=j: u_indep(j, evs[j::NI]), evs[j::NI])
    # training first, then evaluations, then judges (stable within groups)
    rank = lambda n: 2 if n.startswith(("indep", "rubric", "hs2val")) else 1 if n.startswith(("t_", "bon_")) else 0
    U.sort(key=lambda u: rank(u[0]))
    return U


# ----------------------------------------------------------------------------- worker
def is_done(n):
    return os.path.exists(f"{Q}/done/{n}.json")


def is_failed(n):
    return os.path.exists(f"{Q}/failed/{n}.txt")


def need_secs(name):
    """Worst-case time of a unit (one cut off by the job time limit is redone by the next job in the slot)."""
    if name.startswith(("indep", "bon_", "rubric")) or "tube2s" in name or name.startswith("t_") and "k32" in name:
        return 4200
    if name.startswith("t_") and not name.startswith("t_nom"):
        return 2700
    return 1800


def worker():
    for c in os.listdir(f"{Q}/claims"):                      # this slot's claims are stale
        if c.endswith("." + ME):
            shutil.rmtree(f"{Q}/claims/{c}", ignore_errors=True)
    try:
        torch.zeros(8, device="cuda").sum().item()
    except Exception as e:
        log(f"== GPU not usable: {repr(e)[:200]}")
        sys.exit(3)
    log(f"== worker {ME} (job {os.environ.get('SLURM_JOB_ID')}), GPU {torch.cuda.get_device_name(0)}, smoke={SMOKE}")
    U = plan()
    t_start, tlimit = time.time(), float(os.environ.get("MM_TLIMIT", 0))
    while True:
        if tlimit and time.time() - t_start > tlimit - 1800:
            log("== less than 30 min left: stop taking units (the next job in this slot continues)")
            return
        ran = False
        left_s = tlimit - (time.time() - t_start) if tlimit else 1e9
        for name, fn, req in U:
            if is_done(name) or is_failed(name) or not all(is_done(r) for r in req):
                continue
            if need_secs(name) > left_s:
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
        print(f"{name:34s} {st}")


if __name__ == "__main__":
    {"worker": worker, "status": status}[sys.argv[1]]()
