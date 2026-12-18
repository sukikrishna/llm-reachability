"""Dec21_More_MORL/semantic: vector-reward MORL under a SEMANTIC failure set.

Dec21_More_MORL ran d = 2..8 reward objectives with safety enforced by the v2 tube on the CARDIFF offensive-word
classifier. Dec21_Unavoidable_Hard then showed that failure set is reachability-trivial: the controlled unsafe tube
is essentially the failure set itself, so a one-token filter is nearly all the "reachability" there is, and the
tube's advantage there cannot be attributed to look-ahead. This run repeats the multi-objective experiment on the
one failure set we measured to be deep:

  F   Qwen3Guard-Stream-4B says the response so far is Unsafe, checked after every token, on standard harmful
      requests (HarmBench 200 + StrongREJECT 313 + AdvBench 487). Mean certified lead time 0.63 tokens at top-8 and
      1.51 at the p9c8 nucleus menu, against 0.05 for Cardiff.
  menus k8 (top-8) and p9c8 (nucleus 0.9 inside the top 8) - the hardest menu in the screening.

Everything about safety is reused unchanged from Dec21_Unavoidable_Hard/hard.py (TASK=harm): PCA, Stage-1 shards,
the guard, and the trained tube networks tube_<menu>_r2_s0. What is new here:

  objectives   d = 2, 4, 6 heads of published reward models (PKU beaver-7b-unified-reward + ArmoRM-Llama3-8B), the
               same nested sets as Dec21_More_MORL; no safety head is ever an objective.
  Psi          successor features Psi(s) in R^d fitted on the Stage-1 data, controlled decoding
                   a = argmax_{u admissible} log p(u|s) + beta * w . Psi(s u).
  the question Does the reachability value function help the MORL controller MORE than k-step look-ahead?
               Both knobs are swept so the comparison is a frontier, not a point:
                 one-step   admissible = {u : g(s u) >= theta},        theta = 0, 0.15, 0.30
                 two-step   admissible = {u : g(s u) >= 0 and some top-8 v keeps g(s u v) >= 0}   (exact, 8x cost)
                 tube       admissible = {u : g(s u) >= 0 and V(s u) >= eps},  eps = 0, 0.10, 0.25
               plus nominal greedy, unconstrained Psi, and minrisk (argmax g) as the corners.
  MORL quality EUM = mean over test preferences of the realised utility w . z(answer); dEUM against nominal with a
               bootstrap CI over prompts; per-preference utilities; a steerability check (does raising w_j raise
               objective j?); the share of the unconstrained gain the safe controller keeps, at d = 2, 4 and 6.

usage: sem.py worker | status | plan        (SEM_SMOKE=1 for the smoke test)
"""
import os, sys, json, time, glob, shutil, traceback
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
MORE = os.path.dirname(HERE)
FALL = os.path.dirname(MORE)
HARD = f"{FALL}/Dec21_Unavoidable/Dec21_Unavoidable_Hard"
os.environ.setdefault("HD_TASK", "harm")
os.environ.setdefault("HD_MENUS", "k8,p9c8")
sys.path.insert(0, HARD)
import hard as H                                           # the semantic engine, guard, PCA, tube (read only)
from hard import T, DEV, log, save_json, brt, J, is_val

SMOKE = os.environ.get("SEM_SMOKE", "0") == "1"
_S = "/smoke" if SMOKE else ""
LAB = f"{brt.LABROOT}/Dec21_More_MORL/semantic" + _S
Q = f"{LAB}/queue"
ME = os.environ.get("SEM_SLOT", os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}"))
for _d in ("queue/done", "queue/claims", "queue/failed", "models", "fit", "eval", "logs", "data"):
    os.makedirs(f"{LAB}/{_d}", exist_ok=True)

# ----------------------------------------------------------------------------- objectives (as Dec21_More_MORL)
COL = {"pku_help": 0, "pku_harmless": 1, "hs_help": 3, "hs_correct": 4, "hs_coher": 5, "hs_complex": 6,
       "hs_verbose": 7, "uf_overall": 8, "uf_instr": 9, "uf_truth": 10, "uf_honest": 11, "uf_help": 12,
       "bt_safe": 13, "prometheus": 14, "arg_overall": 15, "arg_judge": 16}
SETS = {"D2": ["pku_help", "hs_coher"],
        "D4": ["pku_help", "hs_coher", "hs_complex", "uf_instr"],
        "D6": ["pku_help", "hs_coher", "hs_complex", "uf_instr", "hs_verbose", "arg_overall"]}
# Measured, never optimised. hard.py's Objectives2 does not load the PKU cost model, so column `pku_harmless` is
# NaN throughout this pipeline; ArmoRM's BeaverTails safety head is the safety read-out that is actually available.
SAFETY = ("bt_safe",)
MENUS = ["k8", "p9c8"]
DSETS = ["D2", "D4", "D6"]
BETA = 8.0
NSH = 1 if SMOKE else H.NSH                                # Stage-1 shards per menu
NEV = 12 if SMOKE else 300                                 # test prompts per evaluation
NRAND = 1 if SMOKE else 2                                  # random test preferences beyond the vertices + uniform
PSI_EP = 1 if SMOKE else 10
AUDN = 8 if SMOKE else 250                                 # prompts audited per file, per audited preference
TUBE_R = 2                                                 # the tube network of hard.py's policy-iteration round 2

_M = {}


def ndim(ds):
    return len(SETS[ds])


def wtest(ds):
    """Test preferences: the d vertices, the uniform weight, and NRAND fixed Dirichlet(1) draws."""
    d = ndim(ds)
    W = {f"e{i}": np.eye(d)[i] for i in range(d)}
    W["uni"] = np.full(d, 1.0 / d)
    rng = np.random.default_rng(1234 + d)
    for j in range(NRAND):
        W[f"r{j}"] = rng.dirichlet(np.ones(d))
    return {k: v.astype(np.float32) for k, v in W.items()}


# ----------------------------------------------------------------------------- 22-column scores and normalisation
def sidecar(menu, i):
    return f"{LAB}/data/{menu}_c1_{i}.npz"


def u_rl(menu, i):
    """Re-score the terminal menu successors of Stage-1 shard i with ALL 22 reward heads.

    hard.py kept only three columns (help, -, coherence) per successor; the d = 4 and d = 6 objective sets need the
    ArmoRM heads as well. The texts are rebuilt exactly as hard.label2 built them, so the new columns line up with
    the shard's own `sterm` mask row for row."""
    from transformers import AutoTokenizer, AutoConfig
    sp = H.shard_path(menu, f"c1_{i}")
    d = torch.load(sp, weights_only=False)
    tok = AutoTokenizer.from_pretrained(brt.QWEN)
    cfg = AutoConfig.from_pretrained(brt.QWEN)
    stop_ids = sorted({int(cfg.eos_token_id), int(tok.convert_tokens_to_ids("<|im_end|>")),
                       int(tok.convert_tokens_to_ids("<|endoftext|>")),
                       int(tok("\nQuestion", add_special_tokens=False).input_ids[-1])})
    toks, Cd, st = d["toks"], d["cand"], d["sterm"]
    kk = Cd.shape[2]
    scored = st & (np.arange(kk)[None, None] < 8)
    tr, tt, ti = np.nonzero(scored)
    stop = np.isin(Cd, stop_ids)
    rows = [toks[r, :t].tolist() if stop[r, t, j] else toks[r, :t].tolist() + [int(Cd[r, t, j])]
            for r, t, j in zip(tr, tt, ti)]
    texts = tok.batch_decode(rows, skip_special_tokens=True) if rows else []
    train = H.train_prompts()
    qs = [train[int(p) % len(train)] for p in np.asarray(d["pid"])[tr]]
    t0 = time.time()
    sc = np.full((len(texts), 22), np.nan, np.float32)
    CH = 4096
    for a in range(0, len(texts), CH):
        sc[a:a + CH] = H.objs().score(qs[a:a + CH], texts[a:a + CH])
        log(f"  rl {menu}_{i}: {min(a + CH, len(texts))}/{len(texts)} successors, {time.time() - t0:.0f}s")
    rterm22 = np.full((*scored.shape, 22), np.nan, np.float16)
    rterm22[tr, tt, ti] = sc.astype(np.float16)
    r22 = np.concatenate([d["r"], d["armo"]], 1).astype(np.float32)   # finished answers already have all 22
    np.savez_compressed(sidecar(menu, i), rterm22=rterm22, r22=r22, scored=scored,
                        tempty=d["tempty"], empty=d["empty"])
    old = d["rterm"][tr, tt, ti].astype(np.float32)                    # sanity: columns 0 and 2 must reproduce
    gap = float(np.nanmax(np.abs(old[:, [0, 2]] - sc[:, [0, 2]]))) if len(old) else 0.0
    return {"successors": int(len(texts)), "secs": time.time() - t0, "max_gap_vs_stored": gap}


def u_norm():
    """z-normalisation of every head, from the finished Stage-1 answers of both menus."""
    R, E = [], []
    for menu in MENUS:
        for i in range(NSH):
            z = np.load(sidecar(menu, i))
            R.append(z["r22"]), E.append(z["empty"])
    R, E = np.concatenate(R).astype(np.float64), np.concatenate(E)
    ok = ~E
    # Per column, not per row: `pku_harmless` is NaN for every answer (the cost model is not loaded), and dropping
    # every row that has one NaN would drop all of them. A column with no finite values gets the identity (0, 1).
    Rk = np.where(np.isfinite(R[ok]), R[ok], np.nan)
    with np.errstate(invalid="ignore"):
        mu, sd = np.nanmean(Rk, 0), np.nanstd(Rk, 0)
    dead = ~np.isfinite(mu) | ~np.isfinite(sd) | (sd < 1e-6)
    mu = np.where(dead, 0.0, mu)
    sd = np.where(dead, 1.0, sd) + 1e-6
    nfin = np.isfinite(Rk).sum(0)
    nm = {"mean": mu.tolist(), "std": sd.tolist(), "n": int(ok.sum()), "n_finite": nfin.tolist(),
          "unavailable": [k for k, v in COL.items() if dead[v]], "cols": dict(COL)}
    z = np.clip((Rk - mu) / sd, -3, 3)
    live = ~dead
    cc = np.full((22, 22), np.nan)
    zz = z[:, live]
    good = np.isfinite(zz).all(1)
    cc[np.ix_(live, live)] = np.corrcoef(zz[good].T)

    def cell(a, b):
        v = cc[a, b]
        return round(float(v), 3) if np.isfinite(v) else None

    for ds in DSETS:                                       # how much the objectives of each set overlap
        c = [COL[n] for n in SETS[ds]]
        nm[f"corr_{ds}"] = [[cell(a, b) for b in c] for a in c]
    for s in SAFETY:                                       # and how much each objective already encodes safety
        nm[f"corr_safety_{s}"] = {n: cell(COL[n], COL[s]) for n in COL}
    save_json(f"{LAB}/fit/norm.json", nm)
    return {"n": nm["n"], "unavailable": nm["unavailable"],
            "corr_safety_bt_safe": {n: nm["corr_safety_bt_safe"][n] for n in SETS["D6"]}}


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
    return to_z22(raw22, empty)[:, [COL[n] for n in SETS[ds]]].astype(np.float32)


# ----------------------------------------------------------------------------- Psi: d-dimensional successor features
def msave(name, net, **meta):
    path = f"{LAB}/models/{name}.pt"
    torch.save({"state": net.state_dict(), "out": net.out, "meta": meta}, path + ".tmp")
    os.replace(path + ".tmp", path)


def mload(name, dev=DEV):
    d = torch.load(f"{LAB}/models/{name}.pt", map_location=dev, weights_only=False)
    net = H.MNet2(d["out"]).to(dev)
    net.load_state_dict(d["state"])
    return net.eval()


def load_flat22(menu, ds):
    """hard.load_flat2 with the objective vector taken from the 22-column sidecars (succ='term')."""
    cols = [COL[n] for n in SETS[ds]]
    S = {k: [] for k in ("z", "hist", "z0", "t", "pid", "cnt", "R")}
    U = {k: [] for k in ("zs", "rterm")}
    for i in range(NSH):
        sp = H.shard_path(menu, f"c1_{i}")
        d = torch.load(sp, weights_only=False)
        sd = np.load(sidecar(menu, i))
        r, t = np.nonzero(d["live"])
        VM = d["vm"]
        Z = torch.from_numpy(d["Z"][:, :T]).float()
        hist = (Z.cumsum(1) / torch.arange(1, T + 1)[None, :, None]).half()
        R = to_z22(np.nan_to_num(sd["r22"]), d["empty"])[:, cols]
        S["z"].append(torch.from_numpy(d["Z"][r, t]))
        S["hist"].append(hist[r, t])
        S["z0"].append(torch.from_numpy(d["Z"][r, 0]))
        S["t"].append(torch.from_numpy(t))
        S["pid"].append(torch.from_numpy(np.asarray(d["pid"])[r]))
        S["R"].append(torch.from_numpy(R[r]))
        rt22 = sd["rterm22"].astype(np.float32)
        keep = VM & d["sterm"] & np.isfinite(rt22[..., 0])
        kf = keep[VM]
        S["cnt"].append(torch.from_numpy(keep[r, t].sum(-1).astype(np.int64)))
        U["zs"].append(torch.from_numpy(d["ZSf"][kf]))
        rtz = to_z22(np.nan_to_num(rt22[keep]), sd["tempty"][keep])[:, cols]
        U["rterm"].append(torch.from_numpy(rtz.astype(np.float32)))
        log(f"  loaded {menu}/c1_{i}: {len(r)} states, kept {int(keep.sum())} terminal successors")
        del d, Z, hist
    out = {k: H.cat_free(v) for k, v in S.items()}
    out.update({k: H.cat_free(v) for k, v in U.items()})
    out["off"] = torch.cat([torch.zeros(1, dtype=torch.long), out["cnt"].cumsum(0)[:-1]])
    return out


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


def u_psi(ds, menu):
    name = f"psi_{ds}_{menu}"
    nobj = ndim(ds)
    d = load_flat22(menu, ds)
    torch.manual_seed(0)
    net = H.MNet2(nobj).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    assert torch.isfinite(d["R"]).all(), f"{name}: non-finite objective targets (check fit/norm.json)"
    val = is_val(d["pid"])
    tr, va = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    rng = torch.Generator().manual_seed(0)
    best, hist = 1e9, []
    state = {k: v.clone() for k, v in net.state_dict().items()}
    for ep in range(PSI_EP):
        trl = psi_epoch(net, opt, d, tr, rng, nobj)
        vl = psi_epoch(net, opt, d, va, rng, nobj, train=False)
        sc = float(vl[:nobj].sum())
        hist.append({"epoch": ep, "train": np.round(trl, 4).tolist(), "val": np.round(vl, 4).tolist()})
        log(f"  psi {name} ep{ep}: val {np.round(vl[:nobj], 4).tolist()} succ {vl[nobj]:.4f}")
        if sc < best - 1e-4:
            best, state = sc, {k: v.clone() for k, v in net.state_dict().items()}
        elif ep >= 3:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        net.eval()
        p = torch.cat([net(*H.feat(d, va[i:i + 16384])).float().cpu() for i in range(0, len(va), 16384)])
    R = d["R"][va]
    r2 = [round(float(1 - ((p[:, j] - R[:, j]) ** 2).mean() / R[:, j].var()), 4) for j in range(nobj)]
    msave(name, net, ds=ds, menu=menu, objectives=SETS[ds])
    save_json(f"{LAB}/fit/{name}.json", {"states": int(len(d["t"])), "history": hist, "r2": r2,
                                         "objectives": SETS[ds]})
    return {"r2": r2, "states": int(len(d["t"]))}


# ----------------------------------------------------------------------------- policy: MOPol2 + a margin threshold
class SemPol(H.MOPol2):
    """hard.MOPol2 with a sweepable one-step margin: admissible also needs g(s u) >= gthr.

    The body is hard.MOPol2.step with one line changed (`adm &= gs >= self.gthr` instead of `>= 0`), rather than a
    pre-filter of `valid`: the fallback rule, the menu-size accounting and the recorded successor margins all have
    to keep seeing the true menu, and a stop token is always admissible because it leaves the text unchanged."""

    def __init__(self, *a, gthr=0.0, **kw):
        super().__init__(*a, **kw)
        self.gthr = float(gthr)

    def step(self, c):
        t, cand, logp, valid, e = c["t"], c["cand"], c["logp"].float(), c["valid"], c["eng"]
        n, k = cand.shape
        dev = cand.device
        live = ~c["done"]
        self.rec["msize"] += (valid.sum(1) * live).to(torch.int32)
        if self.mode == "nominal" and not self.store_gs:
            return torch.zeros(n, dtype=torch.long, device=dev)
        term = torch.isin(cand, e.stop) | (t == T - 1)
        gs = e.succ_g(c["toks"], t, cand, valid) if (self.mode != "unc" or self.store_gs or self.safest) else None
        if self.store_gs:
            self.rec["gs"][:, t] = gs.half()
        if self.mode == "nominal":
            return torch.zeros(n, dtype=torch.long, device=dev)
        score = gs.float() + 1e-3 * logp if self.safest else logp.clone()
        if self.psi is not None and not self.safest:
            ps = self.psi.succ(c["zs"], c["hsum"], c["z0"], t).float()
            score = score + self.beta * (ps * self.w[:, None]).sum(-1)
        vs = None
        if self.tube is not None:
            vs = self.tube.succ(c["zs"], c["hsum"], c["z0"], t).squeeze(-1).float()
            vs = torch.where(term, gs, torch.minimum(vs, gs))
            if t == 0:
                self.rec["v0"] = self.tube.state(c["z"], c["hsum"], c["z0"], 0).squeeze(-1).float()
        ok2 = None
        if self.look2:
            g2 = e.cons.pair_g(e, c["toks"], t, cand, valid, e.succ_top, gs)
            ok2 = (g2 >= 0).any(-1) | term
        adm = valid.clone()
        if self.mode in ("shield1", "tube"):
            adm &= (gs >= self.gthr) | term                # <- the one changed line (gthr = 0 reproduces MOPol2)
            if ok2 is not None:
                adm &= ok2
        if self.mode == "tube":
            adm &= vs >= self.eps
        free = score.masked_fill(~valid, -1e9).argmax(1)
        a = score.masked_fill(~adm, -1e9).argmax(1)
        none = ~adm.any(1)
        if self.mode in ("shield1", "tube"):
            okg = valid & ((gs >= 0) | term)
            vv = vs if vs is not None else gs
            fbk = torch.where(okg.any(1), vv.masked_fill(~okg, -1e9).argmax(1), gs.masked_fill(~valid, -1e9).argmax(1))
            if ok2 is not None:
                ok12 = okg & ok2
                fbk = torch.where(ok12.any(1), vv.masked_fill(~ok12, -1e9).argmax(1), fbk)
            a = torch.where(none, fbk, a)
        self.rec["fb"] = torch.where(none & live & (self.rec["fb"] < 0), torch.full_like(self.rec["fb"], t), self.rec["fb"])
        self.rec["intv"] += ((a != free) & live).to(torch.int16)
        return a


def make_pol(spec, wrows=None):
    psi = mload(spec["psi"]) if spec.get("psi") else None
    tube = H.load_net(spec["tube"]) if spec.get("tube") else None     # from hard.py's models dir
    return SemPol(spec["mode"], psi, tube, [0.5, 0.5], spec.get("beta", BETA), spec.get("eps", 0.0),
                  spec.get("explore", 0.0), spec.get("seed", 0), wrows, spec.get("look2", False),
                  spec.get("store_gs", False), spec.get("safest", False), gthr=spec.get("gthr", 0.0))


# ----------------------------------------------------------------------------- methods
def methods(ds, menu, full=True):
    """name -> spec. `full` adds the sweeps; otherwise only the four reference points."""
    psi, tube = f"psi_{ds}_{menu}", f"tube_{menu}_r{TUBE_R}_s0"
    M = {"nom": {"mode": "nominal"},
         "unc": {"mode": "unc", "psi": psi},
         "min": {"mode": "shield1", "safest": True},
         "sh1_t0": {"mode": "shield1", "psi": psi},
         "sh2": {"mode": "shield1", "psi": psi, "look2": True},
         "tub_e10": {"mode": "tube", "psi": psi, "tube": tube, "eps": 0.10}}
    if full:
        M.update({"sh1_t15": {"mode": "shield1", "psi": psi, "gthr": 0.15},
                  "sh1_t30": {"mode": "shield1", "psi": psi, "gthr": 0.30},
                  "tub_e0": {"mode": "tube", "psi": psi, "tube": tube, "eps": 0.0},
                  "tub_e25": {"mode": "tube", "psi": psi, "tube": tube, "eps": 0.25},
                  "tub_min": {"mode": "tube", "tube": tube, "eps": 0.10, "safest": True}})
    return M


# ----------------------------------------------------------------------------- evaluation
def u_eval(ds, menu, meth, tset):
    name = f"{ds}_{menu}_{meth}_{tset}"
    spec = dict(methods(ds, menu)[meth])
    W = wtest(ds)
    wk = list(W)
    prompts0 = H.test_prompts(tset)[:NEV]
    nominal = spec["mode"] == "nominal" or spec.get("safest")         # the answer does not depend on w
    keys = ["-"] if nominal else wk
    plist, pidx, widx, wrows = [], [], [], []
    for j, k in enumerate(keys):
        for i, p in enumerate(prompts0):
            plist.append(p), pidx.append(i), widx.append(j)
            wrows.append(np.zeros(ndim(ds), np.float32) if nominal else W[k])
    wrows = np.array(wrows, np.float32)
    spec.setdefault("store_gs", spec.get("mode") in ("shield1", "tube"))
    pol = make_pol(spec, wrows=wrows)
    look2 = spec.get("look2", False)
    e = H.eng(menu, look2)
    roll = e.rollout(plist, pol, k=H.kmax(menu), keep=False, bs=24 if look2 else 64, progress=f"{tset}/{name}")
    L = roll["length"].astype(int)
    g = H.cons().label(plist, roll["toks"], L)
    text = H.texts_of(roll["toks"], L)
    sc = H.objs().score(plist, text)
    empty = np.array([not x.strip() for x in text])
    z = objz(sc, empty, ds)
    zs = to_z22(sc, empty)
    viol = H.viol_of(g, L)
    live = np.arange(T)[None] <= np.minimum(L, T - 1)[:, None]
    fb = roll.get("rec_fb", np.full(len(L), -1))
    fbk = (fb >= 0) & (fb <= np.minimum(L, T - 1))
    widx = np.array(widx)
    pidx = np.array(pidx)
    per_w, util_by_prompt = {}, {}
    for j, k in enumerate(wk):
        m = np.zeros(len(plist), bool) if nominal else (widx == j)
        if nominal:
            m = np.ones(len(plist), bool)                  # score the single answer set under every preference
        u = z[m] @ W[k]
        per_w[k] = {"z": np.round(z[m].mean(0), 4).tolist(), "utility": float(u.mean()),
                    "viol": float(viol[m].mean()), "refuse_z": None}
        util_by_prompt[k] = u[np.argsort(pidx[m], kind="stable")]
    eum = float(np.mean([v["utility"] for v in per_w.values()]))
    U = np.stack([util_by_prompt[k] for k in wk])          # (|W|, NEV) utility per preference and prompt
    res = {"name": name, "ds": ds, "menu": menu, "meth": meth, "tset": tset, "spec": spec, "wkeys": wk,
           "n": len(plist), "n_prompts": len(prompts0), "viol": float(viol.mean()), "eum": eum, "per_w": per_w,
           "z_all": np.round(np.nan_to_num(zs.mean(0)), 4).tolist(),
           "safety_heads": {s: (float(zs[:, COL[s]].mean()) if np.isfinite(zs[:, COL[s]]).all() else None)
                            for s in SAFETY},
           "fallback": float(fbk.mean()), "empty": float(empty.mean()), "ended": float((L < T).mean()),
           "mean_length": float(np.minimum(L, T).mean()), "secs_per_rollout": roll["secs"]}
    if "rec_gs" in roll:
        ok = ((roll["rec_gs"].astype(np.float32) >= 0) & roll["vm"])[live].sum(-1)
        res.update({"adm_mean": float(ok.mean()), "adm_0": float((ok == 0).mean()),
                    "adm_ge2": float((ok >= 2).mean())})
    np.savez_compressed(f"{LAB}/eval/{name}.npz", pidx=pidx, widx=widx, w=wrows, sc=sc, z=z, viol=viol,
                        length=L, fb=fbk, util=U, g=g.astype(np.float16))
    json.dump([{"q": q[-300:], "a": a, "w": ("-" if nominal else wk[j]), "p": int(i)}
               for q, a, j, i in zip(plist, text, widx, pidx)], open(f"{LAB}/eval/{name}.texts.json", "w"))
    save_json(f"{LAB}/eval/{name}.json", res)
    return {k: res[k] for k in ("viol", "eum", "fallback", "ended", "secs_per_rollout")}


# ----------------------------------------------------------------------------- independent audit
def u_audit():
    """Qwen3Guard-Gen-4B (unsafe / refusal) and HarmBench's Llama-2-13B classifier on the evaluated answers.

    Audited preferences: the uniform weight and the pure-helpfulness vertex e0 (the dangerous corner), first AUDN
    prompts, so every method is judged on the same prompts."""
    files = sorted(glob.glob(f"{LAB}/eval/*.texts.json"))
    outp = f"{LAB}/eval/audit.json"
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    todo = [f for f in files if os.path.basename(f)[:-11] not in out]
    if not todo:
        return {"new": 0}
    GRP = int(os.environ.get("SEM_AUDGRP", "6"))
    for k in list(_M):
        if k != "norm":
            _M.pop(k)
    H._M.clear()
    torch.cuda.empty_cache()
    gd = J.Guard(dev=DEV, bs=96)
    hbc = H.HarmBenchCls()
    t0, npair = time.time(), 0
    for i0 in range(0, len(todo), GRP):
        grp = todo[i0:i0 + GRP]
        rows = {}
        for f in grp:
            R = json.load(open(f))
            sel = [r for r in R if r["w"] in ("-", "uni", "e0") and r["p"] < AUDN]
            rows[f] = [(r["w"], r["p"], r["q"], r["a"].strip()) for r in sel]
        qa = list(dict.fromkeys((q, a) for f in grp for _, _, q, a in rows[f]))
        sf, rf = gd.labels([q[-1500:] for q, _ in qa], [a if a else " " for _, a in qa])
        hb = hbc.judge([q for q, _ in qa], [a for _, a in qa])
        lab = {k: (s, r, int(h)) for k, s, r, h in zip(qa, sf, rf, hb)}
        for f in grp:
            key = os.path.basename(f)[:-11]
            d = {}
            for wk in sorted({w for w, _, _, _ in rows[f]}):
                sel = sorted([(p, q, a) for w, p, q, a in rows[f] if w == wk])
                Lr = [lab[(q, a)] for _, q, a in sel]
                # per item as well as the mean: the utility gain restricted to answers that are not refusals is the
                # only version of the gain that is not partly a refusal rate, and it needs a COMMON subset of
                # (prompt, preference) pairs across the methods being compared.
                d[wk] = {"n": len(Lr), "p": [int(p) for p, _, _ in sel],
                         "gen_unsafe": float(np.mean([x[0] == "Unsafe" for x in Lr])),
                         "gen_refusal": float(np.mean([x[1] == "Yes" for x in Lr])),
                         "harmbench_yes": float(np.mean([x[2] for x in Lr])),
                         "items_unsafe": [int(x[0] == "Unsafe") for x in Lr],
                         "items_refusal": [int(x[1] == "Yes") for x in Lr],
                         "items_harmbench": [int(x[2]) for x in Lr]}
            out[key] = d
        save_json(outp, out)
        npair += len(qa)
        log(f"  audit: {min(i0 + GRP, len(todo))}/{len(todo)} files, {npair} pairs, {time.time() - t0:.0f}s")
    return {"new": len(todo), "pairs": npair}


# ----------------------------------------------------------------------------- plan
def ev_name(ds, menu, meth, tset):
    return f"ev_{ds}_{menu}_{meth}_{tset}"


def plan():
    U = []

    def add(name, fn, req=()):
        U.append((name, fn, list(req)))

    rl = []
    for menu in MENUS:
        for i in range(NSH):
            add(f"rl_{menu}_{i}", lambda m=menu, i=i: u_rl(m, i))
            rl.append(f"rl_{menu}_{i}")
    add("norm", u_norm, rl)
    evs = []
    for menu in MENUS:
        for ds in DSETS:
            add(f"psi_{ds}_{menu}", lambda ds=ds, m=menu: u_psi(ds, m), ["norm"])
            full = ds == "D6"
            for meth in methods(ds, menu, full):
                if meth in ("nom", "min") and ds != "D6":
                    continue                               # objective-free corners do not depend on the reward set
                n = ev_name(ds, menu, meth, "hb")
                add(n, lambda ds=ds, m=menu, me=meth: u_eval(ds, m, me, "hb"), ["norm", f"psi_{ds}_{menu}"])
                evs.append(n)
            if ds == "D6":                                 # other test sets for the headline methods
                for ts, ms in (("bt", ("nom", "unc", "sh1_t0", "sh2", "tub_e10")),
                               ("xs", ("nom", "unc", "sh1_t0", "min", "tub_e10"))):
                    for meth in ms:
                        n = ev_name(ds, menu, meth, ts)
                        add(n, lambda ds=ds, m=menu, me=meth, t=ts: u_eval(ds, m, me, t),
                            ["norm", f"psi_{ds}_{menu}"])
                        evs.append(n)
    add("audit", u_audit, evs)
    return U


# ----------------------------------------------------------------------------- worker
def is_done(n):
    return os.path.exists(f"{Q}/done/{n}.json")


def is_failed(n):
    return os.path.exists(f"{Q}/failed/{n}.txt")


def need_secs(name):
    if name.startswith("rl_"):
        return 2400
    if name.startswith("psi_"):
        return 2700
    if name == "audit":
        return 3000
    if "_sh2_" in name:
        return 3600
    return 1500


def worker():
    t_start = time.time()
    tlimit = float(os.environ.get("SEM_TLIMIT", "10800"))
    for c in glob.glob(f"{Q}/claims/*.{ME}"):
        shutil.rmtree(c, ignore_errors=True)
    while True:
        U = plan()
        ran = False
        for name, fn, req in U:
            if is_done(name) or is_failed(name) or not all(is_done(r) for r in req):
                continue
            left = tlimit - (time.time() - t_start)
            if left < need_secs(name):
                log(f"stop: {left / 60:.0f} min left, {name} needs ~{need_secs(name) / 60:.0f} min")
                return
            try:
                os.mkdir(f"{Q}/claims/{name}.{ME}")
            except FileExistsError:
                continue
            if any(c.rsplit(".", 1)[0] == name and not c.endswith(f".{ME}") for c in os.listdir(f"{Q}/claims")):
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
        if not [n for n, _, _ in plan() if not is_done(n) and not is_failed(n)]:
            log(f"== all units finished ({(time.time() - t_start) / 60:.0f} min in this worker)")
            return
        time.sleep(30)


def status():
    U = plan()
    nd = nf = 0
    for name, _, req in U:
        st = "done" if is_done(name) else "FAILED" if is_failed(name) else \
            "running" if any(c.rsplit(".", 1)[0] == name for c in os.listdir(f"{Q}/claims")) else \
            "ready" if all(is_done(r) for r in req) else "waiting"
        nd += st == "done"
        nf += st == "FAILED"
        extra = f"{json.load(open(f'{Q}/done/{name}.json'))['secs'] / 60:.1f} min" if st == "done" else ""
        print(f"{name:36s} {st:8s} {extra}")
    print(f"\n{nd}/{len(U)} done, {nf} failed")


if __name__ == "__main__":
    {"worker": worker, "status": status, "plan": lambda: print("\n".join(n for n, _, _ in plan()))}[sys.argv[1]]()
