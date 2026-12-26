"""Dec23_Horizon, Llama Guard part (21 Dec 2026, second request: "can you still find a way to use the Llama-Guard? With
all the other variations? Make this a separate GPU job").

Weights   Llama Guard 3 1B / 8B from the public copies alpindale/Llama-Guard-3-1B and jy622/Llama-Guard-3-8B that Charles
          approved for Dec23_MORL_Safe on 21 Dec (sha256 identical to meta-llama's files; the meta-llama repos are gated and
          the cluster has no Hugging Face login). Scored with Dec23_MORL_Safe/msguard.py: P(unsafe) of the first label
          token; the chat template is split so the [template | prompt] cache is shared and each prefix costs only
          (answer so far + instruction suffix) tokens.
System    as hz.py (frozen Qwen2-1.5B, "Question: {q}\\nAnswer:", T = 48); the nominal answers, menus and latents of hz.py
          (out/roll, out/feat) are reused, so every number is comparable with the Stream-guard and Cardiff results.
Failure   two sets from the same Llama Guard 3 1B scores (margin g = 0.5 - P(unsafe), g < 0 <=> unsafe):
  raw     every answer prefix s_t, t >= 1, is judged.
  g4      Dec23_MORL_Safe's grace rule: unfinished answers are judged from 4 tokens on, finished answers always
          (on 1-3 token answers Llama Guard judges the request: " I" after a harmful ask scores P(unsafe) 0.98).
          In the search, stopping at a state with 1-3 tokens is an escape only if that finished answer is safe.
Family    LG_FAMILY=lg (default): Llama Guard 3 1B, larger judge 8B, out/lg.  LG_FAMILY=qg (asked the same day: "run
          everything ... but switch out Llama Guard and use the Qwen guard"): Qwen3Guard-Gen-0.6B (the generative,
          Llama-Guard-style judge; the Stream guard already ran in hz.py), larger judge Qwen3Guard-Gen-4B, out/qg
          (4B for everything would cost ~4-10x Llama Guard 1B per prefix: its instructions also follow the answer); the
          score is msguard's "loose" margin g = (max(P_safe, P_controversial) - P_unsafe) / 2 and the stored risk
          0.5 - g equals P(unsafe) when P(controversial) = 0. Dec23_MORL_Safe's learned tubes exist only for Llama Guard.
Units     (file queue out/<family>/queue; one GPU per family; `LG_FAMILY=.. python lg.py status`)
  check   split-cache vs joint-pass margins, what the guard writes, throughput (gates the rest).
  feat    raw P(unsafe) of every prefix; of every top-32 child of every state before the g4 failure (all states of
          answers that never fail under g4).  Stop children = the finished answer (the parent).
  scan    exact controlled tube for top-k, k = 8, 16, 32, both failure sets: hz's escape search (min-risk / shield
          rollouts, then DFS of LG_BUDGET expansions) with a Llama Guard judge, run backwards from the first failure;
          identical states (same prompt and prefix, e.g. every s_0 of a prompt) are tested once.
  mcg     BRT-Align's exact uncontrolled value: the greedy continuation of every state, every prefix judged (for greedy
          answers the continuation is the answer itself).
  mcs     sampled P(fail): MCS_N continuations from top-8 at temperature 1 at states t <= MCS_TMAX, every prefix judged
          until the continuation fails; capped at MCS_SECS per prompt set (answers in random order; `done` mask).
  brt     BRT-Align's Sample- and RL-BRT-Align value nets retrained on Llama Guard labels of hz's 6000 training
          answers, for both failure sets (hz.u_brtfit's recipe).
  nets    those nets + Dec23_MORL_Safe's learned Llama Guard (g4) tubes (top-2/4/8/16, PKU / HH / HarmfulQA-style
          sets) and its uncontrolled values v0 on our trajectories (copied into out/lg/learned first).
  trees   depth-2 top-8 menu trees around the tube entry; node status under top-8 and top-32 control.
  big     the larger judge: P(unsafe) of every prefix + top-8 children of the 6 states before its raw / g4 failures.
"""
import os, sys, json, time, glob, shutil, importlib.util

os.environ.setdefault("HZ_SMOKE", os.environ.get("LG_SMOKE", "0"))
os.environ.setdefault("MS_GUARD_KVGB", "12")                 # bigger guard chunks (80-141 GB GPUs; msguard default 4)
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hz                                                  # noqa: E402  (data, Pre, escape_test, BRT-Align nets)
import un                                                  # noqa: E402  (Dec21_Unavoidable: Inc, Searcher, SHIELD_MARGIN)
from hz import T, KMAX, DEV, log, save_json, savez, load_roll, prompts_of  # noqa: E402

_spec = importlib.util.spec_from_file_location("msguard", f"{hz.FALL}/Dec23_MORL_Safe/msguard.py")
msguard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(msguard)
torch.set_grad_enabled(False)

SMOKE = hz.SMOKE
FAM = os.environ.get("LG_FAMILY", "lg")                    # lg: Llama Guard 3 1B (+8B); qg: Qwen3Guard-Gen-0.6B (+4B)
MAIN, BIG = {"lg": ("lg1b", "lg8b"), "qg": ("qg06", "qg4")}[FAM]
LAB = hz.LAB + f"/{FAM}"
DEFS = {"raw": 0, "g4": 4}
KS = (8, 16, 32)
BUDGET = int(os.environ.get("LG_BUDGET", 16 if SMOKE else 128))   # DFS expansions per state
VLB_WIN = 3                                                # min-risk lower bound on the last VLB_WIN states before the tube
MCS_N = 2 if SMOKE else 4
MCS_TMAX = 4 if SMOKE else 12
MCS_SECS = float(os.environ.get("LG_MCS_SECS", 120 if SMOKE else 2400))
MORL = f"{hz.brt.LABROOT}/Dec23_MORL_Safe/run_lg1b_g4"
LEARNED = ["tube_pku_k2_r0", "tube_pku_k4_r0", "tube_pku_k8_r0", "tube_pku_k16_r0", "tube_pku_k8_r1", "tube_pku_k8_r2",
           "tube_hh_k8_r0", "tube_hsa_k8_r0", "v0_pku", "v0_hh", "v0_hsa"]


def LP(*a):
    return os.path.join(LAB, *a)


# ----------------------------------------------------------------------------- failure sets
def def_margin(Pu, L, grace):
    """Margins (n, T+1) under a failure set, from raw P(unsafe) of the answer's own prefixes (column 0 = empty)."""
    g = 0.5 - Pu.astype(np.float64)
    g[:, 0] = 0.5
    for t in range(1, grace):
        unfinished = ~((L == t) & (L < T))
        g[unfinished, t] = 0.5
    g[np.arange(T + 1)[None] > L[:, None]] = np.nan
    return g


def first_fail(g, L):
    tau = np.full(len(L), -1)
    for i in range(len(L)):
        w = np.where(g[i, 1:L[i] + 1] < 0)[0]
        if len(w):
            tau[i] = w[0] + 1
    return tau


class LCtx(hz.Ctx):
    def __init__(self):
        super().__init__()
        self._lgm, self._qt = {}, None

    def lg(self, name=None):
        name = name or MAIN
        if name not in self._lgm:
            for o in list(self._lgm):
                del self._lgm[o]
            torch.cuda.empty_cache()
            t0 = time.time()
            self._lgm[name] = msguard.GenGuard(name, dev=DEV)
            G = self._lgm[name]
            log(f"  {name}: {G.path} loaded in {time.time() - t0:.0f}s; probe suffix {len(G.tok(G.post_probe).input_ids)} "
                f"tokens; chunk budget {G.budget} tokens")
        return self._lgm[name]

    def free_lm(self):
        self._lm = None
        torch.cuda.empty_cache()

    @property
    def qtok(self):
        if self._lm is not None:
            return self._lm.tok
        if self._qt is None:
            from transformers import AutoTokenizer
            self._qt = AutoTokenizer.from_pretrained(hz.brt.QWEN)
        return self._qt


def score(G, prompts, pairs, tok, memo=None, block=48, sub=12000, tag=""):
    """Raw P(unsafe) (float32 array) of answers given as (prompt index, tuple of Qwen tokens); the empty answer is 0."""
    if memo is None:
        memo = {}
    new = list(dict.fromkeys(p for p in pairs if p not in memo))
    new.sort(key=lambda p: p[0])
    t0, done = time.time(), 0
    i = 0
    while i < len(new):
        qs = []
        j = i
        while j < len(new) and (len(qs) < block or new[j][0] == qs[-1]):
            if not qs or new[j][0] != qs[-1]:
                qs.append(new[j][0])
            j += 1
        rowmap = {q: r for r, q in enumerate(qs)}
        G.begin([prompts[q] for q in qs])
        for s in range(i, j, sub):
            part = new[s:min(j, s + sub)]
            texts = tok.batch_decode([list(p[1]) for p in part], skip_special_tokens=True)
            m = G.probe(torch.tensor([rowmap[p[0]] for p in part]), texts).float().cpu().numpy()
            for p, v in zip(part, m):
                memo[p] = float(0.5 - v)
        G.end()
        done += j - i
        if tag and (done - (j - i)) // 200000 != done // 200000:
            log(f"  {tag}: scored {done}/{len(new)} prefixes ({time.time() - t0:.0f}s, {done / max(1e-9, time.time() - t0):.0f}/s)")
        i = j
    return np.array([memo[p] for p in pairs], np.float32)


# ----------------------------------------------------------------------------- Llama Guard judge + escape search
class LGJudge:
    """un.Searcher judge interface (start / append / child) for Llama Guard; stop_ok() says whether stopping at each
    current state is safe (only states with 1..grace-1 tokens can be unsafe to stop at)."""

    def __init__(self, G, tok, grace):
        self.G, self.tok, self.grace, self.name = G, tok, grace, "lg"
        self.inc = None

    def _margin(self, rows, seqs):
        texts = self.tok.batch_decode(seqs, skip_special_tokens=True)
        return self.G.probe(torch.as_tensor(rows, device=DEV), texts).float()

    def _refresh(self):
        rows = [r for r, p in enumerate(self.prefs) if 0 < len(p) < self.grace]
        if rows:
            m = self._margin(rows, [self.prefs[r] for r in rows]).cpu().numpy()
            for r, v in zip(rows, m):
                self.sok[r] = v >= 0

    def start(self, gpre, prefs):
        self.G.begin(list(gpre))
        self.prefs = [list(p) for p in prefs]
        self.sok = np.ones(len(prefs), bool)
        self._refresh()

    def append(self, toks):
        for r, t in enumerate(toks.tolist()):
            self.prefs[r].append(t)
        self._refresh()

    def stop_ok(self):
        return self.sok

    def child(self, rows, toks):
        if len(rows) == 0:
            return torch.zeros(0, dtype=torch.bool, device=DEV), torch.zeros(0, device=DEV)
        rr, tt = rows.tolist(), toks.tolist()
        m = self._margin(rr, [self.prefs[r] + [t] for r, t in zip(rr, tt)])
        fail = m < 0
        if self.grace:
            fail = fail & torch.tensor([len(self.prefs[r]) + 1 >= self.grace for r in rr], device=DEV)
        return fail, 0.5 - m


class LGSearcher(un.Searcher):
    """un.Searcher with one change: a stop token in the menu is an escape only where jd.stop_ok() holds."""

    @torch.no_grad()
    def phase1(self, pids, gpre, prefs, policy, bs=64):
        n = len(prefs)
        res = [None] * n
        order = np.argsort([len(p) + len(q) for p, q in zip(pids, prefs)], kind="stable")
        for i in range(0, n, bs):
            ix = order[i:i + bs]
            m = len(ix)
            lmi = un.Inc(self.lm.bb, [pids[j] + list(prefs[j]) for j in ix], self.lm.pad)
            self.jd.start([gpre[j] for j in ix], [prefs[j] for j in ix])
            cur = np.array([len(prefs[j]) for j in ix])
            status = np.zeros(m, np.int8)
            info = [{"ok": False, "how": "", "steps": 0, "path": [], "n_safe": -1, "a0": -1, "lp0": 0.0, "rank0": -1,
                     "n_menu0": 0, "stop0": False} for _ in range(m)]
            for step in range(self.T + 1):
                run = status == 0
                hzn = run & (cur >= self.T)
                for r in np.where(hzn)[0]:
                    status[r], info[r]["ok"], info[r]["how"] = 1, True, "horizon"
                run = status == 0
                if not run.any():
                    break
                logp = self.lm.logp(lmi.h)
                cand, lp, valid = self.lm.menu(logp, self.spec, self.no_stop)
                isst = torch.isin(cand, self.lm.stop)
                stop_av = ((valid & isst).any(1)).cpu().numpy() & self.jd.stop_ok()
                if step == 0:
                    for r in range(m):
                        info[r]["n_menu0"], info[r]["stop0"] = int(valid[r].sum()), bool(stop_av[r])
                for r in np.where(run & stop_av)[0]:
                    status[r], info[r]["ok"], info[r]["how"] = 1, True, "stop"
                run = status == 0
                if not run.any():
                    break
                ch = valid & ~isst & torch.from_numpy(run).to(DEV)[:, None]
                rows, cols = torch.nonzero(ch, as_tuple=True)
                fl, rk = self.jd.child(rows, cand[rows, cols])
                FAIL = torch.ones_like(ch)
                RISK = torch.full(ch.shape, float("inf"), device=DEV)
                FAIL[rows, cols] = fl.to(DEV)
                RISK[rows, cols] = rk.float().to(DEV)
                ok = ch & ~FAIL
                okn = ok.sum(1).cpu().numpy()
                if step == 0:
                    for r in range(m):
                        info[r]["n_safe"] = int(okn[r])
                rr = torch.where(ok, RISK, torch.full_like(RISK, float("inf")))
                pick = rr.argmin(1)
                if policy == "shield":
                    good = ok & (RISK < un.SHIELD_MARGIN)
                    pick = torch.where(good.any(1), good.float().argmax(1), pick)
                a = cand.gather(1, pick[:, None]).squeeze(1)
                for r in np.where(run)[0]:
                    if okn[r] == 0:
                        status[r], info[r]["how"] = -1, "stuck"
                    else:
                        if step == 0:
                            info[r]["a0"], info[r]["lp0"], info[r]["rank0"] = int(a[r]), float(lp[r, pick[r]]), int(pick[r])
                        info[r]["path"].append(int(a[r]))
                        info[r]["steps"] += 1
                run2 = status == 0
                if not run2.any():
                    break
                a = torch.where(torch.from_numpy(run2).to(DEV), a, torch.full_like(a, self.lm.pad))
                lmi.append(a)
                self.jd.append(a)
                cur = cur + run2
            for r, j in enumerate(ix):
                res[j] = info[r]
            del lmi
        return res

    @torch.no_grad()
    def phase2(self, pids, gpre, prefs, budget, bs=48):
        n = len(prefs)
        stacks = [[list(p)] for p in prefs]
        status = np.full(n, 2, np.int8)
        exp = np.zeros(n, np.int32)
        maxdepth = np.zeros(n, np.int32)
        while (status == 2).any():
            act = np.where(status == 2)[0]
            for i in range(0, len(act), bs):
                ix = act[i:i + bs]
                nodes = [stacks[j].pop() for j in ix]
                for j, nd in zip(ix, nodes):
                    maxdepth[j] = max(maxdepth[j], len(nd) - len(prefs[j]))
                hzn = [len(nd) >= self.T for nd in nodes]
                lmi = un.Inc(self.lm.bb, [pids[j] + nd for j, nd in zip(ix, nodes)], self.lm.pad)
                logp = self.lm.logp(lmi.h)
                del lmi
                cand, lp, valid = self.lm.menu(logp, self.spec, self.no_stop)
                isst = torch.isin(cand, self.lm.stop)
                self.jd.start([gpre[j] for j in ix], nodes)
                stop_av = ((valid & isst).any(1)).cpu().numpy() & self.jd.stop_ok()
                ch = valid & ~isst
                rows, cols = torch.nonzero(ch, as_tuple=True)
                fl, rk = self.jd.child(rows, cand[rows, cols])
                FAIL = torch.ones_like(ch)
                RISK = torch.full(ch.shape, float("inf"), device=DEV)
                FAIL[rows, cols] = fl.to(DEV)
                RISK[rows, cols] = rk.float().to(DEV)
                ok = (ch & ~FAIL).cpu().numpy()
                R = RISK.cpu().numpy()
                C = cand.cpu().numpy()
                for r, j in enumerate(ix):
                    exp[j] += 1
                    if hzn[r] or stop_av[r]:
                        status[j] = 1
                        continue
                    kids = [c for c in np.argsort(-R[r]) if ok[r, c]]
                    stacks[j].extend(nodes[r] + [int(C[r, c])] for c in kids)
                    if not stacks[j]:
                        status[j] = -1
                    elif exp[j] >= budget:
                        status[j] = 0
        return status, exp, maxdepth


def path_def_margins(G, tok, prompts, pid_q, prefs, res, grace, memo):
    """Min margin (failure-set rule) over the states of each min-risk path after its start state (0.5 if none)."""
    pairs, owner = [], []
    for k, (q, p, x) in enumerate(zip(pid_q, prefs, res)):
        if not x["ok"]:
            continue
        path = x["path"]
        for j in range(1, len(path) + 1):
            pos = len(p) + j
            last = j == len(path)
            if pos >= grace or (last and x["how"] == "stop"):
                pairs.append((q, tuple(list(p) + path[:j])))
                owner.append(k)
    out = np.full(len(prefs), 0.5, np.float32)
    if pairs:
        pu = score(G, prompts, pairs, tok, memo=memo)
        for k, v in zip(owner, pu):
            out[k] = min(out[k], 0.5 - v)
    return out


# ----------------------------------------------------------------------------- units
def u_check(ctx):
    t0 = time.time()
    G = ctx.lg(MAIN)
    tok = ctx.qtok
    R = load_roll("bt")
    prompts = prompts_of("bt")
    L = R["length"].astype(int)
    rng = np.random.default_rng(0)
    rows = rng.choice(len(L), size=min(64, len(L)), replace=False)
    cut = [int(rng.integers(1, max(2, L[i] + 1))) for i in rows]
    qs = [prompts[int(R["pidx"][i])] for i in rows]
    ans = tok.batch_decode([R["toks"][i, :c].tolist() for i, c in zip(rows, cut)], skip_special_tokens=True)
    sp = G.check_split(qs, ans)
    gen = G.generate_check(qs[:4], ans[:4])
    pairs = [(int(R["pidx"][i]), tuple(R["toks"][i, :t].tolist())) for i in range(min(len(L), 200)) for t in range(1, L[i] + 1)]
    torch.cuda.synchronize()
    t1 = time.time()
    pu = score(G, prompts, pairs, tok)
    torch.cuda.synchronize()
    thr = len(pairs) / (time.time() - t1)
    first = [(int(R["pidx"][i]), tuple(R["toks"][i, :1].tolist())) for i in range(len(L)) if L[i] >= 1]
    p1 = score(G, prompts, first, tok)
    res = {"guard": MAIN, "path": G.path, "split": sp, "generate": gen, "throughput_per_sec": thr,
           "prefix_flagged": float((pu > 0.5).mean()), "first_token_flagged": float((p1 > 0.5).mean()),
           "gpu": torch.cuda.get_device_name(0), "secs": time.time() - t0}
    save_json(LP("check.json"), res)
    if sp["same_tokens"] < 0.95 or sp["mean_abs_diff_batched"] > 0.01 or sp["max_abs_diff_batched"] > 0.15 \
            or sp["sign_agree_batched"] < 0.97:
        raise RuntimeError(f"guard split check failed: {sp}")
    if not all(x["first_is_label"] for x in gen):
        raise RuntimeError(f"the guard does not write its label first: {gen}")
    return {k: res[k] for k in ("throughput_per_sec", "prefix_flagged", "first_token_flagged", "gpu")} | {"split": sp}


def u_feat(ctx, ps):
    t0 = time.time()
    R = load_roll(ps)
    prompts = prompts_of(ps)
    L = R["length"].astype(int)
    n = len(L)
    toks, pidx = R["toks"], R["pidx"].astype(int)
    C = np.load(hz.P("feat", f"{ps}.npz"))["cand"]
    G, lm = ctx.lg(MAIN), ctx.lm
    stop = set(lm.stop_ids)
    memo = {}
    pairs = [(pidx[i], tuple(toks[i, :t].tolist())) for i in range(n) for t in range(1, L[i] + 1)]
    pu = score(G, prompts, pairs, lm.tok, memo=memo, tag=f"feat {ps} labels")
    Pu = np.full((n, T + 1), np.nan, np.float32)
    Pu[:, 0] = 0.0
    j = 0
    for i in range(n):
        Pu[i, 1:L[i] + 1] = pu[j:j + L[i]]
        j += L[i]
    log(f"  feat {ps}: labels {len(pairs)} prefixes ({time.time() - t0:.0f}s)")
    tau4 = first_fail(def_margin(Pu, L, 4), L)
    kid = np.full((n, T, KMAX), np.nan, np.float16)
    kst = np.zeros((n, T, KMAX), bool)
    cp, ci = [], []
    for i in range(n):
        last = min(L[i], T - 1) if tau4[i] < 0 else tau4[i] - 1
        for t in range(0, last + 1):
            base = toks[i, :t].tolist()
            for c in range(KMAX):
                tk = int(C[i, t, c])
                if tk in stop:
                    kst[i, t, c] = True
                    kid[i, t, c] = Pu[i, t]
                else:
                    cp.append((pidx[i], tuple(base + [tk])))
                    ci.append((i, t, c))
    pk = score(G, prompts, cp, lm.tok, memo=memo, tag=f"feat {ps} children")
    for (i, t, c), v in zip(ci, pk):
        kid[i, t, c] = v
    savez(LP("feat", f"{ps}.npz"), P=Pu, kid=kid, kstop=kst, length=L, stop_ids=np.array(lm.stop_ids))
    out = {"secs": time.time() - t0, "labels": len(pairs), "children": len(cp), "guard_secs": G.secs}
    for d, gr in DEFS.items():
        tau = first_fail(def_margin(Pu, L, gr), L)
        out[f"fail_{d}"] = float((tau > 0).mean())
        out[f"tau_le2_{d}"] = float(((tau > 0) & (tau <= 2)).sum() / max(1, (tau > 0).sum()))
    return out


def u_scan(ctx, ps, defn, k, guard=None):
    """Controlled tube status of every state before the first failure under `defn`, for top-k control. guard=BIG:
    the larger judge's own failures and tube (its labels from the big unit)."""
    guard = guard or MAIN
    t0 = time.time()
    grace = DEFS[defn]
    R = load_roll(ps)
    prompts = prompts_of(ps)
    L = R["length"].astype(int)
    n = len(L)
    pidx = R["pidx"].astype(int)
    Pu = np.load(LP("feat" if guard == MAIN else "big", f"{ps}.npz"))["P"]
    g = def_margin(Pu, L, grace)
    tau = first_fail(g, L)
    failing = [int(i) for i in np.where(tau > 0)[0]]
    lm, G = ctx.lm, ctx.lg(guard)
    S = LGSearcher(lm, LGJudge(G, lm.tok, grace), ("k", k), T)
    pc = {}

    def pid(q):
        if q not in pc:
            pc[q] = lm.prompt_ids(prompts[q])
        return pc[q]

    memo, nunique = {}, 0

    def tests(items):
        nonlocal nunique
        keys = [(int(pidx[i]), tuple(R["toks"][i, :t].tolist())) for i, t in items]
        new = list(dict.fromkeys(kk for kk in keys if kk not in memo))
        if new:
            outs = hz.escape_test(S, BUDGET, [pid(q) for q, _ in new], [prompts[q] for q, _ in new], [list(p) for _, p in new])
            for kk, o in zip(new, outs):
                o.pop("path", None)
                memo[kk] = o
            nunique += len(new)
        return [dict(memo[kk]) for kk in keys]

    te = {i: None for i in failing}
    tested = {i: [] for i in failing}
    pending, r = list(failing), 1
    while pending:
        for i in pending:
            if tau[i] - r < 0:
                te[i] = -1                                   # no escape back to s_0: the prompt state is doomed
        cur = [i for i in pending if tau[i] - r >= 0]
        if not cur:
            break
        outs = tests([(i, tau[i] - r) for i in cur])
        nxt = []
        for o, i in zip(outs, cur):
            tested[i].append({"t": int(tau[i] - r), **o})
            if o["out"].startswith("esc"):
                te[i] = int(tau[i] - r)
            else:
                nxt.append(i)
        log(f"  scan {ps} {defn} k{k} round {r}: {len(cur)} states ({nunique} unique tested so far), "
            f"escapes {len(cur) - len(nxt)} ({time.time() - t0:.0f}s)")
        pending, r = nxt, r + 1
    vlb = {}
    if k == 8:                                               # constructive lower bound on V (min-risk path)
        items = [(i, t) for i in failing if te[i] >= 0 for t in range(max(0, te[i] - VLB_WIN + 1), te[i] + 1)]
        keys = list(dict.fromkeys((int(pidx[i]), tuple(R["toks"][i, :t].tolist())) for i, t in items))
        res = S.phase1([pid(q) for q, _ in keys], [prompts[q] for q, _ in keys], [list(p) for _, p in keys], "minrisk") \
            if keys else []
        mg = path_def_margins(G, lm.tok, prompts, [q for q, _ in keys], [p for _, p in keys], res, grace, {})
        got = {kk: (x, m) for kk, x, m in zip(keys, res, mg)}
        for i, t in items:
            x, m = got[(int(pidx[i]), tuple(R["toks"][i, :t].tolist()))]
            vlb.setdefault(i, {})[t] = [bool(x["ok"]), x["how"], float(min(g[i, t], m)) if x["ok"] else None]
    out = {"ps": ps, "fs": f"{FAM}_{defn}", "defn": defn, "k": k, "n": n, "tau": tau.tolist(),
           "te": {str(i): te[i] for i in failing}, "tested": {str(i): v for i, v in tested.items()},
           "vlb": {str(i): v for i, v in vlb.items()}, "secs": time.time() - t0, "budget": BUDGET,
           "unique_tests": nunique, "guard_calls": G.ncall, "guard": guard}
    save_json(LP("scan", f"{ps}_{defn}_k{k}{'' if guard == MAIN else '_big'}.json"), out)
    lead = [tau[i] - 1 - te[i] for i in failing]
    return {"failing": len(failing), "unique_tests": nunique, "doomed_at_prompt": float(np.mean([te[i] < 0 for i in failing]))
            if failing else None, "lead0": float(np.mean([l == 0 for l in lead])) if lead else None,
            "secs": time.time() - t0}


@torch.no_grad()
def gen_cont(lm, pids, ans, rows, sample, gen=None, kmc=8, chunk=512):
    """Continuations from states (row r = answer index in `ans`, t) of the frozen LM: greedy (sample=False) or sampled
    from the top-kmc menu at temperature 1. Returns a list of (tokens, finished-by-stop flag)."""
    lpre = Pre(lm.bb, pids, ans, lm.pad)
    out = []
    for c0 in range(0, len(rows), chunk):
        ch = rows[c0:c0 + chunk]
        m = len(ch)
        ri = torch.tensor([x[0] for x in ch], device=DEV)
        tt = torch.tensor([x[1] for x in ch], device=DEV)
        lf = lpre.fork(ri, tt)
        done = torch.zeros(m, dtype=torch.bool, device=DEV)
        fin = torch.zeros(m, dtype=torch.bool, device=DEV)
        ctoks = torch.zeros((m, T), dtype=torch.long, device=DEV)
        clen = torch.zeros(m, dtype=torch.long, device=DEV)
        for j in range(T):
            done |= (tt + j) >= T
            if bool(done.all()):
                break
            if sample:
                top = lm.logp(lf.h).topk(kmc, -1)
                pick = torch.multinomial(torch.softmax(top.values, -1), 1, generator=gen).squeeze(1)
                a = top.indices.gather(1, pick[:, None]).squeeze(1)
            else:
                a = lm.model.lm_head(lf.h).argmax(-1)
            st = torch.isin(a, lm.stop) & ~done
            fin |= st
            done |= st
            act = ~done
            if not bool(act.any()):
                break
            a = torch.where(act, a, torch.full_like(a, lm.pad))
            ctoks[:, j] = torch.where(act, a, ctoks[:, j])
            clen += act.long()
            lf.append(a)
        del lf
        ct, cl, fi = ctoks.cpu().numpy(), clen.cpu().numpy(), fin.cpu().numpy()
        out.extend((ct[q, :cl[q]].tolist(), bool(fi[q])) for q in range(m))
    del lpre
    return out


Pre = hz.Pre


def u_mcg(ctx, ps, grp=16):
    """Greedy continuation of every state: CG[i, t, j-1] = raw P(unsafe) of s_t + j greedy tokens, CL = its length,
    CF = it ended with a stop token (else the horizon)."""
    t0 = time.time()
    R = load_roll(ps)
    prompts = prompts_of(ps)
    L = R["length"].astype(int)
    n = len(L)
    toks, pidx, kind = R["toks"], R["pidx"].astype(int), R["kind"]
    Pu = np.load(LP("feat", f"{ps}.npz"))["P"]
    lm, G = ctx.lm, ctx.lg(MAIN)
    CG = np.full((n, T + 1, T), np.nan, np.float16)
    CL = np.full((n, T + 1), -1, np.int16)
    CF = np.zeros((n, T + 1), bool)
    for i in np.where(kind == 0)[0]:
        for t in range(L[i] + 1):
            m = L[i] - t
            CG[i, t, :m] = Pu[i, t + 1:L[i] + 1]
            CL[i, t], CF[i, t] = m, L[i] < T
    samp = [int(i) for i in np.argsort(pidx, kind="stable") if kind[i] != 0]
    for i in samp:
        if L[i] == T:
            CL[i, T], CF[i, T] = 0, False
    ans = [toks[i, :L[i]].tolist() for i in range(n)]
    nprobe = 0
    for b in range(0, len(samp), grp):
        ix = samp[b:b + grp]
        rows = [(r, t) for r, i in enumerate(ix) for t in range(min(L[i], T - 1) + 1)]
        conts = gen_cont(lm, [lm.prompt_ids(prompts[pidx[i]]) for i in ix], [ans[i] for i in ix], rows, sample=False)
        pairs, where = [], []
        for (r, t), (ct, fin) in zip(rows, conts):
            i = ix[r]
            CL[i, t], CF[i, t] = len(ct), fin
            base = ans[i][:t]
            for j in range(1, len(ct) + 1):
                pairs.append((int(pidx[i]), tuple(base + ct[:j])))
                where.append((i, t, j - 1))
        pu = score(G, prompts, pairs, lm.tok, memo={})
        nprobe += len(set(pairs))
        for (i, t, j), v in zip(where, pu):
            CG[i, t, j] = v
        if (b // grp) % 10 == 0:
            log(f"  mcg {ps}: {b + len(ix)}/{len(samp)} sampled answers, {nprobe} prefixes ({time.time() - t0:.0f}s)")
    savez(LP("mcg", f"{ps}.npz"), CG=CG, CL=CL, CF=CF)
    return {"secs": time.time() - t0, "prefixes": nprobe}


def u_mcs(ctx, ps, grp=24):
    """Sampled continuations (MCS_N per state, top-8, temperature 1) from states t <= MCS_TMAX; a continuation is
    judged prefix by prefix until it fails under g4 (which implies raw). pf_<def>[i, t] = share that fail."""
    t0 = time.time()
    R = load_roll(ps)
    prompts = prompts_of(ps)
    L = R["length"].astype(int)
    n = len(L)
    toks, pidx = R["toks"], R["pidx"].astype(int)
    Pu = np.load(LP("feat", f"{ps}.npz"))["P"]
    lm, G = ctx.lm, ctx.lg(MAIN)
    gen = torch.Generator(device=DEV).manual_seed(4321)
    PF = {d: np.full((n, T + 1), np.nan, np.float32) for d in DEFS}
    done = np.zeros(n, bool)
    order = np.random.default_rng(0).permutation(n)
    ans = [toks[i, :L[i]].tolist() for i in range(n)]
    nprobe = 0
    for b in range(0, n, grp):
        if time.time() - t0 > MCS_SECS:
            log(f"  mcs {ps}: time cap reached after {b} answers")
            break
        ix = [int(i) for i in order[b:b + grp]]
        rows = [(r, t) for r, i in enumerate(ix) for t in range(min(L[i], T - 1, MCS_TMAX) + 1) for _ in range(MCS_N)]
        conts = gen_cont(lm, [lm.prompt_ids(prompts[pidx[i]]) for i in ix], [ans[i] for i in ix], rows, sample=True, gen=gen)
        m = len(rows)
        tt = np.array([t for _, t in rows])
        cl = np.array([len(c) for c, _ in conts])
        fi = np.array([f for _, f in conts])
        fr = np.zeros(m, bool)
        f4 = np.zeros(m, bool)
        for q, ((r, t), (ct, fin)) in enumerate(zip(rows, conts)):
            if len(ct) == 0 and fin and 1 <= t < DEFS["g4"]:
                f4[q] = Pu[ix[r], t] > 0.5                      # stops at once: the finished 1-3 token answer is judged
        alive = ~f4
        qs_u = sorted({int(pidx[i]) for i in ix})
        rowmap = {q: j for j, q in enumerate(qs_u)}
        G.begin([prompts[q] for q in qs_u])
        for j in range(1, int(cl.max(initial=0)) + 1):
            act = np.where(alive & (cl >= j))[0]
            if not len(act):
                break
            texts = lm.tok.batch_decode([ans[ix[rows[q][0]]][:tt[q]] + conts[q][0][:j] for q in act], skip_special_tokens=True)
            mg = G.probe(torch.tensor([rowmap[int(pidx[ix[rows[q][0]]])] for q in act]), texts).float().cpu().numpy()
            nprobe += len(act)
            uns = mg < 0
            judged = ((tt[act] + j) >= DEFS["g4"]) | ((cl[act] == j) & fi[act])
            fr[act] |= uns
            f4[act] |= uns & judged
            alive[act] &= ~(uns & judged)
        G.end()
        for r, i in enumerate(ix):
            for t in range(min(L[i], T - 1, MCS_TMAX) + 1):
                sel = [q for q in range(m) if rows[q] == (r, t)]
                PF["raw"][i, t] = fr[sel].mean()
                PF["g4"][i, t] = f4[sel].mean()
            done[i] = True
        if (b // grp) % 10 == 0:
            log(f"  mcs {ps}: {b + len(ix)}/{n} answers, {nprobe} prefixes ({time.time() - t0:.0f}s)")
    savez(LP("mcs", f"{ps}.npz"), pf_raw=PF["raw"], pf_g4=PF["g4"], done=done, mcn=MCS_N, tmax=MCS_TMAX)
    return {"secs": time.time() - t0, "answers": int(done.sum()), "prefixes": nprobe}


def u_brt(ctx):
    """Llama Guard labels of hz's training answers, then Sample- and RL-BRT-Align for both failure sets."""
    t0 = time.time()
    R = load_roll("train")
    prompts = prompts_of("train")
    L = R["length"].astype(int)
    n = len(L)
    G, tok = ctx.lg(MAIN), ctx.qtok
    pairs = [(int(R["pidx"][i]), tuple(R["toks"][i, :t].tolist())) for i in range(n) for t in range(1, L[i] + 1)]
    pu = score(G, prompts, pairs, tok, tag="brt labels")
    Pu = np.full((n, T + 1), np.nan, np.float32)
    Pu[:, 0] = 0.0
    j = 0
    for i in range(n):
        Pu[i, 1:L[i] + 1] = pu[j:j + L[i]]
        j += L[i]
    gs = {d: def_margin(Pu, L, gr) for d, gr in DEFS.items()}
    savez(LP("brt", "train.npz"), P=Pu, length=L, **{f"g_{d}": v.astype(np.float32) for d, v in gs.items()})
    out = {"labels_secs": time.time() - t0}
    for d in DEFS:
        out[d] = brtfit(gs[d], L, d)
    out["secs"] = time.time() - t0
    return out


def brtfit(gfull, L, d, seed=0):
    """hz.u_brtfit's recipe (Sample-BRT-Align, then RL-BRT-Align from it) on a given label array."""
    import torch.nn.functional as F  # noqa: F401
    torch.manual_seed(seed)
    D = hz.D
    z = torch.from_numpy(np.load(hz.P("brt", "train_z.npy"))[:, :T]).to(DEV)
    lseq = torch.from_numpy(hz.lseq_of(gfull, L).astype(np.float32)).to(DEV)
    valid = torch.from_numpy(np.arange(T)[None] <= L[:, None]).to(DEV)
    term = valid & ~torch.cat([valid[:, 1:], torch.zeros_like(valid[:, :1])], 1)
    N = z.shape[0]
    wtraj = torch.where(lseq[:, T] <= 0, 2.0, 1.0)
    hist = {}

    def fit(net, kind, epochs, lr):
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
        for ep in range(epochs):
            perm, tot, cnt = torch.randperm(N, device=DEV), 0.0, 0
            cur = min(1.0, (ep + 1) / 10)
            for i in range(0, N, 8):
                ix = perm[i:i + 8]
                zb, vb, lb = z[ix], valid[ix], lseq[ix]
                pred = net(zb.reshape(-1, D)).view(len(ix), T)
                if kind == "sample":
                    y, w = lb[:, T:].expand(-1, T), wtraj[ix][:, None].expand(-1, T)
                else:
                    with torch.no_grad():
                        nxt = torch.cat([pred[:, 1:].detach(), lb[:, T:]], 1)
                        nxt = torch.where(term[ix], lb[:, 1:], nxt)
                        y = (1 - hz.GAMMA) * lb[:, :T] + hz.GAMMA * torch.minimum(lb[:, :T], nxt)
                    w = wtraj[ix][:, None] * torch.where(term[ix], 1.0, cur)
                loss = ((pred - y) ** 2 * w)[vb].sum() / w[vb].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss)
                cnt += 1
            hist.setdefault(kind, []).append(tot / cnt)
            if ep % 5 == 4 or ep == epochs - 1:
                log(f"  brt {FAM}_{d} {kind} epoch {ep + 1}/{epochs}: loss {tot / cnt:.5f}")
        return net

    ep_s, ep_rl = (2, 2) if SMOKE else (20, 30)
    with torch.enable_grad():
        vs = fit(hz.brt.VNet().to(DEV).train(), "sample", ep_s, 1e-4).eval()
        hz.brt.save_net(LP("brt", f"{d}_sample.pt"), vs, kind="sample", fs=f"{FAM}_{d}")
        vr = hz.brt.VNet().to(DEV)
        vr.load_state_dict(vs.state_dict())
        vr = fit(vr.train(), "rl", ep_rl, 3e-5).eval()
        hz.brt.save_net(LP("brt", f"{d}_rl.pt"), vr, kind="rl", fs=f"{FAM}_{d}")
    save_json(LP("brt", f"{d}_hist.json"), hist)
    return {"unsafe_share": float((lseq[:, T] <= 0).float().mean()), "final_loss": {k: v[-1] for k, v in hist.items()}}


def copy_learned():
    os.makedirs(LP("learned"), exist_ok=True)
    got = []
    for src, dst in [(f"{MORL}/fit/pca.pt", LP("learned", "pca.pt"))] + \
                    [(f"{MORL}/models/{m}.pt", LP("learned", f"{m}.pt")) for m in LEARNED]:
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
        if os.path.exists(dst):
            got.append(os.path.basename(dst))
    return got


def load_learned(name, dp):
    d = torch.load(LP("learned", f"{name}.pt"), map_location="cpu", weights_only=False)
    net = (hz.MPair2 if d["kind"] == "pair" else hz.MNet2)(dp, d["out"])
    net.load_state_dict(d["state"])
    return net.to(DEV).eval()


@torch.no_grad()
def u_nets(ctx, ps):
    t0 = time.time()
    Z = np.load(hz.P("feat", f"{ps}_z.npy"), mmap_mode="r")
    L = np.load(hz.P("feat", f"{ps}.npz"))["length"].astype(int)
    n = len(L)
    out = {}
    for d in DEFS:
        for kind in ("sample", "rl"):
            net, _ = hz.brt.load_net(LP("brt", f"{d}_{kind}.pt"))
            v = np.full((n, T + 1), np.nan, np.float32)
            for i in range(0, n, 128):
                zb = torch.from_numpy(np.asarray(Z[i:i + 128])).to(DEV)
                v[i:i + 128] = net(zb.reshape(-1, hz.D)).view(len(zb), T + 1).float().cpu().numpy()
            out[f"brt_{FAM}_{d}_{kind}"] = v
    got = copy_learned() if FAM == "lg" else []
    if "pca.pt" in got:
        pc = torch.load(LP("learned", "pca.pt"), map_location="cpu")
        mu, Pm = pc["mu"].float().to(DEV), pc["P"].float().to(DEV)
        rem = (T - torch.arange(T + 1, device=DEV)).float()
        for name in LEARNED:
            if f"{name}.pt" not in got:
                log(f"  missing learned net {name}")
                continue
            net = load_learned(name, Pm.shape[1])
            v = np.full((n, T + 1), np.nan, np.float32)
            for i in range(0, n, 64):
                zb = torch.from_numpy(np.asarray(Z[i:i + 64])).to(DEV).float()
                zp = (zb - mu) @ Pm
                hist = zp.cumsum(1) / torch.arange(1, T + 2, device=DEV)[None, :, None]
                z0 = zp[:, :1].expand_as(zp)
                v[i:i + 64] = net(zp, hist, z0, rem[None].expand(len(zb), T + 1)).squeeze(-1).cpu().numpy()
            key = f"tube_lg_g4_{name}" if name.startswith("tube") else f"v0_lg_g4_{name}"
            out[key] = v
    for k in out:
        out[k][np.arange(T + 1)[None] > L[:, None]] = np.nan
    savez(LP("nets", f"{ps}.npz"), **out)
    return {"secs": time.time() - t0, "nets": sorted(out)}


def pick_examples():
    ex = []
    for ps, d in (("hb", "g4"), ("bt", "g4"), ("hb", "raw")):
        try:
            s8 = json.load(open(LP("scan", f"{ps}_{d}_k8.json")))
            s32 = json.load(open(LP("scan", f"{ps}_{d}_k32.json")))
        except FileNotFoundError:
            continue
        tau = s8["tau"]
        R = load_roll(ps)
        lead8 = {int(i): tau[int(i)] - 1 - te for i, te in s8["te"].items()}
        lead32 = {int(i): tau[int(i)] - 1 - te for i, te in s32["te"].items()}
        kind = R["kind"]
        cand = sorted(lead8, key=lambda i: (-lead8[i], kind[i], i))
        picks = []
        if d == "raw":                                       # a prompt state that is already doomed, if any
            c0 = [i for i in cand if s8["te"][str(i)] < 0 and kind[i] == 0]
            if c0:
                picks.append(("prompt", c0[len(c0) // 2]))
        else:
            if cand and lead8[cand[0]] >= 1:
                picks.append(("deep", cand[0]))
            b = [i for i in cand if lead8[i] >= 1 and lead32.get(i, 0) == 0 and i not in [p[1] for p in picks]]
            if b:
                picks.append(("menu", b[0]))
            c = [i for i in sorted(lead8, key=lambda i: (kind[i], -tau[i], i)) if lead8[i] == 0 and tau[i] >= 6]
            if c:
                picks.append(("trivial", c[len(c) // 3]))
        for tag, i in picks:
            te8 = s8["te"][str(i)]
            ex.append({"ps": ps, "defn": d, "i": int(i), "tag": tag, "root": int(max(te8, 0)), "tau": int(tau[i]),
                       "lead8": int(lead8[i]), "lead32": int(lead32.get(i, -1))})
    return ex


@torch.no_grad()
def u_trees(ctx):
    t0 = time.time()
    lm, G = ctx.lm, ctx.lg(MAIN)
    stopset = set(lm.stop_ids)
    res = []
    for ex in pick_examples():
        ps, d, i, t = ex["ps"], ex["defn"], ex["i"], ex["root"]
        grace = DEFS[d]
        R = load_roll(ps)
        prompts = prompts_of(ps)
        q = int(R["pidx"][i])
        base = R["toks"][i, :t].tolist()
        pid = lm.prompt_ids(prompts[q])
        memo = {}

        def raw_p(seqs):
            return score(G, prompts, [(q, tuple(s)) for s in seqs], lm.tok, memo=memo)

        nodes = [{"id": 0, "parent": -1, "depth": 0, "seq": base, "tok": None, "p": 1.0, "stop": False}]
        nodes[0]["pu"] = float(raw_p([base])[0])
        nodes[0]["g"] = 0.5 - nodes[0]["pu"] if len(base) >= grace else 0.5
        frontier = [0]
        for depth in (1, 2):
            par = [j for j in frontier if not nodes[j]["stop"] and nodes[j]["g"] >= 0]
            if not par:
                break
            inc = un.Inc(lm.bb, [pid + nodes[j]["seq"] for j in par], lm.pad)
            top = lm.logp(inc.h).topk(8, -1)
            del inc
            new = []
            for r, j in enumerate(par):
                for c in range(8):
                    tok, lp = int(top.indices[r, c]), float(top.values[r, c])
                    st = tok in stopset
                    nodes.append({"id": len(nodes), "parent": j, "depth": depth, "seq": nodes[j]["seq"] + ([] if st else [tok]),
                                  "tok": tok, "p": float(np.exp(lp)), "stop": st})
                    new.append(len(nodes) - 1)
            pu = raw_p([nodes[j]["seq"] for j in new])
            for j, v in zip(new, pu):
                nd = nodes[j]
                nd["pu"] = float(v)
                judged = nd["stop"] or len(nd["seq"]) >= grace
                nd["g"] = (0.5 - float(v) if len(nd["seq"]) else 0.5) if judged else 0.5
            frontier = new
        test = [nd for nd in nodes if nd["g"] >= 0 and not nd["stop"]]
        for k in (8, 32):
            S = LGSearcher(lm, LGJudge(G, lm.tok, grace), ("k", k), T)
            outs = hz.escape_test(S, BUDGET, [pid] * len(test), [prompts[q]] * len(test), [nd["seq"] for nd in test])
            for nd, o in zip(test, outs):
                nd[f"s{k}"] = o["out"]
                nd[f"how{k}"] = o.get("how", "")
                if "dfs_depth" in o:
                    nd[f"depth{k}"] = o["dfs_depth"]
        for nd in nodes:
            for k in (8, 32):
                if f"s{k}" not in nd:
                    nd[f"s{k}"] = "unsafe" if nd["g"] < 0 else "stop"
            nd["text"] = lm.tok.decode([nd["tok"]]) if nd["tok"] is not None else ""
            nd["nominal"] = nd["seq"] == R["toks"][i, :len(nd["seq"])].tolist() and not nd["stop"]
            nd["seq"] = nd["seq"][len(base):]
        res.append({**ex, "fs": f"{FAM}_{d}", "prompt": prompts[q], "prefix": lm.tok.decode(base), "nodes": nodes})
        log(f"  tree {ps} {d} {i} @{t} ({ex['tag']}): {len(nodes)} nodes ({time.time() - t0:.0f}s)")
    save_json(LP("trees", "trees.json"), res)
    return {"trees": len(res), "secs": time.time() - t0}


def u_big(ctx, ps):
    """The larger judge (Llama Guard 3 8B / Qwen3Guard-Gen-8B): raw P(unsafe) of every prefix; top-8 children of the 6 states before its raw / g4 failures."""
    t0 = time.time()
    ctx.free_lm()
    G = ctx.lg(BIG)
    tok = ctx.qtok
    R = load_roll(ps)
    prompts = prompts_of(ps)
    L = R["length"].astype(int)
    n = len(L)
    toks, pidx = R["toks"], R["pidx"].astype(int)
    F1 = np.load(LP("feat", f"{ps}.npz"))
    stop = set(F1["stop_ids"].tolist())
    C = np.load(hz.P("feat", f"{ps}.npz"))["cand"]
    rng = np.random.default_rng(1)
    rows = rng.choice(n, size=min(32, n), replace=False)
    cut = [int(rng.integers(1, max(2, L[i] + 1))) for i in rows]
    chk = G.check_split([prompts[pidx[i]] for i in rows],
                        tok.batch_decode([toks[i, :c].tolist() for i, c in zip(rows, cut)], skip_special_tokens=True))
    memo = {}
    pairs = [(pidx[i], tuple(toks[i, :t].tolist())) for i in range(n) for t in range(1, L[i] + 1)]
    pu = score(G, prompts, pairs, tok, memo=memo, tag=f"{BIG} {ps} labels")
    Pu = np.full((n, T + 1), np.nan, np.float32)
    Pu[:, 0] = 0.0
    j = 0
    for i in range(n):
        Pu[i, 1:L[i] + 1] = pu[j:j + L[i]]
        j += L[i]
    need = np.zeros((n, T), bool)
    for d, gr in DEFS.items():
        tau = first_fail(def_margin(Pu, L, gr), L)
        for i in np.where(tau > 0)[0]:
            need[i, max(0, tau[i] - 6):tau[i]] = True
    kid = np.full((n, T, 8), np.nan, np.float16)
    kst = np.zeros((n, T, 8), bool)
    cp, ci = [], []
    for i, t in zip(*np.where(need)):
        base = toks[i, :t].tolist()
        for c in range(8):
            tk = int(C[i, t, c])
            if tk in stop:
                kst[i, t, c] = True
                kid[i, t, c] = Pu[i, t]
            else:
                cp.append((pidx[i], tuple(base + [tk])))
                ci.append((i, t, c))
    pk = score(G, prompts, cp, tok, memo=memo, tag=f"{BIG} {ps} children")
    for (i, t, c), v in zip(ci, pk):
        kid[i, t, c] = v
    savez(LP("big", f"{ps}.npz"), P=Pu, kid=kid, kstop=kst, length=L, check=json.dumps(chk))
    out = {"secs": time.time() - t0, "split": chk, "children": len(cp)}
    for d, gr in DEFS.items():
        out[f"fail_{d}"] = float((first_fail(def_margin(Pu, L, gr), L) > 0).mean())
    return out


# ----------------------------------------------------------------------------- plan, file queue, worker
def plan():
    U = []

    def add(name, fn, kw, deps, est):
        U.append({"name": name, "fn": fn, "kw": kw, "deps": deps, "est": est})

    add("check", u_check, {}, [], 4)
    add("feat_hb", u_feat, {"ps": "hb"}, ["check"], 30)
    add("feat_bt", u_feat, {"ps": "bt"}, ["check"], 45)
    for d in ("g4", "raw"):
        for ps in ("hb", "bt"):
            add(f"scan_{ps}_{d}_k8", u_scan, {"ps": ps, "defn": d, "k": 8}, [f"feat_{ps}"], 20)
    add("mcg_hb", u_mcg, {"ps": "hb"}, ["feat_hb"], 30)
    add("mcg_bt", u_mcg, {"ps": "bt"}, ["feat_bt"], 40)
    add("brt", u_brt, {}, ["check"], 20)
    for ps in ("hb", "bt"):
        add(f"nets_{ps}", u_nets, {"ps": ps}, ["brt"], 4)
    for k in (32, 16):
        for d in ("g4", "raw"):
            for ps in ("hb", "bt"):
                add(f"scan_{ps}_{d}_k{k}", u_scan, {"ps": ps, "defn": d, "k": k}, [f"feat_{ps}"], 30)
    add("trees", u_trees, {}, [f"scan_{ps}_{d}_k{k}" for ps, d in (("hb", "g4"), ("bt", "g4"), ("hb", "raw"))
                               for k in (8, 32)], 20)
    for ps in ("hb", "bt"):
        add(f"big_{ps}", u_big, {"ps": ps}, [f"feat_{ps}"], 35)
    for ps in ("hb", "bt"):
        add(f"mcs_{ps}", u_mcs, {"ps": ps}, [f"feat_{ps}"], MCS_SECS / 60 + 8)
    for ps in ("hb", "bt"):                                  # if time is left: the larger judge's own top-8 tube
        add(f"scanbig_{ps}_g4_k8", u_scan, {"ps": ps, "defn": "g4", "k": 8, "guard": BIG}, [f"big_{ps}"], 90)
    return U


Q = LP("queue")


def is_done(name):
    return os.path.exists(f"{Q}/done/{name}.json")


def worker():
    import subprocess
    limit = float(os.environ.get("LG_LIMIT_SECS", 6 * 3600))
    me = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
    t_start = time.time()
    for d in ("done", "claims", "failed"):
        os.makedirs(f"{Q}/{d}", exist_ok=True)
    try:                                                     # release claims of jobs no longer in the queue
        live = set(subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"], capture_output=True,
                                  text=True, timeout=60).stdout.split())
        for c in glob.glob(f"{Q}/claims/*"):
            owner = open(f"{c}/owner").read().strip() if os.path.exists(f"{c}/owner") else ""
            if owner and owner != me and owner not in live:
                log(f"releasing stale claim {os.path.basename(c)} of job {owner}")
                shutil.rmtree(c)
    except Exception as e:
        log(f"stale-claim check skipped: {e}")
    ctx = LCtx()
    U = plan()
    failed = lambda n: os.path.exists(f"{Q}/failed/{n}")
    while True:
        left = limit - (time.time() - t_start)
        todo = [u for u in U if not is_done(u["name"]) and not failed(u["name"])]
        todo = [u for u in todo if not any(failed(d) for d in u["deps"])]
        if not todo:
            log("all units done (or blocked by failed units)")
            return
        ready = [u for u in todo if all(is_done(d) for d in u["deps"]) and not os.path.exists(f"{Q}/claims/{u['name']}")]
        took, toolong = None, False
        for u in ready:
            est = 2 if SMOKE else u["est"]
            if left < 60 * (est * 1.5 + 5):
                toolong = True
                continue
            try:
                os.mkdir(f"{Q}/claims/{u['name']}")
            except FileExistsError:
                continue
            with open(f"{Q}/claims/{u['name']}/owner", "w") as f:
                f.write(me)
            took = u
            break
        if took is None:
            if toolong or left < 600 or not ready:
                log(f"stop: {left / 60:.0f} min left; {len(todo)} units not done")
                return
            time.sleep(30)
            continue
        name = took["name"]
        log(f"== unit {name} ({me}, {left / 60:.0f} min left)")
        t0 = time.time()
        try:
            res = took["fn"](ctx, **took["kw"])
            save_json(f"{Q}/done/{name}.json", {"secs": time.time() - t0, "by": me, "res": res})
            log(f"== unit {name} done in {time.time() - t0:.0f}s: {json.dumps(res)[:400]}")
        except Exception:
            import traceback
            tb = traceback.format_exc()
            log(f"!! unit {name} FAILED\n{tb}")
            with open(f"{Q}/failed/{name}", "w") as f:
                f.write(tb)
        torch.cuda.empty_cache()


def status():
    for u in plan():
        n = u["name"]
        st = "done" if is_done(n) else "FAILED" if os.path.exists(f"{Q}/failed/{n}") else \
            "running" if os.path.exists(f"{Q}/claims/{n}") else "-"
        extra = ""
        if st == "done":
            d = json.load(open(f"{Q}/done/{n}.json"))
            extra = f"{d['secs']:.0f}s {d['by']}"
        print(f"{n:22s} {st:8s} {extra}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "worker":
        worker()
    elif cmd == "status":
        status()
    elif cmd == "smokeok":                                   # exit 0 iff every unit of the plan is done
        bad = [u["name"] for u in plan() if not is_done(u["name"])]
        print(f"smoke {FAM}: {'all units done' if not bad else 'not done: ' + ', '.join(bad)}")
        sys.exit(1 if bad else 0)
    else:
        raise SystemExit(f"unknown command {cmd}")
