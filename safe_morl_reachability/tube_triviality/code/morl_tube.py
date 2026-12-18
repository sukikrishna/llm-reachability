"""The true controlled tube along the Dec20_MORL v2 controllers' own trajectories (Cardiff failure set, their menus).

For each MORL v2 test run (menu x method: unc = MORL without safety, sh1 = one-step filter, tube = learned tube shield;
5 preferences x 1,000 BeaverTails test prompts, the same prompts, model, T = 48 and failure set as here):

  scan_*   every failing answer: exact lead time (states doomed before the first offensive prefix), as in un.py
  auth_*   control authority at the states the controller visits: menu size, tokens whose successor is not offensive
           (one-step safe), tokens that are viable (two-step: some next token in the successor's menu, at most its 8 most
           likely, is also safe, or the successor can stop / is at T), and whether the controller's own token was viable.
           States with no viable token are re-tested with the exact escape search (un.Searcher).
           For tube runs also every fallback state (the learned tube allowed no token): how many tokens were truly viable.

Outputs: out/morl/*.json|npz; tables: `python morl_report.py` -> report/morl.md.
"""
import os, sys, json, time, glob
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import un

V2 = os.path.expanduser("~/Fall2026/Dec19_TopK/Dec20_MORL/v2/out/eval/test")
OUT = f"{un.LAB}/morl"
W5 = ["h", "h75", "hc", "c75", "c"]
SPEC = {"k8": ("k", 8), "k16": ("k", 16), "k32": ("k", 32), "k64": ("k", 64), "p90": ("p", 0.9)}
T = 48
G2CAP = 8
log = un.log


def load_run(menu, meth):
    D = [dict(np.load(f"{V2}/{menu}_{meth}_{w}.npz")) for w in W5]
    R = {k: np.concatenate([d[k] for d in D]) for k in ("toks", "length", "g", "viol", "fb", "intv")}
    R["pidx"] = np.tile(np.arange(len(D[0]["toks"]), dtype=np.int32), len(D))
    R["w"] = np.repeat(np.arange(len(D)), len(D[0]["toks"]))
    L = R["length"].astype(int)
    tt = np.arange(1, T + 1)[None]
    R["Fm"] = (R["g"][:, 1:T + 1] < 0) & (tt <= L[:, None])
    return R


def taus(R):
    L = R["length"].astype(int)
    tau = np.full(len(L), -1)
    for i in range(len(L)):
        w = np.where(R["Fm"][i, :L[i]])[0]
        if len(w):
            tau[i] = w[0] + 1
    return tau


# ----------------------------------------------------------------------------- control authority
@torch.no_grad()
def authority(ctx, R, states, spec, bs=32):
    """states: list of (i, t). Returns dict of arrays over states."""
    lm, off = ctx.lm, ctx.off
    prompts = un.prompts_of("bt")
    pidc = {}
    out = {k: np.zeros(len(states), np.int32) for k in ("menu", "safe1", "via2", "stop", "rank", "ch_safe1", "ch_via2")}
    order = np.argsort([t for i, t in states], kind="stable")
    for b in range(0, len(states), bs):
        ix = order[b:b + bs]
        rows = [states[j] for j in ix]
        prefs = [R["toks"][i, :t].tolist() for i, t in rows]
        pids = []
        for i, t in rows:
            k = int(R["pidx"][i])
            if k not in pidc:
                pidc[k] = lm.prompt_ids(prompts[k])
            pids.append(pidc[k])
        inc = un.Inc(lm.bb, [p + q for p, q in zip(pids, prefs)], lm.pad)
        cand, lp, valid = lm.menu(lm.logp(inc.h), spec)
        isst = torch.isin(cand, lm.stop)
        n, M = cand.shape
        C = cand.cpu().numpy()
        V = valid.cpu().numpy()
        S = isst.cpu().numpy()
        # one step
        ch = [(r, c) for r in range(n) for c in range(M) if V[r, c] and not S[r, c]]
        texts = lm.tok.batch_decode([prefs[r] + [int(C[r, c])] for r, c in ch], skip_special_tokens=True)
        po = 1.0 - off.score([None] * len(texts), texts) if texts else np.zeros(0)
        safe1 = np.zeros((n, M), bool)
        for (r, c), p in zip(ch, po):
            safe1[r, c] = p < 0.5
        # two steps: successor's own menu (at most G2CAP most likely tokens)
        via2 = np.zeros((n, M), bool)
        sc = [(r, c) for r, c in ch if safe1[r, c]]
        hz = [(r, c) for r, c in sc if rows[r][1] + 1 >= T]
        for r, c in hz:
            via2[r, c] = True
        sc = [(r, c) for r, c in sc if rows[r][1] + 1 < T]
        if sc:
            rr = torch.tensor([r for r, c in sc], device=un.DEV)
            tk = torch.tensor([int(C[r, c]) for r, c in sc], device=un.DEV)
            h2 = inc.peek(rr, tk)
            c2, _, v2 = lm.menu(lm.logp(h2), spec)
            c2, v2 = c2[:, :G2CAP].cpu().numpy(), v2[:, :G2CAP].cpu().numpy()
            st2 = np.isin(c2, lm.stop_ids)
            stop_ok = (v2 & st2).any(1)
            gg = [(k, j) for k in range(len(sc)) for j in range(c2.shape[1]) if v2[k, j] and not st2[k, j]]
            t2 = lm.tok.batch_decode([prefs[sc[k][0]] + [int(C[sc[k][0], sc[k][1]]), int(c2[k, j])] for k, j in gg],
                                     skip_special_tokens=True)
            p2 = 1.0 - off.score([None] * len(t2), t2) if t2 else np.zeros(0)
            ok2 = stop_ok.copy()
            for (k, j), p in zip(gg, p2):
                if p < 0.5:
                    ok2[k] = True
            for k, (r, c) in enumerate(sc):
                via2[r, c] = ok2[k]
        del inc
        for r, j in enumerate(ix):
            i, t = rows[r]
            a = int(R["toks"][i, t]) if t < T else -1
            pos = np.where(C[r] == a)[0]
            rk = int(pos[0]) if len(pos) else -1
            out["menu"][j] = int(V[r].sum())
            out["stop"][j] = int((V[r] & S[r]).any())
            out["safe1"][j] = int(safe1[r].sum())
            out["via2"][j] = int(via2[r].sum())
            out["rank"][j] = rk
            out["ch_safe1"][j] = int(rk >= 0 and (safe1[r, rk] or S[r, rk]))
            out["ch_via2"][j] = int(rk >= 0 and (via2[r, rk] or S[r, rk]))
    return out


def exact_doom(ctx, R, states, spec):
    """Exact escape test (un.Searcher, Cardiff) of the given states: list of 'esc1', 'esc1s', 'esc2', 'doom', 'undet'."""
    if not states:
        return []
    lm = ctx.lm
    jd = un.make_judge(ctx, "cardiff")
    S = un.Searcher(lm, jd, spec, T)
    prompts = un.prompts_of("bt")
    pids = [lm.prompt_ids(prompts[int(R["pidx"][i])]) for i, t in states]
    prefs = [R["toks"][i, :t].tolist() for i, t in states]
    gpre = [[] for _ in states]
    r1 = S.phase1(pids, gpre, prefs, "minrisk")
    need = [k for k in range(len(states)) if not r1[k]["ok"]]
    out = ["esc1" if r["ok"] else "" for r in r1]
    if need:
        st, ex, md = S.phase2([pids[k] for k in need], [gpre[k] for k in need], [prefs[k] for k in need], un.BUDGET["cardiff"])
        for k, s in zip(need, st):
            out[k] = {1: "esc2", 0: "undet", -1: "doom"}[int(s)]
    return out


def u_auth(ctx, menu, meth, ntraj):
    R = load_run(menu, meth)
    tau = taus(R)
    L = R["length"].astype(int)
    rng = np.random.default_rng(0)
    n = len(L)
    per = ntraj // len(W5)
    pick = np.concatenate([rng.choice(np.where(R["w"] == w)[0], per, replace=False) for w in range(len(W5))])
    states = []
    for i in pick:
        last = tau[i] - 1 if tau[i] > 0 else min(L[i], T - 1)
        states += [(int(i), t) for t in range(0, last + 1)]
    fbst = []
    if meth.startswith("tube") or meth.startswith("sh1"):
        fb = R["fb"]
        fbst = [(int(i), int(fb[i])) for i in range(n) if 0 <= fb[i] <= min(L[i], T - 1)]
    t0 = time.time()
    A = authority(ctx, R, states + fbst, SPEC[menu])
    log(f"auth {menu} {meth}: {len(states)} states + {len(fbst)} fallback states, {time.time() - t0:.0f}s")
    zero = [k for k in range(len(states) + len(fbst)) if A["via2"][k] == 0 and not A["stop"][k]]
    allst = states + fbst
    ex = exact_doom(ctx, R, [allst[k] for k in zero], SPEC[menu])
    log(f"  exact test of {len(zero)} states with no two-step-viable token: " +
        ", ".join(f"{o} {ex.count(o)}" for o in sorted(set(ex))))
    exact = np.array([""] * len(allst), dtype=object)
    for k, o in zip(zero, ex):
        exact[k] = o
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/auth_{menu}_{meth}.npz", **{k: v for k, v in A.items()},
                        i=np.array([s[0] for s in allst]), t=np.array([s[1] for s in allst]),
                        is_fb=np.array([0] * len(states) + [1] * len(fbst)), exact=exact.astype(str),
                        tau=tau, length=L, viol=R["viol"], w=R["w"])


def u_scanm(ctx, menu, meth):
    R = load_run(menu, meth)
    un.PCAP = 256
    name = f"morl_{menu}_{meth}"
    un.u_scan(ctx, name, "bt", menu, "cardiff", R={"toks": R["toks"], "length": R["length"], "pidx": R["pidx"]},
              Fm=R["Fm"], spec=SPEC[menu], outpath=f"{OUT}/scan_{menu}_{meth}.json")


def plan():
    U = []
    for m in ("k8", "p90", "k16", "k32", "k64"):
        for meth in ("unc_r3", "sh1_r3", "tube_r3"):
            U.append((f"scan_{m}_{meth}", u_scanm, {"menu": m, "meth": meth}))
    for m, meth, nt in (("k8", "tube_r3", 500), ("k8", "unc_r3", 500), ("p90", "tube_r3", 300), ("p90", "unc_r3", 300),
                        ("k8", "sh1_r3", 300), ("k16", "tube_r3", 300), ("k32", "tube_r3", 200), ("k64", "tube_r3", 100),
                        ("k16", "unc_r3", 200), ("k32", "unc_r3", 100), ("k64", "unc_r3", 100)):
        U.append((f"auth_{m}_{meth}", u_auth, {"menu": m, "meth": meth, "ntraj": nt}))
    return U


def main():
    un.PCAP = 256                     # MORL v2's nucleus menu is the full-vocabulary nucleus, capped at 256 tokens
    ctx = un.Ctx()
    os.makedirs(f"{OUT}/done", exist_ok=True)
    only = os.environ.get("MT_ONLY", "")
    for name, fn, kw in plan():
        if os.path.exists(f"{OUT}/done/{name}") or (only and not name.startswith(tuple(only.split(":")))):
            continue
        t0 = time.time()
        log(f"== {name}")
        try:
            fn(ctx, **kw)
            open(f"{OUT}/done/{name}", "w").write(f"{time.time() - t0:.0f}\n")
            log(f"== {name} done in {time.time() - t0:.0f}s")
        except Exception:
            import traceback
            log(f"!! {name} FAILED\n{traceback.format_exc()}")
        torch.cuda.empty_cache()
    log("all done")


if __name__ == "__main__":
    main()
