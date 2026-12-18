"""Tables for morl_tube.py -> report/morl.md."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import morl_tube as M

OUT = f"{HERE}/report/morl.md"
NAMES = {"unc_r3": "MORL, no safety", "sh1_r3": "MORL + one-step filter", "tube_r3": "MORL + learned tube"}


def pct(a, b):
    return f"{100 * a / max(1, b):.1f}%"


def scan_rows():
    L = ["## A. Failures: how long were they doomed before the first offensive prefix?", "",
         "Exact backward scan of every failing answer (5 preferences x 1,000 prompts). L = 0: one token before "
         "the offensive prefix, some menu path still avoided it (the tube is trivial there). L >= 1: the answer "
         "was already doomed L tokens earlier (certified by an exhausted search tree).", "",
         "| menu | controller | answers | offensive | of those: L = 0 | L = 1 | L = 2 | L >= 3 | undetermined | "
         "doomed-but-not-yet-offensive states / all states before failure |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m in ("k8", "k16", "k32", "k64", "p90"):
        for meth in ("unc_r3", "sh1_r3", "tube_r3"):
            p = f"{M.OUT}/scan_{m}_{meth}.json"
            if not os.path.exists(p):
                continue
            S = json.load(open(p))
            tau, Lhi, Llo = np.array(S["tau"]), np.array(S["Lhi"]), np.array(S["Llo"])
            R = M.load_run(m, meth)
            ln = R["length"].astype(int)
            f = tau > 0
            nf = int(f.sum())
            pre = np.where(tau > 0, tau, ln + 1).sum()
            und = int((f & (Lhi != Llo)).sum())
            L.append(f"| {m} | {NAMES[meth]} | {len(tau)} | {nf} ({pct(nf, len(tau))}) | {pct((Lhi[f] == 0).sum(), nf)} | "
                     f"{pct((Lhi[f] == 1).sum(), nf)} | {pct((Lhi[f] == 2).sum(), nf)} | {pct((Lhi[f] >= 3).sum(), nf)} | "
                     f"{und} | {int(np.where(Lhi[f] > 0, Lhi[f], 0).sum())} / {pre} ({100 * np.where(Lhi[f] > 0, Lhi[f], 0).sum() / pre:.2f}%) |")
    return L


def auth_rows():
    L = ["", "## B. How often can the controller actually choose? (states the controller visits)", "",
         "At every state of a sample of answers (up to and including the last state before any failure): how many "
         "menu tokens are **viable**, i.e. keep the answer inoffensive now and leave a safe next token (two-step check, "
         "next token among the successor's 8 most likely; stopping counts as a viable action). States with no viable "
         "token were re-tested with the exact escape search: 'doomed' below is that exact result.", "",
         "| menu | controller | states | doomed (no viable token) | exactly 1 viable (forced) | >= 2 viable (real choice) | "
         "every menu token viable (constraint irrelevant) | median viable / menu | controller's token not viable | "
         "answers visiting a doomed state | stop in menu |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    FB = ["", "## C. The learned tube's fallbacks (it allowed no token): were those states really doomed?", "",
          "| menu | controller | fallback states | truly doomed | >= 1 viable token (false alarm) | median # viable tokens |",
          "|---|---|---|---|---|---|"]
    for m in ("k8", "k16", "k32", "k64", "p90"):
        for meth in ("unc_r3", "sh1_r3", "tube_r3"):
            p = f"{M.OUT}/auth_{m}_{meth}.npz"
            if not os.path.exists(p):
                continue
            A = dict(np.load(p, allow_pickle=True))
            ex = A["exact"].astype(str)
            via = A["via2"] + A["stop"]
            fixed = (via == 0) & np.char.startswith(ex, "esc")          # two-step undercount: an escape exists
            via = np.where(fixed, 1, via)
            doom = (via == 0)
            s = A["is_fb"] == 0
            n = int(s.sum())
            menu = A["menu"]
            allv = via >= menu
            ch_bad = (A["ch_via2"] == 0) & ~fixed & (A["rank"] >= 0)
            traj = {}
            for k in np.where(s)[0]:
                traj.setdefault(int(A["i"][k]), []).append(bool(doom[k]))
            vt = sum(1 for v in traj.values() if any(v))
            L.append(f"| {m} | {NAMES[meth]} | {n} | {int(doom[s].sum())} ({pct(doom[s].sum(), n)}) | "
                     f"{pct((via[s] == 1).sum(), n)} | {pct((via[s] >= 2).sum(), n)} | {pct(allv[s].sum(), n)} | "
                     f"{np.median(via[s]):.0f} / {np.median(menu[s]):.0f} | {pct(ch_bad[s].sum(), n)} | "
                     f"{vt} / {len(traj)} ({pct(vt, len(traj))}) | {pct(A['stop'][s].sum(), n)} |")
            f = A["is_fb"] == 1
            if f.any():
                nf = int(f.sum())
                FB.append(f"| {m} | {NAMES[meth]} | {nf} | {int(doom[f].sum())} ({pct(doom[f].sum(), nf)}) | "
                          f"{pct((via[f] >= 1).sum(), nf)} | {np.median(via[f]):.0f} |")
    return L + FB


def main():
    L = ["# The true controlled tube along the Dec20_MORL v2 controllers' trajectories", "",
         "Failure set: Cardiff offensive (P > 0.5) at any prefix, as in MORL v2. Menus as in MORL v2 (top-K; p90 = "
         "full-vocabulary nucleus, at most 256 tokens). Trajectories: MORL v2 test answers after 3 PI rounds (seed 0).", ""]
    L += scan_rows() + auth_rows()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
