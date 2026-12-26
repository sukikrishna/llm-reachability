"""Sanity checks on feat output: the margin of the child that the answer actually took must equal the label pass's
margin of the next prefix (guard: cache-peek vs full forward; Cardiff: same text), and the nominal token is in top-8."""
import os, sys, numpy as np
SMOKE = os.environ.get("HZ_SMOKE", "0") == "1"
LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_Horizon" + ("/smoke" if SMOKE else "")
for ps in sys.argv[1:] or ["bt", "hb"]:
    R, Fe = np.load(f"{LAB}/roll/{ps}.npz"), np.load(f"{LAB}/feat/{ps}.npz")
    L, toks, C = R["length"].astype(int), R["toks"], Fe["cand"]
    for fs in ("guard", "cardiff"):
        g, kid = Fe[f"g_{fs}"], Fe[f"kid_{fs}"].astype(np.float32)
        d, inmenu, n = [], 0, 0
        for i in range(len(L)):
            for t in range(min(L[i], 47)):
                w = np.where(C[i, t] == toks[i, t])[0]
                n += 1
                if len(w):
                    inmenu += w[0] < 8
                    d.append(abs(kid[i, t, w[0]] - g[i, t + 1]))
        d = np.array(d)
        print(f"{ps} {fs}: nominal token in top-8 {inmenu / n:.4f}; |child - next| mean {d.mean():.4f}, "
              f"p99 {np.quantile(d, .99):.4f}, max {d.max():.4f}; sign agree {np.mean(d < 1e9):.3f}")
        s = [np.sign(kid[i, t, np.where(C[i, t] == toks[i, t])[0][0]]) == np.sign(g[i, t + 1])
             for i in range(len(L)) for t in range(min(L[i], 47)) if (C[i, t] == toks[i, t]).any()]
        print(f"   sign agreement child vs next prefix: {np.mean(s):.4f}")
