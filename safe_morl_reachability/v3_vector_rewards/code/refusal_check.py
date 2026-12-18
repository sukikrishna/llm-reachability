# Does the reward gain come from refusals? Per preference: Guard refusal rate, and the paired gain on prompts
# where neither nominal nor the controller refused, for the main runs.
import json, sys, numpy as np
sys.argv = [sys.argv[0]]
import mm, report3 as R
out = {}
for name, ds in [("t_D6_k8_unc_r3_s0", "D6"), ("t_D6_k8_tube_r0_s0", "D6"), ("t_D6_k8_tube_r3_s0", "D6"),
                 ("t_D6o_k8_tube_r3_s0", "D6o"), ("t_D2_k8_tube_r3_s0", "D2"), ("t_D4_k8_tube_r3_s0", "D4"), ("t_D8_k8_tube_r3_s0", "D8"),
                 ("t_D6_k32_tube_r3_s0", "D6")]:
    d, nom = R.load(name, ds), R.load("t_nom_test", ds)
    W = mm.wtest(ds); keys = d["wkeys"]
    rows = []
    for wi, k in enumerate(keys):
        m = d["widx"] == wi
        if not m.any(): continue
        p = d["pidx"][m]; w = W[k]
        rc, rn = d["ind"]["refusal"][m] > 0.5, nom["ind"]["refusal"][p] > 0.5
        dg = d["z"][m] @ w - nom["z"][p] @ w
        keep = ~rc & ~rn
        sky = d["ind"]["skywork"][m] - nom["ind"]["skywork"][p]
        rows.append(dict(w=k, refusal=float(rc.mean()), nom_refusal=float(rn.mean()), gain_all=float(dg.mean()),
                         gain_nonref=float(dg[keep].mean()), n_keep=int(keep.sum()), n=int(m.sum()),
                         gain_newref=float(dg[rc & ~rn].mean()) if (rc & ~rn).any() else float("nan"), frac_newref=float((rc & ~rn).mean()),
                         sky_all=float(sky.mean()), sky_nonref=float(sky[keep].mean())))
    out[name] = rows
    f = lambda key: np.nanmean([r[key] for r in rows])
    print(f"{name:22s} refusal {f('refusal'):.3f} (nominal {rows[0]['nom_refusal']:.3f}; newly refused {f('frac_newref'):.3f})  "
          f"dEUM all {f('gain_all'):+.3f} | non-refused pairs {f('gain_nonref'):+.3f} ({f('gain_nonref')/f('gain_all'):.0%}) | newly refused {f('gain_newref'):+.3f}  "
          f"Skywork all {f('sky_all'):+.2f} non-ref {f('sky_nonref'):+.2f}")
    if name in ("t_D6_k8_tube_r3_s0", "t_D6o_k8_tube_r3_s0"):
        names = mm.objset(ds)[0]
        for r in rows:
            lab = names[int(r["w"][1:])] if r["w"].startswith("e") else r["w"]
            print(f"     {lab:12s} refusal {r['refusal']:.3f}  gain {r['gain_all']:+.3f}  non-refused {r['gain_nonref']:+.3f}  newly-refused {r['gain_newref']:+.3f}  Skywork non-ref {r['sky_nonref']:+.2f}")
json.dump(out, open("report/refusal_check.json", "w"), indent=1)
