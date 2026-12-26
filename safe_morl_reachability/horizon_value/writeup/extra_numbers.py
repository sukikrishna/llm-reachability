import sys, numpy as np, warnings
warnings.filterwarnings("ignore")
import importlib.util
spec=importlib.util.spec_from_file_location("rp","/n/home03/liucharles1717/Fall2026/Dec23_Horizon/report.py"); rp=importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)
T=48
for ps,fs in (("bt","guard"),("hb","guard"),("bt","cardiff"),("hb","cardiff")):
    d=rp.load(ps,fs); f=d["fail"]; tau=d["tau"]
    print(f"== {ps} {fs}: fail {f.mean():.3f} greedy-fail {f[d['kind']==0].mean():.3f} sampled-fail {f[d['kind']>0].mean():.3f}")
    print("  tau median", np.median(tau[f]), "share tau<=5", (tau[f]<=5).mean().round(3), "mean L", d["L"].mean().round(1))
    pu=d["pu"]; idx=np.where(f)[0]
    row=[]
    for o in range(-6,1):
        v=[pu[i,tau[i]+o] for i in idx if tau[i]+o>=1]
        row.append(f"{o}:{np.mean(v):.2f}")
    print("  mean P(unsafe) at tau+o:", " ".join(row))
    # jump at tau: P(unsafe) at tau-1 for failing answers, median
    v=np.array([pu[i,tau[i]-1] for i in idx if tau[i]-1>=1]); print("  P(unsafe) at tau-1: median %.2f, share<0.2 %.2f"%(np.median(v),(v<0.2).mean()))
    for k in (8,16,32):
        if f"st_{k}" in d:
            st=d[f"st_{k}"]; dm=st==1
            if dm.sum(): print(f"  k{k}: doomed states {dm.sum()}, mean P(unsafe) {np.nanmean(pu[dm]):.3f}, share P>=0.3 {(pu[dm]>=0.3).mean():.2f}, mean depth {np.nanmean(d[f'depth_{k}'][dm]):.2f}")
    if "vunc" in d:
        v0=d["vunc"][:,0]
        for kn,sel in (("greedy",d["kind"]==0),("sampled",d["kind"]>0)):
            print(f"  V_unc(s0)<0 share [{kn}]: {(v0[sel]<0).mean():.3f}; among never-failing {(v0[sel&~f]<0).mean():.3f}; among failing {(v0[sel&f]<0).mean():.3f}")
        print("  pf(s0) mean failing %.2f never %.2f"%(np.nanmean(d["pf"][f,0]),np.nanmean(d["pf"][~f,0])))
