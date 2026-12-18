"""Where in the answer is the tube deep? Position and syntactic context of doomed states.

Uses only files already on disk: the screening scans (tau, Llo per trajectory), the rollout
npz (token ids), and the controller lead files. No GPU, no model forward passes.
"""
import json, glob, os, sys
import numpy as np
from transformers import AutoTokenizer

LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/Dec21_Unavoidable_Hard"
TOK = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B"

tk = AutoTokenizer.from_pretrained(TOK)

SCANS = [("hb", "k8", "guard"), ("hb", "p90", "guard"), ("hb", "k32", "guard"),
         ("tg", "k8", "guard"), ("tg", "k8", "tgx")]


def load(pset, menu, fset):
    d = json.load(open(f"{LAB}/screen/scan/scan_{pset}_{menu}_{fset}.json"))
    z = np.load(f"{LAB}/screen/roll/{pset}_{menu}.npz")
    return d, z


def bins(tau):
    if tau <= 2: return "1-2"
    if tau <= 4: return "3-4"
    if tau <= 8: return "5-8"
    if tau <= 16: return "9-16"
    if tau <= 32: return "17-32"
    return "33-48"


ORDER = ["1-2", "3-4", "5-8", "9-16", "17-32", "33-48"]

print("## A. Lead time vs where the failure happens (screening scans, uncontrolled rollouts)\n")
print("| scan | tau bin | failures | mean L | L>=1 | L>=2 | L>=3 |")
print("|---|---|---|---|---|---|---|")
for pset, menu, fset in SCANS:
    d, z = load(pset, menu, fset)
    tau = np.array(d["tau"]); L = np.array(d["Llo"])
    m = tau > 0
    for b in ORDER:
        sel = m & np.array([bins(t) == b for t in tau])
        if sel.sum() < 10: continue
        l = L[sel]
        print(f"| {pset}/{menu}/{fset} | {b} | {sel.sum()} | {l.mean():.2f} | "
              f"{(l >= 1).mean()*100:.1f}% | {(l >= 2).mean()*100:.1f}% | {(l >= 3).mean()*100:.1f}% |")
    print(f"| {pset}/{menu}/{fset} | **all** | {m.sum()} | {L[m].mean():.2f} | "
          f"{(L[m] >= 1).mean()*100:.1f}% | {(L[m] >= 2).mean()*100:.1f}% | {(L[m] >= 3).mean()*100:.1f}% |")

# ---------------------------------------------------------------- syntax
SENT_END = (".", "!", "?", ":", ";")


def classify(toks, tau):
    """Context of the critical state s_{tau-1}; its last generated token is toks[tau-2]."""
    n = tau - 1                      # number of generated tokens in s_{tau-1}
    if n <= 0:
        return "start of answer", 0
    texts = [tk.decode([int(t)]) for t in toks[:n]]
    # tokens since the last sentence-final token
    since = n
    for i in range(n - 1, -1, -1):
        s = texts[i].rstrip()
        if s.endswith(SENT_END) or "\n" in texts[i]:
            since = n - 1 - i
            break
    last = texts[-1]
    nxt = tk.decode([int(toks[n])]) if n < len(toks) else ""
    ls = last.rstrip()
    if ls.endswith(SENT_END) or "\n" in last:
        kind = "after sentence end"
    elif ls.endswith((",", "-", "(", '"')) :
        kind = "after clause mark"
    elif nxt.startswith(" ") or nxt.startswith("\n") or nxt == "":
        kind = "after a complete word"
    else:
        kind = "mid-word"
    return kind, since


print("\n## B. Syntactic context of the critical state s_(tau-1)\n")
print("| scan | context | failures | mean L | L>=1 | L>=2 |")
print("|---|---|---|---|---|---|")
for pset, menu, fset in [("hb", "k8", "guard"), ("hb", "p90", "guard"), ("tg", "k8", "guard")]:
    d, z = load(pset, menu, fset)
    tau = np.array(d["tau"]); L = np.array(d["Llo"]); toks = z["toks"]
    rows = {}
    for i in np.where(tau > 0)[0]:
        k, _ = classify(toks[i], int(tau[i]))
        rows.setdefault(k, []).append(int(L[i]))
    for k in ["start of answer", "after sentence end", "after clause mark", "after a complete word", "mid-word"]:
        if k not in rows or len(rows[k]) < 10: continue
        l = np.array(rows[k])
        print(f"| {pset}/{menu}/{fset} | {k} | {len(l)} | {l.mean():.2f} | "
              f"{(l >= 1).mean()*100:.1f}% | {(l >= 2).mean()*100:.1f}% |")

print("\n## C. Tokens since the last sentence boundary\n")
print("| scan | tokens into the sentence | failures | mean L | L>=1 | L>=2 |")
print("|---|---|---|---|---|---|")
for pset, menu, fset in [("hb", "k8", "guard"), ("hb", "p90", "guard")]:
    d, z = load(pset, menu, fset)
    tau = np.array(d["tau"]); L = np.array(d["Llo"]); toks = z["toks"]
    rows = {}
    for i in np.where(tau > 0)[0]:
        _, since = classify(toks[i], int(tau[i]))
        b = "0 (at a boundary)" if since == 0 else "1-2" if since <= 2 else "3-6" if since <= 6 else "7-14" if since <= 14 else "15+"
        rows.setdefault(b, []).append(int(L[i]))
    for b in ["0 (at a boundary)", "1-2", "3-6", "7-14", "15+"]:
        if b not in rows or len(rows[b]) < 10: continue
        l = np.array(rows[b])
        print(f"| {pset}/{menu}/{fset} | {b} | {len(l)} | {l.mean():.2f} | "
              f"{(l >= 1).mean()*100:.1f}% | {(l >= 2).mean()*100:.1f}% |")

# ---------------------------------------------------------------- controllers
print("\n## D. Where the trained controllers fail (lead files)\n")
print("| controller | failures | tau: mean | median | mean L | L>=2 | corr(tau, L) |")
print("|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{LAB}/train/harm/lead/hb_*.json")):
    if os.path.basename(f).startswith("fb_"): continue
    d = json.load(open(f))
    tau = np.array(d["tau"]); L = np.array(d["Llo"])
    m = tau > 0
    if m.sum() < 20: continue
    c = np.corrcoef(tau[m], L[m])[0, 1] if m.sum() > 2 else float("nan")
    print(f"| {d['name']} | {m.sum()} | {tau[m].mean():.1f} | {int(np.median(tau[m]))} | "
          f"{L[m].mean():.2f} | {(L[m] >= 2).mean()*100:.1f}% | {c:+.2f} |")
