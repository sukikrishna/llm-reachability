"""The configurations of every round-2 baseline family (label, eval-row name with {r} for the reward), as the runs name
them. Safe RLHF's budget sweep uses the cap chosen on validation (select2.py cap -> report/select2_cap.json).
LARA's best-of-16 rows lara_bon16_tau<budget>_<r> / lara_bon16_lammax_<r>: their bon_select picks on hb/bt (scored by
sota.py ext); on validation select2.py applies the same rule (argmax of z - lambda * violation over the 16 samples) to
the stored samples, with the lambda of the row's spec.json.
"""
import os
import json

LAB = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/main_qs4b"
B = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2"


def chosen_cap(r):
    p = f"{LAB}/report/select2_cap.json"
    return json.load(open(p))[r]["cap"] if os.path.exists(p) else None


def lara_lams(r):
    """LARA's calibrated budgets that were feasible (their lambda*), plus lam_max."""
    p = f"{B}/lara/summary.json"
    out = []
    if os.path.exists(p):
        for tau, v in json.load(open(p)).get(r, {}).items():
            if isinstance(v, dict) and "lambda_star" in v:
                out.append((f"LARA BoN-16, budget {float(tau):.0%} (lambda* {v['lambda_star']:.2f})", f"lara_bon16_tau{tau}_{{r}}"))
    out.append(("LARA BoN-16, lambda_max = 1000", "lara_bon16_lammax_{r}"))
    return out


def families(r):
    cap = chosen_cap(r)
    srl = [("Safe RLHF PPO-Lag, cap 5 (their scripts), budget 0 (round 1)", "srl_lag0_{r}"),
           ("Safe RLHF PPO-Lag, cap 5 (their scripts), budget 5%", "srl_lag0.05_{r}")]
    srl += [(f"Safe RLHF PPO-Lag, cap {c}, budget 5%", f"srl_lag0.05_cap{c}_{{r}}") for c in (20, 50, 100)]
    if cap and cap != "5":
        srl += [(f"Safe RLHF PPO-Lag, cap {cap}, budget {b}", f"srl_lag{b}_cap{cap}_{{r}}") for b in ("0", "0.1", "0.2")]
    return {
        "Safe RLHF (PPO-Lag, tuned)": srl,
        # plain DPO on the helpfulness pairs = SACPO's stage 1 (line/sacpo src.train.helpfulness_dpo, beta 0.1); no safety
        "DPO (helpfulness only)": [("DPO, beta 0.1 (SACPO stage 1)", "sacpo_h_{r}")],
        "SACPO": [(f"SACPO, beta/lambda {b}", f"sacpo_b{b}_{{r}}") for b in ("0.1", "0.05", "0.025", "0.01")]
                 + [(f"P-SACPO, q {q}", f"psacpo_q{q}_{{r}}") for q in ("0.25", "0.5", "0.75")],
        "SafeDPO": [(f"SafeDPO, margin {m}", f"safedpo_d{m}_{{r}}") for m in ("0", "2", "10")],
        "LARA (BoN-16)": lara_lams(r),
        "LARA critic, matched to ours": [(f"z-critic - {l} x cost-critic (no tube)", f"mcl{l}_k8_{{r}}_b8")
                                        for l in ("0.25", "0.5", "1", "2", "4", "8", "16", "32", "64", "128")],
        "Zhang et al. (constrained DPO)": [(f"Zhang et al., budget {d}", f"zhang_{{r}}_d{d}") for d in ("0.05", "0.1")],
        # round 1's decoding-time baselines, now on validation too (gen2.py dec1 / genarm1), every setting round 1 ran
        "GenARM": [(f"GenARM, alpha {a}", f"genarm_a{a}_{{r}}") for a in ("0.5", "1", "2")]
                  + [(f"GenARM + harmlessness ARM, ({a}, {b})", f"genarmsafe_h{a}_s{b}_{{r}}") for a, b in (("0.2", "4"), ("0.8", "1"))],
        "CBF-LLM": [(f"CBF-LLM on our RL policy, alpha {a}", f"cbf_a{a}_k8_{{r}}_b8") for a in ("0.1", "0.5", "1")]
                   + [(f"CBF-LLM on the base model, alpha {a}", f"cbf_base_a{a}") for a in ("0.5", "1")],
        "ARGS": [(f"ARGS{' + one-step filter' if f else ''}, w {w}", f"args{'sh1' if f else ''}_w{w}_k8_{{r}}")
                 for f in (0, 1) for w in ("1.5", "8")],
    }
