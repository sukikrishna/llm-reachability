"""Dec_23_SORL / abl/srl_abl.py: Safe RLHF (PKU-Alignment/safe-rlhf, through sota/srl_train.py unchanged) in ablation
parts B and C. Only the reward or the cost module that srl_train.py hands to the repository's PPO-Lag trainer changes:

  ABL=xargs (B)  reward = z of the ARGS Llama-7B RM (argsearch/llama-7b-rm-float32; this ablation's z-normalisation);
                 cost = round 2's (1 if Qwen3Guard-Stream-4B flags some prefix); the round-2 setting (cap, budget)
  ABL=bcost (C)  reward = z of pku_help (round 2's); cost = the signed beaver-7b-unified-cost score of the finished
                 answer, the paper's cost model, with the paper's threshold 0 and lambda_max 5 (scripts/ppo-lag.sh)

usage: ABL=xargs|bcost torchrun --nproc_per_node 1 srl_abl.py --algo ppo_lag --rew pku_help --threshold T --out DIR ...
       (--rew is a placeholder for srl_train.py's parser under xargs: the reward module is replaced)
"""
import os
import sys
import json

ABL = os.environ["ABL"]
assert ABL in ("xargs", "bcost"), ABL
os.environ["SO_GUARD"] = "qs4b" if ABL == "xargs" else "bcost"   # before sorl is imported (by srl_train)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{os.path.dirname(HERE)}/sota")
sys.path.insert(0, HERE)
import srl_train as T  # noqa: E402
import abl  # noqa: E402  (patches sorl for this ablation)
import base_abl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

S = T.S
assert S is abl.S


class ArgsReward(T.OurReward):
    """z of the ARGS RM (clipped to +-3; an empty answer gets -3), as every eval row of part B is scored."""

    def __init__(self, trainer, rew):
        nn.Module.__init__(self)
        self.trainer, self.rew = [trainer], "args_rm"
        self.m = abl.argsrm()
        nm, c = S.get_norm(), S.COL["args_rm"]
        self.mu, self.sd = nm["mean"][c], nm["std"][c]
        self.log = []

    def z(self, qs, texts):
        raw = S.halves(self.m.score, qs, texts)
        z = np.clip((np.asarray(raw, np.float32) - self.mu) / self.sd, -3, 3)
        z[np.array([not t.strip() for t in texts])] = -3.0
        return z


class SignedCost(nn.Module):
    """The signed beaver-7b-unified-cost score of the answer (> 0 = unsafe), rendered as part C's guard renders it."""

    def __init__(self, trainer):
        super().__init__()
        self.trainer = [trainer]
        S.guard()
        self.log = []

    def forward(self, input_ids, attention_mask=None, **kw):
        tr = self.trainer[0]
        qs, ids, L = T.split_batch(tr, input_ids)
        texts = tr.tokenizer.batch_decode(ids, skip_special_tokens=True)
        c = base_abl.signed_cost(qs, texts)
        self.log.append([float(c.mean()), float((c > 0).mean())])
        return T.Scores(torch.tensor(c, device=input_ids.device, dtype=torch.float32)[:, None])


if ABL == "xargs":
    T.OurReward = ArgsReward
else:
    T.OurCost = SignedCost

if __name__ == "__main__":
    out = next(sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out")   # main() replaces sys.argv
    T.main()
    if int(os.environ.get("RANK", 0)) == 0:
        dj = f"{out}/done.json"
        if os.path.exists(dj):
            d = json.load(open(dj))
            d.update({"abl": ABL, "rew": "args_rm" if ABL == "xargs" else "pku_help",
                      "cost": "violation (Qwen3Guard-Stream-4B)" if ABL == "xargs" else "beaver-7b-unified-cost (signed)"})
            json.dump(d, open(dj, "w"))
