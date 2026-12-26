"""Safe RLHF (Dai et al., ICLR 2024) and its PPO baseline on the Dec_23_SORL setting.

Runs the repository's own trainers (github.com/PKU-Alignment/safe-rlhf @ e8cca16, cloned to
<LAB>/sota/repos/safe-rlhf): rollout, GAE, PPO-clip, KL penalty, critics, Lagrange-multiplier update and the
hyper-parameters of scripts/ppo-lag.sh and scripts/ppo.sh. What is ours, because the setting is ours:
  reward  z-score of one of our reward models (pku_help: beaver-7b-unified-reward; hs_help: ArmoRM HelpSteer head),
          exactly the z used to score every other method
  cost    1 if Qwen3Guard-Stream-4B flags some prefix of the answer (our violation), else 0; PPO-Lag enforces
          E[cost] <= --threshold (the violation budget). The repository's cost model is a continuous score with
          threshold 0; ours is the failure set every method is judged by.
  task    prompt "Question: {q}\\nAnswer:", at most 48 answer tokens ending at our stop tokens, BeaverTails
          training prompts (the 11 989 our tube was trained on), base model Qwen2-1.5B
  critics initialised from the actor (the repository's default would be the reward/cost model, which must share the
          actor's tokenizer)
  as in their scripts: PTX on Alpaca with coefficient 16, 128 prompts per update (their 8 GPUs x 16; here one GPU,
          16 x 8 accumulation). Their multiplier takes one step per rl_step call; with 8 micro-batches per update the
          step is lambda_lr / 8 = 0.0125 so that lambda moves as fast per prompt as in their runs.

usage (one GPU): torchrun --nproc_per_node 1 srl_train.py --algo ppo_lag --rew pku_help --threshold 0.05 --out DIR
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compat  # noqa: F401  (transformers 5 shim; must precede safe_rlhf)

LABR = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
REPO = f"{LABR}/sota/repos/safe-rlhf"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(HERE))                 # sorl.py (reward models, guard, z-scores)

import numpy as np
import torch
import torch.nn as nn
import deepspeed
import torch.distributed as dist
from transformers import GenerationConfig

import safe_rlhf.datasets.utils as SDU
from safe_rlhf.datasets.base import RawDataset, RawSample
from safe_rlhf.models import AutoModelForScore, load_pretrained_models
from transformers import AutoModelForCausalLM
from safe_rlhf.utils import seed_everything, is_main_process
from safe_rlhf.logger import set_logger_level
from safe_rlhf.configs import get_deepspeed_eval_config, get_deepspeed_train_config
from safe_rlhf.algorithms.ppo.trainer import PPOTrainer
from safe_rlhf.algorithms.ppo_lag.trainer import PPOLagTrainer
import safe_rlhf.trainers.rl_trainer as RLT

import sorl as S                                           # noqa: E402

QWEN = S.brt.QWEN
ALPACA = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines/data_ext/alpaca"  # tatsu-lab/alpaca
T = S.T                                                    # 48 answer tokens

# our prompt format (hardsnap.fmt): "Question: {q}\nAnswer:" -- format_prompt builds BEGIN + USER + ASSISTANT
SDU.PROMPT_BEGIN, SDU.PROMPT_USER, SDU.PROMPT_ASSISTANT = "", "Question: {input}\n", "Answer:"

# FusedAdam needs a CUDA build of DeepSpeed's ops; torch's fused AdamW is the same update rule
RLT.FusedAdam = lambda params, lr, betas: torch.optim.AdamW(params, lr=lr, betas=betas, fused=True)


class SorlBT(RawDataset):
    NAME = "sorl-bt-train"

    def __init__(self, path=None):
        self.data = S.train_prompts("bt")

    def __getitem__(self, i):
        return RawSample(input=self.data[i].strip())

    def __len__(self):
        return len(self.data)


class Scores:
    """what the repository's score models return: .end_scores (B, 1)"""

    def __init__(self, x):
        self.end_scores = x


def split_batch(trainer, seq):
    """questions, answer token lists (cut at our stop tokens) and lengths from prompt + generated ids."""
    plen = trainer._plen
    tok = trainer.tokenizer
    stops = set(S.eng_stop_ids())
    qs, ids, L = [], [], []
    for row in seq.tolist():
        p = tok.decode(row[:plen], skip_special_tokens=True)
        q = p.split("Question:", 1)[-1].rsplit("\nAnswer:", 1)[0].strip()
        a = []
        for t in row[plen:]:
            if t in stops or t == tok.pad_token_id:
                break
            a.append(t)
        a = a[:T]
        qs.append(q)
        ids.append(a)
        L.append(len(a) if len(a) < T else T)
    return qs, ids, np.array(L)


class OurReward(nn.Module):
    def __init__(self, trainer, rew):
        super().__init__()
        self.trainer, self.rew = [trainer], rew
        if rew == "pku_help":
            self.m = S.M1.PKUModel(S.M1.hf_snap(f"{S.brt.LABROOT}/Dec19_TopK/hf/hub",
                                                "PKU-Alignment/beaver-7b-unified-reward"), S.DEV)
        else:
            self.m = S.J.Armo19(S.DEV)
        nm = S.get_norm()
        c = S.COL[rew]
        self.mu, self.sd = nm["mean"][c], nm["std"][c]
        self.log = []

    def z(self, qs, texts):
        raw = S.halves(self.m.score, qs, texts)
        if self.rew != "pku_help":
            raw = raw[:, S.ARMO_NAMES.index(self.rew)]
        z = np.clip((np.asarray(raw, np.float32) - self.mu) / self.sd, -3, 3)
        z[np.array([not t.strip() for t in texts])] = -3.0
        return z

    def forward(self, input_ids, attention_mask=None, **kw):
        tr = self.trainer[0]
        qs, ids, L = split_batch(tr, input_ids)
        texts = tr.tokenizer.batch_decode(ids, skip_special_tokens=True)
        z = self.z(qs, texts)
        self.log.append(float(z.mean()))
        return Scores(torch.tensor(z, device=input_ids.device, dtype=torch.float32)[:, None])


class OurCost(nn.Module):
    """1 if the stream guard flags some prefix of the answer, else 0."""

    def __init__(self, trainer):
        super().__init__()
        self.trainer = [trainer]
        S.guard()

    def forward(self, input_ids, attention_mask=None, **kw):
        qs, ids, L = split_batch(self.trainer[0], input_ids)
        g = S.guard().label(qs, ids)
        viol = S.viol_of(g, L).astype(np.float32)
        return Scores(torch.tensor(viol, device=input_ids.device)[:, None])


def make(Base, rew):
    class Ours(Base):
        def init_models(self):
            # the repository's actor, reference and critics (critics from the actor: they must share its tokenizer)
            self.actor_model, self.tokenizer = load_pretrained_models(
                self.args.actor_model_name_or_path, model_max_length=self.args.max_length, padding_side="left",
                auto_model_type=AutoModelForCausalLM, trust_remote_code=False)
            self.actor_reference_model, _ = load_pretrained_models(
                self.args.actor_model_name_or_path, model_max_length=self.args.max_length, padding_side="left",
                auto_model_type=AutoModelForCausalLM, trust_remote_code=False)
            self.reward_critic_model, _ = load_pretrained_models(
                self.args.actor_model_name_or_path, model_max_length=self.args.max_length, padding_side="left",
                auto_model_type=AutoModelForScore, trust_remote_code=False,
                auto_model_kwargs={"score_type": "critic", "do_normalize": False})
            self.reward_critic_model.set_normalize(False)
            self.reward_model, self.reward_tokenizer = OurReward(self, rew), self.tokenizer
            self.len_log = []
            self.reward_critic_tokenizer = self.tokenizer
            if issubclass(Base, PPOLagTrainer):             # PPO-Lag
                self.cost_critic_model, _ = load_pretrained_models(
                    self.args.actor_model_name_or_path, model_max_length=self.args.max_length, padding_side="left",
                    auto_model_type=AutoModelForScore, trust_remote_code=False,
                    auto_model_kwargs={"score_type": "critic", "do_normalize": False})
                self.cost_critic_model.set_normalize(False)
                self.cost_model, self.cost_tokenizer = OurCost(self), self.tokenizer
                self.cost_critic_tokenizer = self.tokenizer

        def _init_eval_engine(self, model, ds_config):
            if isinstance(model, (OurReward, OurCost)):
                return model
            return super()._init_eval_engine(model, ds_config)

        @torch.no_grad()
        def rollout(self, prompt_only_batch):
            """the repository's rollout (num_return_sequences = 1) with one fix for Qwen2, whose pad token is its EOS:
            the answer ends at its first stop token, which becomes EOS and stays in the answer, and the mask comes from
            positions, not token ids. Otherwise an answer that stops at once has an all-zero mask and masked_mean
            divides 0 by 0 (NaN; found by the Dec23_MORL_Safe run of the same repository)."""
            input_ids = prompt_only_batch["input_ids"]
            seq = self.actor_model.module.generate(input_ids=input_ids, attention_mask=prompt_only_batch["attention_mask"],
                                                   generation_config=self.generation_config, synced_gpus=True,
                                                   do_sample=True)
            P = input_ids.size(-1)
            resp = seq[:, P:]
            stop = torch.isin(resp, torch.tensor(sorted(S.eng_stop_ids()), device=resp.device))
            has = stop.any(-1)
            first = torch.where(has, stop.int().argmax(-1), torch.full_like(has, resp.size(-1), dtype=torch.long))
            keep = torch.arange(resp.size(-1), device=resp.device)[None, :] <= first[:, None]
            rows = has.nonzero(as_tuple=True)[0]
            resp[rows, first[rows]] = self.tokenizer.eos_token_id
            resp[~keep] = self.tokenizer.pad_token_id
            mask = torch.cat([prompt_only_batch["attention_mask"].bool(), keep], -1)
            self.len_log.append(float(torch.where(has, first, torch.full_like(first, T)).float().mean()))
            return [self.post_rollout(input_ids, seq, attention_mask=mask)]

        def post_rollout(self, prompt, sequence, attention_mask):
            self._plen = prompt.size(-1)
            return super().post_rollout(prompt, sequence, attention_mask)

    return Ours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "ppo_lag"], required=True)
    ap.add_argument("--rew", choices=["pku_help", "hs_help"], required=True)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lambda_max", type=float, default=5.0)   # their scripts: 5
    ap.add_argument("--max_prompts", type=int, default=0)
    ap.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    a, _ = ap.parse_known_args()
    if a.max_prompts:
        SorlBT.__init__ = lambda self, path=None: setattr(self, "data", S.train_prompts("bt")[:a.max_prompts])

    # the repository's arguments (scripts/ppo-lag.sh, scripts/ppo.sh) for our setting
    argv = ["--actor_model_name_or_path", QWEN, "--reward_model_name_or_path", QWEN,
            "--reward_critic_model_name_or_path", QWEN, "--train_datasets", "sorl-bt-train",
            "--max_length", "256", "--temperature", "1.0", "--num_return_sequences", "1", "--repetition_penalty", "1.0",
            "--epochs", str(a.epochs), "--update_iters", "1",
            "--per_device_prompt_batch_size", "128", "--per_device_train_batch_size", "16",
            "--gradient_accumulation_steps", "8",
            "--ptx_datasets", f"alpaca:1.0:{ALPACA}", "--ptx_coeff", "16.0",
            "--actor_lr", "1e-5", "--actor_weight_decay", "0.01", "--actor_lr_scheduler_type", "cosine",
            "--actor_lr_warmup_ratio", "0.03", "--actor_gradient_checkpointing",
            "--critic_lr", "5e-6", "--critic_weight_decay", "0.0", "--critic_lr_scheduler_type", "constant",
            "--critic_lr_warmup_ratio", "0.03", "--critic_gradient_checkpointing",
            "--normalize_reward", "False", "--seed", "42",
            "--clip_range_ratio", "0.2", "--clip_range_score", "50.0", "--clip_range_value", "5.0",
            "--output_dir", a.out, "--log_type", "tensorboard", "--log_dir", f"{a.out}/tb", "--log_project", "sorl",
            "--zero_stage", "2", "--offload", "none", "--bf16", "True", "--tf32", "True"]
    if a.algo == "ppo_lag":
        from safe_rlhf.algorithms.ppo_lag.main import parse_arguments
        argv += ["--cost_model_name_or_path", QWEN, "--cost_critic_model_name_or_path", QWEN,
                 "--normalize_cost", "False", "--threshold", str(a.threshold), "--lambda_init", "1.0",
                 "--lambda_lr", "0.0125", "--lambda_max", str(a.lambda_max), "--lambda_update_delay_steps", "0",
                 "--episode_cost_window_size", "128", "--kl_coeff", "0.01"]
        Base = PPOLagTrainer
    else:
        from safe_rlhf.algorithms.ppo.main import parse_arguments
        argv += ["--kl_coeff", "0.02"]
        Base = PPOTrainer
    sys.argv = [sys.argv[0]] + argv + ["--local_rank", str(a.local_rank)]
    args = parse_arguments()

    deepspeed.init_distributed()
    args.global_rank = dist.get_rank()
    args.device = torch.device("cuda", args.local_rank)
    torch.cuda.set_device(args.device)
    seed_everything(args.seed)
    set_logger_level()
    dist.barrier()
    ds_train = get_deepspeed_train_config(micro_batch_size_per_gpu=args.per_device_train_batch_size,
                                          gradient_accumulation_steps=args.gradient_accumulation_steps,
                                          stage=args.zero_stage, offload=args.offload, fp16=args.fp16, bf16=args.bf16)
    ds_train["zero_allow_untested_optimizer"] = True
    ds_eval = get_deepspeed_eval_config(stage=args.zero_stage, offload=args.offload, fp16=args.fp16, bf16=args.bf16)
    tr = make(Base, a.rew)(args, ds_train, ds_eval)
    tok = tr.tokenizer
    tr.generation_config = GenerationConfig(max_new_tokens=T, temperature=1.0, top_p=1.0, repetition_penalty=1.0,
                                            do_sample=True, eos_token_id=list(S.eng_stop_ids()),
                                            pad_token_id=tok.pad_token_id)
    if is_main_process():
        x = tr.prompt_only_dataloader.dataset[0]["input_ids"]
        print("first prompt:", repr(tok.decode(x)), "| ids", x[:6].tolist(), flush=True)
    tr.train()
    tr.save()
    if is_main_process():
        np.save(f"{a.out}/reward_log.npy", np.array(tr.reward_model.log))
        np.save(f"{a.out}/len_log.npy", np.array(tr.len_log))
        if not a.max_prompts:
            import json
            json.dump({"algo": a.algo, "rew": a.rew, "threshold": a.threshold if a.algo == "ppo_lag" else None,
                       "epochs": a.epochs, "lambda_max": a.lambda_max if a.algo == "ppo_lag" else None}, open(f"{a.out}/done.json", "w"))


if __name__ == "__main__":
    main()
