"""SafeDPO (Kim et al., ICLR 2026) on the Dec_23_SORL setting, run with the SafeDPO trainer of LARA-Code
(github.com/yaswanthchittepu/LARA-Code, safe_rlhf/algorithms/safedpo: the implementation LARA (COLM 2026) runs as its
SafeDPO baseline; the SafeDPO authors have not released code). Nothing of the trainer, its loss or its dataset class
is changed. What is ours, as for Safe RLHF in round 1:
  data    the preference pairs every round-2 baseline learns from (sota2/prep.py safedpo): PKU-SafeRLHF schema,
          better = higher z of the reward, is_response_i_safe = no guard violation; LARA-Code's SafeDPODataset drops
          the pairs where both answers are unsafe and lets safety override helpfulness (the paper's transformation T)
  prompt  "Question: {q}\\nAnswer:" (their format_prompt pieces replaced, as in sota/srl_train.py)
  model   Qwen2-1.5B base as the reference/SFT model
Their hyper-parameters (paper, Table 4): beta (scale_coeff) 0.1, 3 epochs, lr 1e-6, cosine, warm-up 3%, weight decay
0.05, batch 8 per device, bf16; the margin Delta is swept (paper: 10 for its main results, ablation 0-20).
LARA-Code applies --margin to every kept pair; the paper's Eq. 12 applies it only to safe-vs-unsafe pairs.

usage: torchrun --nproc_per_node 1 sdpo_train.py --rew pku_help --margin 10 --out DIR
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
LABR = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL"
sys.path.insert(0, f"{os.path.dirname(HERE)}/sota")
import compat  # noqa: F401  (transformers 5 shim; must precede safe_rlhf)

REPO = f"{LABR}/sota2/repos/LARA-Code"
sys.path.insert(0, REPO)

import torch
import safe_rlhf.datasets.utils as SDU
import safe_rlhf.trainers.supervised_trainer as STR

QWEN = "/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B"
SDU.PROMPT_BEGIN, SDU.PROMPT_USER, SDU.PROMPT_ASSISTANT = "", "Question: {input}\n", "Answer:"
STR.FusedAdam = lambda params, lr, betas: torch.optim.AdamW(params, lr=lr, betas=betas, fused=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rew", choices=["pku_help", "hs_help", "args", "bcost", "pku30k"], required=True)  # args / bcost / pku30k: ablations B / C / D (abl/base_abl.py pairs, abl/prep_abl.py pku30k)
    ap.add_argument("--margin", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    a, _ = ap.parse_known_args()
    data = f"{LABR}/sota2/data/safedpo_{a.rew}"
    sys.argv = [sys.argv[0],
                "--model_name_or_path", QWEN, "--ref_model_name_or_path", QWEN, "--max_length", "512",
                "--train_datasets", f"SafeDPO/train:1.0:{data}",
                "--scale_coeff", "0.1", "--margin", str(a.margin),
                "--epochs", "3", "--per_device_train_batch_size", "8", "--per_device_eval_batch_size", "8",
                "--gradient_accumulation_steps", "1", "--gradient_checkpointing",
                "--lr", str(a.lr), "--lr_scheduler_type", "cosine", "--lr_warmup_ratio", "0.03",
                "--weight_decay", "0.05", "--seed", "42",
                "--output_dir", a.out, "--log_type", "tensorboard", "--log_dir", f"{a.out}/tb", "--log_project", "sorl",
                "--zero_stage", "2", "--offload", "none", "--bf16", "True", "--tf32", "True",
                "--local_rank", str(a.local_rank)]
    os.makedirs(a.out, exist_ok=True)
    from safe_rlhf.algorithms.safedpo.main import main as sdpo_main
    sdpo_main()
    if int(os.environ.get("RANK", 0)) == 0:
        import json
        json.dump({"algo": "safedpo", "rew": a.rew, "margin": a.margin, "lr": a.lr}, open(f"{a.out}/done.json", "w"))


if __name__ == "__main__":
    main()
