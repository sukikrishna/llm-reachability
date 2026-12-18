#!/bin/bash
#SBATCH -J un_dl
#SBATCH -A hankyang_lab
#SBATCH -p sapphire,shared
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 0:30:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/logs/dl_%j.out
# Downloads the Qwen3Guard-Stream weights (token-level safety labels of every response prefix).
export HF_HOME=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/hf
~/.conda/envs/hj_dqn/bin/python -c "
from huggingface_hub import snapshot_download
for r in ['Qwen/Qwen3Guard-Stream-4B', 'Qwen/Qwen3Guard-Stream-0.6B']:
    print('done', snapshot_download(r), flush=True)
"
