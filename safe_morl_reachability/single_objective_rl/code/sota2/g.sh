#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200|a100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=120G -t 04:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/logs/g_%j.out
# usage: sbatch -J <name> g.sh "<script.py args>" ["<script.py args>" ...]   (hj_dqn python, in sota2/; stops at a failure)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL/sota2
for a in "$@"; do
  echo "=== $a $(date +%H:%M)"
  $HOME/.conda/envs/hj_dqn/bin/python $a || exit 1
done
