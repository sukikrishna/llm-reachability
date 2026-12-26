#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 03:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/abl/logs/a_%j.out
# Ablation part A (abl/judge_a.py): beaver-cost, Llama Guard 3 1B, ARGS RM and sentiment on the finished answers of
# every row of the round-2 comparison (and part D). Incremental: rows already judged are skipped.
# usage: sbatch -J abl_a a.sh [names...]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "== $(date) $(hostname) job $SLURM_JOB_ID part A"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL/abl && $HOME/.conda/envs/hj_dqn/bin/python judge_a.py "$@" || exit 1
echo "== part A done $(date +%H:%M)"
