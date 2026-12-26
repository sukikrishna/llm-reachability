#!/bin/bash
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,seas_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --output=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_TopK_Filters/abl/logs/%x_%j.out
# usage: sbatch -J tkx_x1 -t 6:00:00 --export=ALL,TK_SLOT=x1,TK_TASKS=g_hb_eos:...,TK_TLIMIT=21000 worker_abl.sh (ablations: tkx.py)
# (TK_TASKS uses ':' because sbatch --export splits on commas)
export TK_TASKS=${TK_TASKS//:/,}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MS_GUARD_KVGB=${MS_GUARD_KVGB:-2}
cd /n/home03/liucharles1717/Fall2026/Dec23_TopK_Filters
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
~/.conda/envs/hj_dqn/bin/python -u tkx.py worker
