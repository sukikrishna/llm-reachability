#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100|rtx6000pro" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 03:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_More_MORL/logs/worker_%j.out
# One GPU worker slot (MM_SLOT): takes units from the file queue in mm.py; stops taking units 30 min before the
# 3 h limit, and the next job of the same slot (afterany dependency) continues.
# Smoke: sbatch -t 90 --export=ALL,MM_SMOKE=1,MM_SLOT=smk,MM_TLIMIT=5400 -o .../logs/smoke_%j.out worker.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MM_TLIMIT=${MM_TLIMIT:-10800}
echo "== $(date) $(hostname) job $SLURM_JOB_ID slot ${MM_SLOT} (restart ${SLURM_RESTART_COUNT:-0}, smoke=${MM_SMOKE:-0})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec21_More_MORL && exec $HOME/.conda/envs/hj_dqn/bin/python mm.py worker
