#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100|rtx6000pro" --exclude=holygpu8a31105
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=100G -t 02:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL/logs/worker_%j.out
# One GPU worker: takes work units from the shared list in mo.py until none is left (every unit restartable).
# Smoke test: sbatch -t 30 --export=ALL,MO_SMOKE=1 -o .../logs/smoke_%j.out worker.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "== $(date) $(hostname) worker $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}, smoke=${MO_SMOKE:-0})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec19_TopK/Dec20_MORL && exec $HOME/.conda/envs/hj_dqn/bin/python mo.py worker
