#!/bin/bash
#SBATCH --account=hankyang_lab
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=160G -t 06:00:00
#SBATCH --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines/logs/blworker_%x_%j.out
# One GPU worker of the baseline comparison (bl/blq.py). Partition / constraint given at submission:
#   A: -p gpu,seas_gpu --constraint="a100|h200"   B: -p seas_gpu --constraint=h200 (Safe RLHF PPO-Lag needs > 80 GB)
# (torch 2.2.2 of the official environments has no Blackwell kernels: no rtx6000pro)
export BL_TLIMIT=${BL_TLIMIT:-21000}
echo "== $(date) $(hostname) job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec $HOME/.conda/envs/hj_dqn/bin/python $HOME/Fall2026/Dec23_MORL_Safe/bl/blq.py worker
