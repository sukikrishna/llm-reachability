#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100"
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=100G -t 03:00:00
#SBATCH -J un_morl --open-mode=append --exclude=holygpu8a31105
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/logs/morl_%j.out
# The true controlled tube along the Dec20_MORL v2 controllers' trajectories (morl_tube.py); restartable.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "== $(date) $(hostname) morl $SLURM_JOB_ID"; nvidia-smi --query-gpu=name --format=csv,noheader
cd $HOME/Fall2026/Dec21_Unavoidable && exec $HOME/.conda/envs/hj_dqn/bin/python morl_tube.py
