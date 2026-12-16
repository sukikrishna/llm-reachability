#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h100|h200" --exclude=holygpu8a31105
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=64G -t 00:40:00
#SBATCH -J mo2_meas -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL/v2/logs/measure_%j.out
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "== $(date) $(hostname) $SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec19_TopK/Dec20_MORL/v2 && exec $HOME/.conda/envs/hj_dqn/bin/python measure.py
