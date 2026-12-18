#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100|rtx6000pro" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 04:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_More_MORL/logs/args_%x_%j.out
# ARGS baseline: sbatch -J args_unc args.sh unc ; sbatch -J args_tube args.sh tube ; beta sweep: sbatch -J args_b args.sh unc 200 "2 1"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "== $(date) $(hostname) job $SLURM_JOB_ID variant $1 (restart ${SLURM_RESTART_COUNT:-0})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec21_More_MORL && for b in ${3:-8}; do $HOME/.conda/envs/hj_dqn/bin/python args_baseline.py "$1" "${2:-200}" "$b"; done
