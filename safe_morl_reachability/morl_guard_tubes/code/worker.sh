#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100|rtx6000pro" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 06:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/logs/worker_%j.out
# One GPU worker slot (MS_SLOT): takes units from ms.py's file queue; does not start a unit it cannot finish before
# the limit, and the next job of the same slot (afterany dependency) continues. MS_GUARD selects the guard.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export MS_TLIMIT=${MS_TLIMIT:-21000}
echo "== $(date) $(hostname) job $SLURM_JOB_ID slot ${MS_SLOT} guard ${MS_GUARD:-lg1b} (restart ${SLURM_RESTART_COUNT:-0}, smoke=${MS_SMOKE:-0})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec23_MORL_Safe && exec $HOME/.conda/envs/hj_dqn/bin/python ms.py worker
