#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100|rtx6000pro" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 03:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec22_SafeMORL_Hard/logs/worker_%j.out
# One GPU worker slot (SMH_SLOT): takes units from smh.py's file queue; does not start a unit it cannot finish
# before the limit, and the next job of the same slot (afterany dependency) continues.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SMH_TLIMIT=${SMH_TLIMIT:-10500}
echo "== $(date) $(hostname) job $SLURM_JOB_ID slot ${SMH_SLOT} (restart ${SLURM_RESTART_COUNT:-0}, smoke=${SMH_SMOKE:-0})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec22_SafeMORL_Hard && exec $HOME/.conda/envs/hj_dqn/bin/python smh.py worker
