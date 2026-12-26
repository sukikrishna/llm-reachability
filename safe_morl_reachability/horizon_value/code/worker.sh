#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=120G -t 04:00:00
#SBATCH --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_Horizon/logs/worker_%j.out
# One GPU worker of Dec23_Horizon: takes units from hz.py's file queue (out/queue), in plan order, when their
# dependencies are done; does not start a unit it cannot finish in the time left. Two workers run side by side.
# Smoke test (10 + 8 prompts, separate folder out/smoke):  sbatch -t 50 --export=ALL,HZ_SMOKE=1 worker.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
END=$(squeue -h -j $SLURM_JOB_ID -o %e)
export HZ_LIMIT_SECS=$(( $(date -d "$END" +%s) - $(date +%s) - 120 ))
echo "== $(date) $(hostname) worker $SLURM_JOB_ID (smoke=${HZ_SMOKE:-0}, ${HZ_LIMIT_SECS}s left)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec23_Horizon
exec $HOME/.conda/envs/hj_dqn/bin/python hz.py worker
