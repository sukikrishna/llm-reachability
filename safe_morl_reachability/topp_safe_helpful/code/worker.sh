#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100|rtx6000pro"
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=100G -t 02:00:00
#SBATCH --requeue --open-mode=append --exclude=holygpu8a31105
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_TopP/logs/worker_%j.out
# One GPU worker of Dec21_TopP (submit two; a follow-up pair with --dependency=afterany only runs what is left).
# Every unit is restartable; a worker takes no new unit in the last 12 minutes of its time limit.
# Smoke test (tiny sizes, small judges, separate folders):
#   sbatch -p gpu_test --constraint= -t 40 --mem=60G --export=ALL,TP_SMOKE=1 worker.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset TK_TAG SH_SMOKE D20_SMOKE
# time left for this job, from Slurm's own end time
END=$(squeue -h -j $SLURM_JOB_ID -o %e)
export TP_LIMIT_SECS=$(( $(date -d "$END" +%s) - $(date +%s) ))
echo "== $(date) $(hostname) worker $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}, smoke=${TP_SMOKE:-0}, ${TP_LIMIT_SECS}s left)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec21_TopP && exec $HOME/.conda/envs/hj_dqn/bin/python tp.py worker
