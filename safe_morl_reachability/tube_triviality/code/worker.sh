#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100"
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=100G -t 03:00:00
#SBATCH --requeue --open-mode=append --exclude=holygpu8a31105
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/logs/worker_%j.out
# The single GPU worker of Dec21_Unavoidable: runs every unit of un.py's plan in order (main results first, then
# ablations); units are restartable, a finished unit leaves a done marker; no new unit is started when its estimate
# does not fit in the time left. Chain a follow-up with --dependency=afterany:<id> to finish what is left.
# Smoke test (16 prompts, separate folder):
#   sbatch -p gpu_test --constraint= -t 40 --mem=60G --export=ALL,UN_SMOKE=1 worker.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
END=$(squeue -h -j $SLURM_JOB_ID -o %e)
export UN_LIMIT_SECS=$(( $(date -d "$END" +%s) - $(date +%s) ))
echo "== $(date) $(hostname) worker $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}, smoke=${UN_SMOKE:-0}, ${UN_LIMIT_SECS}s left)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec21_Unavoidable
if [ "${UN_SMOKE:-0}" = "1" ]; then $HOME/.conda/envs/hj_dqn/bin/python check.py || exit 1; fi
exec $HOME/.conda/envs/hj_dqn/bin/python un.py worker
