#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=96G -t 08:00:00
#SBATCH --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_Horizon/logs/%x_%j.out
# One GPU worker of lg.py for one guard family (LG_FAMILY=lg: Llama Guard 3 1B/8B; qg: Qwen3Guard-Gen 0.6B/4B).
# First the whole plan on the smoke data (10 + 8 prompts, out/smoke/<family>); production only if every smoke unit
# passed. Links of a chain (afterany) continue the same file queue; finished units are skipped.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export LG_FAMILY=${LG_FAMILY:-lg}
cd $HOME/Fall2026/Dec23_Horizon
PY=$HOME/.conda/envs/hj_dqn/bin/python
END=$(squeue -h -j $SLURM_JOB_ID -o %e)
echo "== $(date) $(hostname) lg worker $SLURM_JOB_ID family $LG_FAMILY"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
LG_SMOKE=1 LG_LIMIT_SECS=3600 $PY lg.py worker
LG_SMOKE=1 $PY lg.py smokeok || { echo "smoke failed: not starting production"; exit 1; }
export LG_LIMIT_SECS=$(( $(date -d "$END" +%s) - $(date +%s) - 120 ))
echo "== $(date) production, ${LG_LIMIT_SECS}s left"
exec $PY lg.py worker
