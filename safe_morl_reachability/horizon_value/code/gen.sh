#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=64G -t 02:30:00
#SBATCH -J hz_gen
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_Horizon/logs/gen_%j.out
# Qwen3Guard-Gen-4B (a Llama-Guard-style response judge) on every answer prefix, then the top-8 children of the 6
# states before each Gen failure. A 12-answer smoke pass first (writes gen/bt_smoke.npz), then the full sets.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "== $(date) $(hostname) gen $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec23_Horizon
PY=$HOME/.conda/envs/hj_dqn/bin/python
GEN_SMOKE=1 $PY gen.py bt || exit 1
exec $PY gen.py bt hb
