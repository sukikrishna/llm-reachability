#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 06:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/abl/logs/abl_%j.out
# One worker of an ablation run (abl.py = sorl.py's file-queue worker, patched): ABL=xargs (ARGS reward model) or
# bcost (beaver-7b-unified-cost as the failure set). Several workers of one run share its queue.
# usage: sbatch -J abl_<run>_<slot> --export=ALL,ABL=<run>,SO_SLOT=<slot> abl.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SO_TLIMIT=${SO_TLIMIT:-20500}
echo "== $(date) $(hostname) job $SLURM_JOB_ID ABL=$ABL slot ${SO_SLOT} (restart ${SLURM_RESTART_COUNT:-0})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL/abl && exec $HOME/.conda/envs/hj_dqn/bin/python abl.py worker
