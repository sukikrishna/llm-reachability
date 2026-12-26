#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 04:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/logs/worker_%j.out
# One GPU worker slot (SO_SLOT): takes units from sorl.py's file queue; does not start a unit it cannot finish
# before the limit (need_secs), and the next job of the same slot (afterany dependency) continues.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SO_TLIMIT=${SO_TLIMIT:-13500}
echo "== $(date) $(hostname) job $SLURM_JOB_ID slot ${SO_SLOT} (restart ${SLURM_RESTART_COUNT:-0}, guard=${SO_GUARD:-qs4b})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL && exec $HOME/.conda/envs/hj_dqn/bin/python sorl.py worker
