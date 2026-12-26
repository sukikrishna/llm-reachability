#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 01:30:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/logs/smoke_%j.out
# Smoke test of the whole plan at tiny sizes (SO_SMOKE=1), then a throughput benchmark at production batch sizes.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SO_SMOKE=1 SO_GUARD=${SO_GUARD:-granite} SO_TLIMIT=${SO_TLIMIT:-4800}
echo "== $(date) $(hostname) job $SLURM_JOB_ID guard $SO_GUARD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL
PY=$HOME/.conda/envs/hj_dqn/bin/python
$PY sorl.py check
$PY sorl.py worker
$PY sorl.py status
[ "${SO_BENCH:-1}" = 1 ] && $PY sorl.py bench
