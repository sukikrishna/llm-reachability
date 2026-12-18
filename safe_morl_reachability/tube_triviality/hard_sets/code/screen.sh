#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=100G -t 02:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/Dec21_Unavoidable_Hard/logs/screen_%j.out
# One GPU worker for screen.py (tube triviality of the harder unsafe sets). Units are restartable (done markers);
# UN_ONLY=prefix1:prefix2 restricts a worker to some units so that several GPUs can share the plan.
# Smoke (16 prompts, separate folder): sbatch -t 40 --export=ALL,HD_SMOKE=1,UN_ONLY=... screen.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
END=$(squeue -h -j $SLURM_JOB_ID -o %e)
export UN_LIMIT_SECS=$(( $(date -d "$END" +%s) - $(date +%s) ))
echo "== $(date) $(hostname) screen $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}, smoke=${HD_SMOKE:-0}, only=${UN_ONLY:-all}, ${UN_LIMIT_SECS}s left)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec21_Unavoidable/Dec21_Unavoidable_Hard
if [ "${HD_SMOKE:-0}" = "1" ]; then $HOME/.conda/envs/hj_dqn/bin/python screen.py check || exit 1; fi
exec $HOME/.conda/envs/hj_dqn/bin/python screen.py worker
