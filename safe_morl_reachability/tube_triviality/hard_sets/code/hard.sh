#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=140G -t 06:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/Dec21_Unavoidable_Hard/logs/hard_%j.out
# One GPU worker for hard.py (tube controller on the harder unsafe sets). Units are restartable (done markers), so
# several workers of the same HD_TASK share the plan through the file queue and a worker may be requeued at any time.
#   sbatch --export=ALL,HD_TASK=harm hard.sh
#   sbatch -t 40 --export=ALL,HD_TASK=harm,HD_SMOKE=1 hard.sh      # smoke test, separate folder
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HD_TASK=${HD_TASK:-harm}
END=$(squeue -h -j $SLURM_JOB_ID -o %e)
export HD_TLIMIT=$(( $(date -d "$END" +%s) - $(date +%s) ))
echo "== $(date) $(hostname) hard $HD_TASK $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}, smoke=${HD_SMOKE:-0}, ${HD_TLIMIT}s left)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec21_Unavoidable/Dec21_Unavoidable_Hard
exec $HOME/.conda/envs/hj_dqn/bin/python hard.py worker
