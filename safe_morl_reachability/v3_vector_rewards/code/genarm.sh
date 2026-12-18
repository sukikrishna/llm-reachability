#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu
#SBATCH --constraint="a100|h200|h100|rtx6000pro" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 03:00:00
#SBATCH --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_More_MORL/logs/genarm_%x_%j.out
# GenARM baseline: sbatch -J ga_train genarm.sh train ; sbatch -J ga_unc --dependency=afterok:<train> genarm.sh eval unc 200 1 4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "== $(date) $(hostname) job $SLURM_JOB_ID: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# several runs in one job: separate argument groups with "+"
cd $HOME/Fall2026/Dec21_More_MORL || exit 1
grp=()
for x in "$@" +; do
  if [ "$x" = "+" ]; then
    [ ${#grp[@]} -gt 0 ] && $HOME/.conda/envs/hj_dqn/bin/python genarm.py "${grp[@]}"
    grp=()
  else
    grp+=("$x")
  fi
done
