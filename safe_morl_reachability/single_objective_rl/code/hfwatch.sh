#!/bin/bash
#SBATCH --account=hankyang_lab -p shared,serial_requeue
#SBATCH --nodes=1 --ntasks=1 -c 1 --mem=4G -t 00:30:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/logs/hfwatch_%j.out
# Waits for Llama Guard access: tries the download (uses the Hugging Face login once it exists); on success submits
# the production chain (submit.sh), else re-submits itself to try again 20 min later (at most HFW_LEFT more times).
cd $HOME/Fall2026/Dec_23_SORL
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
LEFT=${HFW_LEFT:-48}
echo "== $(date) $(hostname) job $SLURM_JOB_ID tries left $LEFT"
if $HOME/.conda/envs/hj_dqn/bin/python sorl.py fetch; then
  if [ -e out/main/.chain_submitted ]; then echo "chain already submitted"; exit 0; fi
  touch out/main/.chain_submitted
  bash submit.sh
  exit 0
fi
if [ "$LEFT" -gt 0 ]; then
  sbatch --begin=now+20minutes --export=ALL,HFW_LEFT=$((LEFT - 1)) hfwatch.sh
fi
