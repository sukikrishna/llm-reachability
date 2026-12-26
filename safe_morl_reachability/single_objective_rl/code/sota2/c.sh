#!/bin/bash
#SBATCH --account=hankyang_lab -p shared,sapphire,serial_requeue
#SBATCH -c 4 --mem=64G -t 01:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/logs/c_%j.out
# usage: sbatch -J <name> c.sh "<python> <script.py args>" ...   (CPU; in sota2/; stops at a failure)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_DATASETS_OFFLINE=1
cd $HOME/Fall2026/Dec_23_SORL/sota2
for a in "$@"; do echo "=== $a $(date +%H:%M)"; eval $a || exit 1; done
