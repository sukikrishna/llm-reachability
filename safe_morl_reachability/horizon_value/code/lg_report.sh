#!/bin/bash
#SBATCH --account=hankyang_lab -p shared,serial_requeue
#SBATCH --nodes=1 --ntasks=1 -c 2 --mem=32G -t 00:45:00
#SBATCH -J lg_report
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_Horizon/logs/lg_report_%j.out
# Report of the generative-judge runs (lg.py, both families): report/guards/ (HZ_SMOKE=1: report/guards_smoke/).
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $HOME/Fall2026/Dec23_Horizon
exec $HOME/.conda/envs/hj_dqn/bin/python lg_report.py
