#!/bin/bash
#SBATCH --account=hankyang_lab -p shared,serial_requeue
#SBATCH --nodes=1 --ntasks=1 -c 2 --mem=24G -t 00:40:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_Horizon/logs/report_%j.out
# CPU job: rebuild report/ (tables + figures) from whatever results exist. Pass HZ_SMOKE=1 for the smoke folder.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
cd $HOME/Fall2026/Dec23_Horizon && $HOME/.conda/envs/hj_dqn/bin/python report.py
