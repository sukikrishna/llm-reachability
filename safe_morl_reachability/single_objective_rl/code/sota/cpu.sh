#!/bin/bash
#SBATCH --account=hankyang_lab -p shared,sapphire,serial_requeue
#SBATCH --nodes=1 --ntasks=1 -c 4 --mem=96G -t 00:40:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota/logs/cpu_%j.out
# usage: sbatch -J <name> cpu.sh <script.py> [args]   (hj_dqn env, CPU only)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
cd $HOME/Fall2026/Dec_23_SORL/sota && exec $HOME/.conda/envs/hj_dqn/bin/python "$@"
