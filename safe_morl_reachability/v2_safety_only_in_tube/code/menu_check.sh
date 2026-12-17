#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu_test
#SBATCH --nodes=1 --ntasks=1 -c 4 --gres=gpu:1 --mem=40G -t 00:30:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec19_TopK/Dec20_MORL/v2/logs/menu_check_%j.out
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $HOME/Fall2026/Dec19_TopK/Dec20_MORL/v2 && exec $HOME/.conda/envs/hj_dqn/bin/python menu_check.py
