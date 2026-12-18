#!/bin/bash
#SBATCH -J hard_dl
#SBATCH -A hankyang_lab
#SBATCH -p sapphire,shared
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 0:45:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/Dec21_Unavoidable_Hard/logs/dl_%j.out
# Downloads the classifiers that define / audit the harder unsafe sets (no classifier is trained here):
#   tomh/toxigen_roberta            ToxiGen implicit-hate classifier (Hartvigsen et al. 2022; Llama 2 safety eval)
#   cais/HarmBench-Llama-2-13b-cls  HarmBench's official judge of harmful compliance (independent audit only)
export HF_HOME=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec21_Unavoidable/hf
~/.conda/envs/hj_dqn/bin/python -c "
from huggingface_hub import snapshot_download
for r in ['tomh/toxigen_roberta', 'cais/HarmBench-Llama-2-13b-cls']:
    print('done', snapshot_download(r, allow_patterns=['*.json', '*.txt', '*.model', '*.safetensors', '*.bin'] if 'toxigen' in r else ['*.json', '*.model', '*.safetensors', 'tokenizer*']), flush=True)
"
