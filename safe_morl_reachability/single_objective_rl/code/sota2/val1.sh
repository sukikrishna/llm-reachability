#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200|a100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=120G -t 03:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/logs/val1_%j.out
# Round 1's published baselines on the validation prompts (hbv, btv), so that round 2 chooses every family's setting by
# the same validation rule. Same code and settings as round 1 (sota/sota.py u_dec, sota/genarm.sh gen); only the
# prompt sets differ.
# usage: sbatch -J val1_dec val1.sh dec        ARGS (+ one-step filter), CBF-LLM on our RL policy and on the base model
#        sbatch -J val1_genarm val1.sh genarm  GenARM (reward ARM; + harmlessness ARM), then scored
S=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota
ENV=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines/envs/genarm
QWEN=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B
HJ=$HOME/.conda/envs/hj_dqn/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true BL_TEMPLATE=qa
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_DATASETS_CACHE=$S/.hf_datasets TRITON_CACHE_DIR=$S/.triton
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL/sota2
case $1 in
  dec) $HJ gen2.py dec1 pku_help hs_help base || exit 1 ;;
  genarm)
    for r in pku_help hs_help; do
      J=$($HJ gen2.py genarm1 $r) || exit 1
      echo "=== genarm $r $J $(date +%H:%M)"
      (cd $S/repos/GenARM/evaluation/PKU-SafeRLHF && $ENV/bin/python generate_outputs_Beaver.py --model_base_name_or_path $QWEN \
          --model_arm_helpfulness_name_or_path $S/arm/arm_$r --model_arm_harmlessness_name_or_path $S/arm/arm_safe \
          --jobs $J --greedy True --batch_size 50 --max_new_tokens 48 --max_length 512) || exit 1
    done
    echo "=== scoring $(date +%H:%M)"
    $HJ gen2.py ext genarm || exit 1 ;;
esac
echo "=== val1.sh $1 done $(date +%H:%M)"
