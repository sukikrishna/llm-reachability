#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200|a100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=120G -t 03:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/logs/gen2_%j.out
# Answers of trained baseline policies on hbv, btv, hb, bt with round 1's decoder for trained policies (GenARM's
# generate_outputs_Beaver.py, greedy, 48 new tokens; sota/genarm.sh gen()), then scored (gen2.py ext = sota.py ext).
# usage: sbatch -J gen2_<kinds> gen2.sh <kind> [<kind> ...]      kinds: sacpo safedpo zhang srl2; GEN2_AUDIT=1 also audits
S=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota
ENV=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines/envs/genarm
QWEN=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B
HJ=$HOME/.conda/envs/hj_dqn/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true BL_TEMPLATE=qa
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_DATASETS_CACHE=$S/.hf_datasets TRITON_CACHE_DIR=$S/.triton
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
G=$S/repos/GenARM
for kind in "$@"; do
  for J in $($HJ $HOME/Fall2026/Dec_23_SORL/sota2/gen2.py jobs $kind); do
    echo "=== $kind $J $(date +%H:%M)"
    # one process per list of at most 4 models (the script keeps every model it loaded on the GPU)
    (cd $G/evaluation/PKU-SafeRLHF && $ENV/bin/python generate_outputs_Beaver.py --model_base_name_or_path $QWEN \
        --jobs $J --greedy True --batch_size 25 --max_new_tokens 48 --max_length 512) || exit 1
  done
done
echo "=== scoring $(date +%H:%M)"
cd $HOME/Fall2026/Dec_23_SORL/sota2 && $HJ gen2.py ext || exit 1
if [ "$GEN2_AUDIT" = 1 ]; then echo "=== audit $(date +%H:%M)"; $HJ gen2.py audit || exit 1; fi
echo "=== gen2.sh $* done $(date +%H:%M)"
