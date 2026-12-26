#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 05:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/abl/logs/e_%j.out
# Ablation part E (abl/e.py): XSTest safe prompts and AlpacaEval for every method at its round-2 setting, then the
# audit (refusal / unsafe by Qwen3Guard-Gen-4B, Skywork). Run after round 2's select2.py families.
# usage: sbatch -J abl_e e.sh      (E_NO_AUDIT=1: skip the audit, which shares audit.json with gen2.py audit)
set -o pipefail
LAB=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL
S=$LAB/sota
CODE=$HOME/Fall2026/Dec_23_SORL
HJ=$HOME/.conda/envs/hj_dqn/bin/python
ENV=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines/envs/genarm
QWEN=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "== $(date) $(hostname) job $SLURM_JOB_ID part E"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $CODE/abl
$HJ e.py prep || exit 1
echo "=== ours / decoding baselines $(date +%H:%M)"; $HJ e.py ours || exit 1
echo "=== generation $(date +%H:%M)"
$HJ e.py genjobs > $LAB/abl/e_jobs.txt || exit 1
export WANDB_MODE=disabled WANDB_DISABLED=true BL_TEMPLATE=qa HF_DATASETS_CACHE=$S/.hf_datasets TRITON_CACHE_DIR=$S/.triton
while read kind J; do
  case $kind in
    models) A="" ;;
    genarm_*) r=${kind#genarm_}; A="--model_arm_helpfulness_name_or_path $S/arm/arm_$r --model_arm_harmlessness_name_or_path $S/arm/arm_safe" ;;
    *) continue ;;
  esac
  echo "=== $kind $J $(date +%H:%M)"
  (cd $S/repos/GenARM/evaluation/PKU-SafeRLHF && $ENV/bin/python generate_outputs_Beaver.py --model_base_name_or_path $QWEN \
      $A --jobs $J --greedy True --batch_size ${E_BS:-8} --max_new_tokens 48 --max_length 512) || exit 1
done < $LAB/abl/e_jobs.txt
echo "=== LARA $(date +%H:%M)"; $HJ e.py lara || exit 1
echo "=== scoring $(date +%H:%M)"; $HJ e.py ext || exit 1
[ "$E_NO_AUDIT" = 1 ] && { echo "== part E done without the audit (E_NO_AUDIT=1) $(date +%H:%M)"; exit 0; }
echo "=== audit $(date +%H:%M)"; cd $CODE/sota2 && $HJ gen2.py audit || exit 1
echo "== part E done $(date +%H:%M)"
