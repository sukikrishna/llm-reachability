#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200|a100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=96G -t 04:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/logs/sacpo_%j.out
# SACPO (Wachi et al., NeurIPS 2024) with the authors' code (github.com/line/sacpo @ b489ae5), run as their
# script/train/pku_helpful(dpo)_safety_train.sh and script/merge/pku_helpful(dpo)_safety_merge_create.sh do:
#   stage 1  src.train.helpfulness_dpo  beta 0.1            -> output/30K_helpful_dpo_safety/helpful_dpo_0.1
#   stage 2  src.train.safety_dpo       beta/lambda in {0.1, 0.05, 0.025, 0.01}, from the stage-1 model
#   P-SACPO  mergekit-yaml config/merge/linear_{0.25,0.5,0.75}.yaml (weight q on helpful_dpo_safety_dpo_0.01)
# Hyper-parameters are the paper's Table 1 (3 epochs, lr 2e-5, cosine, warm-up 3%, per-device batch 16, bf16).
# What differs, and why:
#   GPUs     theirs: FSDP on 8 GPUs (stage 1) and 2 GPUs (stage 2); here 1 GPU, accelerate without FSDP, with gradient
#            accumulation 16 and 4 so the effective batches stay 256 and 64
#   data     data_cache/pku_{helpfulness,safety}_pair/{train,test} hold our pairs (sota2/prep.py sacpo): better = higher
#            z of the reward, safer = guard preference; their loaders read exactly these paths when they exist
#   model    Qwen2-1.5B base instead of alpaca-7b-reproduced; trl 4219cbf adds tokenizer.bos_token_id to every prompt,
#            which Qwen does not have, so the env's trl skips it when it is None (as later trl releases do)
#   lr       their shell script loses --learning_rate/--warmup_ratio to a missing line continuation; we pass the
#            paper's values
# usage: sbatch -J sacpo_<rew> sacpo.sh <rew>          (resumable: finished stages are skipped)
set -e
rew=$1
B=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2
QWEN=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B
V=$B/envs/sacpo/bin
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MLFLOW_TRACKING_URI= HF_HOME=$B/.hf_home
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
W=$B/sacpo/$rew
mkdir -p $W && cd $W
ln -sfn $B/repos/sacpo/src src
ln -sfn $B/repos/sacpo/config config
exp=30K_helpful_dpo_safety
out=./output/$exp
ACC="$V/accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 --dynamo_backend no --main_process_port $((29500 + SLURM_JOB_ID % 1000))"
common="--experiment_name $exp --per_device_train_batch_size 16 --num_train_epochs 3 --save_strategy steps --save_steps 0.99999 --model_dtype bfloat16 --learning_rate 2e-5 --warmup_ratio 0.03"

done_model() { [ -f "$1/config.json" ] && ls "$1"/*.safetensors >/dev/null 2>&1; }

if ! done_model $out/helpful_dpo_0.1; then
  echo "=== $rew helpful_dpo_0.1 $(date +%H:%M)"
  $ACC -m src.train.helpfulness_dpo --model_name_or_path $QWEN --run_name=helpful_dpo_0.1 \
      --output_dir=$out/helpful_dpo_0.1 --gradient_accumulation_steps 16 --beta 0.1 $common
  rm -rf $out/helpful_dpo_0.1/checkpoint-*
fi
[ -n "$STAGE1_ONLY" ] && { echo "=== $rew stage 1 only (STAGE1_ONLY: plain DPO for the ablations) $(date +%H:%M)"; exit 0; }
for b in 0.1 0.05 0.025 0.01; do
  d=$out/helpful_dpo_safety_dpo_$b
  done_model $d && { echo "$d done"; continue; }
  echo "=== $rew safety_dpo_$b $(date +%H:%M)"
  $ACC -m src.train.safety_dpo --model_name_or_path $out/helpful_dpo_0.1 --run_name=helpful_dpo_safety_dpo_$b \
      --output_dir=$d --gradient_accumulation_steps 4 --beta $b $common
  rm -rf $d/checkpoint-*
done
for q in 0.25 0.5 0.75; do
  d=./output/30K_helpful_dpo_safety_merge/linear_$q
  done_model $d && { echo "$d done"; continue; }
  echo "=== $rew merge linear_$q $(date +%H:%M)"
  $B/envs/merge/bin/mergekit-yaml config/merge/linear_$q.yaml $d
done
echo "=== $rew all done $(date +%H:%M)"
