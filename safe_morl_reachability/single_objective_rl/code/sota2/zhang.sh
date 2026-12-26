#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200|a100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=128G -t 06:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/logs/zhang_%j.out
# Zhang et al. multi-shot constrained DPO (their trainers/multi_shot_trainer.py through zhang_run.py) with the
# settings of their exec/multi_shot_trainer.sh: 4 iterations, warm start from the one-shot lambda, LoRA r 8 / alpha 16 /
# dropout 0.05, lr 5e-4 cosine, warm-up 100 steps, beta 0.1, paged_adamw_32bit, batch 7 x 5 (their 5 GPUs; here
# gradient accumulation 5 on one GPU), bf16. One GPU: training, the in-process vLLM engine (40% of the GPU) and the
# scorer (a subprocess) take turns.
# usage: sbatch -J zhang_<name> zhang.sh <rew> <budget> [<rew> <budget> ...]   (runs in turn; skips done)
B=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2
QWEN=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B
V=$B/envs/zhang/bin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline WANDB_PROJECT=constrained-llm-dpo
export TRITON_CACHE_DIR=$B/.triton VLLM_CACHE_ROOT=$B/.vllm_cache
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL/sota2
# the scorer must reproduce our evaluation (z and violation of an evaluated answer file) before it drives a dual step
[ -f $B/runs/.zscore_checked ] || { $HOME/.conda/envs/hj_dqn/bin/python zscore.py check srl_lag0_pku_help hb pku_help && touch $B/runs/.zscore_checked; } || exit 1
while [ $# -ge 2 ]; do
  rew=$1; d=$2; shift 2
  out=$B/runs/zhang_${rew}_d$d
  [ -f $out/done.json ] && { echo "$out done"; continue; }
  rm -rf $out/run
  echo "=== zhang $rew d=$d $(date +%H:%M)"
  $V/python zhang_run.py --z_rew $rew --z_budget $d --z_out $out --z_vllm_mem 0.4 \
      --if_resampling true --num_iterations 4 --is_warm_start true --is_peft_model false --faster_eval false \
      --model_name_or_path $QWEN --tokenizer_name $QWEN \
      --dataset_path $B/data/zhang_$rew/train.json --eval_dataset_path $B/data/zhang_val.json \
      --model_dtype bfloat16 --seed 42 --max_prompt_length 160 --max_length 128 \
      --learning_rate 5e-4 --beta 0.1 --num_train_epochs 4 --max_steps -1 \
      --per_device_train_batch_size 7 --per_device_eval_batch_size 7 --gradient_accumulation_steps 5 \
      --gradient_checkpointing true --save_strategy epoch --save_steps 300 --eval_strategy steps --eval_steps 500 \
      --logging_steps 50 --lora_r 8 --lora_alpha 16 --lora_dropout 0.05 --lr_scheduler_type cosine \
      --min_lr_rate 1e-4 --warmup_steps 100 --optimizer_type paged_adamw_32bit || exit 1
done
echo "=== all done $(date +%H:%M)"
