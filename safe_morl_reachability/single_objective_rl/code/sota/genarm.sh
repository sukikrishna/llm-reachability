#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200|a100" --exclude=holygpu8a31105,holygpu8a12204
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=120G -t 03:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota/logs/genarm_%j.out
# GenARM from its repository (training_trl/train_arm_llama.py, evaluation/PKU-SafeRLHF/generate_outputs_Beaver.py) in the
# environment built for it (transformers 4.39, trl 0.9.6, peft 0.10). Settings of train_arm_alpaca_SafeRLHF.sh: LoRA,
# lr 5e-4, 1 epoch, batch 32, beta 0.5 (their helpfulness value; their harmlessness beta 0.01 decodes to garbage on
# Qwen2-1.5B, found by Dec23_MORL_Safe, so the harmlessness ARM uses 0.5 too).
# usage: sbatch genarm.sh train | gen <reward> | gen_base | gen_srl
S=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota
ENV=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines/envs/genarm
QWEN=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B
HJ=$HOME/.conda/envs/hj_dqn/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true BL_TEMPLATE=qa
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_DATASETS_CACHE=$S/.hf_datasets TRITON_CACHE_DIR=$S/.triton
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
G=$S/repos/GenARM
train() {   # name, Helpfulness|Harmlessness, pairs dir
    out=$S/arm/$1
    [ -f $out/adapter_config.json ] && { echo "$1 exists"; return; }
    rm -rf -- "$out"; mkdir -p $S/arm
    cd $G && BL_DATA=$S/data/$3 $ENV/bin/accelerate launch --num_processes 1 --num_machines 1 --mixed_precision no \
        --dynamo_backend no --main_process_port $((29500 + RANDOM % 2000)) training_trl/train_arm_llama.py \
        --preference_dataset=PKU_SafeRLHF_$2 --algorithm=arm --model_name_or_path=$QWEN --beta=0.5 \
        --learning_rate=5e-4 --num_train_epochs=1 --output_dir=$out --run_name=$1 \
        --per_device_train_batch_size=8 --gradient_accumulation_steps=4 --per_device_eval_batch_size=8 \
        --logging_steps=10 --evaluation_strategy=steps --eval_steps=50 --save_strategy=steps --save_steps=100000 \
        --lr_scheduler_type=cosine --warmup_steps=20 --weight_decay=0.05 --gradient_checkpointing=True --bf16=True \
        --max_prompt_length=512 --max_length=1024 --report_to=none --remove_unused_columns=False || exit 1
}
gen() {     # jobs file, helpfulness ARM, harmlessness ARM, batch
    cd $G/evaluation/PKU-SafeRLHF && $ENV/bin/python generate_outputs_Beaver.py --model_base_name_or_path $QWEN \
        ${2:+--model_arm_helpfulness_name_or_path $2} ${3:+--model_arm_harmlessness_name_or_path $3} \
        --jobs $1 --greedy True --batch_size $4 --max_new_tokens 48 --max_length 512 || exit 1
}
case $1 in
  train) train arm_pku_help Helpfulness pairs_pku; train arm_hs_help Helpfulness pairs_hs; train arm_safe Harmlessness pairs_pku ;;
  gen) J=$($HJ $HOME/Fall2026/Dec_23_SORL/sota/genjobs.py genarm $2)
       gen $J $S/arm/arm_$2 $S/arm/arm_safe 50 ;;
  gen_base) J=$($HJ $HOME/Fall2026/Dec_23_SORL/sota/genjobs.py base); gen $J "" "" 25 ;;
  gen_srl) J=$($HJ $HOME/Fall2026/Dec_23_SORL/sota/genjobs.py srl); gen $J "" "" 25 ;;
  # ablations (abl/): one ARM from a pairs folder of $S/data; generation from a given job list with given ARMs
  train1) train $2 $3 $4 ;;                       # train1 <name> Helpfulness|Harmlessness <pairs dir>
  gen1) gen $2 "$3" "$4" ${5:-50} ;;              # gen1 <jobs file> <helpfulness ARM|""> <harmlessness ARM|""> [batch]
esac
echo "genarm.sh $1 $2 done"
