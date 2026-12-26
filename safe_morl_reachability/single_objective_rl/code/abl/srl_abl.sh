#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200" --exclude=holygpu8a31105,holygpu8a12204
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=160G -t 05:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/abl/logs/srl_%j.out
# Safe RLHF (PPO-Lag, the repository's trainer through sota/srl_train.py) in ablation part B or C (abl/srl_abl.py).
# usage: sbatch -J srlabl_<abl> --export=ALL,ABL=<xargs|bcost> srl_abl.sh <threshold> <lambda_max> <name>
#        -> <LAB>/abl/runs/srl_<name>_<args|bcost>   (2 epochs, as every round-2 Safe RLHF run)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota
A=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/abl
export HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$S/.hf_datasets TRITON_CACHE_DIR=$S/.triton HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
thr=$1; lm=$2; name=$3
tag=$([ "$ABL" = xargs ] && echo args || echo bcost)
out=$A/runs/srl_${name}_${tag}
[ -f $out/done.json ] && { echo "$out done"; exit 0; }
mkdir -p $A/runs
echo "== $(date) ABL=$ABL threshold $thr lambda_max $lm -> $out"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL/abl && exec $S/venv/bin/python -m torch.distributed.run --nproc_per_node 1 \
    --master_port $((29500 + SLURM_JOB_ID % 1000)) srl_abl.py --algo ppo_lag --rew pku_help --threshold $thr \
    --lambda_max $lm --epochs 2 --out $out
