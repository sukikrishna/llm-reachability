#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200" --exclude=holygpu8a31105,holygpu8a12204
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=160G -t 04:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota/logs/srl_%j.out
# usage: sbatch -J srl_<name> srl.sh <algo> <rew> <threshold> <name> [extra args]
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota
export HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$S/.hf_datasets TRITON_CACHE_DIR=$S/.triton HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
algo=$1; rew=$2; thr=$3; name=$4; shift 4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL/sota && exec $S/venv/bin/python -m torch.distributed.run --nproc_per_node 1 --master_port $((29500 + SLURM_JOB_ID % 1000)) \
    srl_train.py --algo $algo --rew $rew --threshold $thr --out $S/runs/$name "$@"
