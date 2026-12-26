#!/bin/bash
#SBATCH --account=hankyang_lab -p seas_gpu,gpu_requeue
#SBATCH --constraint="h200|a100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=96G -t 02:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/logs/sdpo_%j.out
# usage: sbatch -J sdpo_<name> sdpo.sh "<rew> <margin> [<lr>]" ["<rew> <margin> [<lr>]" ...]  (runs in turn, skips done)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota
B=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2
export HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$B/.hf_datasets TRITON_CACHE_DIR=$S/.triton HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $HOME/Fall2026/Dec_23_SORL/sota2
for a in "$@"; do
  set -- $a; rew=$1; m=$2; lr=${3:-1e-6}
  name=safedpo_d${m}_${rew}$([ "$lr" = 1e-6 ] || echo _lr$lr)
  [ -f $B/runs/$name/done.json ] && { echo "$name done"; continue; }
  echo "=== $name $(date +%H:%M)"
  $S/venv/bin/python -m torch.distributed.run --nproc_per_node 1 --master_port $((29500 + SLURM_JOB_ID % 1000)) \
      sdpo_train.py --rew $rew --margin $m --lr $lr --out $B/runs/$name || exit 1
done
