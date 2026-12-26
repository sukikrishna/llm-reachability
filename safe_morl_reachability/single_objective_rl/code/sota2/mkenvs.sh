#!/bin/bash
#SBATCH --account=hankyang_lab -p shared,sapphire
#SBATCH -c 4 --mem=24G -t 02:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2/logs/mkenvs_%j.out
# Environments for the second round of published baselines (each repository's own pins where it has them).
#   sacpo  : line/sacpo requirements.txt (torch 2.1.0+cu118, transformers 4.38.2, trl @ 4219cbf, accelerate 0.27.2,
#            datasets 2.17.1, peft 0.9.0); mlflow/openai/boto3 only serve their logging and GPT-4 evaluation: left out.
#   merge  : mergekit (P-SACPO's merge tool, run on their merge configs).
#   zhang  : botong516/Constrained-LLMs environment.yaml (torch 2.6.0, transformers >= 4.37, trl, peft, vllm,
#            deepspeed, unpinned): the trl/vllm pair whose VLLMClient(host, server_port, group_port) their code uses.
# usage: sbatch mkenvs.sh [sacpo] [merge] [zhang]
set -e
B=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/sota2
PY=/n/sw/Mambaforge-23.11.0-0/bin/python3
export PIP_CACHE_DIR=$B/.pipcache
mkdir -p $B/envs
for e in "${@:-sacpo merge zhang}"; do for env in $e; do
  echo "=== $env $(date +%H:%M)"
  V=$B/envs/$env
  [ -x $V/bin/python ] || $PY -m venv $V
  $V/bin/pip install -q -U pip wheel 2>&1 | tail -2
  case $env in
    sacpo)
      $V/bin/pip install -q torch==2.1.0+cu118 --find-links https://download.pytorch.org/whl/torch_stable.html 2>&1 | tail -3
      $V/bin/pip install -q accelerate==0.27.2 transformers==4.38.2 datasets==2.17.1 peft==0.9.0 numpy==1.26.4 \
          sentencepiece==0.2.0 python-dotenv==1.0.1 "git+https://github.com/huggingface/trl.git@4219cbfedcf27ef75754f87079c0d97b767f27f0" 2>&1 | tail -3
      $V/bin/python -c "import torch, transformers, trl, peft; print('sacpo env: torch', torch.__version__, 'transformers', transformers.__version__, 'trl', trl.__version__, 'peft', peft.__version__)" ;;
    merge)
      $V/bin/pip install -q mergekit 2>&1 | tail -3
      $V/bin/python -c "import mergekit, torch; print('merge env: torch', torch.__version__)"; ls $V/bin/mergekit-yaml ;;
    zhang)
      $V/bin/pip install -q torch==2.6.0 vllm==0.8.5 trl==0.17.0 transformers==4.51.3 peft==0.15.2 accelerate==1.6.0 \
          deepspeed bitsandbytes datasets scipy matplotlib wandb sentencepiece 2>&1 | tail -3
      $V/bin/python -c "import torch, transformers, trl, peft, vllm; print('zhang env: torch', torch.__version__, 'transformers', transformers.__version__, 'trl', trl.__version__, 'vllm', vllm.__version__)" ;;
  esac
done; done
echo "=== done $(date +%H:%M)"
