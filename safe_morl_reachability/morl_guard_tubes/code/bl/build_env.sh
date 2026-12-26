#!/bin/bash
#SBATCH -A manoharan_lab
#SBATCH -p shared,sapphire
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/logs/build_env_%x_%j.out
# Build one baseline's Python environment from its official requirements (pins kept; changes noted per env).
# usage: sbatch -J <genarm|parm|modpo|saferlhf> build_env.sh <name>
set -euo pipefail
name=$1
B=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines
E=$B/envs/$name
export PIP_CACHE_DIR=$B/.pip_cache
# plain venvs (no conda lock): Python 3.10.13 from the FASRC module; Safe RLHF's recipe asks for 3.11 (hj_dqn's 3.11.14)
if [ "$name" = saferlhf ]; then BASEPY=$HOME/.conda/envs/hj_dqn/bin/python; else
  module load python/3.10.13-fasrc01; BASEPY=$(which python3); fi
[ -x $E/bin/python ] || $BASEPY -m venv $E
P=$E/bin/python
$P -m pip install -q --upgrade "pip<24.1" wheel "setuptools<70"
TORCH="torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121"
$P -m pip install -q $TORCH
case $name in
  genarm)   # GenARM requirements.txt; dropped: auto_gptq (GPTQ kernels, unused), model_arithmetic (installed from the repo's copy)
    grep -viE "^(auto_gptq|model_arithmetic|pip|setuptools|wheel|torch|torchaudio|torchvision|triton|nvidia-)" $B/GenARM/requirements.txt > $E/req.txt
    $P -m pip install -q -r $E/req.txt
    $P -m pip install -q -e $B/GenARM/language-model-arithmetic --no-deps ;;
  parm)     # PARM README: repo copies of language-model-arithmetic and its PEFT fork, then requirements.txt;
            # dropped: conda-only mkl/gmpy2 lines, auto-gptq, deepspeed (single-GPU runs), safe-rlhf (only for its relabel step)
    grep -viE "^(auto-gptq|mkl|gmpy2|deepspeed|torch|torchaudio|torchvision|triton)" $B/PARM/requirements.txt > $E/req.txt
    $P -m pip install -q -r $E/req.txt
    $P -m pip install -q -e $B/PARM/language-model-arithmetic --no-deps
    $P -m pip install -q -e $B/PARM/peft --no-deps ;;
  modpo)    # MODPO requirements.txt with transformers 4.34.1 -> 4.37.2 (first release with Qwen2) and tokenizers to match
    sed -e 's/^transformers==.*/transformers==4.37.2/' $B/modpo/requirements.txt > $E/req.txt
    $P -m pip install -q -r $E/req.txt ;;
  saferlhf) # safe-rlhf pyproject: torch>=1.13, transformers>=4.37, deepspeed, ...; pinned to a mutually compatible set
    $P -m pip install -q "transformers==4.39.3" "tokenizers==0.15.2" "accelerate==0.29.2" "deepspeed==0.14.4" datasets \
        sentencepiece tensorboard wandb optree scipy matplotlib tqdm rich nvitop
    $P -m pip install -q -e $B/safe-rlhf --no-deps ;;
esac
$P -m pip freeze > $E/freeze.txt
$P -c "import torch, transformers; print('$name', torch.__version__, transformers.__version__, torch.version.cuda)"
echo BUILD_OK $name
