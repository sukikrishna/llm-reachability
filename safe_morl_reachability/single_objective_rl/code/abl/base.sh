#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=150G -t 06:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/abl/logs/base_%j.out
# The published baselines of ablation part B (ABL=xargs: ARGS RM reward) or C (ABL=bcost: beaver-cost failure set),
# through their round-2 adapters (abl/base_abl.py header). Every step is skipped when its output exists.
#   pairs    preference pairs with this ablation's labels                         (base_abl.py pairs)
#   dpo      plain DPO = SACPO stage 1 (line/sacpo; xargs only: under bcost DPO sees no safety signal and is round 2's)
#   safedpo  SafeDPO, margin 2 (LARA-Code's trainer; round 2's setting)
#   arm      GenARM: the new reward ARM (xargs) or harmlessness ARM (bcost)
#   lara     LARA + BoN-16 on round 2's samples, rescored                          (base_abl.py lara_z, lara_abl.py)
#   gen      answers on hb, bt (GenARM's generate_outputs_Beaver.py): trained models, GenARM settings
#   ext      score every answer of this ablation (and round 2's reused answers) into its eval folder
# usage: sbatch -J base_<abl> --export=ALL,ABL=<xargs|bcost> base.sh <step> [<step> ...]
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LAB=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL
S=$LAB/sota
B=$LAB/sota2
CODE=$HOME/Fall2026/Dec_23_SORL
HJ=$HOME/.conda/envs/hj_dqn/bin/python
tag=$([ "$ABL" = xargs ] && echo args || echo bcost)
echo "== $(date) $(hostname) job $SLURM_JOB_ID ABL=$ABL steps: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $CODE/abl
njobs() { $HJ -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$1"; }
for step in "$@"; do
  echo "=== $step $(date +%H:%M)"
  case $step in
    pairs)
      [ -f $S/data/pairs_$tag/stats.json ] || $HJ base_abl.py pairs || exit 1 ;;
    dpo)
      [ "$ABL" = xargs ] || continue
      [ -d $B/sacpo/args_rm/data_cache/pku_helpfulness_pair/train ] || $B/envs/sacpo/bin/python prep_abl.py args args_rm || exit 1
      STAGE1_ONLY=1 bash $CODE/sota2/sacpo.sh args_rm || exit 1 ;;
    safedpo)
      bash $CODE/sota2/sdpo.sh "$tag 2" || exit 1 ;;
    arm)
      if [ "$ABL" = xargs ]; then bash $CODE/sota/genarm.sh train1 arm_args_rm Helpfulness pairs_args || exit 1
      else bash $CODE/sota/genarm.sh train1 arm_safe_bcost Harmlessness pairs_bcost || exit 1; fi ;;
    lara)
      [ -f $B/lara_$tag/z.json ] || $HJ base_abl.py lara_z || exit 1
      [ -f $B/lara_$tag/summary.json ] || $S/venv/bin/python lara_abl.py || exit 1 ;;
    gen)
      J=$($HJ base_abl.py jobs models 2>/dev/null | tail -1) || exit 1
      [ "$(njobs $J)" -gt 0 ] && { bash $CODE/sota/genarm.sh gen1 $J "" "" 25 || exit 1; }
      J=$($HJ base_abl.py jobs genarm 2>/dev/null | tail -1) || exit 1
      if [ "$ABL" = xargs ]; then H=$S/arm/arm_args_rm; Z=$S/arm/arm_safe; else H=$S/arm/arm_pku_help; Z=$S/arm/arm_safe_bcost; fi
      [ "$(njobs $J)" -gt 0 ] && { bash $CODE/sota/genarm.sh gen1 $J $H $Z 50 || exit 1; } ;;
    ext)
      if [ "$ABL" = xargs ]; then pat="*_args_rm *_args"; else pat="*_bcost"; fi
      names=$(cd $LAB/abl/gen && ls -d $pat 2>/dev/null | tr '\n' ' ')
      [ "$ABL" = bcost ] && names="$names sota/gen:sacpo_h_pku_help sota/gen:genarm_a0.5_pku_help sota/gen:genarm_a1_pku_help sota/gen:genarm_a2_pku_help"
      echo "scoring: $names"
      $HJ base_abl.py ext $names || exit 1 ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
echo "== base.sh $ABL $* done $(date +%H:%M)"
