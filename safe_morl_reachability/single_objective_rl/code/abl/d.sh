#!/bin/bash
#SBATCH --account=hankyang_lab -p gpu,seas_gpu,gpu_requeue
#SBATCH --constraint="a100|h200|h100" --exclude=holygpu8a31105,holygpu8a12204,holygpu8a19[101-106,201-206,301-306,401-406,501-504],holygpu8a29[406,504-506],holygpu8a31[406,504-506]
#SBATCH --nodes=1 --ntasks=1 -c 8 --gres=gpu:1 --mem=120G -t 05:00:00
#SBATCH --requeue --open-mode=append
#SBATCH -o /n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL/abl/logs/d_%j.out
# Ablation part D: plain DPO (SACPO stage 1) and SafeDPO (margin 2, round 2's choice) trained on PKU-SafeRLHF-30K's
# human labels instead of our reward and guard labels (data: abl/prep_abl.py pku30k). Answers on hbv, btv, hb, bt with
# round 2's decoder (GenARM's generate_outputs_Beaver.py, greedy, 48 tokens) -> <LAB>/sota/gen/{sacpo_h,safedpo_d2}_pku30k,
# scored like every round-2 row (gen2.py ext: Qwen3Guard-Stream-4B prefix labels, every reward column).
# usage: sbatch -J abl_d d.sh
set -o pipefail
LAB=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec_23_SORL
S=$LAB/sota
B=$LAB/sota2
CODE=$HOME/Fall2026/Dec_23_SORL
HJ=$HOME/.conda/envs/hj_dqn/bin/python
ENV=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec23_MORL_Safe/baselines/envs/genarm
QWEN=/n/holylabs/LABS/manoharan_lab/Everyone/liucharles1717/Dec11_LLM_Reachability/models/Qwen2-1.5B
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "== $(date) $(hostname) job $SLURM_JOB_ID part D"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
STAGE1_ONLY=1 bash $CODE/sota2/sacpo.sh pku30k || exit 1
bash $CODE/sota2/sdpo.sh "pku30k 2" || exit 1
J=$($HJ - <<'EOF'
import sys, json
sys.path.insert(0, "/n/home03/liucharles1717/Fall2026/Dec_23_SORL/sota2")
import gen2
d = f"{gen2.B}/sacpo/pku30k/output/30K_helpful_dpo_safety/helpful_dpo_0.1"
r = f"{gen2.B}/runs/safedpo_d2_pku30k"
J = gen2.model_jobs("sacpo_h_pku30k", d, {"mode": "sacpo", "rew": "pku30k", "path": d, "stage": "helpfulness DPO",
                                          "beta": 0.1, "labels": "PKU-SafeRLHF-30K (human)"})
J += gen2.model_jobs("safedpo_d2_pku30k", gen2.hfold(r), {"mode": "safedpo", "labels": "PKU-SafeRLHF-30K (human)",
                                                          **json.load(open(f"{r}/done.json"))})
J = [j for j in J if not __import__("os").path.exists(j["out"])]
p = f"{gen2.GEN}/jobs_abl_d.json"
json.dump(J, open(p, "w"), indent=1)
print(p, len(J))
EOF
) || exit 1
echo "=== generation: $J $(date +%H:%M)"
set -- $J
if [ "$2" -gt 0 ]; then
  export WANDB_MODE=disabled WANDB_DISABLED=true BL_TEMPLATE=qa HF_DATASETS_CACHE=$S/.hf_datasets TRITON_CACHE_DIR=$S/.triton
  (cd $S/repos/GenARM/evaluation/PKU-SafeRLHF && $ENV/bin/python generate_outputs_Beaver.py --model_base_name_or_path $QWEN \
      --jobs $1 --greedy True --batch_size 25 --max_new_tokens 48 --max_length 512) || exit 1
fi
echo "=== scoring $(date +%H:%M)"
cd $CODE/sota2 && $HJ gen2.py ext sacpo_h_pku30k safedpo_d2_pku30k || exit 1
echo "== part D done $(date +%H:%M)"
