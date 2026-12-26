#!/bin/bash
# Production launch of the ablations (tkx.py): 4 slots on hankyang GPUs, each a 6 h job + one afterany follow-up link.
cd /n/home03/liucharles1717/Fall2026/Dec23_TopK_Filters
TASKS=g_hb_free:l_hb_free:g_hb_none:l_hb_none:g_bt_eos:l_bt_eos:g_bt_none:l_bt_none:g_bt_eosp:l_bt_eosp:g_bt_free:l_bt_free
for s in x1 x2 x3 x4; do
  a=$(sbatch --parsable -J tkx_$s -t 6:00:00 --export=ALL,TK_SLOT=$s,TK_TASKS=$TASKS,TK_TLIMIT=21000 worker_abl.sh)
  sleep 1
  b=$(sbatch --parsable -J tkx_${s}b -t 6:00:00 --dependency=afterany:$a --export=ALL,TK_SLOT=$s,TK_TASKS=$TASKS,TK_TLIMIT=21000 worker_abl.sh)
  sleep 1
  echo "slot $s: $a -> $b"
done
