#!/bin/bash
# Queue chained GPU workers for one task: submit.sh <task> [workers] [slots] [hours]
# Each worker is a chain of `slots` jobs (the next starts when the previous ends, however it ends), so a run
# survives a dropped session or a requeue. Workers of the same task share the plan through hard.py's file queue.
set -e
TASK=${1:-harm}; W=${2:-2}; SLOTS=${3:-2}; H=${4:-6}
cd "$(dirname "$0")"
for w in $(seq 1 $W); do
  dep=""
  for s in $(seq 1 $SLOTS); do
    id=$(sbatch --parsable $dep -J hd_${TASK}_w${w} -t ${H}:00:00 \
         --export=ALL,HD_TASK=$TASK,HD_SLOT=${TASK}_w${w} hard.sh)
    echo "$TASK worker $w slot $s: job $id"
    dep="--dependency=afterany:$id"
    sleep 1
  done
done
