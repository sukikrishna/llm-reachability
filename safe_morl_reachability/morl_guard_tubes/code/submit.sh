#!/bin/bash
# Production: 3 worker slots on hankyang_lab, each a chain of LINKS jobs of 6 h (afterany), paced 1 s apart.
# usage: MS_GUARD=lg1b LINKS=3 bash submit.sh   (output run_${MS_GUARD}_g4; MS_GRACE default 4)
cd $HOME/Fall2026/Dec23_MORL_Safe
LINKS=${LINKS:-3}
export MS_GUARD=${MS_GUARD:-lg1b}
for s in s1 s2 s3; do
  prev=""
  for l in $(seq 1 $LINKS); do
    dep=${prev:+--dependency=afterany:$prev}
    prev=$(sbatch --parsable -J ms_${MS_GUARD}_$s $dep --export=ALL,MS_SLOT=$s,MS_GUARD=$MS_GUARD worker.sh)
    echo "$s link $l: $prev"
    sleep 1
  done
done
