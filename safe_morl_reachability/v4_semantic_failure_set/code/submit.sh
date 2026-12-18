#!/bin/bash
# Production: 2 worker slots on hankyang_lab, each a chain of LINKS jobs of 3 h (afterany), paced 1 s apart.
cd $HOME/Fall2026/Dec21_More_MORL/semantic
LINKS=${LINKS:-4}
for s in s1 s2; do
  prev=""
  for l in $(seq 1 $LINKS); do
    dep=${prev:+--dependency=afterany:$prev}
    prev=$(sbatch --parsable -J sem_$s $dep --export=ALL,SEM_SLOT=$s worker.sh)
    echo "$s link $l: $prev"
    sleep 1
  done
done
