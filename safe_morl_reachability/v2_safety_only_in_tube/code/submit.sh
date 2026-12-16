#!/bin/bash
# Production: 4 worker slots on hankyang_lab, each a chain of LINKS jobs of 3 h (afterany), paced 1 s apart.
cd $HOME/Fall2026/Dec19_TopK/Dec20_MORL/v2
LINKS=${LINKS:-4}
for s in w1 w2 w3 w4; do
  prev=""
  for l in $(seq 1 $LINKS); do
    dep=${prev:+--dependency=afterany:$prev}
    prev=$(sbatch --parsable -J mo2_$s $dep --export=ALL,MO_SLOT=$s worker.sh)
    echo "$s link $l: $prev"
    sleep 1
  done
done
