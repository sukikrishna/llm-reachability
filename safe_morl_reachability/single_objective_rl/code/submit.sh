#!/bin/bash
# Production: 3 worker slots on hankyang_lab, each a chain of LINKS jobs of 4 h (afterany), paced 1 s apart.
cd $HOME/Fall2026/Dec_23_SORL
LINKS=${LINKS:-4}
for s in s1 s2 s3; do
  prev=""
  for l in $(seq 1 $LINKS); do
    dep=${prev:+--dependency=afterany:$prev}
    prev=$(sbatch --parsable -J so_$s $dep --export=ALL,SO_SLOT=$s worker.sh)
    echo "$s link $l: $prev"
    sleep 1
  done
done
