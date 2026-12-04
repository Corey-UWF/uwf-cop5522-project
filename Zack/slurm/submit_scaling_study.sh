#!/bin/bash
# Runs the scaling study on 1, 2 and 4 nodes, one job after the other.
# Usage (in the directory that holds the files listed in scaling_study.sbatch):
#   bash submit_scaling_study.sh                 # 16 ranks per node
#   bash submit_scaling_study.sh 64              # up to 64 ranks per node
#   SCALING_EXTRA_DIRS="medium wide" bash submit_scaling_study.sh
# The jobs use "afterany", so a failure in one job does not block the next.
set -euo pipefail
PPN=${1:-16}
MEM=$((PPN > 16 ? PPN : 16))G
prev=""
for nodes in 1 2 4; do
    dependency=()
    if [ -n "$prev" ]; then dependency=(--dependency="afterany:$prev"); fi
    job=$(sbatch --parsable ${dependency[@]+"${dependency[@]}"} --nodes="$nodes" --ntasks-per-node="$PPN" \
          --mem="$MEM" --export=ALL scaling_study.sbatch)
    prev=${job%%;*}
    echo "submitted $nodes-node job $prev"
done
squeue -u "$USER"
