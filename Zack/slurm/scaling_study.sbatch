#!/bin/bash
# Scaling study of the node-shared and scalable MPI programs on Expanse.
#
# One job = one node count. Submit with the node count you want:
#   sbatch --nodes=1 --ntasks-per-node=16 scaling_study.sbatch
# or run 1, 2 and 4 nodes one after the other with submit_scaling_study.sh.
#
# Files needed in the submit directory (the same flat layout as the other jobs):
#   mpi_scalable.c  mpi_nodeshared.c  mpi_nodeshared_spec.c  mpi_nodeshared_proposal.c
#   network_probe.c  scaling_study.py
#   validate_large_outputs.py  sequential-v21  large-inputs/  reverse-inputs/
# Optional larger inputs from the hw3 generator: scaling-inputs/<name>/
#   (regular-A.csr clustered-strong-A.csr X.dense W.dense), named in SCALING_EXTRA_DIRS.
#
# Settings (all optional, pass with --export=ALL,NAME=value):
#   SCALING_VARIANTS    default "nodeshared nodeshared-spec nodeshared-proposal scalable scalable-cost scalable-equal scalable-dist"
#                       (also available: scalable-nnz). "scalable" uses the I/O-aware partition.
#   SCALING_DATASETS    default "regular_AXW clustered_AXW regular_AX_W clustered_AX_W"
#   SCALING_EXTRA_DIRS  default "" (for example "medium large wide")
#   SCALING_RANKS       default: 1 node -> powers of two up to ntasks-per-node;
#                       several nodes -> nodes x (4, 8, ... ntasks-per-node ranks per node)
#   SCALING_REPS        default 10      SCALING_WARMUPS  default 2
#SBATCH --job-name=scaling-study
#SBATCH --account=fsu125
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --mem=16G
#SBATCH --output=scaling-%j.out
#SBATCH --error=scaling-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load cpu/0.17.3b
module load gcc/10.2.0/npcyll4
module load openmpi/4.1.1
module load openblas/0.3.18
module load slurm/expanse/23.02.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset OPENBLAS_CORETYPE || true   # Expanse is AMD Zen: do not force an Intel core type

NODES=$SLURM_JOB_NUM_NODES
PPN=${SLURM_NTASKS_PER_NODE:-16}
VARIANTS=${SCALING_VARIANTS:-"nodeshared nodeshared-spec nodeshared-proposal scalable scalable-cost scalable-equal scalable-dist"}
DATASETS=${SCALING_DATASETS:-"regular_AXW clustered_AXW regular_AX_W clustered_AX_W"}
EXTRA_DIRS=${SCALING_EXTRA_DIRS:-""}
REPS=${SCALING_REPS:-10}
WARMUPS=${SCALING_WARMUPS:-2}

for f in mpi_scalable.c mpi_nodeshared.c mpi_nodeshared_spec.c mpi_nodeshared_proposal.c \
    network_probe.c scaling_study.py validate_large_outputs.py sequential-v21; do
    test -f "$f" || { echo "Missing $f" >&2; exit 1; }
done
OPENBLAS_SO=$(ldd ./sequential-v21 | awk '/libopenblas.so.0/ {print $3; exit}')
test -f "$OPENBLAS_SO"
OPENBLAS_LIB=$(dirname "$OPENBLAS_SO")
BUILD_DIR="$PWD/expanse-build-scaling-${SLURM_JOB_ID}"
mkdir -p "$BUILD_DIR" expanse-benchmarks
for program in mpi_scalable mpi_nodeshared mpi_nodeshared_spec mpi_nodeshared_proposal; do
    mpicc -O3 -Wall -Wextra -std=c11 -o "$BUILD_DIR/$program" "$program.c" \
        -L"$OPENBLAS_LIB" -Wl,-rpath,"$OPENBLAS_LIB" -lopenblas -lm
done
mpicc -O3 -Wall -Wextra -std=c11 -o "$BUILD_DIR/network_probe" network_probe.c
sha256sum mpi_scalable.c mpi_nodeshared.c mpi_nodeshared_spec.c mpi_nodeshared_proposal.c \
    network_probe.c scaling_study.py > "expanse-benchmarks/scaling-sources-${SLURM_JOB_ID}.sha256"

echo "== Network probe (one rank per node)"
if [ "$NODES" -gt 1 ]; then
    mpirun --map-by ppr:1:node -np "$NODES" "$BUILD_DIR/network_probe" || echo "probe failed (continuing)"
else
    echo "single node: skipped"
fi
echo "== Open MPI"; ompi_info | grep -i -E "Open MPI:|btl|pml|osc" | head -20 || true

# Variants: name=executable[@settings].
VARIANT_ARGS=()
for v in $VARIANTS; do
    case "$v" in
        nodeshared)       VARIANT_ARGS+=(--variant "nodeshared=$BUILD_DIR/mpi_nodeshared") ;;
        nodeshared-spec)  VARIANT_ARGS+=(--variant "nodeshared-spec=$BUILD_DIR/mpi_nodeshared_spec") ;;
        nodeshared-proposal) VARIANT_ARGS+=(--variant "nodeshared-proposal=$BUILD_DIR/mpi_nodeshared_proposal") ;;
        scalable)         VARIANT_ARGS+=(--variant "scalable=$BUILD_DIR/mpi_scalable") ;;
        scalable-dist)    VARIANT_ARGS+=(--variant "scalable-dist=$BUILD_DIR/mpi_scalable@SCALE_XW=distribute") ;;
        scalable-cost)    VARIANT_ARGS+=(--variant "scalable-cost=$BUILD_DIR/mpi_scalable@SCALE_PARTITION=cost") ;;
        scalable-equal)   VARIANT_ARGS+=(--variant "scalable-equal=$BUILD_DIR/mpi_scalable@SCALE_PARTITION=equal") ;;
        scalable-nnz)     VARIANT_ARGS+=(--variant "scalable-nnz=$BUILD_DIR/mpi_scalable@SCALE_PARTITION=nnz") ;;
        *) echo "Unknown variant $v" >&2; exit 1 ;;
    esac
done

# Datasets: the four standard workloads, plus optional larger inputs (A(XW) shapes).
L=large-inputs
R=reverse-inputs
DATASET_ARGS=()
for d in $DATASETS; do
    case "$d" in
        regular_AXW)    DATASET_ARGS+=(--dataset "$d" "$L/regular-A.csr" "$L/X.dense" "$L/W.dense") ;;
        clustered_AXW)  DATASET_ARGS+=(--dataset "$d" "$L/clustered-strong-A.csr" "$L/X.dense" "$L/W.dense") ;;
        regular_AX_W)   DATASET_ARGS+=(--dataset "$d" "$L/regular-A.csr" "$R/X.dense" "$R/W.dense") ;;
        clustered_AX_W) DATASET_ARGS+=(--dataset "$d" "$L/clustered-strong-A.csr" "$R/X.dense" "$R/W.dense") ;;
        *) echo "Unknown dataset $d" >&2; exit 1 ;;
    esac
done
for dir in $EXTRA_DIRS; do
    S="scaling-inputs/$dir"
    test -d "$S" || { echo "Missing $S" >&2; exit 1; }
    DATASET_ARGS+=(--dataset "${dir}_regular" "$S/regular-A.csr" "$S/X.dense" "$S/W.dense")
    DATASET_ARGS+=(--dataset "${dir}_clustered" "$S/clustered-strong-A.csr" "$S/X.dense" "$S/W.dense")
done

# Ranks.
if [ -n "${SCALING_RANKS:-}" ]; then
    RANKS=$SCALING_RANKS
elif [ "$NODES" -eq 1 ]; then
    RANKS=""; for ((r = 1; r <= PPN; r *= 2)); do RANKS="$RANKS $r"; done
else
    RANKS=""; for ((p = 4; p <= PPN; p *= 2)); do RANKS="$RANKS $((NODES * p))"; done
fi
echo "== Nodes=$NODES ranks: $RANKS  variants: $VARIANTS"

python3 scaling_study.py \
    --reference ./sequential-v21 --nodes "$NODES" --ranks $RANKS \
    --repetitions "$REPS" --warmups "$WARMUPS" \
    --workdir "$BUILD_DIR/work" \
    --csv "expanse-benchmarks/scaling-${NODES}nodes-${SLURM_JOB_ID}.csv" \
    "${VARIANT_ARGS[@]}" "${DATASET_ARGS[@]}"
