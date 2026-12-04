#!/bin/bash
#SBATCH --job-name=hw3-factorial
#SBATCH --account=fsu125
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --output=hw3-factorial-%j.out
#SBATCH --error=hw3-factorial-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load cpu/0.17.3b
module load gcc/10.2.0/npcyll4
module load openmpi/4.1.1
module load openblas/0.3.18
module load slurm/expanse/23.02.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset OPENBLAS_CORETYPE NODESHARED_TEST_NODES
module list
NODES=$SLURM_JOB_NUM_NODES
if [[ $NODES != 1 && $NODES != 2 && $NODES != 4 ]]; then echo 'Use 1, 2 or 4 nodes' >&2; exit 1; fi
if [[ ${SLURM_NTASKS:-0} != 16 ]]; then echo 'Request 16 total ranks' >&2; exit 1; fi
PER=$((16 / NODES))
FILES=(mpi_nodeshared_hw3_factorial.c matrix_rect.c matrix_rect.h test_matrix_rect.c Makefile.hw3-factorial compare_hw3_factorial.py validate_hw3_kernel_outputs.py)
L=${FACTORIAL_PRIMARY_DIR:-large-inputs}
R=${FACTORIAL_REVERSE_DIR:-reverse-inputs}
for f in "${FILES[@]}" sequential-v21 "$L/regular-A.csr" "$L/clustered-strong-A.csr" "$L/X.dense" "$L/W.dense" "$R/X.dense" "$R/W.dense"; do
  test -f "$f" || { echo "Missing $f" >&2; exit 1; }
done
OPENBLAS_SO=$(ldd ./sequential-v21 | awk '/libopenblas.so/ && $3 ~ /^\// {print $3; exit}')
test -n "$OPENBLAS_SO" || { echo 'Cannot resolve OpenBLAS from sequential-v21' >&2; exit 1; }
BUILD_DIR="$PWD/expanse-build-hw3-factorial-${SLURM_JOB_ID}"
mkdir -p "$BUILD_DIR" expanse-benchmarks
cp "${FILES[@]}" "$BUILD_DIR/"
make -C "$BUILD_DIR" -f Makefile.hw3-factorial BLAS_DIR="$(dirname "$OPENBLAS_SO")"
"$BUILD_DIR/test-matrix-rect-factorial"
sha256sum "${FILES[@]}" sequential-v21 "$L/regular-A.csr" "$L/clustered-strong-A.csr" "$L/X.dense" "$L/W.dense" "$R/X.dense" "$R/W.dense" > "expanse-benchmarks/hw3-factorial-${SLURM_JOB_ID}.sha256"
RANKS=(16)
MPIEXEC="mpirun --bind-to core --map-by ppr:${PER}:node"
python3 "$BUILD_DIR/compare_hw3_factorial.py" --reference ./sequential-v21 \
    --variant "control=$BUILD_DIR/mpi-factor-control" \
    --variant "overlap=$BUILD_DIR/mpi-factor-overlap" \
    --variant "hw3=$BUILD_DIR/mpi-factor-hw3" \
    --variant "combined=$BUILD_DIR/mpi-factor-combined" \
    --dataset regular_A_XW "$L/regular-A.csr" "$L/X.dense" "$L/W.dense" \
    --dataset clustered_A_XW "$L/clustered-strong-A.csr" "$L/X.dense" "$L/W.dense" \
    --dataset regular_AX_W "$L/regular-A.csr" "$R/X.dense" "$R/W.dense" \
    --dataset clustered_AX_W "$L/clustered-strong-A.csr" "$R/X.dense" "$R/W.dense" \
    --ranks "${RANKS[@]}" --warmups "${FACTORIAL_WARMUPS:-2}" --repetitions "${FACTORIAL_REPS:-10}" --nodes "$NODES" \
    --mpiexec "$MPIEXEC" --workdir "$BUILD_DIR/out" \
    --csv "expanse-benchmarks/hw3-factorial-${NODES}nodes-${SLURM_JOB_ID}.csv"
