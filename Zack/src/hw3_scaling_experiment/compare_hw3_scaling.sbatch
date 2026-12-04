#!/bin/bash
#SBATCH --job-name=hw3-scaling
#SBATCH --account=fsu125
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --mem=16G
#SBATCH --output=hw3-scaling-%j.out
#SBATCH --error=hw3-scaling-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load cpu/0.17.3b
module load gcc/10.2.0/npcyll4
module load openmpi/4.1.1
module load openblas/0.3.18
module load slurm/expanse/23.02.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export FACTORIAL_ORTE_RETRIES=${FACTORIAL_ORTE_RETRIES:-3}
unset OPENBLAS_CORETYPE NODESHARED_TEST_NODES
module list
NODES=$SLURM_JOB_NUM_NODES
LABEL=${SCALING_DATASET:-medium}
case "$LABEL" in medium|intermediate|large|wide) L="scaling-inputs/$LABEL";; *) echo 'Unknown dataset' >&2; exit 1;; esac
IFS=: read -ra RANKS <<< "${SCALING_RANKS:-$SLURM_NTASKS}"
for r in "${RANKS[@]}"; do
    [[ $r =~ ^[1-9][0-9]*$ ]] && (( r <= SLURM_NTASKS && r % NODES == 0 )) || { echo "Invalid rank count $r for $NODES nodes and $SLURM_NTASKS slots" >&2; exit 1; }
done
FILES=(mpi_nodeshared_hw3_factorial.c matrix_rect.c matrix_rect.h test_matrix_rect.c Makefile.hw3-factorial compare_hw3_scaling.py validate_hw3_kernel_outputs.py)
for f in "${FILES[@]}" sequential-v21 "$L/regular-A.csr" "$L/clustered-strong-A.csr" "$L/X.dense" "$L/W.dense" "$L/inputs.sha256"; do
    test -f "$f" || { echo "Missing $f" >&2; exit 1; }
done
sha256sum -c expected_factorial_sources.sha256
(cd "$L"; sha256sum -c inputs.sha256; cat metadata.txt)
OPENBLAS_SO=$(ldd ./sequential-v21 | awk '/libopenblas.so/ && $3 ~ /^\// {print $3; exit}')
test -n "$OPENBLAS_SO" || { echo 'Cannot resolve OpenBLAS from sequential-v21' >&2; exit 1; }
BUILD_DIR="$PWD/expanse-build-hw3-scaling-${SLURM_JOB_ID}"
mkdir -p "$BUILD_DIR" expanse-benchmarks
cp "${FILES[@]}" "$BUILD_DIR/"
make -C "$BUILD_DIR" -f Makefile.hw3-factorial BLAS_DIR="$(dirname "$OPENBLAS_SO")" mpi-factor-control mpi-factor-combined test-matrix-rect-factorial
"$BUILD_DIR/test-matrix-rect-factorial"
sha256sum "${FILES[@]}" compare_hw3_scaling.sbatch expected_factorial_sources.sha256 sequential-v21 "$L/regular-A.csr" "$L/clustered-strong-A.csr" "$L/X.dense" "$L/W.dense" "$L/metadata.txt" "$L/generator.sha256" > "expanse-benchmarks/hw3-scaling-${SLURM_JOB_ID}.sha256"
MPIEXEC='mpirun --bind-to core --map-by ppr:{per_node}:node'
python3 "$BUILD_DIR/compare_hw3_scaling.py" --reference ./sequential-v21 \
    --variant "control=$BUILD_DIR/mpi-factor-control" --variant "combined=$BUILD_DIR/mpi-factor-combined" \
    --dataset "${LABEL}_regular_A_XW" "$L/regular-A.csr" "$L/X.dense" "$L/W.dense" \
    --dataset "${LABEL}_clustered_A_XW" "$L/clustered-strong-A.csr" "$L/X.dense" "$L/W.dense" \
    --ranks "${RANKS[@]}" --warmups "${SCALING_WARMUPS:-1}" --repetitions "${SCALING_REPS:-6}" --reference-reps "${SCALING_REFERENCE_REPS:-3}" --nodes "$NODES" \
    --mpiexec "$MPIEXEC" --workdir "$BUILD_DIR/out" \
    --csv "expanse-benchmarks/hw3-scaling-${LABEL}-${NODES}nodes-${SLURM_JOB_ID}.csv"
# Keep logs and CSV; outputs are regenerable and large. Remove only after success.
rm -f "$BUILD_DIR/out/expected.dense" "$BUILD_DIR/out/scratch.dense"
