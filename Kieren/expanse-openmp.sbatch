#!/bin/bash
#SBATCH --job-name=axw-openmp
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=Kieren/openmp-%j.out
#SBATCH --account=fsu125

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load cpu/0.17.3b gcc/10.2.0/npcyll4 openblas/0.3.18 slurm/expanse/23.02.7
export OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=close
export OMP_PLACES=cores
BLAS_LIB="$OPENBLASHOME/lib/libopenblas.so"
test -f "$BLAS_LIB"
RUN_DIR="${SLURM_TMPDIR:-${SCRATCH:-$SLURM_SUBMIT_DIR}/axw-openmp-$SLURM_JOB_ID}"
mkdir -p "$RUN_DIR" Kieren/results
python3 Kieren/benchmark_openmp.py \
  --out "$RUN_DIR" \
  --blas-library "$BLAS_LIB" \
  --n 12000 --threads 1 2 4 --runs 5 \
  | tee "$RUN_DIR/summary.txt"
cp "$RUN_DIR/openmp-results.json" "Kieren/results/openmp-$SLURM_JOB_ID.json"
