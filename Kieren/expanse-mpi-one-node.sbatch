#!/bin/bash
#SBATCH --job-name=axw-mpi-one-node
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=Kieren/mpi-one-node-%j.out
#SBATCH --account=fsu125
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load cpu/0.17.3b
module load gcc/10.2.0/npcyll4
module load openmpi/4.1.1
module load slurm/expanse/23.02.7
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
RUN_DIR="$SLURM_SUBMIT_DIR/Kieren/tmp/axw-mpi-one-node-$SLURM_JOB_ID"
mkdir -p "$RUN_DIR" Kieren/results
module list
hostname
which mpicc
which mpirun
mpicc --version
mpirun --version
python3 Kieren/benchmark_mpi.py --out "$RUN_DIR" --launcher mpirun \
  --n 4000 --ranks 1 2 4 --runs 5 | tee "$RUN_DIR/summary.txt"
cp "$RUN_DIR/results.json" "Kieren/results/mpi-one-node-$SLURM_JOB_ID.json"
