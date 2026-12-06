#!/bin/bash
#SBATCH --job-name=axw-mpi-two-node
#SBATCH --partition=compute
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=Kieren/mpi-two-node-%j.out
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
RUN_DIR="$SLURM_SUBMIT_DIR/Kieren/tmp/axw-mpi-two-node-$SLURM_JOB_ID"
mkdir -p "$RUN_DIR" Kieren/results
module list
hostname
which mpicc
which mpirun
mpicc --version
mpirun --version
echo "Rank placement across nodes:"
mpirun -np 8 hostname | sort | uniq -c
python3 Kieren/benchmark_mpi.py --out "$RUN_DIR" --launcher mpirun \
  --n 20000 --ranks 1 2 4 8 --runs 5 | tee "$RUN_DIR/summary.txt"
cp "$RUN_DIR/results.json" "Kieren/results/mpi-two-node-$SLURM_JOB_ID.json"
