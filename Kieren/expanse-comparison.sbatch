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

python3 - "$RUN_DIR" "$SLURM_JOB_ID" <<'PY'
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from Kieren.benchmark_mpi import compare

work = Path(sys.argv[1])
job_id = sys.argv[2]
with (work / "openmp-results.json").open() as handle:
    omp = json.load(handle)

env = os.environ.copy()
env["OPENBLAS_NUM_THREADS"] = "1"
env["OMP_NUM_THREADS"] = "1"

report = {
    "job_id": job_id,
    "input": omp["input"],
    "input_sha256": omp["input_sha256"],
    "machine": omp["machine"],
    "sequential": {},
    "speedup_vs_sequential": {}
}

for workload in ("regular", "irregular"):
    files = [work / (workload + "-A.csr"),
             work / "X.dense", work / "W.dense"]
    output = work / ("sequential-measured-" + workload + ".dense")
    reference = work / ("reference-" + workload + ".dense")
    measured_ms = []

    for iteration in range(6):
        command = [str(work / "v21")] + [str(p) for p in files] + [str(output)]
        process = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True, env=env)
        if process.returncode:
            raise RuntimeError(process.stderr)
        match = re.search(r"Time = ([\d.eE+-]+) us", process.stdout)
        if not match:
            raise RuntimeError("Sequential timer missing: " + process.stdout)
        if iteration == 0:
            check = compare(reference, output)
            if check["failures"]:
                raise RuntimeError("Sequential output mismatch: " + str(check))
        else:
            measured_ms.append(float(match.group(1)) / 1000.0)

    median_ms = statistics.median(measured_ms)
    report["sequential"][workload] = {
        "warmups": 1, "measured_runs_ms": measured_ms,
        "median_ms": median_ms, "correctness_failures": 0
    }
    report["speedup_vs_sequential"][workload] = {}
    for schedule, counts in omp["summary"][workload].items():
        report["speedup_vs_sequential"][workload][schedule] = {}
        for count, result in counts.items():
            speedup = median_ms / (1000 * result["median_seconds"])
            report["speedup_vs_sequential"][workload][schedule][count] = {
                "speedup": speedup,
                "efficiency": speedup / int(count)
            }

destination = Path("Kieren/results") / ("comparison-" + job_id + ".json")
destination.write_text(json.dumps(report, indent=2) + "\n")
print("Sequential and OpenMP comparison:")
print(json.dumps(report["sequential"], indent=2))
print("Saved:", destination)
PY
