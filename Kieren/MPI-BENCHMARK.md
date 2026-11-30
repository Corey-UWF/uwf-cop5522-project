# MPI results and Kieren's pending independent experiment

## Completed team measurements

The MPI findings currently reported in [Kieren's main README](README.md)
come from Zack's Expanse runs, not from Kieren's batch scripts. Zack tested
equal-row and nonzero-balanced partitioning and multiple nodes on different,
larger inputs than Kieren's OpenMP experiment. In the strongly clustered
40,000-row case at 16 ranks on two nodes, nonzero balancing reduced median
rank-local computation from about 10.54 ms to 6.11 ms, while median MPI elapsed
time changed from 81.02 ms to 77.99 ms. CSR distribution took about 46–47 ms.
See [Zack's recorded measurements](https://github.com/Corey-UWF/uwf-cop5522-project/blob/zack/mpi-parallelization/Zack/expanse-benchmarks/mpi-multinode-2nodes-56009407.csv).
These figures cannot be combined with the 12,000-row OpenMP timings into a
direct cross-implementation speedup calculation.

## Kieren's independent test plan (not yet run on Expanse)

The scripts below and `benchmark_mpi.py` are prepared for an additional
correctness and scaling experiment. No `Kieren/results/mpi-*.json` Expanse
result has been committed as of November 30, 2026. The following methodology
describes what those jobs *will* measure, not findings already obtained.

This experiment tests the team's existing `Zack/mpi_baseline.c` on matched
regular and skewed CSR inputs. It uses `Roly/src/project1_fileio_portable_v15.c`
as a numerical reference. All sources are from the same repository checkout.
The MPI code computes `(AX)W` with contiguous equal-row partitions. Rolando's
adaptive v21 can use a different operation order, so MPI speedup is calculated
against the one-rank MPI median, not against v21.

The generator uses `N=4000`, `F=128`, `H=64`, 16 nonzeros per row for the
regular case, and a fixed-seed skewed row distribution with exactly the same
total nonzeros for the irregular case. These are **new synthetic inputs**, not
Rolando's frozen A060 and A075 matrices. The script records dimensions, row
statistics, input checksums, raw runs, compiler, host and scheduler metadata.
It compares each MPI output against v15 using
`abs(mpi-reference) <= 1e-4 + 1e-4*abs(reference)` and stops on any failure.

The timed MPI interval includes distribution, computation and gathering. It
excludes input parsing and output writing. Run one warm-up and five measured
runs per rank count; compare medians. The one-rank MPI median defines speedup
and efficiency for a given workload. Do not directly combine the one-node
`N=4000` table with the two-node `N=20000` table into one speedup curve.

## Local preparation

From the repository root, this generates and fingerprints the inputs without
needing an MPI development installation:

```sh
python3 Kieren/benchmark_mpi.py --out /tmp/axw-input-check --generate-only
```

Where MPI headers and libraries are installed, a small smoke test is:

```sh
python3 Kieren/benchmark_mpi.py --out /tmp/axw-mpi-check --ranks 1 2 4
```

## Expanse runs

Stage the required `Kieren/benchmark_mpi.py`, `Zack/mpi_baseline.c`, and
`Roly/src/project1_fileio_portable_v15.c` files under the same root on Expanse.
From that root, submit with the course allocation (currently `fsu125`):

```sh
sbatch Kieren/expanse-mpi-one-node.sbatch
sbatch Kieren/expanse-mpi-two-node.sbatch
```

The first job uses the shared partition and a 4,000-row input for correctness
and one-node scaling. The second requests two compute nodes and a larger
20,000-row input for the course's multi-node requirement. It runs 1, 2, 4 and
8 ranks inside the *same two-node allocation*, so those numbers form a
consistent scaling curve. The compute partition allocates whole nodes even
though this experiment uses only four tasks per node; record this resource
cost and the actual rank placement in the final analysis.

Both jobs save compact `Kieren/results/mpi-*.json` files and write Slurm logs
to `Kieren/mpi-*.out`. Generated input and output matrices remain in the
per-job scratch directory reported by the script. Check `correctness` for zero
failures before reporting any timing. If MPI speedup is poor, inspect input
size, per-rank nonzero counts and communication timing before claiming a
specific cause; the baseline currently does not report a phase breakdown.
The scripts use Expanse's MVAPICH2 module and request Slurm's `pmi2` plugin
for each MPI run. The one-node job uses 1, 2, and 4 ranks; only the eight-rank
run of the two-node job necessarily spans both nodes. These are separate
input sizes and allocations, so form speedup curves within each job only.

This independent script tests only the equal-row MPI baseline; Zack's separate
results provide the nonzero-balanced comparison. The completed OpenMP
measurements are in [OPENMP-BENCHMARK.md](OPENMP-BENCHMARK.md). Do not describe
the independent MPI experiment as completed until both jobs have finished,
their output has passed correctness checks, and the JSON results are saved.
