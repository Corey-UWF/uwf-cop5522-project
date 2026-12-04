# Homework 3 combined MPI experiment

## Goal
Compare the two previously tested optimizations in one 2 x 2 factorial design.
All four executables share one source, the same compiler flags (-O3 -std=c11
-Wall -Wextra -pedantic -march=znver2), one BLAS thread, partitioning, sparse
kernel, shared windows, file I/O and MPI timing boundaries. The existing
rectangular dense kernel and CSR overlap code are reused from the earlier
experiment archives. No new progress polling, padding or panel decomposition
is introduced. All four still link OpenBLAS for a controlled comparison.

| Variant | Dense backend | CSR communication | Flags |
|---|---|---|---|
| control | OpenBLAS | blocking | HW3_KERNEL=0, HW3_OVERLAP=0 |
| overlap | OpenBLAS | nonblocking | HW3_KERNEL=0, HW3_OVERLAP=1 |
| hw3 | custom SIMD | blocking | HW3_KERNEL=1, HW3_OVERLAP=0 |
| combined | custom SIMD | nonblocking | HW3_KERNEL=1, HW3_OVERLAP=1 |

Overlap only activates on multiple nodes when A(XW) is selected. In those cases
node leaders post CSR broadcasts, root-node ranks compute XW, leaders wait, and
node_sync publishes shared data before CSR partitioning or reading XW. The
combined version calls the same custom kernel as the hw3-only version. It does
not guarantee asynchronous network progress or additive speedups. One-node and
(AX)W runs are negative controls for the overlap factor, not active overlap tests.

## Transfer and submit
Extract the ZIP into the existing Final_Project benchmark directory containing
sequential-v21, large-inputs/ and reverse-inputs/. The four reused files
(matrix_rect.c/.h, test_matrix_rect.c and validate_hw3_kernel_outputs.py) are
unchanged copies from the previous kernel archive. No original submission
source, Makefile or executable is modified. The Slurm script compiles all
four variants in a job-specific build directory; no manual compilation needed.

From the Expanse shell:

```bash
cd ~/Final_Project
j1=$(sbatch --parsable --nodes=1 --ntasks-per-node=16 compare_hw3_factorial.sbatch)
j2=$(sbatch --parsable --dependency=afterok:${j1%%;*} --nodes=2 --ntasks-per-node=8 compare_hw3_factorial.sbatch)
j4=$(sbatch --parsable --dependency=afterok:${j2%%;*} --nodes=4 --ntasks-per-node=4 compare_hw3_factorial.sbatch)
echo "$j1 $j2 $j4"
squeue -u "$USER"
```

The script uses the prior Expanse module stack and fsu125 allocation. If a job
fails, inspect its .out/.err before resubmitting or updating dependencies.

## Design and outputs
16 fixed ranks, placed evenly across 1, 2 or 4 nodes (one core per rank).
Four existing workloads: regular and strongly clustered A with primary
F=128,H=64 and reverse F=64,H=128 dense inputs, N=40000 and nnz=640000.
Each workload first runs sequential-v21 (2 warmups, 10 timed reference runs).
Each variant is validated once against that reference with absolute and relative
tolerances of 1e-4. All subsequent MPI runs verify topology, order, kernel,
BLAS thread count, and actual overlap activation. Two warmups then ten measured
runs per variant. Four treatments rotate through a Williams sequence (balanced
positions and first-order transitions over each complete four-block cycle);
with ten measured repetitions the last two blocks give partial balance.
All measured runs are preserved, written incrementally to CSV. Each repetition
contains all four variants and is the matched block for analysis. Correctness
checks are before timing, not repeated for every timed run.

Expect 160 data rows + header per job, 480 total data rows, 48 integrated
validation runs, and 32 standalone dense kernel tests per job. Check:

```bash
wc -l expanse-benchmarks/hw3-factorial-*.csv
# replace IDs with the actual jobs submitted
sacct -j "${j1%%;*},${j2%%;*},${j4%%;*}" --format=JobID,State,Elapsed,ExitCode
grep -E '^validation|^FAIL' hw3-factorial-*.out
```

CSV files: expanse-benchmarks/hw3-factorial-<nodes>nodes-<jobid>.csv
SHA256 manifests: expanse-benchmarks/hw3-factorial-<jobid>.sha256
Slurm logs: hw3-factorial-<jobid>.out and .err.
Use job IDs to select only the intended runs if experiments are repeated.

All internal times and seq_ms are milliseconds; wall and seq_wall are seconds.
`dense` is the maximum rank-local dense kernel duration, including custom
output zeroing. `csr_xw` is the maximum rank-local interval from the start of
timed execution through CSR distribution, partitioning and XW (if applicable).
`elapsed` is the main MPI interval, `inclusive` adds selected setup intervals,
and `wall` covers launcher, process lifetime and text I/O. Phase maxima can
occur on different ranks and are not additive. Setup-inclusive is not full
application time. Report each measurement separately.

Compare medians for each variant within each dataset and node count. For active
overlap configurations, use matched repetitions to examine main effects and
interaction. With runtimes C (control), O (overlap), H (hw3), B (combined),
interaction on additive runtime scale = B - H - O + C. Positive means the
combined time is higher than an additive prediction (less-than-additive
savings); negative means the opposite. A log-time interaction is also useful
for proportional effects. Do not pool active and inactive overlap conditions
without modeling that difference. One allocation per node count limits
inference about between-allocation variability.

## Larger workload follow-up
After evaluating these results, the same script can accept compatible larger
input folders via FACTORIAL_PRIMARY_DIR and FACTORIAL_REVERSE_DIR. They must
contain the same filenames and matching shapes as the current folders (regular
and clustered-strong CSR, X.dense and W.dense for primary and reverse). For
example, set --export=ALL,FACTORIAL_PRIMARY_DIR=medium-inputs,FACTORIAL_REVERSE_DIR=medium-reverse-inputs,FACTORIAL_REPS=5
when the new files have actually been generated and validated. Check memory,
job time and input checksums first. This archive does not generate larger inputs
or change the final project-4 interface. Select the best variant first, then
run scaling tests and integrate it with the required three-input interface.

## Local preparation checks
The unchanged rectangular kernel passed all 32 standalone tests locally
against the available OpenBLAS library and double-precision reference. Makefile
dry run and Python/Bash syntax checks passed. The benchmark driver was tested
with mock program outputs for both orders, all four variants and four measured
blocks (32 rows), verifying factor activation and balanced order. These are not
MPI numerical or performance tests. No MPI compiler/runtime was available in
the local preparation environment. The new combined implementation must be
compiled and tested on Expanse before adoption. Preserve the current project-4.
