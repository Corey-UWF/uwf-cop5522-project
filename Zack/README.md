# Zack's Additions

## MPI baseline

`mpi_baseline.c` is an initial MPI implementation for the assigned distributed-memory
work. It partitions rows of the CSR matrix as evenly as possible, replicates `X`
and `W` on each rank, computes `Y = (A X) W` for local rows, then gathers the
output on rank 0. This is a correctness-first baseline; it does not yet balance
work by nonzero count or compare the alternate multiplication order `A (X W)`.

### Build and run

Build with an MPI C compiler. The starter accepts the same four-file command
line and matrix encodings as Rolando's sequential versions:

```sh
make
mpirun -np 4 ./mpi-baseline A.csr X.dense W.dense Y.dense
```

The files contain whitespace-separated text values:

- `A.csr`: `rows columns nnz`, followed by `rows+1` zero-based CSR row
  pointers, `nnz` zero-based column indices, then `nnz` single-precision values.
- `X.dense` and `W.dense`: `rows columns`, followed by row-major values.
- `Y.dense`: `rows columns`, followed by row-major values.

The implementation expects `A` to be `N x N`, `X` to be `N x F`, and `W` to
be `F x H`. It computes `(A X) W`, uses contiguous equal-row partitions, and
replicates `X` and `W` on all ranks. The output is written by rank 0; elapsed
distributed time is printed separately to standard output.

### Current limitations and next steps

This is a basic correctness-oriented MPI version, not the final optimized
parallel program. Validate its output against the sequential reference first.
Then compare the current equal-row partition with one balanced by CSR nonzero
counts, and measure multiple process counts on multiple nodes. The current
timing includes MPI distribution, multiplication, and output gathering, but
excludes input-file reading and writing.

## Generating a larger regular workload

`generate_regular_inputs.c` exports the deterministic single-precision formulas
from Rolando's `project1_portable_sequential_v12.c`. It produces a square CSR
matrix with `N=4000`, exactly 16 nonzeros per row (64,000 total), and dense
matrices with `F=128` and `H=64`. Nine significant digits preserve the float
values when the text files are read back.

This is a **v12-derived regular synthetic workload**, not a confirmed reproduction
of the frozen inputs behind Rolando's v15-v17 results. It is not power-law data
and does not test irregular row-load balance.

Upload the generator and updated Makefile to your Zack directory on Bridges-2.
The following commands are for the remote Linux shell:

```sh
make generate-regular-inputs CC=gcc
./generate-regular-inputs regular-A.csr regular-X.dense regular-W.dense
sha256sum regular-A.csr regular-X.dense regular-W.dense > regular-inputs.sha256
```

The generator overwrites its three output files. Use distinct filenames that do
not refer to existing data you need to keep. Retain the checksums with benchmark
results so each implementation can be tested on identical inputs.

Inside a compute allocation, with the matching compiler/MPI modules loaded:

```sh
./sequential-reference regular-A.csr regular-X.dense regular-W.dense Y-seq-regular.dense
mpirun -np 1 ./mpi-baseline regular-A.csr regular-X.dense regular-W.dense Y-mpi-regular-1.dense
mpirun -np 2 ./mpi-baseline regular-A.csr regular-X.dense regular-W.dense Y-mpi-regular-2.dense
mpirun -np 4 ./mpi-baseline regular-A.csr regular-X.dense regular-W.dense Y-mpi-regular-4.dense
```

Adjust the sequential executable path if it is in a sibling directory. Compare
each MPI output with the sequential output; use a numerical tolerance if text
comparison shows floating-point differences. Once correctness is checked, perform
one warm-up and at least five measured runs per supported process count.
Report median elapsed times, speedup relative to one MPI rank, and efficiency.
Record node count, rank placement, modules, compiler flags, and timing boundaries.
This workload may still be too small for useful multi-node scaling; measure before
drawing conclusions or increasing the workload size.

## Adaptive MPI implementation

`mpi_adaptive.c` is a separate equal-row optimized version; `mpi_baseline.c` is
unchanged. It adapts Rolando's v21 sparse kernel (128-column feature blocks,
no software prefetching, and a guarded `noinline` attribute) and uses OpenBLAS
`cblas_sgemm` for dense multiplication.

- When `H <= F`, rank 0 computes `XW`, broadcasts that `N x H` intermediate,
  and each rank computes its local sparse multiplication.
- When `H > F`, all ranks receive `X` and `W`, compute local `AX`, and use
  SGEMM for their local output rows.
- Both paths gather the output on rank 0 and use the same four-file interface.
- OpenBLAS is explicitly restricted to one thread per rank in the program.
  Also export `OPENBLAS_NUM_THREADS=1` for the sequential comparison.

The dimension rule matches v21's arithmetic heuristic. It does not guarantee
the fastest distributed execution: the root-only `XW` computation is serial
across MPI ranks and may limit scaling.

### Build and run on ACCESS

Upload `mpi_adaptive.c` and the updated Makefile into your remote Zack directory.
Load the course's matching compiler/MPI modules and an OpenBLAS development
module. Discover the OpenBLAS module with `module avail openblas`; its exact
name and include/library paths depend on the machine.

```sh
make mpi-adaptive
export OPENBLAS_NUM_THREADS=1
mpirun -np 4 ./mpi-adaptive A.csr X.dense W.dense Y-adaptive.dense
```

Run MPI inside a compute allocation. `make` still builds the original baseline
and generator without requiring OpenBLAS; the adaptive target is explicit.
If the loaded OpenBLAS module does not automatically expose its paths, use:

```sh
make mpi-adaptive BLAS_CPPFLAGS="-I/actual/openblas/include" BLAS_LDFLAGS="-L/actual/openblas/lib"
```

Substitute the paths supplied by that module, not the literal example paths.
This version requires `cblas.h` and standard LP64 OpenBLAS (32-bit BLAS
dimensions), not an ILP64 library. Dimensions and MPI message counts are
limited to `INT_MAX`.

### Timing and validation

The output reports the chosen order, OpenBLAS thread count, and seconds for:

1. CSR distribution, including local CSR allocation and reconstruction.
2. Root-only `XW` SGEMM (zero for the `(AX)W` path).
3. Dense broadcasts.
4. Local sparse and, where applicable, dense kernels.
5. Output gathering.
6. Total distributed elapsed time.

Each reported time is the maximum across ranks. A barrier before dense
broadcast excludes waiting for root SGEMM from that communication phase.
A barrier before gathering excludes waiting for other ranks' kernels from
the gathering phase. Total time includes allocation and those barriers;
it starts before CSR distribution and ends after gathering, excluding file
I/O, initial input/dimension exchange, partition setup, and timing reductions.
Phase maxima need not sum to total time. These are instrumented measurements,
not a claim of pure communication cost or an exact compute-only comparison
with sequential v21.

Local WSL validation with MPICH 4.0 and OpenBLAS 0.3.20 passed comparisons
against v21 and an independently calculated result at absolute and relative
tolerances of `1e-4`. Cases covered `H < F`, `H > F`, `H = F`, a partial
128-column block, empty rows, and an all-zero CSR matrix at 1, 2, and 8 ranks,
including ranks with zero rows. Malformed CSR pointers were also rejected.
This is correctness evidence, not ACCESS performance or multi-node validation.
Before benchmarking, repeat numerical comparisons on your ACCESS datasets;
BLAS and reassociation can change floating-point rounding.

## Nonzero-balanced MPI implementation

`mpi_balanced.c` is a separate version derived from `mpi_adaptive.c`. Neither
the adaptive nor baseline source is modified. The sparse kernel, OpenBLAS
SGEMM, single-thread configuration, `H <= F` decision, dense communication,
matrix output format, and existing phase timing labels are preserved.

### Row partitioning

Rank 0 computes contiguous boundaries for cumulative targets
`p * total_nnz / ranks`, for `p=1,...,ranks-1`. A binary search finds the
first CSR pointer at or above each target. The nearer of that boundary and
the preceding boundary is selected; equal distances select the preceding
boundary. Targets are compared as scaled 64-bit integers, so fractional
targets are retained without floating-point or integer-division rounding.

Duplicate pointers and repeated boundaries are valid: they can assign empty
rows or no rows to a rank. The first boundary is zero, the final boundary is
`N`, and boundaries are nondecreasing. Entire CSR rows are preserved. When
all nonzero counts are zero, the algorithm instead distributes rows evenly,
including the case with more ranks than rows.

Rank 0 derives each rank's row count/offset, nonzero count/offset, and output
count/offset from those boundaries, then broadcasts all six metadata arrays
before distribution. Local pointers are reconstructed from row lengths and
checked to start at zero and end at the local nonzero count. Input and output
products are constrained to `INT_MAX` so MPI counts and displacements fit
32-bit integers. Partitioning costs `O(P log N)` and uses `O(P)` metadata.

### Build on cs-ssh or Expanse

The balanced version uses explicit LP64 CBLAS/OpenBLAS declarations adapted
from sequential v21; it does **not** need `cblas.h`. It requires a standard
32-bit-dimension OpenBLAS library, not ILP64. Load the matching MPI/compiler
environment and make OpenBLAS available. For the stated cs-ssh environment:

```sh
module load mpi/openmpi-x86_64
mpicc -O3 -Wall -Wextra -std=c11 -o mpi-balanced mpi_balanced.c -lopenblas -lm
```

Alternatively, use `make mpi-balanced`. On Expanse use the course's appropriate
compiler, MPI, and OpenBLAS modules; if needed pass
`BLAS_LDFLAGS="-L/actual/openblas/lib"` to make. The original default `make`
targets are unchanged.

Inside your allocated execution environment:

```sh
export OPENBLAS_NUM_THREADS=1
mpirun -np 4 ./mpi-balanced A.csr X.dense W.dense Y-balanced.dense
```

### Diagnostics and controlled comparison

Rank 0 prints total rows/nonzeros/ranks, minimum/maximum assigned rows,
minimum/maximum/average assigned nonzeros, and
`max_nnz / average_nnz`. The ratio is explicitly `N/A` for a zero-nonzero
matrix because division by zero is undefined, not evidence of imbalance.
The summary also reports minimum, maximum, and mean rank-local kernel times
using reductions; its maximum equals the original `Local computation` time.
These times exclude root-only `XW`, which retains its own phase.

Diagnostics go to stdout and never into the matrix file. Partition setup,
metadata broadcasts, diagnostic reductions, and summary printing are outside
the existing total timer. CSR reconstruction checks are inside distribution.
Phase maxima need not add up to total time; allocation and instrumentation
barriers remain included as described for the adaptive implementation.

Use identical files, rank placement, compiler flags, BLAS environment,
warm-ups, and repetitions when comparing adaptive and balanced versions.
Preserve input checksums and report partitioning/setup exclusions. This code
does not establish a performance improvement.

### Correctness tests

Build the focused partition test and run it as a single MPI process:

```sh
make test-balanced-partition
mpirun -np 1 ./test-balanced-partition
```

It checks contiguous coverage, counts/displacements, deterministic tie handling,
duplicate pointers, a dominant row, zero nonzeros, excess ranks, one rank,
and cumulative targets near `INT_MAX` without allocating enormous matrices.
Do not compile this assertion-based test with `-DNDEBUG`.

For full numerical testing, build `mpi-adaptive` in its working environment
and Rolando's sequential v21 executable. Then run:

```sh
python3 test_balanced_mpi.py --reference /actual/path/to/sequential-v21
```

The script creates temporary deterministic inputs, runs both MPI versions and
v21, and removes those inputs after completion. It defaults to 1, 2, and 4 ranks.
Use an allocation with enough slots, or explicitly change `--ranks 1 2`;
`--mpiexec`, `--balanced`, and `--adaptive` can select alternate executable paths.
The test-generated data is not claimed to reproduce Rolando's frozen inputs.

Cases include both `N=4000, nnz=64000` dimension configurations, empty rows,
a dominant high-degree row, more ranks than rows, zero nonzeros, a partial
128-column block, and strongly irregular power-law-style row counts for both
orders. It checks file shapes, finite results, partition summaries, timing
fields, and numerical agreement using
`abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`.

Local WSL verification with MPICH 4.0 and OpenBLAS 0.3.20 passed the partition
test and all 27 numerical configurations. Primary outputs matched v21 exactly;
the largest reverse-case absolute difference was `6.1e-05`, within tolerance.
Repeat validation against your actual cs-ssh/Expanse inputs and record errors;
bitwise agreement can vary with BLAS kernel selection and local GEMM shapes.

### Limitations

- An indivisible high-degree row can prevent good balance and leave ranks idle.
  Its nonzeros must stay on one rank; the reported ratio reveals this limit.
- Empty-row placement is deterministic but does not balance row counts. For
  `(AX)W`, dense work depends on local row count as well as sparse nonzeros;
  nonzero balance therefore does not guarantee computation-time balance.
- `A(XW)` still computes `XW` only on rank 0. Replicated dense data, broadcasts,
  gathering, synchronization, and root memory requirements can limit scaling.
- Matrices/messages beyond the current `INT_MAX` limits are rejected. There is
  no row splitting, asynchronous scheduling, or alternate sparse format.
- The local tests are correctness evidence only. ACCESS performance and
  multi-node scalability require separate controlled experiments.

## Node-shared MPI implementation (`src/mpi_nodeshared.c`)

A single-file rewrite aimed at the bottlenecks in your Expanse phase data. For the
regular `N=40000` workload at 16 ranks on one node, the earlier versions spent
about 14 ms on a root-only `XW`, about 17 ms broadcasting the 10 MB intermediate
to every rank, and about 7 ms scattering/gathering, but only about 1 ms on local
sparse compute. The sequential OpenBLAS version (about 21-25 ms) beat the 16-rank runs.

### Place in the project

The proposal commits the MPI work to row-based vs nonzero-balanced partitioning,
the cost of distributing or replicating dense data, communication volume, and
multi-node scaling. The progress report maps the baseline to `project-3` and the
tuned parallel version to `project-4`. The MPI programs form one chain, where each
step answers a question the previous one raised (details are in `LOG.txt`):

| Step | Program | Question | What was learned |
|---|---|---|---|
| Baseline (`project-3`) | `mpi_baseline.c` | Is a simple row-partitioned `(AX)W` correct? | Yes; it is the reference for every later version. |
| Adaptive | `mpi_adaptive.c` | Does Rolando's `A(XW)` finding carry over? | `A(XW)` when `H <= F`, otherwise `(AX)W`. |
| Balanced | `mpi_balanced.c` | Does balancing nonzeros fix load imbalance? | It evens out nonzeros (imbalance 2.69 to 1.003 on the clustered matrix) but runtime was mixed, and for `(AX)W` it can give a rank far too many rows. |
| Hybrid | `mpi_hybrid.c` | Should dense work per row count too? | A per-row cost term fixed that case. |
| CSR replication / node-aware | `mpi_hybrid_*` | Scatter or replicate the CSR data? | The best choice depends on node count. A warm-up experiment showed that about 40% of one apparent gain came from setup timing, not real end-to-end savings. |
| Node-shared (`project-4`) | `mpi_nodeshared.c` | Phase data showed communication, not compute, limits scaling. Can it be removed? | Share one copy per node, as described below. |

This version is the response to a measured result: at 16 ranks the earlier versions
lost to sequential because of data movement, not sparse compute. It does not
replace the partitioning study; it removes the overhead that hid it. Note that
it fixes its own cost-based partition, so use the earlier programs for any
row-based vs nonzero-balanced comparison. It also changes several things at once
(shared memory, parallel `XW`, partitioning, leader-only communication), so its
gain cannot be assigned to any single change without a separate ablation.

### How it works

1. **One shared copy per node.** Ranks on a node share a single MPI-3
   shared-memory window holding `A`, `X`, `W`, the dense intermediate and `Y`.
   Nothing is copied per rank, so the memory-bandwidth-bound broadcast disappears.
2. **Rank 0 reads the input straight into that window**, so on one node there is
   no scatter. Each rank writes its rows of `Y` in place, so there is no gather.
3. **`XW` is computed in parallel.** Every rank on the root node multiplies its
   slice of the rows of `X` by `W` (OpenBLAS SGEMM, one thread per rank).
4. **Rows of `A` are split by estimated work** (nonzeros plus a per-row cost, in
   the spirit of the hybrid version), one contiguous block per rank.
5. **Only one "leader" rank per node uses the network.** With several nodes the
   leaders broadcast `A` and the dense input, and gather `Y` to rank 0.

The order is `A(XW)` when `H <= F`, otherwise `(AX)W`, as in sequential v21.

### Build and run

```sh
mpicc -O3 -Wall -Wextra -std=c11 -o mpi-nodeshared src/mpi_nodeshared.c -lopenblas -lm
export OPENBLAS_NUM_THREADS=1
mpirun -np 16 ./mpi-nodeshared A.csr X.dense W.dense Y.dense
```

`make mpi-nodeshared` does the same. It needs an MPI-3 library and standard
(32-bit) OpenBLAS, but not `cblas.h`. The report keeps the labels your existing
drivers parse (`CSR distribution`, `Root XW`, `Dense broadcast`,
`Local computation`, `Output gathering`, `MPI elapsed time`). Here `Root XW` means
"`XW` computed by the ranks of the root node", and the dense-broadcast and gather
phases are zero on one node. `MPI setup-inclusive time` adds the time spent before
the timer on creating the node communicators and the shared window (the maximum
over ranks), so it is the figure to use when comparing against versions that do
their setup differently. It also prints `Input reading` and `Output writing`.

### What the timer covers

The timer starts after rank 0 has read the files (as before) and ends after `Y` is
complete on rank 0. The earlier versions read into rank 0's private memory and then
distributed it inside the timer. This version reads directly into shared memory,
so that cost is not in `MPI elapsed time`. To avoid overstating the gain, the table
below also shows the hybrid time with its distribution and gather phases removed.
Input parsing and text output (about 4-8 s per run) are outside the timer and
dominate wall-clock time for every version, including this one.

### Tests

```sh
python3 tests/test_nodeshared.py --executable ./mpi-nodeshared \
    --reference ./sequential-v21 --mpiexec "mpirun --oversubscribe"
```

It compares against sequential v21 for both orders, empty rows, a dominant row,
more ranks than rows, zero nonzeros, a one-row matrix, a partial 128-column
block, and power-law-like rows, at 1, 2, 3, 4, 7 and 16 ranks. It also checks the
reported partition against an independent calculation and that bad input stops
every rank. Setting `NODESHARED_TEST_NODES=k` makes the program pretend there are
`k` nodes (ranks are dealt round-robin), which exercises the leader broadcast and
gather on one machine; the test runs 1 (real), 2 and 3 pretend nodes.

All 198 runs passed against both MPICH 4.0 and Open MPI 4.1.2 (Expanse uses Open
MPI 4.1.1). The largest absolute difference from v21 was `1.2e-4` (regular
`A(XW)` case), within the `1e-4` absolute plus relative tolerance. The Expanse
runs below were also validated against the sequential reference by the benchmark
scripts.

### Expanse results

From `expanse-benchmarks/nodeshared-{1,2,4}nodes-*.csv`: `N=40000`, 10 repetitions
per cell, 16 ranks per node, medians in ms. "Sequential" is the v21 compute-only
median (`sequential-baseline-56025892.csv`: 21.0, 24.7, 20.8, 24.5 ms for the
four workloads in the order below). `MPI elapsed` excludes setup and reading the
input; `setup-inclusive` adds communicator and shared-window setup (not recorded
for the 1-node job). The ratios against sequential compare an in-timer MPI time
with a compute-only time, so treat them as indicative.

One node, 16 ranks:

| Workload | Hybrid | Node-shared | Speedup vs hybrid | Speedup vs sequential |
|---|---:|---:|---:|---:|
| regular, A(XW) | 30.1 | 7.9 | 3.8x | 2.68x |
| clustered, A(XW) | 32.6 | 9.3 | 3.5x | 2.66x |
| regular, (AX)W | 22.3 | 7.4 | 3.0x | 2.82x |
| clustered, (AX)W | 24.9 | 10.0 | 2.5x | 2.45x |

Several nodes (32 and 64 ranks), node-shared against hybrid:

| Nodes | Workload | MPI elapsed (hybrid / shared) | Setup-inclusive (hybrid / shared) | Elapsed vs sequential |
|---|---|---:|---:|---:|
| 2 | regular, A(XW) | 155.0 / 13.9 | 155.6 / 98.3 | 1.51x |
| 2 | clustered, A(XW) | 159.3 / 18.0 | 159.9 / 99.8 | 1.37x |
| 2 | regular, (AX)W | 143.8 / 14.8 | 144.3 / 94.7 | 1.40x |
| 2 | clustered, (AX)W | 149.7 / 17.1 | 150.2 / 101.7 | 1.43x |
| 4 | regular, A(XW) | 50.8 / 24.0 | 55.8 / 38.2 | 0.88x |
| 4 | clustered, A(XW) | 50.4 / 27.0 | 59.7 / 40.4 | 0.92x |
| 4 | regular, (AX)W | 38.9 / 24.6 | 47.3 / 38.6 | 0.84x |
| 4 | clustered, (AX)W | 40.4 / 27.4 | 48.7 / 41.4 | 0.90x |

What these show, and what they do not:

- **Within a node the redesign works.** It is 2.5-3.8x lower than the hybrid at 16
  ranks and 2.45-2.82x faster than sequential. That is still only about 15-18%
  parallel efficiency on 16 ranks, so scaling is far from ideal.
- **Across nodes it does not beat sequential in a way that matters.** At 4 nodes
  its elapsed time is above the sequential time (0.84-0.92x), and at 2 nodes the
  setup-inclusive time (95-102 ms) is several times the 21-25 ms sequential run.
  For `N=40000` the whole computation is too small to repay moving a 10 MB dense
  matrix and creating the communicators. The scaling limit is communication and
  setup, not load imbalance, since the regular matrix, which has no imbalance, shows
  the same pattern (clustered runs are somewhat slower, so imbalance still costs
  something).
- **The advantage over hybrid shrinks as the timer widens.** The 2-node gap is
  8.7-11.2x on elapsed time but 1.48-1.60x setup-inclusive, and 1.05-1.26x on external
  wall time, because serial text input and output (seconds per run) dominate for
  every version. Report which timer each number uses.
- **The hybrid's 2-node times (144-160 ms) are slower than its 4-node times
  (39-51 ms) in the raw data.** The cause has not been investigated, so do not
  attribute the 2-node ratios to node-shared alone.

### Figures

`python3 scripts/make_nodeshared_figures.py` regenerates everything in
`figures/final/` from the raw CSVs (needs matplotlib 3.4 or newer). It does not
touch `figures/old/` or `figures/new/`. Each variant keeps one color and marker
throughout, and every caption names the timer it uses.

| Figure | Shows |
|---|---|
| `fig01_single_node_elapsed` | MPI elapsed vs ranks on one node, with the sequential time as a reference. |
| `fig02_single_node_efficiency` | Parallel efficiency; node-shared reaches about 15-18% at 16 ranks. |
| `fig03_single_node_phases` | Node-shared phase times. Root-node `XW` falls from about 12 ms at 1 rank to about 5.6 ms at 4 ranks, then stays between 4.9 and 6 ms to 16 ranks; local compute flattens the same way on the regular matrix. This is where scaling stops on one node. The cause (memory bandwidth, shared window, BLAS shape) has not been tested. |
| `fig04_fixed16_placement` | The same 16 ranks on 1, 2 and 4 nodes, for all four variants, on both MPI elapsed and setup-inclusive time. |
| `fig05_fixed16_speedup_by_timer` | Node-shared speedup over sequential, by timer. On MPI elapsed it is 2.8-3.0x on one node; with setup included it is 0.66-0.91x, so it is not faster than sequential. |
| `fig06_end_to_end_wall_time` | Whole-program wall time; the largest gap between variants in any panel is about 0.9 s. |
| `fig07_nodeshared_phases_by_node` | Node-shared phase times at fixed 16 ranks. On one node the network phases are about 0; at 4 nodes distribution, broadcast and gather are about 9-18 ms each. The `XW` phase barely changes, so the growth is network time, not fewer ranks on the root node. |
| `fig08_16_ranks_per_node` | 1, 2 and 4 nodes at 16 ranks per node. Node-shared elapsed passes above sequential at 4 nodes. |

Some numbers differ slightly between jobs for the same configuration: node-shared
regular `A(XW)` at 1 node and 16 ranks is 7.9 ms in the rank sweep and 7.0 ms in
the fixed-16 job. Figures 01-03 and 08 use the sweep and figures 04-07 use the
fixed-16 job, so compare within a figure, not across them. The sequential
reference is `sequential-baseline-56025892.csv` in every figure, whereas the
older `figures/new/` set read it from each job's own log.

### Local measurements (not Expanse)

Open MPI 4.1.2, OpenBLAS 0.3.20, a Ryzen 7 7435HS laptop (8 cores, 16 threads)
under WSL2, `N=40000`, `nnz=640000`, one warm-up and five repetitions, with
`scripts/compare_variants.py` checking every variant against sequential v21 first.
`regular` and `clustered` are the datasets from `generate_large_inputs.py`
(`clustered-strong`); `A(XW)` uses `F=128, H=64`, `(AX)W` uses `F=64, H=128`.
Medians of `MPI elapsed time` in ms at 8 ranks (one per physical core):

| Workload | Sequential v21 | Hybrid | Hybrid without distribute + gather | Node-shared | vs hybrid | vs stricter hybrid | vs sequential |
|---|---:|---:|---:|---:|---:|---:|---:|
| regular, A(XW) | 48.4 | 93.8 | 59.9 | 15.1 | 6.2x | 4.0x | 3.2x |
| clustered, A(XW) | 89.6 | 99.5 | 74.9 | 22.9 | 4.3x | 3.3x | 3.9x |
| regular, (AX)W | 66.6 | 97.0 | 45.5 | 15.9 | 6.1x | 2.9x | 4.2x |
| clustered, (AX)W | 84.2 | 128.2 | 77.9 | 20.6 | 6.2x | 3.8x | 4.1x |

Sequential times are compute only. At 1 rank the new version is about equal to
sequential (0.87-1.17x), as it should be, and the hybrid is 1.3-2.2x slower
than the new version. The 16-rank runs are oversubscribed (16 ranks on 8 physical cores) and
noisy, so they are not shown. This laptop has a different CPU, memory system and
BLAS from Expanse, so absolute times and scaling differ. Prefer the Expanse
results above for the report; these are kept as the development record.

### Running the comparison on Expanse

`slurm/compare_nodeshared.sbatch` builds the hybrid and node-shared versions and
runs `scripts/compare_variants.py` (validation, warm-ups, 10 repetitions) on
1, 2 or 4 nodes: `sbatch --nodes=2 compare_nodeshared.sbatch`. The CSVs behind the
results above have the columns this script writes; the 2- and 4-node ones add a
`setup_inclusive` column, so the script was extended after it was first written.

### Limitations

- Every node holds the whole of `A` and the dense input, so memory per node does
  not shrink as nodes are added. `XW` is done only by the root node's ranks, and
  with several nodes the dense input must cross the network once per node.
- The ranks on a node must be able to share memory (MPI-3 windows); the
  `Y` rows of a node must fit one `MPI_Gatherv` (`N*H <= INT_MAX`).
- Reading and writing text files is serial on rank 0 and now dominates total run
  time. Parsing the files in parallel is the next place to look for savings
  (`mpi_scalable.c`, below, does this).

## Spec-aligned node-shared variants

`mpi_nodeshared.c` differed from the project in a few places. Two new programs
fix that; `mpi_nodeshared.c` itself is unchanged so earlier results stay reproducible.

| Program | What it is |
|---|---|
| `src/mpi_nodeshared_spec.c` | `mpi_nodeshared.c` with only the spec deviations fixed (below). Same shared-window design. |
| `src/mpi_nodeshared_proposal.c` | The proposal's MPI structure: rank 0 reads, `MPI_Scatterv` gives each rank its own CSR rows, `MPI_Gatherv` collects `Y`. Only X, W and the dense intermediate are shared per node. |

Changes made in both, relative to `mpi_nodeshared.c`:

- **Kernel:** Rolando's v21 sparse kernel (128-column blocks, `noinline`, no
  `restrict`). His log (entries 05-06) measured `noinline` as 20-30% faster and
  `restrict` as slower; the old kernel here used `restrict` and no blocking.
- **Interface:** `A.csr X.dense W.dense Y.dense` (the course form) or the
  three-file form from the project description. With three files `Y` goes to
  `$SCALE_OUTPUT` (default `Y.dense`; `-` writes to stdout and the report to stderr).
  The three-file output location is my assumption; confirm it with the professor.
- **Partitioning:** the last block always ends at row `n`, so trailing empty rows
  are never dropped.
- **Report:** same labels as the baseline/adaptive/balanced programs.

`mpi_nodeshared_proposal.c` additionally keeps a private local CSR per rank
(row pointers start at zero), so it can be compared against `mpi_nodeshared_spec.c`
to see what sharing `A` and `Y` inside a node is worth against the proposal's
scatter/gather. Both use `NODESHARED_TEST_NODES=k` to emulate `k` nodes.

Tests: `tests/test_nodeshared.py` passes for both on MPICH and Open MPI
(198 runs each, 1 to 16 ranks, real and emulated nodes, every edge case in the
balanced list), and the three-argument and stdout forms were checked.

## Scalable MPI implementation (`src/mpi_scalable.c`)

Whole-program time on Expanse was 2.6-4.5 s against 8-30 ms of MPI time, because
rank 0 parsed and printed every text file serially. This program removes that:

- Each rank parses a byte range of every input file, so reading is parallel
  (ranks on a node share one window, as in node-shared). Any whitespace layout works.
- Each rank formats its own rows of `Y` and writes them with `MPI_File_write_at`,
  so no gather is needed. This needs a file system visible to all nodes.
- Options (environment): `SCALE_PARTITION=equal|nnz|cost|io` (default `io`, which
  adds the cost of formatting and writing each row; see the results below),
  `SCALE_XW=replicate|distribute` (default `replicate`), `SCALE_OUTPUT`, and
  `SCALE_TEST_NODES=k` for emulating nodes. The options exist so the proposal's
  row-vs-nonzero partitioning and replicate-vs-distribute questions can be
  measured as ablations.
- The report keeps the old labels and adds `Program time (read + compute + write)`.
  `MPI elapsed time` is still the computation/communication timer; `Program time`
  is the one to compare against the sequential program's total time.

Tests: `tests/test_scalable.py` (15 matrix cases, all option combinations, input
layouts, output destinations, bad input). 484 runs passed against v21 on both
Open MPI and MPICH. A run is repeated once if a timer reads negative, which happens
under WSL where the wall clock steps back about 1 s every 35 s.

## Scaling study on Expanse

`scripts/scaling_study.py` runs any set of programs on any set of datasets,
validates each against v21 (`1e-4`), alternates variant order, and writes a CSV
plus a median table. `slurm/scaling_study.sbatch` builds all programs and runs it
for one node count; `slurm/submit_scaling_study.sh` chains 1, 2 and 4 nodes.

Upload to one directory: `mpi_scalable.c`, `mpi_nodeshared.c`,
`mpi_nodeshared_spec.c`, `mpi_nodeshared_proposal.c`, `network_probe.c`,
`scaling_study.py`, `validate_large_outputs.py`, `sequential-v21`, `large-inputs/`,
`reverse-inputs/`, and the two sbatch files. Then `bash submit_scaling_study.sh`
(16 ranks per node; pass `64` for more). Variants: `nodeshared`, `nodeshared-spec`,
`nodeshared-proposal`, `scalable`, `scalable-cost`, `scalable-equal`, `scalable-dist`
(also `scalable-nnz`); set `SCALING_VARIANTS` to choose. `network_probe` measures
inter-node bandwidth on multi-node jobs.

### Expanse results (jobs 56170406, 56170407, 56170408)

Raw data: `expanse-benchmarks/scaling-{1,2,4}nodes-*.csv` (10 repetitions per cell, after
2 warm-ups; all four datasets; 1, 2 and 4 nodes). Figures: `figures/scaling/`, made by
`python3 scripts/make_scaling_figures.py`. All values below are medians, `N=40000`.
**`scalable` in these runs used the cost partition, which was the default then. The
I/O-aware `io` default was measured afterwards; see "Partition rerun" below.**
The jobs hold the problem size fixed, so they show strong scaling only, not weak scaling.

**Whole program (wall clock, seconds), regular `A(XW)`.** Sequential v21: 1.56 s.

| Nodes x ranks | nodeshared | nodeshared-spec | nodeshared-proposal | scalable |
|---|---|---|---|---|
| 1 x 1 | 2.14 | 2.12 | 2.13 | 2.31 |
| 1 x 4 | 2.22 | 2.19 | 2.21 | 1.04 |
| 1 x 8 | 2.41 | 2.40 | 2.40 | 1.01 |
| 1 x 16 | 2.91 | 2.89 | 2.89 | 1.40 |
| 2 x 16 | 2.75 | 2.75 | 2.78 | 1.35 |
| 4 x 64 | 2.96 | 3.01 | 2.91 | 1.55 |

- The three node-shared programs are slower than sequential end to end everywhere
  (0.55-0.75x), because rank 0 still reads and writes the text serially.
- `scalable` is faster than sequential only up to a point: at best 1.5x on one node with
  8 ranks (1.9x for regular `(AX)W`, 1.22 s against 2.34 s), about 1.0-1.3x with 2 or 4
  nodes, and about 0.9x at 2 nodes x 32 ranks. More ranks and more nodes do not help the
  whole program.
- Wall time minus the program's own read, compute and write time grows from 0.4 s at one
  rank to 1.2-1.3 s at 16 or more ranks. I did not measure what causes it (mpirun
  start-up, MPI initialisation and window setup are the candidates).

**MPI-timer strong scaling on one node, regular `A(XW)`** (sequential compute: 20.5 ms):

| Ranks | nodeshared (ms) | scalable (ms) | scalable speedup | scalable efficiency |
|---|---|---|---|---|
| 1 | 19.8 | 20.6 | 1.0x | 99% |
| 2 | 13.6 | 12.2 | 1.7x | 84% |
| 4 | 7.3 | 6.5 | 3.2x | 79% |
| 8 | 5.5 | 4.8 | 4.3x | 53% |
| 16 | 5.5 | 4.3 | 4.8x | 30% |

Across nodes the `scalable` MPI time stays at 4-5 ms (2 x 16: 4.8, 4 x 16: 5.4,
4 x 64: 5.0), roughly the cost of computing `XW` once per node (4.7 ms). The
node-shared programs get slower across nodes (13-15 ms at 2 nodes, 24-42 ms at 4 nodes)
because they broadcast A and the dense data. **These MPI timers are not comparable between
the two families:** `scalable` leaves distribution out of its timer because every node
reads the files itself, and that time is counted in its read timer. Compare them on
wall time.

**Findings for the proposal's questions**

- *Dense data: replicate or distribute.* On 4 nodes x 16 ranks, distributing `XW` cuts the
  XW phase from 4.7 ms to 1.4 ms but adds a 25 ms exchange (MPI time 27 ms against 5.4 ms
  replicated). Recomputing `XW` on each node is cheaper than communicating it.
- *Proposal structure across nodes.* `nodeshared-proposal` (scatter of CSR rows from rank 0,
  gather of `Y`) is slow across nodes: 44 ms at 2 x 8 ranks and 120 ms at 2 x 32, against
  15 ms for `nodeshared`. On one node it is only slightly slower.
- *Row vs nonzero partitioning.* On the clustered matrix with 8 ranks, balancing nonzeros
  cut the slowest rank's compute from 8.5 ms (equal rows) to 3.6 ms, but the whole program
  was slower (1.31 s against 1.05 s) because output formatting and writing scale with rows
  (481 ms against 226 ms). With parallel output, the partition has to balance the output
  work too. This is why the `io` partition was added (see "Partition rerun").
- *Spec-aligned kernel.* `nodeshared-spec` is about the same as `nodeshared` at 8 and 16
  ranks and a little slower at 1-2 ranks (22.9 against 19.8 ms at one rank, regular
  `A(XW)`). Rolando's kernel choices come from his sequential measurements, and they did
  not show a gain in this MPI code.
- *Unexplained:* `nodeshared` on 4 nodes takes 41.6 ms with 32 ranks but 23.8 ms with 64.
  I did not investigate this.

Limitations: A is replicated per node (memory per node does not shrink); MPI-IO needs a
shared file system; the three-file output location is unconfirmed; one problem size only;
no weak-scaling data; the spread of the 10 runs is not shown in the figures.

### Partition rerun (jobs 56179449, 56179450, 56179451)

The same study was rerun with only `scalable` (now the `io` partition), `scalable-cost`
(the earlier default) and `scalable-equal`; raw data in
`expanse-benchmarks/partition-{1,2,4}nodes-*.csv`, figure `figures/scaling/7_partitioning_rerun.png`.
All cells have 10 repetitions. The `cost` rows reproduce the first study (for example the
clustered `A(XW)` wall time at 8 ranks: 1.24 s against 1.31 s earlier).

Clustered `A(XW)`, one node, wall time in seconds (sequential v21: 1.62 s):

| Ranks | io | cost | equal |
|---|---|---|---|
| 2 | 1.46 | 1.92 | 1.47 |
| 4 | 1.08 | 1.49 | 1.08 |
| 8 | 1.00 | 1.24 | 1.01 |
| 16 | 1.34 | 1.48 | 1.35 |

- `io` is about 20% faster than `cost` on the clustered matrix at 2-8 ranks (format and
  write 226 ms against 479 ms at 8 ranks). The best whole-program time is 1.00 s, 1.6x
  faster than sequential.
- **`io` is not better than equal rows.** The output cost dominates the row weight (about
  2400 nonzeros per row against 16 nonzeros per row on average), so `io` produces almost the
  same blocks as `equal`: the slowest rank's compute is 8.6 ms for both, against 3.6 ms
  for `cost`. On this data the simpler equal-row split gives the same result.
- On the regular matrix all three partitions are the same, as expected. For clustered
  `(AX)W` the difference is small (1.20 s for `io` and `equal`, 1.23 s for `cost` at 8 ranks).
- On 2 and 4 nodes the three partitions differ by less than the run-to-run variation I see
  between repeated cells (up to about 0.2-0.4 s, for example clustered `A(XW)` at 4 x 16
  ranks: 1.51 s for `io`, 1.28 s for `equal`, 1.40 s for `cost`), so I do not rank them
  there.
- Lesson for the proposal's partitioning question: for the whole program with parallel
  text output, balancing nonzeros helps the compute phase but hurts the total, because
  output formatting is proportional to rows. Balancing rows is as good as the I/O-aware
  weighting for these inputs. The `io` mode is kept because it protects against a matrix
  whose heavy rows are so extreme that equal rows would unbalance the compute phase, but
  that case was not tested.
