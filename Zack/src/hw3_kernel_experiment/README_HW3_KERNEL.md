# Homework 3 rectangular kernel vs OpenBLAS

## Purpose
Isolate the dense kernel in the existing node-shared MPI program. Two executables
are built from the same `mpi_nodeshared_hw3_kernel.c`: `mpi-nodeshared-openblas`
uses the original SGEMM call; `mpi-nodeshared-hw3` uses `matrix_rect.c`, adapted
from Homework 3 `matrix.c`. Both retain blocking node-leader communication,
shared windows, the sparse kernel, cost-balanced partitioning, file I/O and the
adaptive order rule. The earlier nonblocking CSR overlap is deliberately off in
both variants. The original project files and submission Makefile are untouched.

The custom kernel preserves 192-element cache tiling, the original explicit SIMD
microkernel (AVX2/FMA, 6 rows x 16 columns on Expanse), and independent scalar or
compiler-vectorized edge loops. It now accepts rectangular dimensions and
independent leading dimensions. It zeroes the output before accumulation so its
semantics match SGEMM beta=0. It does not pad or pack inputs; padding experiments
and `-ffast-math` are deliberately deferred. Both programs use the same
`-O3 -std=c11 -Wall -Wextra -pedantic -march=znver2` flags and one BLAS thread
per rank. This compares against the freshly compiled OpenBLAS control, not
against timings from previous jobs (which used different compiler flags).

## Transfer and run
Extract the ZIP and place its files directly in `~/Final_Project` (or the existing
benchmark directory), beside `sequential-v21`, `large-inputs/`, `reverse-inputs/`.
No need to compile before submitting. No group files need to be overwritten.
The script loads the same modules as the completed overlap experiment, creates a
job-specific build directory, builds both variants and the unit test, then runs
the test, numerical checks and performance measurements.

Start with one node, 16 ranks:

```bash
j1=$(sbatch --parsable --nodes=1 --ntasks-per-node=16 compare_hw3_kernel.sbatch)
echo "$j1"
```

To include 1, 4 and 16 ranks on one node instead, use:

```bash
j1=$(sbatch --parsable --export=ALL,KERNEL_SCALING=1 --nodes=1 --ntasks-per-node=16 compare_hw3_kernel.sbatch)
```

Optional fixed-16-rank multi-node comparison (after one-node completion, or
submit now with dependencies):

```bash
j2=$(sbatch --parsable --dependency=afterok:${j1%%;*} --nodes=2 --ntasks-per-node=8 compare_hw3_kernel.sbatch)
j4=$(sbatch --parsable --dependency=afterok:${j2%%;*} --nodes=4 --ntasks-per-node=4 compare_hw3_kernel.sbatch)
```

The four existing workloads combine regular/strongly clustered CSR with both
F=128,H=64 (A(XW)) and F=64,H=128 ((AX)W). N=40,000, nnz=640,000 based on the
prior experiment. Two warmups, ten measured repetitions, alternating variant
order, and correctness checked before each dataset/rank comparison. The validator
uses abs(error) <= 1e-4 + 1e-4*abs(reference). A validation failure stops that
job; do not loosen the tolerance without investigating the discrepancy.
Default jobs collect 80 measurements each (81 CSV lines with header), optional
one-node scaling collects 240 (241 lines). Validation runs and sequential
reference repetitions are separate, not included in these counts.

## Results
Files: `expanse-benchmarks/hw3-kernel-<nodes>nodes-<jobid>.csv`, matching source/input
SHA256 manifest and `hw3-kernel-<jobid>.out/.err`. CSV internal times are ms;
`wall` and `seq_wall` are seconds. `rep` matches variant pairs. `dense` is the
maximum rank-local dense kernel duration (includes zeroing for custom, excludes
MPI barriers). For A(XW) this is the max of root-node ranks; for (AX)W it is the
max across participating ranks. `xw` includes synchronization; `compute` includes
the sparse stage and, for (AX)W, dense multiplication and allocation. `elapsed`,
`inclusive`, `read`, `write`, `distribution`, `broadcast`, `gather` have the
same meaning as in the original node-shared code. Setup-inclusive is the sum
of selected setup and elapsed intervals per rank, reduced by max, not the full
process lifetime. Phase maxima are not additive. End-to-end wall time includes
launcher, I/O, and process lifetime. Compare matched variants at identical
rank/node counts; use paired median ratios or median differences and variability.

## Local validation and limitations
The standalone kernel test uses deterministic signed inputs, double-precision
reference arithmetic and OpenBLAS SGEMM, checks unaligned output and sentinel
padding, and covers zero sizes, odd dimensions, tile tails and relevant feature
widths. All 32 cases passed locally with GCC 14.2 `-march=znver2` and the bundled
OpenBLAS library on an Intel host, including max absolute error ~1.76e-5 vs
double precision and ~1.72e-5 vs OpenBLAS. The MPI compiler/runtime is not
available locally, so the integrated executable must still be compiled and
validated on Expanse. No performance improvement is claimed. The supplied
benchmark driver is based on the completed overlap experiment.
