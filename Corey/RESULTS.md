# OpenMP results on Expanse (1 node, 128 cores, jobs 56159608 / 56159612)

Data: `expanse-benchmarks/omp-*.csv` (2536 measurements, 0 failed/invalid; every configuration validated
against sequential v21 at 1, 16 and 128 threads). Tables: `results/summary.md`. Figures: `results/*.png`.
Experiments: 3 rounds x 30 in-process reps (warm medians). Head-to-head: fresh process per measurement,
single cold shot, median over rounds. Differences under ~10% should not be trusted (3 rounds).

## Headline (128 threads / ranks, compute only, cold single shot)

| dataset | seq v21 ms | MPI best (ranks) ms | omp_basic ms | omp_best ms | omp_best vs seq | omp_best vs MPI best |
|---|---|---|---|---|---|---|
| regular_AXW | 22.95 | 7.12 (32) | 9.86 | 0.97 | 23.7x | 7.3x |
| clustered_AXW | 26.46 | 8.30 (32) | 16.05 | 3.43 | 7.7x | 2.4x |
| regular_AX_W | 22.58 | 6.89 (32) | 10.17 | 0.92 | 24.5x | 7.5x |
| clustered_AX_W | 28.48 | 8.31 (32) | 14.99 | 3.13 | 9.1x | 2.7x |

At equal width (1 thread / 1 rank) omp_best is 1.13-1.24x faster than MPI. MPI compute stops improving
beyond ~16-32 ranks and degrades at 128; omp_best keeps improving to 64-128 threads.
End to end (wall) omp_best takes 0.12-0.18 s against 1.5-2.3 s for sequential (~13x). MPI wall grows
from ~2 s (1 rank) to ~10 s (128 ranks); the cause was not investigated (rank-scaling text I/O or launch
cost, not the compute kernel), so wall is not a like-for-like kernel comparison.

## Strong scaling of omp_best (warm median, vs 1 thread)

| dataset | 1 thr ms | 128 thr ms | speedup | efficiency | best point |
|---|---|---|---|---|---|
| regular_AXW | 15.8 | 0.53 | 29.8x | 0.23 | 128 |
| regular_AX_W | 16.8 | 0.41 | 41.0x | 0.32 | 128 |
| clustered_AX_W | 19.2 | 0.52 | 37.2x | 0.29 | 128 |
| clustered_AXW | 18.5 | 3.02 | 6.1x | 0.05 | 64 threads, 2.46 ms (7.5x) |

At 0.4-0.5 ms per run fixed costs (parallel region, barrier, per-thread start) are a visible fraction,
which caps efficiency at 128 threads.

## What produced the speed (measured)

1. Parallel text I/O: wall 1.75 s -> 0.13 s at 128 threads (0.20 s at 16); no effect at 1 thread. Largest
   end-to-end gain.
2. Contiguous cost-balanced blocks (`nnz_static`) beat every many-chunk schedule on the regular matrix at
   128 threads: 0.58 ms against 3.8 (balanced_dyn), 2.3 (rows_dynamic), 1.8 (rows_guided), 2.6 (cyclic
   balanced). Row-static is equal on regular but 2.2-3.6x worse thread imbalance on clustered (busy max/mean
   2.9 vs 1.3). Chunks per thread (4/32/256) makes no difference once blocks are static.
3. Built-in dense kernel above 4 threads: OpenBLAS cold start costs ~12-16 ms per process; at 128 threads
   own 0.40-0.59 ms against BLAS 0.81-2.27 ms even warm. At 1 thread BLAS is 1.6x faster (15.8 vs 26.0 ms),
   hence `SPMM_DENSE=auto` (BLAS <= 4 threads, own above).
4. Fused (AX)W panels: on clustered at 128 threads 0.54-0.61 ms against 0.89-1.05 ms unfused; no effect on
   regular. At 1 thread fused with the own kernel is slow (28 ms at panel 16, 16.7 at panel 256).
5. Heavy-row splitting (4 rows with 4259-12047 nnz): marginal (busy ratio 1.49 -> 1.29 for nnz_static on
   clustered_AXW, times within noise).

## Tried and rejected / no effect

- Register-blocked `reg` kernel: 1.5x slower at 1 thread, no gain elsewhere.
- Dynamic/guided/cyclic schedules at 128 threads: 2-6x slower (loss of contiguous locality, not only the
  shared counter, since static-cyclic was equally slow).
- `SPMM_DENSE_RATIO` and `SPMM_PANEL`: no useful effect (ratio 16 worse on clustered).
- Thread binding: close/spread/false equal except `bind=false` on regular_AXW at 128 threads (1.76 vs 0.57
  ms); numactl interleave and pretouch=0 show no consistent warm effect (pretouch helps the cold first call).

## Open items

- clustered_AXW stops scaling at ~7x although busy ratio is 1.0-1.3 and the same matrix with the same
  operand width in clustered_AX_W scales 37x. Remaining difference: the sparse operand T = X*W is produced
  just before the sparse pass in A(XW) order (written in per-thread blocks, then gathered across
  threads), while (AX)W gathers X read from input. Cheap test: run clustered-strong with `SPMM_ORDER=ax_w`.
- BLAS wins warm at 16 threads (regular_AXW 1.07 vs 1.72 ms) but its cold start is not measured there; the
  4-thread cut-over is a conservative guess for single-shot runs.
