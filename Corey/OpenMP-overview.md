# OpenMP portion: what we built, why, and what we learned

*Team notes (Corey), 30 November 2026. These notes are not the course report. They explain the reasoning so the
team can talk about the OpenMP work confidently, and they flag what is still unknown.*

---

## 1. The problem in one paragraph

We compute **Y = A · X · W**. A is a 40,000 × 40,000 **sparse** matrix (640,000 nonzeros, stored in CSR). X is a
dense 40,000 × F matrix and W is a dense F × H matrix. Matrix multiplication is associative, so there are two
orders:

* **A(XW):** do the small dense product X·W first, then one sparse product.
* **(AX)W:** do the sparse product A·X first, then a dense product.

Roly's sequential rule picks the order that does fewer operations: **A(XW) when H ≤ F, otherwise (AX)W**. That
keeps the sparse step 64 columns wide in both of our test cases. We kept the rule, and the experiments
confirmed it (section 5).

**Dataset names**

| Name | Inputs | Order used | Sparse step width |
|---|---|---|---|
| `regular_AXW` | regular A, F=128 → H=64 | A(XW) | 64 |
| `clustered_AXW` | clustered A, F=128 → H=64 | A(XW) | 64 |
| `regular_AX_W` | regular A, F=64 → H=128 | (AX)W | 64 |
| `clustered_AX_W` | clustered A, F=64 → H=128 | (AX)W | 64 |

**The two kinds of A**

* **Regular:** every row has 16 nonzeros, and each row's columns are close to the row itself. The work is
  evenly spread, and most memory reads stay near data the same core already owns. This is the friendly case.
* **Clustered (strong):** the row lengths follow a power law. The median row has 7 nonzeros and the longest
  has 12,047, and the heavy rows are bunched at the top of the matrix. The columns are random. This is the hard
  case: the work is badly unbalanced, and reads land anywhere in memory, including on the *other* CPU socket.

**The machine:** one SDSC Expanse compute node. It has 2 sockets of AMD EPYC 7742, 64 cores each, for 128 cores
in total. There are 8 NUMA domains, and groups of 4 cores share 16 MB of L3 cache.

---

## 2. Bottom line

Head-to-head job 56166701: cold single runs, median of 10, compute time in ms. "Best MPI" is Zack's
`mpi_nodeshared` at its best rank count, which is 32 ranks in every case.

| Dataset | Sequential v21 | Best MPI | **OpenMP best (128 threads)** | Speedup over sequential | Speedup over best MPI |
|---|---|---|---|---|---|
| regular_AXW | 21.34 | 7.05 | **0.98** | 21.9× | 7.2× |
| clustered_AXW | 26.88 | 8.15 | **3.18** | 8.5× | 2.6× |
| regular_AX_W | 21.85 | 7.07 | **0.90** | 24.2× | 7.8× |
| clustered_AX_W | 28.01 | 8.34 | **3.18** | 8.8× | 2.6× |

* **Whole program, including reading and writing files:** about 0.12–0.18 s for OpenMP best. The sequential
  program takes 1.5–2.3 s, and MPI takes 4 s at 32 ranks and rises to about 10–11 s at 128 ranks.
* **Regular matrices are close to the hardware limit.** Clustered matrices are limited by traffic between the
  two sockets (section 6).
* **"OpenMP basic"** is a straightforward version: row-split static schedule, no tuning, serial I/O. It stalls
  at 4–15 ms. The gap between basic and best is what the optimizations bought.

<p align="center"><img src="figures/speedup-omp_best.png" width="520" alt="omp_best strong scaling"></p>

<p align="center"><img src="figures/h2h-speedup-regular_AXW.png" width="330" alt="regular_AXW"> <img src="figures/h2h-speedup-clustered_AXW.png" width="330" alt="clustered_AXW"></p>

*Left: regular_AXW. Right: clustered_AXW. MPI is fastest at 32 ranks; OpenMP best keeps improving to 128 threads. On clustered_AXW at 64 and 128 the old rule actually ran 24 and 48 threads.*

---

## 3. How the program works (the pipeline)

1. **Parallel file reading.** The text input is split into chunks, each thread parses its own chunk, and the
   results are stitched together. This took wall time from about 1.75 s to about 0.12 s, and it is the biggest
   single win for whole-program time.
2. **Choose the order** (A(XW) or (AX)W) using Roly's rule.
3. **Plan the work once.** The rows are cut into one contiguous block per thread, so that every block has
   about the same number of *nonzeros* (`nnz_static`), not the same number of rows. Rows with at least 4,096
   nonzeros are split into 1,024-nonzero pieces and summed afterwards in a fixed order, so results do not depend
   on the thread count.
4. **Dense step.** This is a hand-written kernel at high thread counts. OpenBLAS is used only at 4 threads or
   fewer (`SPMM_DENSE=auto`).
5. **Sparse step.** Each thread walks its block of rows and gathers the needed rows of X or T.
   * In the (AX)W order, the sparse and dense steps are **fused**: after every 64 rows of A·X, the thread
     immediately multiplies those rows by W while they are still in its cache.
6. **Locality rule** (final version). The program measures what fraction of nonzeros point into the other half
   of the rows, which is the other socket. If more than 25% do, and the order is A(XW), it turns on **CLWB
   write-back** after the dense step. One parallel pass over the nonzeros decides this. The regular matrix
   measures about 0, the clustered one 0.50.
7. **Parallel output writing**, the mirror image of step 1.

Every behavior is controlled by an environment variable (`SPMM_*`), so each experiment toggles one thing
without recompiling. The README lists them all.

---

## 4. Why this route: the decisions and the evidence behind them

| Decision | Why | Evidence |
|---|---|---|
| Parallelize file I/O | I/O dominated whole-program time | Wall time about 1.75 s → 0.12 s |
| Balance by nonzeros, contiguous blocks (`nnz_static`) | Clustered rows differ by about 1,700× in cost, so balancing by rows fails; contiguous blocks keep each thread's data together | It beat dynamic, guided and round-robin schedules at 128 threads; dynamic scheduling's overhead was measurable |
| Split heavy rows | Rows of 12,047 nonzeros would otherwise make one thread finish last | Effect was small but kept; it also makes results independent of the thread count |
| Own dense kernel above 4 threads, OpenBLAS at ≤ 4 | OpenBLAS is excellent on one core (81% of peak) but has a 12–16 ms start-up cost at 128 threads, which is larger than the whole computation | Measured cold start; a 1-thread regression was found and fixed |
| Fuse the (AX)W panels | Use A·X rows while still in cache instead of writing 10 MB and reading it back | Part of the reason (AX)W datasets reach 24× |
| Keep Roly's order rule | It is the right call for single runs | Forcing the other order was 1.6–2× slower cold on clustered, and 10× slower on clustered_AX_W |
| `OMP_PROC_BIND=spread`, `OMP_PLACES=cores` | Pin each thread to a core; spread was slightly better on clustered | Tuning grid: 5–10% better on clustered, no difference on regular |
| Write-back rule (CLWB) only when the matrix points across sockets | The sparse step reads T rows that cores on the other socket just wrote; flushing them first makes those reads cheaper | −17% on clustered, reproduced on two nodes in an interleaved test; it hurts regular, which is why it is conditional |

---

## 5. What did not work (and why that is useful)

* **Dynamic, guided and round-robin schedules.** The per-chunk scheduling overhead and the loss of contiguous
  data outweighed the balance gain at 128 threads.
* **OpenBLAS at high thread counts.** The start-up cost dominates such a small problem.
* **Forcing (AX)W on clustered_AXW.** Repeated runs ("warm") were 2–3× *faster*: 0.93 against 3.14 ms at 128
  threads. Single runs ("cold") were *slower*: about 7.6 against 4.4 ms. So the best order depends on whether
  the same matrix is reused. Our benchmark is single-shot, so the rule stays.
* **Capping threads to 48 when the matrix is cross-socket heavy.** It looked like a win in two early jobs, then
  lost by 45% in a careful test. The cause was **binding**: with `close` binding, 48 threads sit on one socket
  and avoid the cross-socket traffic entirely. With `spread`, they straddle both sockets. It is now off by
  default, but still available as `SPMM_CAP`.
* **Socket-local copy of T** (`SPMM_REPL=1`), the idea from the NUMA graph-processing literature (Polymer,
  PPoPP 2015). Each socket keeps its own full copy of T, so every gather is local.
  * On clustered it ties write-back at 64 threads (3.18–3.22 ms).
  * The copy itself costs about 0.7 ms, against the 0.1 ms we estimated, which makes regular about 65% slower.
  * It is off by default.
* **Software prefetching** (`SPMM_PF`), after Ainsworth and Jones (2019). It had no measurable effect; the
  EPYC's out-of-order hardware already overlaps these reads.

---

## 6. How close to the hardware limits?

These come from a dedicated microbenchmark job (`limits.c`):

| Quantity | Measured | Reference |
|---|---|---|
| One core, single-precision matrix multiply | 58 GFLOP/s | 72 GFLOP/s peak, so 81% |
| Memory bandwidth, 128 threads | 291 GB/s | 346 GB/s STREAM copy measured by SDSC; 409.5 theoretical |
| Starting a parallel region, 128 threads | 37.7 µs | — |
| One barrier, 128 threads | 6.2 µs | — |
| Dense step time | ≈ 0.22 ms + 19.4 ms ÷ threads | It has a fixed floor near 0.2 ms |

What this means:

* **The problem is small for 128 cores.** At 128 threads each core does only about 86 µs of dense math, and
  OpenMP itself costs tens of µs per parallel region. The regular cases, at about 1 ms, are within roughly
  20–30% of what is achievable at this size.
* **The clustered cases are limited by the socket link, not by arithmetic or memory bandwidth.**
  * The clustered sparse step speeds up to 48–64 threads (one socket), then gets *worse*: 1.49 ms at 48
    threads, 2.99 ms at 128.
  * A gather microbenchmark shows why. Reading rows that other cores have just written takes 7.66 ms at 128
    threads. With write-back first it takes 4.84 ms, and once the data is settled in caches it takes 0.25 ms.

---

## 7. Lessons about measuring

1. **Cold and warm answers differ.** A single run ("cold") and the median of 30 repeated runs ("warm") gave
   *opposite* conclusions about the operation order. Measure the case you are graded on (single runs).
2. **Interleave configurations.** Running each configuration as a block of 15 runs let drift on the node
   masquerade as an optimization. The final test ran all configurations in random order on two different nodes.
3. **Binding changes what a thread count means.** "48 threads" is a different experiment under `close` (one
   socket) than under `spread` (two sockets).
4. **Single cold runs vary about ±15% between jobs**, and about 1% of runs take 10–60 ms (node jitter). Use
   medians and repeat counts, and quote ranges, not single numbers.
5. **Check outputs, not just times.** Every optimization was checked for identical or within-tolerance output.
   The test suite runs 600–3,700 configurations with 0 failures.

---

## 8. Open questions

* **Close binding plus a one-socket thread cap plus write-back.** This scored 3.07 ms in the early tuning grid,
  but it was never tested in the interleaved design. It might beat the final default of about 3.2 ms.
* **Why the socket-local copy costs 0.7 ms instead of about 0.1 ms.** The cause might be cross-socket copy
  bandwidth, or something about memory placement. It has not been investigated.
* **The (AX)W first-run penalty** of about 6 ms on clustered, cold. The hypothesis is that the first reads of X
  come from remote memory; this is untested.
* **Why MPI wall time grows to about 10 s at 128 ranks.** It is probably start-up or per-rank file I/O, but it
  has not been investigated, and it is Zack's code.
* **Larger problems.** All results are for N = 40,000. A larger N would give each core more work, and the
  scaling would likely look better. It has not been run.
* **How general the locality rule is.** The 25% threshold and the "half of the rows = other socket" model assume
  two sockets and our inputs. They are untested on the shuffled and moderate matrices.
* **Portability of write-back.** CLWB needs a CPU that has it and `-march=native`; elsewhere the switch silently
  does nothing.
* **Final numbers.** The head-to-head above ran the earlier rule with `close` binding. The final default
  (`spread`, write-back only) measured 3.18–3.31 ms on clustered in the settle jobs, which is the same within
  noise. A rerun with the final code is planned before the report.

---

## 9. Reproducing (one node on Expanse)

```bash
export BLAS_DIR=<OpenBLAS lib directory from spack>
module load slurm/expanse/23.02.7
sbatch slurm/omp_headtohead.sbatch    # sequential vs MPI vs OpenMP, ~41 min
sbatch slurm/omp_experiments.sbatch   # schedules, kernels, NUMA, I/O, scaling
sbatch slurm/omp_limits.sbatch        # hardware-limit microbenchmarks
sbatch slurm/omp_settle.sbatch        # interleaved comparison of the rule variants
```

The figures are produced from the CSVs in `expanse-benchmarks/` with `scripts/analyze_omp.py`. That needs
matplotlib, which does not work on the Expanse login nodes, so run it elsewhere.

**Main switches:**

| Variable | Default | Purpose |
|---|---|---|
| `SPMM_ORDER` | `auto` | `a_xw` or `ax_w` force an order |
| `SPMM_SCHED` | `nnz_static` | Also `balanced`, `rows_static`, `rows_dynamic`, `rows_guided` |
| `SPMM_DENSE` | `auto` | `blas` or `own` |
| `SPMM_LOCALITY` | `1` | The write-back rule |
| `SPMM_WB` | unset | Force write-back on or off |
| `SPMM_CAP` | `0` | Thread cap for the rule; 0 means no cap |
| `SPMM_REPL` | `0` | Socket-local copy of T (experiment) |
| `SPMM_PF` | `0` | Prefetch distance (experiment) |

---

### Sources for the two literature ideas

* K. Zhang, R. Chen, H. Chen, "NUMA-aware graph-structured analytics," PPoPP 2015 (Polymer).
* S. Ainsworth, T. M. Jones, "Software prefetching for indirect memory accesses: a microarchitectural
  perspective," ACM TOCS 36(3), 2019.
