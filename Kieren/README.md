# Performance Benchmarking and Experimental Analysis

**Primary contribution: Kieren Gregory.** This work measures sequential v21, an OpenMP sparse-row prototype, and MPI rank scaling on Expanse. It also analyzes the team's separate MPI partitioning experiments. The computation is $Y=AXW$, with $A$ stored in compressed sparse row (CSR) format. Uneven nonzeros per row can change the work assigned to threads and MPI ranks.

## Benchmark Methodology


The matched sequential and OpenMP experiment used a regular CSR matrix and a synthetically skewed CSR matrix. Both had $N=12{,}000$ rows and columns, $\mathrm{nnz}(A)=192{,}000$, $X$ of size $12{,}000\times128$, and $W$ of size $128\times64$. Regular rows had 16 nonzeros each. The skewed input had 240 empty rows, median row degree 4, and a maximum row degree of 12,000. Both inputs used the same dense matrices and deterministic seed 5522. The skewed input probes row imbalance; it is synthetic rather than a sampled real-world power-law graph.

The Expanse shared-partition job used one task and four allocated CPU cores, GCC 10.2.0, OpenBLAS 0.3.18 restricted to one thread, and the same `-O3` optimization level for sequential v21 and OpenMP. OpenMP threads were bound to cores. Static, dynamic, and guided scheduling were each measured with 1, 2, and 4 OpenMP threads. Every configuration had one warm-up and five measured runs; reported times are medians. All 18 OpenMP correctness configurations passed comparison against sequential v21 using `abs(actual - reference) <= 1e-4 + 1e-4*abs(reference)`.

The C programs time **computation only**, excluding text input and output. The matched run (Slurm job `56136397`, node `exp-5-28`) measured sequential v21 after the OpenMP configurations in the same allocation. Speedup relative to sequential v21 and efficiency are

$$
S_p=\frac{T_{\mathrm{seq}}}{T_p}, \qquad E_p=\frac{S_p}{p}.
$$

The OpenMP benchmark JSON also reports scaling relative to its own one-thread OpenMP time. That is a **different baseline** and should be labeled separately.

## Sequential and OpenMP Results

| Input | Schedule | Sequential v21 median | Four-thread OpenMP median | Speedup vs. sequential | Efficiency |
| --- | --- | ---: | ---: | ---: | ---: |
| Regular | Static | 10.479 ms | 8.665 ms | 1.209× | 30.2% |
| Regular | Dynamic | 10.479 ms | 8.851 ms | 1.184× | 29.6% |
| Regular | Guided | 10.479 ms | **8.508 ms** | **1.232×** | 30.8% |
| Skewed | Static | 10.322 ms | 8.812 ms | 1.171× | 29.3% |
| Skewed | Dynamic | 10.322 ms | 8.842 ms | 1.167× | 29.2% |
| Skewed | Guided | 10.322 ms | **8.497 ms** | **1.215×** | 30.4% |

The sparse stage improved as threads were added, but dense multiplication remained serial. For the skewed input with guided scheduling, median sparse-stage time fell from 4.345 ms at one thread to 2.108 ms at four threads; dense-stage time stayed near 6.4 ms. This limits total speedup even when sparse-row work is divided among threads. Guided had the lowest four-thread total median in the matched job. In the earlier Expanse job `56135668`, dynamic had the lowest four-thread median for the skewed input. The schedule differences are small and vary between jobs, so these results do not establish a consistently best schedule.

The full [OpenMP raw data](results/openmp-56136397.json) contains per-run times, stage times, input and source checksums, machine details, and correctness checks. The [matched comparison](results/comparison-56136397.json) contains five sequential measurements per input and speedups computed against sequential v21. The [earlier independent OpenMP run](results/openmp-56135668.json) documents variation between allocations. The first attempted job `56135607` failed while compiling an incompletely copied v21 source; no timings from that job were used.

## Independent MPI Scaling on Expanse

My [one-node MPI job](results/mpi-one-node-56167652.json) used $N=4{,}000$ and 64,000 nonzeros. Two ranks had the lowest median runtime for regular (8.246 ms, 1.288× relative to one rank) and synthetic irregular input (8.408 ms, 1.193×). My [two-node allocation](results/mpi-two-node-56168145.json) used $N=20{,}000$ and 320,000 nonzeros. Four ranks performed best: 25.239 ms and 1.534× for regular input, 25.220 ms and 1.539× for irregular input. Eight ranks were placed four per node and slowed to about 30 ms, with approximately 16% efficiency. All 14 MPI rank/workload configurations passed correctness against portable sequential v15. MPI speedups use the one-rank MPI median, not v15 time. The jobs used different input sizes, so compare scaling within each job rather than absolute runtimes across jobs. See [MPI methodology and analysis](MPI-BENCHMARK.md) and the [plotting script](plot_mpi_results.py).

## MPI Partitioning Analysis (Team Measurements)

Zack's MPI measurements used **different, larger inputs** (for the cases below, $N=40{,}000$) and must not be ranked directly against the 12,000-row OpenMP times. For the strongly clustered input at 16 ranks on two nodes, nonzero-balanced partitioning reduced median rank-local computation from approximately 10.54 ms (equal-row partitioning) to 6.11 ms. Median MPI elapsed time improved only from 81.02 to 77.99 ms, while CSR distribution took roughly 46–47 ms. Balancing nonzeros helped local computation, but communication limited the total benefit. These are medians from [Zack's two-node MPI results](https://github.com/Corey-UWF/uwf-cop5522-project/blob/zack/mpi-parallelization/Zack/expanse-benchmarks/mpi-multinode-2nodes-56009407.csv), not a separate MPI run by Kieren.

In [Zack's single-node large-input experiment](https://github.com/Corey-UWF/uwf-cop5522-project/blob/zack/mpi-parallelization/Zack/expanse-benchmarks/mpi-large-single-55961832.csv), the original equal-row adaptive MPI implementation on the regular input took a median 25.91 ms at one rank, 24.21 ms at two ranks, and 38.94 ms at 16 ranks. Adding ranks beyond two increased MPI elapsed time in that experiment. Later node-shared MPI variants changed where setup and communication appear in the timers; their MPI elapsed, setup-inclusive, and full wall times must be labeled separately when interpreting improvements.

These experiments support conclusions about serial dense work, row imbalance, and measured MPI communication costs. They do not establish cache misses, NUMA effects, or memory bandwidth as primary causes without separate measurements.

## Reproducing the OpenMP Experiment on Expanse

From the repository root, with `Kieren/` and `Roly/src/project1_fileio_blas_adaptive_v21.c` present, submit:

```sh
sbatch Kieren/expanse-comparison.sbatch
```

The script requests the course allocation `fsu125`, loads its recorded Expanse compiler and OpenBLAS modules, generates deterministic regular and skewed inputs, compiles sequential v21 and the OpenMP prototype, checks correctness, and saves `Kieren/results/openmp-JOBID.json` and `Kieren/results/comparison-JOBID.json`. The Slurm log is `Kieren/openmp-JOBID.out`. The helper `benchmark_mpi.py` supplies input generation and output comparison and supports Expanse's default Python 3.6. These Expanse-specific modules and allocation must be adjusted on another system.

For a direct sequential/OpenMP/MPI runtime ranking, all three implementations would need the same input files, hardware, and timing boundaries. The separate MPI results here are used to analyze MPI scalability and bottlenecks, not as a same-workload race against the OpenMP prototype.
