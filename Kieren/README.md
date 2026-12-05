# Benchmarking and Performance Analysis

**Contribution: Kieren Gregory.** This directory contains benchmark drivers, Expanse batch scripts, correctness checks, and analysis for $Y=AXW$, where $A$ is a compressed sparse row (CSR) matrix. The experiments evaluate sequential performance, OpenMP schedules, and MPI rank scaling on regular and deliberately skewed synthetic matrices. The skewed inputs are not sampled real-world power-law graphs.

## Performance engineering method

I first established numerical correctness, then varied thread count, schedule, or MPI rank count while holding the input fixed. I repeated measurements, inspected stage times and run-to-run variation, and revised conclusions when larger inputs changed the scaling behavior. The initial $N=12{,}000$ OpenMP and $N=4{,}000$/$20{,}000$ MPI experiments established correctness and exposed short-run limitations. Following feedback that millisecond-scale tests were too small, I repeated the work at $N=160{,}000$ and $N=200{,}000$.

The larger inputs used $F=128$, $H=64$, seed 5522, and 16 nonzeros per row on average: $2{,}560{,}000$ and $3{,}200{,}000$ nonzeros, respectively. Regular rows had 16 nonzeros each; the synthetic irregular matrices had uneven row lengths but matched the regular matrices in dimensions and total nonzeros. The larger jobs used one warm-up and ten measured runs per configuration and reported medians. OpenMP used 1, 2, and 4 threads with static, dynamic, and guided schedules. MPI used 1/2/4 ranks on one node or 1/2/4/8 ranks in a two-node allocation. GCC 10.2.0 and `-O3` were used; the MPI environment used Open MPI 4.1.1, and the sequential/OpenMP jobs used single-threaded OpenBLAS. The successful larger two-node MPI runs launched via `srun --mpi=pmix`.

The C sequential/OpenMP timings cover computation and exclude text input and output. MPI timing reports maximum rank elapsed time and includes matrix distribution, computation, and gathering, but excludes file parsing and output-file writing. MPI strong-scaling speedup and efficiency are computed **within a single fixed-size allocation**:

$$
S_p=\frac{T_1}{T_p}, \qquad E_p=\frac{S_p}{p}.
$$

Here $T_1$ is the one-rank MPI median for the same input and allocation. OpenMP speedup versus sequential v21 uses $T_{\mathrm{seq}}/T_p$, a different baseline. Results from different input sizes, allocations, or timing boundaries must not be combined into one speedup calculation. Parallel outputs were compared with sequential references using absolute and relative tolerances of $10^{-4}$.

## Larger-input sequential and OpenMP results

| Input | Sequential v21 median | Guided, 4 threads | Speedup vs sequential v21 | Correctness |
| --- | ---: | ---: | ---: | --- |
| $N=160{,}000$, regular | 221.334 ms | 114.823 ms | 1.928× | Passed |
| $N=160{,}000$, irregular | 213.530 ms | 113.509 ms | 1.881× | Passed |
| $N=200{,}000$, regular | 470.970 ms | 194.064 ms | 2.427× | Passed |
| $N=200{,}000$, irregular | 464.344 ms | 243.007 ms | 1.911× | Passed |

All 18 input/schedule/thread configurations passed correctness at each size. The 200k sequential and OpenMP run times varied substantially between repetitions; their median speedups describe these allocations and are not precise estimates of performance on other allocations. In the earlier $N=12{,}000$ experiments, the OpenMP sparse stage improved with more threads, while the serial dense stage limited total speedup. The fastest schedule changed between the two small-input jobs, so those runs did not establish a consistently best schedule.

## Larger-input baseline MPI results

The following results are from the **$N=200{,}000$ two-node allocation**, holding the input fixed as ranks increase. Effective GFLOP/s is a nominal arithmetic-work estimate divided by the measured MPI interval, not a hardware-counter measurement.

| Input | Ranks | Median MPI time | Speedup vs 1 rank | Efficiency | Effective GFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular | 1 | 618.462 ms | 1.000× | 100.0% | 6.62 |
| Regular | 2 | 348.671 ms | 1.774× | 88.7% | 11.75 |
| Regular | 4 | 254.170 ms | 2.433× | 60.8% | 16.12 |
| Regular | 8 | 181.667 ms | 3.404× | 42.6% | 22.55 |
| Irregular | 1 | 600.327 ms | 1.000× | 100.0% | 6.82 |
| Irregular | 2 | 341.782 ms | 1.756× | 87.8% | 11.98 |
| Irregular | 4 | 251.358 ms | 2.388× | 59.7% | 16.30 |
| Irregular | 8 | 180.229 ms | 3.331× | 41.6% | 22.73 |

All eight rank/input configurations passed correctness. Eight ranks reduced total MPI time for both patterns, although efficiency fell with rank count. At eight ranks the interquartile ranges were 180.203–185.121 ms (regular) and 178.845–181.395 ms (irregular). The separate $N=160{,}000$ two-node experiment showed 3.396× regular and 3.219× irregular speedup at eight ranks, each against its own one-rank MPI run. Neither job isolated network, synchronization, or rank-imbalance costs, so the efficiency loss cannot be assigned to a measured cause. See [MPI benchmark details](MPI-BENCHMARK.md).

## Place within the four project approaches

The team's progress report proposes four final runnable approaches: basic sequential (Project 1), optimized sequential (Project 2), basic parallel (Project 3), and optimized parallel (Project 4). These experiments measure optimized sequential v21, an additional OpenMP prototype, and Zack's baseline MPI implementation. Zack's later node-shared MPI implementation is distinct optimized parallel work with separate results. **The measurements above are not a matched four-program comparison.** Such a comparison requires the frozen final executables, one saved input, verified output, stated thread/rank counts, and compatible timing boundaries. The team must also decide whether OpenMP is an additional study or one of its four final programs.

Zack's separate $N=40{,}000$ clustered-input partitioning experiment at 16 ranks reduced rank-local computation from 10.54 to 6.11 ms when balancing nonzeros, but MPI elapsed time improved from only 81.02 to 77.99 ms; CSR distribution took roughly 46–47 ms. This is a separate implementation and input, so those numbers do not belong on the 200k baseline MPI scaling plot.

## Reproducibility and limits

Earlier raw JSON results are committed in [`results/`](results/). The larger runs, their successful job records, and the diagnosis of failed compilation or MPI launches are documented in [`LOG.txt`](LOG.txt). **The 160k/200k raw JSON and larger-input batch scripts have not yet been committed to this branch.** The existing batch scripts default to smaller inputs, so upload the larger artifacts before describing the new experiments as reproducible from this repository. Failed runs were excluded from the performance data.

The synthetic irregular patterns do not establish behavior on sampled real-world graphs. No hardware counters or isolated network measurements were collected; cache misses, NUMA, bandwidth, and network effects are hypotheses rather than measured explanations. The 200k one-node shared-allocation MPI and sequential/OpenMP timings also had considerable spread, so the two-node MPI experiment provides the clearest large-input MPI scaling evidence here.
