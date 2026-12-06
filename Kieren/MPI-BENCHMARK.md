# MPI Benchmark: Correctness and Strong Scaling

## Question and method

How does Zack's baseline, row-partitioned MPI implementation of $Y=AXW$ scale when rank count increases on fixed-size regular and synthetically irregular CSR inputs? The benchmark compiles the MPI source copy at `Zack/mpi_baseline.c`, generates deterministic input (seed 5522), and checks each output against Rolando's portable sequential v15. The v15 executable is **only a numerical reference**; MPI speedup uses the one-rank MPI median. The benchmark records source and input hashes to identify the measured copies.

For each input and allocation,

$$
S_p=\frac{T_1}{T_p}, \qquad E_p=\frac{S_p}{p},
$$

where $T_1$ is the one-rank MPI median, $T_p$ is the $p$-rank MPI median, and efficiency $E_p$ is expressed as a percentage in the tables. Matrix size is held fixed **within** each rank sweep: these are strong-scaling experiments, not weak-scaling results or speedups versus sequential v21.

The Expanse jobs used GCC 10.2.0, Open MPI 4.1.1, `-O3`, and single-threaded BLAS settings. The MPI timer is the maximum elapsed rank time and includes distribution, computation, and gathering. File input parsing, writing the output file, and full batch-job startup are excluded. Numerical comparison used absolute and relative tolerances of $10^{-4}$. The early pilot used one warm-up and five measured runs per configuration; the later 160k and 200k jobs used one warm-up and ten measured runs. Tables report medians.

## Primary result: 200,000 rows, two-node allocation

Both inputs had $N=200{,}000$, $F=128$, $H=64$, and $\operatorname{nnz}(A)=3{,}200{,}000$. Regular rows had 16 nonzeros each. The irregular input had uneven row lengths, including 4,000 empty rows, but the same total nonzeros. The job tested 1, 2, 4, and 8 ranks in a two-node allocation. The successful larger two-node jobs used `srun --mpi=pmix` after `mpirun` daemon failures in earlier attempts. Input and source hashes matched those in the separate 200k one-node MPI experiment.

| Input | Ranks | Median time (ms) | Speedup $S_p$ | Efficiency $E_p$ | Effective GFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular | 1 | 618.462 | 1.000× | 100.0% | 6.62 |
| Regular | 2 | 348.671 | 1.774× | 88.7% | 11.75 |
| Regular | 4 | 254.170 | 2.433× | 60.8% | 16.12 |
| Regular | 8 | 181.667 | 3.404× | 42.6% | 22.55 |
| Irregular | 1 | 600.327 | 1.000× | 100.0% | 6.82 |
| Irregular | 2 | 341.782 | 1.756× | 87.8% | 11.98 |
| Irregular | 4 | 251.358 | 2.388× | 59.7% | 16.30 |
| Irregular | 8 | 180.229 | 3.331× | 41.6% | 22.73 |

All eight rank/input configurations passed correctness checks. The eight-rank interquartile ranges were 180.203–185.121 ms regular and 178.845–181.395 ms irregular. Effective GFLOP/s estimates nominal arithmetic work divided by the measured MPI interval; it does not measure processor instructions or isolate sparse multiplication. Increasing ranks through eight reduced total time but lowered efficiency. The experiment did not separately measure communication, load imbalance, or synchronization costs, so it cannot establish which caused the efficiency decline.

## Supporting large-input runs

The $N=160{,}000$ two-node experiment used $F=128$, $H=64$, and $\operatorname{nnz}(A)=2{,}560{,}000$. It also improved through eight ranks:

| Input | 1 rank (ms) | 2 ranks (ms) | 4 ranks (ms) | 8 ranks (ms) | 8-rank speedup | 8-rank efficiency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | 499.097 | 281.772 | 203.875 | 146.947 | 3.396× | 42.5% |
| Irregular | 488.580 | 279.644 | 202.700 | 151.780 | 3.219× | 40.2% |

All eight configurations passed correctness. This is supporting evidence for the **within-allocation rank trend**, not another series in the 200k strong-scaling plot. The separate $N=200{,}000$ one-node shared-allocation job also passed all six correctness configurations, but its individual times varied widely. One-node regular medians for 1, 2, and 4 ranks were 1,187.845, 1,011.404, and 828.364 ms; irregular medians were 1,057.912, 1,013.702, and 874.474 ms. These came from a different node and allocation and are not the one-rank baseline for the two-node table.

## Earlier pilot and interpretation

The committed pilot JSONs used $N=4{,}000$ on one node and $N=20{,}000$ in a two-node allocation, with $F=128$, $H=64$, and 16 nonzeros per row on average. All 14 rank/input configurations passed correctness. Two ranks were fastest at 4k (8.246 ms regular; 8.408 ms irregular). Four ranks were fastest at 20k (25.239 and 25.220 ms); eight ranks increased time to 30.166 and 30.484 ms. Unlike those short pilot runs, eight ranks continued reducing time at 160k and 200k. The observed scaling limit therefore depended on input size and allocation; the pilot did not predict the larger-input trend.

These runs measure **baseline MPI rank scaling**, not Zack's later optimized node-shared MPI executable. In a separate $N=40{,}000$ clustered-input partitioning experiment at 16 ranks, Zack found that nonzero balancing reduced rank-local compute from 10.54 to 6.11 ms, while total MPI elapsed changed from 81.02 to 77.99 ms. The input, implementation, and timing context differ, so that experiment should not be joined to this rank-scaling series.

## Reproduction and reporting

The committed pilot data are [`mpi-one-node-56167652.json`](results/mpi-one-node-56167652.json) and [`mpi-two-node-56168145.json`](results/mpi-two-node-56168145.json). The committed `expanse-mpi-one-node.sbatch` and `expanse-mpi-two-node.sbatch` reproduce **those small-input jobs**, not the large runs summarized here. The 160k/200k raw JSON and larger-input batch scripts still need to be added to this branch. Job records and launch troubleshooting are in [`LOG.txt`](LOG.txt).

For graphs, show MPI median time and speedup against rank count, with regular and irregular as separate series. Keep 160k and 200k in separate panels or figures. Label the baseline as the one-rank MPI median **from the same input and allocation**; $S_p=p$ is the ideal reference. A direct Project 1–4 ranking requires final frozen executables on common inputs with compatible timing boundaries.

The irregular inputs are synthetic rather than sampled power-law graphs. No hardware counters or isolated network-cost measurements were collected. Cache, NUMA, memory bandwidth, and communication explanations require more evidence.
