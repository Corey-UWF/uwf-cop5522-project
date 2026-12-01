# MPI Performance Benchmark

## Purpose

This benchmark evaluates the correctness and scalability of the MPI implementation of the sparse-dense matrix computation:

```math
Y = AXW
```

The experiments measure execution time, speedup, parallel efficiency, correctness, and the effect of increasing the number of MPI ranks.

Speedup is calculated as:

```math
S_p = \frac{T_1}{T_p}
```

Parallel efficiency is calculated as:

```math
E_p = \frac{S_p}{p}
```

where `T1` is the one-rank execution time and `Tp` is the execution time using `p` MPI ranks.

## Experimental Environment

The experiments ran on the SDSC Expanse system through SLURM compute-node allocations.

Software configuration:

- GCC 10.2.0
- Open MPI 4.1.1
- UCX 1.10.1
- SLURM 23.02.7
- Compiler optimization: `-O3`
- Random seed: 5522
- One warm-up execution
- Five measured executions per configuration
- Median time reported

The benchmark compared each MPI result with the sequential reference using:

- Absolute tolerance: `0.0001`
- Relative tolerance: `0.0001`

## One-Node Experiment

Expanse job `56167652` tested 1, 2, and 4 MPI ranks on one compute node.

Input configuration:

| Parameter | Value |
|---|---:|
| N | 4,000 |
| F | 128 |
| H | 64 |
| Nonzeros | 64,000 |
| Regular degree | 16 |
| Irregular median degree | 5 |
| Irregular maximum degree | 4,000 |
| Irregular empty rows | 80 |

### One-Node Results

| Workload | Ranks | Median time | Speedup | Efficiency |
|---|---:|---:|---:|---:|
| Regular | 1 | 10.624 ms | 1.000x | 100.0% |
| Regular | 2 | 8.246 ms | 1.288x | 64.4% |
| Regular | 4 | 8.936 ms | 1.189x | 29.7% |
| Irregular | 1 | 10.033 ms | 1.000x | 100.0% |
| Irregular | 2 | 8.408 ms | 1.193x | 59.7% |
| Irregular | 4 | 8.573 ms | 1.170x | 29.3% |

Two ranks produced the lowest median time for both workloads. Four ranks were slightly slower than two ranks. Additional MPI overhead is a plausible explanation, but the experiment did not isolate its components.

All six configurations passed correctness checking with zero failures and zero maximum absolute error.

## Two-Node Experiment

Expanse job `56168145` tested 1, 2, 4, and 8 MPI ranks using a two-node allocation.

SLURM assigned ranks as follows:

```text
4 ranks on exp-3-37
4 ranks on exp-3-38
```

The eight-rank configuration therefore crossed the network between two compute nodes.

Input configuration:

| Parameter | Value |
|---|---:|
| N | 20,000 |
| F | 128 |
| H | 64 |
| Nonzeros | 320,000 |
| Regular degree | 16 |
| Irregular median degree | 4 |
| Irregular 90th-percentile degree | 19 |
| Irregular 99th-percentile degree | 162 |
| Irregular maximum degree | 19,613 |
| Irregular empty rows | 400 |

### Two-Node Results

| Workload | Ranks | Median time | Speedup | Efficiency |
|---|---:|---:|---:|---:|
| Regular | 1 | 38.729 ms | 1.000x | 100.0% |
| Regular | 2 | 30.189 ms | 1.283x | 64.1% |
| Regular | 4 | 25.239 ms | 1.534x | 38.4% |
| Regular | 8 | 30.166 ms | 1.284x | 16.0% |
| Irregular | 1 | 38.805 ms | 1.000x | 100.0% |
| Irregular | 2 | 31.123 ms | 1.247x | 62.3% |
| Irregular | 4 | 25.220 ms | 1.539x | 38.5% |
| Irregular | 8 | 30.484 ms | 1.273x | 15.9% |

Four ranks produced the best performance:

- Regular speedup: `1.534x`
- Irregular speedup: `1.539x`
- Regular median time: `25.239 ms`
- Irregular median time: `25.220 ms`

Increasing from four to eight ranks increased runtime by approximately 20%. Parallel efficiency also decreased from approximately 38% at four ranks to 16% at eight ranks.

The eight-rank configuration crossed two nodes and ran slower than four ranks. Inter-node communication and synchronization likely contributed, but their individual costs were not measured in this benchmark.

All eight configurations passed correctness checking with zero failures and zero maximum absolute error.

## Partitioning Analysis

The new Expanse experiments measure MPI rank scaling. They do not independently compare equal-row and nonzero-balanced partitioning.

Zack's committed MPI measurements provide the partitioning comparison:

| Partitioning method | Local computation | Total elapsed time |
|---|---:|---:|
| Equal rows | 10.54 ms | 81.02 ms |
| Balanced nonzeros | 6.11 ms | 77.99 ms |

Balancing partitions by nonzeros reduced local sparse computation by approximately 42%. Total elapsed time improved by only approximately 3.7% because CSR distribution required approximately 46–47 ms.

The partitioning result demonstrates that balancing sparse work can reduce local computation, but communication and data-distribution costs may still dominate overall MPI performance.

## Correctness

Every measured configuration passed comparison with the sequential reference:

- One-node configurations: 6 of 6 passed
- Two-node configurations: 8 of 8 passed
- Maximum absolute error: `0.0`
- Total correctness failures: `0`

## Limitations

The one-node and two-node experiments used different input sizes. Their absolute execution times should not be compared directly. Scaling should be evaluated within each experiment.

The irregular input is a deterministic synthetic distribution designed to create uneven sparse-row work. It is not a sampled real-world power-law graph.

The MPI and OpenMP experiments also used different execution methods and timing configurations. Their absolute runtimes should not be treated as a direct implementation comparison.

Hardware counters were not collected, so memory bandwidth, cache behavior, and network traffic were not measured directly.

## Conclusions

The MPI implementation produced correct results at every tested rank count.

For the smaller one-node workload, two ranks produced the best performance. For the larger experiment, four ranks produced approximately `1.54x` speedup.

Eight ranks crossed two nodes but performed worse than four ranks, and parallel efficiency fell to approximately 16%. Communication and synchronization are plausible contributors to the slowdown, alongside other unmeasured costs.

The experiments show that additional MPI ranks do not guarantee better performance. Useful scaling depends on having enough computation per rank to offset communication, synchronization, distribution, and process-management costs.

## Reproduction

One-node experiment:

```bash
sbatch Kieren/expanse-mpi-one-node.sbatch
```

Two-node experiment:

```bash
sbatch Kieren/expanse-mpi-two-node.sbatch
```

Raw results:

```text
Kieren/results/mpi-one-node-56167652.json
Kieren/results/mpi-two-node-56168145.json
```

To regenerate the figures from the committed JSON files, install Matplotlib and run `python3 Kieren/plot_mpi_results.py` from the repository root. The plots are saved in `Kieren/graphs/`.
