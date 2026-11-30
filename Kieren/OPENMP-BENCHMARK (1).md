## Expanse Measurements (Completed November 29, 2026)

Two Expanse jobs measured the OpenMP prototype using regular and synthetically
skewed CSR matrices with N=12,000, nnz(A)=192,000, F=128, and H=64. Each
schedule and thread count had one warm-up and five measured runs. GCC 10.2.0
compiled both C versions with `-O3`, and OpenBLAS 0.3.18 used one thread.
The C timers exclude text file input and output. All 18 OpenMP configurations
passed comparison against sequential v21.

- [Job 56135668](results/openmp-56135668.json) measured OpenMP scheduling.
- [Job 56136397](results/openmp-56136397.json) repeated the OpenMP experiment
  and measured sequential v21 on the same inputs and compute-node allocation.
  Its [matched comparison](results/comparison-56136397.json) records the
  sequential measurements and speedups against sequential v21.

| Input | Sequential v21 | Best four-thread OpenMP | Speedup vs. sequential | Efficiency |
| --- | ---: | ---: | ---: | ---: |
| Regular | 10.479 ms | Guided: 8.508 ms | 1.232x | 30.8% |
| Skewed | 10.322 ms | Guided: 8.497 ms | 1.215x | 30.4% |

The sparse stage improved with additional threads, but the serial dense stage
limited total speedup. Guided had the lowest four-thread median in the matched
job; dynamic had the lowest skewed-input median in the earlier job. These
small, changing differences do not establish a consistently best schedule.
The skewed input is synthetic rather than a sampled power-law graph.

To reproduce the matched experiment on Expanse, submit from the repository root:

```sh
sbatch Kieren/expanse-comparison.sbatch
```
