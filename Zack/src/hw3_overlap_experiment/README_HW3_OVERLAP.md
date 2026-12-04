# Homework 3-inspired MPI overlap experiment

This is an experimental branch of the supplied four-argument `mpi_nodeshared.c`, not a replacement for `project-4` or the submission Makefile. Both executables are built from the same experimental source; only `HW3_OVERLAP` differs.

- `control`: original blocking CSR broadcasts, partition, then root-node XW.
- `overlap`: for multi-node A(XW), leaders post nonblocking broadcasts of all CSR chunks, the root-node ranks compute XW using unchanged OpenBLAS and row decomposition, leaders complete the requests, and all ranks synchronize shared memory before reading CSR or XW. Partitioning follows completion. One node and (AX)W use the original blocking path. No explicit polling, feature paneling or custom dense kernel is introduced.

## Run on Expanse

Extract the archive locally and upload its contents into the existing flat benchmark directory on Expanse (the folder containing `sequential-v21`, `large-inputs/`, and `reverse-inputs/`). `validate_large_outputs.py` is the supplied validator; if already present, retain it if identical. The new standalone Makefile does not change `Makefile` or build the required submission executables. Run the following from that directory; the scripts use the provided module setup and account. Use sequential dependencies to avoid overlapping runs and the earlier launch issues.

```bash
j1=$(sbatch --parsable --nodes=1 --ntasks-per-node=16 compare_hw3_overlap.sbatch)
j2=$(sbatch --parsable --dependency=afterok:${j1%%;*} --nodes=2 --ntasks-per-node=8 compare_hw3_overlap.sbatch)
j4=$(sbatch --parsable --dependency=afterok:${j2%%;*} --nodes=4 --ntasks-per-node=4 compare_hw3_overlap.sbatch)
squeue -u "$USER"
```

The script holds total ranks at 16 and uses one rank per core with an even placement across nodes. It requires the existing regular and strongly clustered CSR files, primary and reverse feature matrices, and a working dynamically linked `sequential-v21` binary. It records input and source hashes (does not regenerate inputs). Check module/library paths if compilation fails. There are 60 measured MPI runs per job (3 datasets x 2 variants x 10 repetitions), plus warmups, sequential reference runs and correctness runs. Both variants are validated against v21 at atol=rtol=1e-4 before timing. Runs alternate ordering, with incremental CSV writes; if a job fails, its partial file is retained but is not a complete benchmark. New job IDs create new output files.

## Interpretation

CSV timing columns are milliseconds except `wall` and `seq_wall`, which are seconds. `seq_ms` is sequential compute-only median, not directly equivalent to MPI elapsed. Compare paired medians of `csr_xw` (maximum rank interval spanning CSR distribution, partition and XW), `elapsed`, `inclusive`, and `wall`. The overlap version's distribution time includes posting, completion, synchronization and partition; XW is local computation only. The control's XW includes its original node synchronization. Do not compare those individual phase values as identical metrics or add their maxima. The overlap changes collective type, scheduling and synchronization (two node barriers become one in the first phases); a speedup cannot be attributed exclusively to network overlap. MPI asynchronous progress is not guaranteed. The existing setup-inclusive metric retains the original timing boundaries and is not end-to-end; use external wall for application-level claims. One node and reverse order are negative controls. Only claim measured speedups after correctness and actual Expanse runs.

## Validation of package

Python syntax checks, shell syntax check, Makefile dry run, and a mock-process test of the benchmark driver (validation, timing parsing, overlap flag, CSV rows) passed. No MPI compiler/runtime or OpenBLAS development environment was available in the preparation container; the C implementation has not been compiled or run here, including real shared-memory and multi-node behavior. No performance results are claimed.
