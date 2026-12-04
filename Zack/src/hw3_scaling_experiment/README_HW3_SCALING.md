# HW3 larger-workload MPI scaling experiment

## Files and dependencies
Upload the five new files (generator C, generator Slurm script, scaling Python
script, scaling Slurm script, expected_factorial_sources.sha256) into Final_Project.
Keep existing `mpi_nodeshared_hw3_factorial.c`, `matrix_rect.c`, `matrix_rect.h`,
`test_matrix_rect.c`, `Makefile.hw3-factorial`, `validate_hw3_kernel_outputs.py`,
and `sequential-v21`. The expected source manifest comes from successful job
56166070. No existing source, driver, input or project-4 needs replacement.

## Generate data on Expanse
```
cd ~/Final_Project
df -h .
g=$(sbatch --parsable generate_scaling_inputs.sbatch)
echo "$g"
```
Generator uses C11 and libc/libm only. Four directories under `scaling-inputs/`:
medium (100000,128,64), intermediate (200000,128,64), large (400000,128,64),
wide (100000,512,256), each containing regular and clustered CSR, shared X/W,
metadata and SHA256 manifests. Each CSR has 16N nonzeros, valid zero-based
columns without duplicates and row pointers. Regular degree=16; clustered
rank weights proportional to (i+1)^-0.8, capped at N, with one minimum per row
and deterministic rounding to exact nnz. Hub rows are adjacent, not graph
communities. Columns are random distinct sorted per row; values and features
are deterministic positive quantized numbers, seed 20261130. This is a new
synthetic input family, NOT a reconstruction of the original 40k generator.
The input families hold shape, degree budget and random generation method fixed,
not the exact degree histogram at different N. A(XW) only for initial scaling.
Allow several GB for data, temporary outputs and logs; check allocation quota too.
Existing complete directories are verified and reused. A failed generation
leaves a hidden partial directory, not a published dataset. Do not start two
generator jobs concurrently. On completion verify `cat hw3-gen-${g%%;*}.out`.

## Stage 1: medium strong scaling and fixed-rank topology
Submit from the same directory. Dependencies assume generator job ID in g.
```
m1=$(sbatch --parsable --dependency=afterok:${g%%;*} --nodes=1 --ntasks-per-node=16 --export=ALL,SCALING_DATASET=medium,SCALING_RANKS=1:4:16 compare_hw3_scaling.sbatch)
m2=$(sbatch --parsable --dependency=afterok:${m1%%;*} --nodes=2 --ntasks-per-node=16 --export=ALL,SCALING_DATASET=medium,SCALING_RANKS=16:32 compare_hw3_scaling.sbatch)
m4=$(sbatch --parsable --dependency=afterok:${m2%%;*} --nodes=4 --ntasks-per-node=16 --export=ALL,SCALING_DATASET=medium,SCALING_RANKS=16:64 compare_hw3_scaling.sbatch)
echo "$m1 $m2 $m4"
```
If generation already completed, omit its dependency. Six measured repetitions
per variant (alternating order), one warm-up, three sequential reference runs
plus one warm-up per sparsity pattern per job. The baseline and combined build
use identical C source and flags, OpenBLAS linked and one BLAS/OMP thread per rank.
Rank counts distribute evenly among the allocated nodes (1/4/16 on node 1,
8/16 per node on 2, 4/16 per node on 4). The launcher uses rank-dependent ppr.
The driver verifies reported ranks, nodes, multiplication order, backend and
activation before accepting timings. Each variant and rank configuration is
validated against sequential-v21 at atol=rtol=1e-4 before timing. It retries
only the observed ORTE startup error with no application stdout, up to 3 retries.
Successful-run timing excludes failed attempts/delays; logs preserve them.

Expected CSV lines (including header): 73, 49, 49; integrated checks: 12, 8, 8.
Total 168 measurements. Check `sacct -j ... --format=JobID,State,Elapsed,ExitCode`,
`wc -l expanse-benchmarks/hw3-scaling-*.csv`, and
`grep -E 'validation|FAIL|ORTE_RETRY' hw3-scaling-*.out hw3-scaling-*.err`.
The job automatically compiles its own build, verifies checksums, runs standalone
kernel tests, and deletes only temporary result matrices after success.

## Stage 2 (after medium passes)
Repeat the three submissions with SCALING_DATASET=large to measure strong scaling
at 400k. For weak scaling, reuse medium/1node/16ranks and large/4nodes/64ranks;
run intermediate/2nodes/32ranks using SCALING_RANKS=32. This maintains 6250
rows and 100000 nonzeros per rank on average. This is workload-size weak scaling,
not equal memory/communication per rank: A is replicated per node, and XW is
computed by root-node ranks only. Test wide separately if warranted; same N and
nnz as medium but F=512 H=256. To avoid mixing experimental phases, submit
sequentially and compare the same metric, dataset and implementation.

## Analysis
Strong speedup T(1)/T(P) and efficiency speedup/P use the same implementation
and dataset. Report sequential-v21-relative compute speedup separately; `seq_ms`
is its reported compute-only time. Fixed-rank 16 across 1,2,4 nodes measures
placement overhead, not strong scaling. Weak efficiency T(16,100k)/T(P,N).
CSV phase timings and `seq_ms` are ms; `wall` and `seq_wall` are seconds.
`nnz_imbalance` is max/mean nonzeros per rank; `compute_min`, `compute_mean`
are rank-local computation in ms (max is `compute`). Rank-max phase times are
not additive. Report MPI elapsed, setup-inclusive and wall separately. Compare
medians and paired differences; six repetitions within a single allocation are
not independent cluster allocations. Root-node-only XW and per-node replication
can prevent crossover even with more rows. Wide features grow dense computation
quadratically in feature width, but also increase dense data movement.

## Local checks and limitations
Generator compiled warning-free and generated byte-identical small datasets;
checked CSR structure, uniqueness, dimensions, exact nnz and clustered row degree
ordering; sequential v21 compiled against local system BLAS and matched an
independent NumPy calculation for a small clustered input. The 100k degree
pattern was also generated with 1x1 feature dimensions as a generator test.
Driver exercised with a mock MPI launcher, actual sequential reference and
validator for two rank counts, both variants; CSV counts and fields verified.
Python and shell syntax checks passed. No real MPI execution or full-size timing
was possible locally. Full Expanse generation and numerical validation are
required. New positive-valued data may be less cancellation-sensitive than
signed data; retain the original factorial experiment as separate evidence.
