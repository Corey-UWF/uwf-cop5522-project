#!/usr/bin/env python3
"""Scaling study for the MPI variants of Y = A X W (COP5522). Python 3.6 compatible.

For every dataset and rank count it validates each variant against sequential v21,
then times all variants with warm-ups and repetitions (variant order alternates so
no variant is always first). It reports several timers side by side, because they
measure different things:

  wall      the whole run as seen from outside (launcher, file input and output)
  elapsed   MPI elapsed time: the compute and communication phases only
  program   (new programs only) read + compute + write inside the program
  seq wall  sequential v21 timed the same way, including its own serial file I/O

A variant is NAME=EXE or NAME=EXE@VAR=VALUE,VAR=VALUE (environment settings, for
example scalable-dist=./mpi-scalable@SCALE_XW=distribute).

Example (inside an Expanse allocation):
  python3 scaling_study.py --reference ./sequential-v21 --nodes 2 --ranks 8 16 32 \
      --variant nodeshared=./mpi-nodeshared --variant scalable=./mpi-scalable \
      --dataset regular_AXW large-inputs/regular-A.csr large-inputs/X.dense large-inputs/W.dense \
      --csv expanse-benchmarks/scaling-2nodes.csv
"""
import argparse
import csv
import os
import re
import statistics
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATOR = next((p for p in (HERE / "validate_large_outputs.py",
                              HERE.parent / "tests" / "validate_large_outputs.py") if p.is_file()),
                 HERE / "validate_large_outputs.py")
LABELS = [("xw_ms", "Root XW"), ("exchange_ms", "Dense broadcast"), ("compute_ms", "Local computation"),
          ("elapsed_ms", "MPI elapsed time"), ("inclusive_ms", "MPI setup-inclusive time"),
          ("read_ms", "Input reading"), ("write_ms", "Output writing"),
          ("program_ms", "Program time (read + compute + write)")]
FIELDS = (["job_id", "dataset", "nodes", "ranks", "variant", "repetition", "wall_s"]
          + [key for key, _ in LABELS])


def launch(command, env, what):
    """Runs a command; retries the intermittent Open MPI daemon start-up failure."""
    for attempt in range(4):
        start = time.perf_counter()
        result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True)
        wall = time.perf_counter() - start
        if result.returncode == 0:
            return result.stdout, wall
        if attempt < 3 and re.search(r"ORTE|orted|daemon", result.stdout + result.stderr):
            print("  retrying %s after a launcher start-up failure (attempt %d)" % (what, attempt + 1),
                  flush=True)
            time.sleep(5)
            continue
        sys.exit("Command failed (%s): %s\n%s\n%s" % (what, " ".join(command), result.stdout[-1500:],
                                                      result.stderr[-1500:]))


def parse(output):
    values = {}
    for key, label in LABELS:
        match = re.search(r"^%s\s*=\s*([0-9.eE+-]+) seconds" % re.escape(label), output, re.M)
        values[key] = float(match.group(1)) * 1000.0 if match else None
    if values["elapsed_ms"] is None:
        sys.exit("No 'MPI elapsed time' in output:\n" + output[-1500:])
    return values


def parse_variant(text):
    name, _, rest = text.partition("=")
    exe, _, settings = rest.partition("@")
    env = {}
    for item in filter(None, settings.split(",")):
        key, _, value = item.partition("=")
        env[key] = value
    if not name or not exe:
        sys.exit("Bad --variant %r (use NAME=EXE or NAME=EXE@VAR=VALUE,...)" % text)
    return name, exe, env


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def cell(value, fmt):
    return fmt % value if value is not None else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="sequential v21 executable")
    parser.add_argument("--variant", action="append", required=True, metavar="NAME=EXE[@VAR=VAL,...]")
    parser.add_argument("--dataset", action="append", nargs=4, required=True,
                        metavar=("NAME", "A.csr", "X.dense", "W.dense"))
    parser.add_argument("--ranks", type=int, nargs="+", required=True)
    parser.add_argument("--nodes", type=int, default=int(os.environ.get("SLURM_JOB_NUM_NODES", "1")))
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--mpiexec", default="mpirun --bind-to core --map-by ppr:{ppn}:node -np {ranks}",
                        help="launcher template; {ranks} and {ppn} (ranks per node) are filled in")
    parser.add_argument("--env-flag", default="-x",
                        help="launcher option that exports a variable ('' to rely on inheritance)")
    parser.add_argument("--workdir", type=Path, default=Path("scaling-work"))
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.repetitions < 1 or args.warmups < 0:
        parser.error("Invalid repetition counts")
    for r in args.ranks:
        if r % args.nodes:
            parser.error("ranks (%d) must be divisible by nodes (%d)" % (r, args.nodes))
    variants = [parse_variant(v) for v in args.variant]
    base_env = dict((k, v) for k, v in os.environ.items() if not k.startswith("SCALE_"))
    job = os.environ.get("SLURM_JOB_ID", "local")
    args.workdir.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)

    def mpi_command(variant, ranks, a, x, w, out):
        name, exe, env = variant
        command = shlex.split(args.mpiexec.format(ranks=ranks, ppn=ranks // args.nodes))
        if args.env_flag:
            for key in sorted(env):
                command += [args.env_flag, key]
        return command + [exe, a, x, w, out], dict(base_env, **env)

    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()

        def record(**row):
            full = dict((f, "") for f in FIELDS)
            full.update(job_id=job, nodes=args.nodes, **row)
            writer.writerow(full)
            handle.flush()

        for dataset, a, x, w in args.dataset:
            expected = str(args.workdir / "expected.dense")
            scratch = str(args.workdir / "scratch.dense")
            print("\n=== %s (nodes=%d)" % (dataset, args.nodes), flush=True)

            seq_wall, seq_ms = [], []
            for rep in range(-1, args.repetitions):
                out, wall = launch([args.reference, a, x, w, expected], base_env, "sequential")
                if rep >= 0:
                    seq_wall.append(wall)
                    seq_ms.append(float(re.search(r"Time = ([0-9.eE+-]+) us", out).group(1)) / 1000.0)
                    record(dataset=dataset, ranks=1, variant="sequential-v21", repetition=rep + 1,
                           wall_s="%.6f" % wall, elapsed_ms="%.6f" % seq_ms[-1])
            seq_wall_med, seq_ms_med = statistics.median(seq_wall), statistics.median(seq_ms)
            print("sequential v21: compute %.2f ms, wall %.2f s (includes its serial file I/O)"
                  % (seq_ms_med, seq_wall_med), flush=True)

            table = {}
            for ranks in args.ranks:
                for variant in variants:  # correctness first
                    command, env = mpi_command(variant, ranks, a, x, w, scratch)
                    launch(command, env, "%s ranks=%d" % (variant[0], ranks))
                    check = subprocess.run([sys.executable, str(VALIDATOR), expected, scratch,
                                            "--atol", "1e-4", "--rtol", "1e-4"],
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           universal_newlines=True)
                    if check.returncode != 0:
                        sys.exit("VALIDATION FAILED: %s ranks=%d dataset=%s\n%s%s" % (
                            variant[0], ranks, dataset, check.stdout, check.stderr))
                samples = dict((v[0], []) for v in variants)
                for rep in range(-args.warmups, args.repetitions):
                    for variant in (variants if rep % 2 == 0 else variants[::-1]):
                        command, env = mpi_command(variant, ranks, a, x, w, scratch)
                        out, wall = launch(command, env, "%s ranks=%d" % (variant[0], ranks))
                        if rep < 0:
                            continue
                        sample = parse(out)
                        sample["wall_s"] = wall
                        samples[variant[0]].append(sample)
                        record(dataset=dataset, ranks=ranks, variant=variant[0], repetition=rep + 1,
                               wall_s="%.6f" % wall,
                               **dict((k, "" if v is None else "%.6f" % v) for k, v in sample.items()
                                      if k != "wall_s"))
                for variant in variants:
                    s = samples[variant[0]]
                    table[(ranks, variant[0])] = dict(
                        wall=median([r["wall_s"] for r in s]), elapsed=median([r["elapsed_ms"] for r in s]),
                        read=median([r["read_ms"] for r in s]), write=median([r["write_ms"] for r in s]),
                        program=median([r["program_ms"] for r in s]))
                print("  validated and timed ranks=%d" % ranks, flush=True)

            print("\n%s: medians of %d runs (validated against v21 at 1e-4)" % (dataset, args.repetitions))
            print("%6s %-16s %8s %9s %10s %9s %9s %10s %11s" % (
                "ranks", "variant", "wall(s)", "vs seq", "own 1-rank", "MPI(ms)", "read(ms)",
                "write(ms)", "program(ms)"))
            for ranks in args.ranks:
                for variant in variants:
                    t = table[(ranks, variant[0])]
                    own = table.get((args.ranks[0], variant[0]))
                    scale = (own["wall"] / t["wall"]) if own and args.ranks[0] == 1 else None
                    print("%6d %-16s %8.3f %8.2fx %10s %9.2f %9s %10s %11s" % (
                        ranks, variant[0], t["wall"], seq_wall_med / t["wall"],
                        cell(scale, "%.2fx"), t["elapsed"], cell(t["read"], "%.1f"),
                        cell(t["write"], "%.1f"), cell(t["program"], "%.1f")), flush=True)
    print("\nWrote %s" % args.csv)


if __name__ == "__main__":
    main()
