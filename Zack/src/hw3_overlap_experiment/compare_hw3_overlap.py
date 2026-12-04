#!/usr/bin/env python3
"""Times MPI variants of Y = A X W on identical inputs and prints median phase times.

Every variant is first checked against the sequential reference, then timed with
warm-ups and repetitions (variant order alternates to avoid ordering bias).
Compatible with Python 3.6.

Example (inside an allocation):
  python3 scripts/compare_variants.py --reference ./sequential-v21 \
      --variant hybrid=./mpi-hybrid-timed --variant nodeshared=./mpi-nodeshared \
      --dataset regular large-inputs/regular-A.csr large-inputs/X.dense large-inputs/W.dense \
      --ranks 1 4 16 --mpiexec "mpirun --bind-to core"
"""
import argparse
import csv
import math
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

PHASES = [("distribution", "CSR distribution"), ("xw", "Root XW"),
          ("broadcast", "Dense broadcast"), ("compute", "Local computation"),
          ("gather", "Output gathering"), ("elapsed", "MPI elapsed time"),
          ("inclusive", "MPI setup-inclusive time"), ("csr_xw", "CSR plus XW"),
          ("read", "Input reading"), ("write", "Output writing")]
HERE = Path(__file__).resolve().parent
# Works from the repository layout (tests/ next to scripts/) and from a flat directory.
VALIDATOR = next((p for p in (HERE.parent / "tests" / "validate_large_outputs.py",
                              HERE / "validate_large_outputs.py") if p.is_file()),
                 HERE / "validate_large_outputs.py")


def run(command):
    start = time.perf_counter()
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    if result.returncode != 0:
        sys.exit("Command failed: %s\n%s\n%s" % (" ".join(command), result.stdout, result.stderr))
    return result.stdout, time.perf_counter() - start


def parse(output):
    values = {}
    for key, label in PHASES:
        match = re.search(r"^%s\s*=\s*([0-9.eE+-]+) seconds" % re.escape(label), output, re.M)
        if match is None:
            sys.exit("Missing '%s' in output:\n%s" % (label, output[-1500:]))
        values[key] = float(match.group(1)) * 1000.0
        if not math.isfinite(values[key]) or values[key] < 0:
            sys.exit("Invalid timing: %s" % key)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="sequential v21 executable")
    parser.add_argument("--variant", action="append", required=True, metavar="NAME=EXE")
    parser.add_argument("--dataset", action="append", nargs=4, required=True,
                        metavar=("NAME", "A.csr", "X.dense", "W.dense"))
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--mpiexec", default="mpirun")
    parser.add_argument("--workdir", type=Path, default=Path("."))
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--csv", type=Path, help="write every measurement to this file")
    args = parser.parse_args()
    variants = [v.split("=", 1) for v in args.variant]
    if [v[0] for v in variants] != ["control", "overlap"]:
        parser.error("Use --variant control=EXE --variant overlap=EXE in that order")
    if min(args.ranks) < 1 or args.nodes < 1 or args.repetitions < 1 or args.warmups < 0:
        parser.error("Invalid ranks, nodes, or repetition counts")
    launcher = shlex.split(args.mpiexec)
    args.workdir.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "nodes", "ranks", "variant", "rep", "seq_ms", "seq_wall", "overlap_active"] + [p[0] for p in PHASES] + ["wall"]
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="") as handle:
            csv.DictWriter(handle, fieldnames=fields).writeheader()

    for name, a, x, w in args.dataset:
        expected = str(args.workdir / "expected.dense")
        scratch = str(args.workdir / "scratch.dense")
        seq_times = []
        seq_walls = []
        for _ in range(args.warmups):
            run([args.reference, a, x, w, expected])
        for _ in range(args.repetitions):
            out, _wall = run([args.reference, a, x, w, expected])
            seq_walls.append(_wall)
            seq_times.append(float(re.search(r"Time = ([0-9.eE+-]+) us", out).group(1)) / 1000.0)
        seq = statistics.median(seq_times)
        seq_wall = statistics.median(seq_walls)
        print("\n== %s: sequential v21 median (compute only) = %.3f ms" % (name, seq), flush=True)
        print("%5s %-11s %9s %8s %8s %8s %8s %8s %8s %8s" % (
            "ranks", "variant", "elapsed", "distrib", "rootXW", "bcast", "compute", "gather",
            "wall(s)", "incl(ms)"), flush=True)
        for ranks in args.ranks:
            def command(exe):
                return launcher + ["-n", str(ranks), exe, a, x, w, scratch]
            for vname, exe in variants:                  # correctness first
                out, _wall = run(command(exe))
                checked, _ = run([sys.executable, str(VALIDATOR), expected, scratch,
                                  "--atol", "1e-4", "--rtol", "1e-4"])
                print("validation %s %d %s: %s" % (name, ranks, vname, checked.strip()), flush=True)
            samples = dict((vname, []) for vname, _ in variants)
            for rep in range(-args.warmups, args.repetitions):
                for vname, exe in (variants if rep % 2 == 0 else variants[::-1]):
                    out, wall = run(command(exe))
                    if rep >= 0:
                        sample = parse(out)
                        sample["wall"] = wall
                        samples[vname].append(sample)
                        active = re.search(r"^HW3 overlap active = ([01])$", out, re.M)
                        actual_nodes = re.search(r"\bNodes=(\d+)", out)
                        actual_ranks = re.search(r"\bRanks=(\d+)", out)
                        order = re.search(r"^Order=(\S+)", out, re.M)
                        if (not active or not actual_nodes or not actual_ranks or not order
                                or int(actual_nodes.group(1)) != args.nodes or int(actual_ranks.group(1)) != ranks):
                            sys.exit("Unexpected MPI configuration: " + out)
                        expected_active = int(vname == "overlap" and args.nodes > 1 and order.group(1) == "A(XW)")
                        if int(active.group(1)) != expected_active:
                            sys.exit("Unexpected overlap state: " + out)
                        row = dict(dataset=name, nodes=args.nodes, ranks=ranks, variant=vname,
                                   rep=rep+1, seq_ms=seq, seq_wall=seq_wall,
                                   overlap_active=int(active.group(1)), **sample)
                        if args.csv:
                            with args.csv.open("a", newline="") as handle:
                                csv.DictWriter(handle, fieldnames=fields).writerow(row)
            for vname, _ in variants:
                med = dict((k, statistics.median(s[k] for s in samples[vname]))
                           for k in [p[0] for p in PHASES] + ["wall"])
                print("%5d %-11s %9.3f %8.3f %8.3f %8.3f %8.3f %8.3f %8.2f %8.3f" % (
                    ranks, vname, med["elapsed"], med["distribution"], med["xw"],
                    med["broadcast"], med["compute"], med["gather"], med["wall"],
                    med["inclusive"]), flush=True)
                print("      combined CSR+XW %.3f ms" % med["csr_xw"], flush=True)



if __name__ == "__main__":
    main()
