"""Checks mpi-scalable against sequential v21.

It covers both multiplication orders, every SCALE_PARTITION / SCALE_XW setting,
real and emulated multi-node layouts, input files laid out in different ways
(parallel parsing splits files by bytes, so the layout matters), many ranks on
tiny files, the three output destinations, and malformed input.

Example:
  python3 tests/test_scalable.py --executable ./mpi-scalable \
      --reference ./sequential-v21 --mpiexec "mpirun --oversubscribe"
"""
import argparse
import math
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_balanced_mpi import compare, read_matrix, write_inputs  # noqa: E402

POWER_LAW = [0 if i % 11 == 10 else max(1, 64 // ((i + 1) ** 2)) for i in range(64)]
# (name, nonzeros in each row, features F, hidden H)
CASES = {
    "regular A(XW)": ([16] * 300, 128, 64),
    "regular (AX)W": ([16] * 300, 64, 128),
    "F equals H": ([3, 1, 4, 1, 5, 9, 2, 6], 5, 5),
    "empty rows": ([0, 0, 4, 0, 4, 0], 7, 3),
    "trailing empty rows A(XW)": ([3, 0, 2, 0, 0, 0], 4, 3),
    "trailing empty rows (AX)W": ([3, 0, 2, 0, 0, 0], 3, 4),
    "dominant row": ([1, 128, 0, 1], 3, 7),
    "more ranks than rows": ([1, 0, 2], 4, 4),
    "single row": ([5], 3, 2),
    "tiny 1x1": ([1], 1, 1),
    "zero nonzeros": ([0] * 5, 3, 7),
    "block tail A(XW)": ([0, 1, 2, 1, 0], 131, 130),
    "block tail (AX)W": ([0, 1, 2, 1, 0], 131, 133),
    "power law A(XW)": (POWER_LAW, 7, 3),
    "power law (AX)W": (POWER_LAW, 3, 7),
}
OPTION_SUBSET = ["regular A(XW)", "power law A(XW)", "dominant row", "trailing empty rows A(XW)",
                 "power law (AX)W", "zero nonzeros"]
FORMAT_SUBSET = ["empty rows", "tiny 1x1", "power law (AX)W", "block tail A(XW)", "single row"]
DEFAULT = ("io", "replicate")


def expected_bounds(pointers, workers, mode, use_xw_first, hidden, features):
    """The row blocks the C program should choose (computed independently)."""
    n = len(pointers) - 1
    nnz = pointers[-1]
    if mode == "equal" or nnz == 0:
        return [n * w // workers for w in range(workers + 1)]
    row_cost = 0 if mode == "nnz" else 1 + (0 if use_xw_first else hidden // 2)
    if mode == "io":
        width = hidden if use_xw_first else features
        row_cost += 2400 * hidden // width
    total = nnz + row_cost * n
    bounds, row = [0], 0
    for w in range(1, workers):
        while row < n and (pointers[row] + row_cost * row) * workers < total * w:
            row += 1
        bounds.append(row)
    bounds.append(n)
    return bounds


def run(command, env_extra=None, cwd=None, timeout=240):
    env = dict(os.environ)
    for key in ("SCALE_PARTITION", "SCALE_XW", "SCALE_OUTPUT", "SCALE_TEST_NODES"):
        env.pop(key, None)
    env.update(env_extra or {})
    return subprocess.run(command, env=env, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, universal_newlines=True, timeout=timeout)


def check_report(output, pointers, ranks, nodes, features, hidden, mode, xw):
    use_xw_first = hidden <= features
    assert "Order=" + ("A(XW)" if use_xw_first else "(AX)W") in output, output
    assert "Ranks=%d Nodes=%d OpenBLAS_threads=1" % (ranks, nodes) in output, output
    assert "Options: partition=%s xw=%s input=parallel output=parallel" % (mode, xw) in output, output
    bounds = expected_bounds(pointers, ranks, mode, use_xw_first, hidden, features)
    assert bounds == sorted(bounds) and bounds[0] == 0 and bounds[-1] == len(pointers) - 1
    rows = [b - a for a, b in zip(bounds, bounds[1:])]
    counts = [pointers[b] - pointers[a] for a, b in zip(bounds, bounds[1:])]
    assert "Rows per rank: min=%d max=%d" % (min(rows), max(rows)) in output, output
    assert "Nonzeros per rank: min=%d max=%d" % (min(counts), max(counts)) in output, output
    seconds = {}
    for label, value in re.findall(r"^(.*?) = ([0-9.]+) seconds", output, re.M):
        seconds[label] = float(value)
    for label in ("CSR distribution", "Root XW", "Dense broadcast", "Local computation",
                  "Output gathering", "MPI elapsed time", "MPI setup-inclusive time",
                  "Input reading", "Output writing", "Program time (read + compute + write)"):
        assert label in seconds and math.isfinite(seconds[label]) and seconds[label] >= 0, (label, output)
    assert seconds["MPI setup-inclusive time"] >= seconds["MPI elapsed time"], output
    assert seconds["Program time (read + compute + write)"] >= max(
        seconds["Input reading"], seconds["MPI elapsed time"], seconds["Output writing"]) * 0.999, output
    if xw == "replicate" or nodes == 1 or not use_xw_first:
        assert "dense XW = 0.000 MiB" in output, output


def reformat(path, kind, header_tokens, row_width, rng):
    """Rewrites a matrix file with the same numbers in a different layout."""
    tokens = Path(path).read_text().split()
    head, data = tokens[:header_tokens], tokens[header_tokens:]
    if kind == "rows":
        lines = [" ".join(head)]
        lines += [" ".join(data[i:i + row_width]) for i in range(0, len(data), row_width)]
        text = "\n".join(lines) + "\n"
    elif kind == "crlf":
        text = "\r\n".join(head + data) + "\r\n"
    else:  # ragged: random runs of blanks, tabs and newlines, with leading and trailing space
        seps = [" ", "  ", "\t", "\n", " \n ", "\r\n", "\n\n", "   \t "]
        text = rng.choice(seps)
        for token in head + data:
            text += token + rng.choice(seps)
        text += "\n\n"
    Path(path).write_bytes(text.encode())


def mutate(path, how):
    tokens = Path(path).read_text().split()
    if how == "truncate":
        tokens = tokens[:-3]
    elif how == "letters":
        tokens[len(tokens) // 2] = "abc"
    elif how == "header_rows":
        tokens[0] = str(int(tokens[0]) + 1)
    elif how == "decreasing":  # row pointers 0 a b ... : swap two so they decrease
        tokens[4], tokens[5] = tokens[5], tokens[4]
    elif how == "column_range":
        n = int(tokens[0])
        tokens[3 + (n + 1)] = str(n + 5)
    Path(path).write_text(" ".join(tokens) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--executable", default="./mpi-scalable")
    parser.add_argument("--reference", required=True, help="sequential v21 executable")
    parser.add_argument("--mpiexec", default="mpirun", help="launcher command, may include options")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3, 4, 7, 16])
    parser.add_argument("--nodes", type=int, nargs="+", default=[0, 2, 3],
                        help="0 = real node layout; k > 0 pretends there are k nodes")
    parser.add_argument("--quick", action="store_true", help="skip the option and format sweeps")
    args = parser.parse_args()
    launcher = shlex.split(args.mpiexec)
    exe = str(Path(args.executable).resolve())
    reference = str(Path(args.reference).resolve())
    runs = 0

    def launch(ranks, files, out, mode, xw, pretend, cwd=None, extra=None):
        env = {"SCALE_PARTITION": mode, "SCALE_XW": xw}
        if pretend:
            env["SCALE_TEST_NODES"] = str(pretend)
        env.update(extra or {})
        return run(launcher + ["-n", str(ranks), exe] + files + ([str(out)] if out else []), env, cwd)

    with tempfile.TemporaryDirectory(prefix="scalable-tests-") as temp:
        directory = Path(temp)
        prepared = {}
        for index, (name, (degrees, features, hidden)) in enumerate(CASES.items()):
            case_dir = directory / ("case%02d" % index)
            case_dir.mkdir()
            a, x, w, pointers = write_inputs(case_dir, degrees, features, hidden)
            expected = case_dir / "expected.dense"
            result = run([reference, str(a), str(x), str(w), str(expected)])
            assert result.returncode == 0, result.stderr
            prepared[name] = (case_dir, a, x, w, pointers, expected, features, hidden)

        def check(name, ranks, pretend, mode, xw, files=None, label=""):
            nonlocal runs
            case_dir, a, x, w, pointers, expected, features, hidden = prepared[name]
            out = case_dir / "actual.dense"
            if out.exists():
                out.unlink()
            result = launch(ranks, [str(p) for p in (files or (a, x, w))], out, mode, xw, pretend)
            assert result.returncode == 0, "%s %s ranks=%d nodes=%d %s/%s: %s" % (
                name, label, ranks, pretend, mode, xw, result.stderr)
            nodes = min(pretend, ranks) if pretend else 1
            error = compare(expected, out)
            try:
                check_report(result.stdout, pointers, ranks, nodes, features, hidden, mode, xw)
            except AssertionError:
                # A system clock stepped backwards (seen in WSL with MPICH) gives negative
                # timers. The output was already compared above, so only rerun the report check.
                if " = -" not in result.stdout:
                    raise
                result = launch(ranks, [str(p) for p in (files or (a, x, w))], out, mode, xw, pretend)
                assert result.returncode == 0, result.stderr
                compare(expected, out)
                check_report(result.stdout, pointers, ranks, nodes, features, hidden, mode, xw)
            runs += 1
            return error

        # 1. Every case, default options, standard layout.
        for name in CASES:
            worst = max(check(name, r, p, *DEFAULT) for p in args.nodes for r in args.ranks)
            print("PASS %-28s max abs error vs v21 = %.3g" % (name, worst))

        # The default partition (no environment variable) is the I/O-aware one.
        case_dir, a, x, w, pointers, expected, features, hidden = prepared["power law A(XW)"]
        result = run(launcher + ["-n", "4", exe, str(a), str(x), str(w), str(case_dir / "default.dense")])
        assert result.returncode == 0, result.stderr
        assert "Options: partition=io xw=replicate" in result.stdout, result.stdout
        compare(expected, case_dir / "default.dense")
        print("PASS default partition is io")

        if not args.quick:
            # 2. Every partition / XW setting on a subset of cases.
            for mode in ("io", "cost", "equal", "nnz"):
                for xw in ("replicate", "distribute"):
                    if (mode, xw) == DEFAULT:
                        continue
                    for name in OPTION_SUBSET:
                        for p in (0, 3):
                            for r in (3, 16):
                                check(name, r, p, mode, xw)
                    print("PASS options partition=%s xw=%s" % (mode, xw))

            # 3. The same numbers laid out differently.
            rng = random.Random(5522)
            for kind in ("rows", "crlf", "ragged"):
                for name in FORMAT_SUBSET:
                    case_dir, a, x, w, pointers, expected, features, hidden = prepared[name]
                    fdir = case_dir / ("fmt-" + kind)
                    fdir.mkdir(exist_ok=True)
                    files = []
                    for src, header, width in ((a, 3, 10 ** 9), (x, 2, features), (w, 2, hidden)):
                        dst = fdir / src.name
                        dst.write_bytes(src.read_bytes())
                        reformat(dst, kind, header, width, rng)
                        files.append(dst)
                    for p in (0, 2):
                        for r in (1, 7, 16):
                            check(name, r, p, *DEFAULT, files=files, label="layout=" + kind)
                print("PASS input layout: %s" % kind)

        # 4. Output destinations.
        case_dir, a, x, w, pointers, expected, features, hidden = prepared["regular A(XW)"]
        run_dir = case_dir / "cwd"
        run_dir.mkdir(exist_ok=True)
        files = [str(a), str(x), str(w)]
        result = launch(4, files, None, "cost", "replicate", 2, cwd=run_dir)
        assert result.returncode == 0, result.stderr
        compare(expected, run_dir / "Y.dense")
        named = case_dir / "named.dense"
        result = launch(4, files, None, "cost", "replicate", 0, cwd=run_dir, extra={"SCALE_OUTPUT": str(named)})
        assert result.returncode == 0, result.stderr
        compare(expected, named)
        result = launch(5, files, None, "cost", "replicate", 2, cwd=run_dir, extra={"SCALE_OUTPUT": "-"})
        assert result.returncode == 0, result.stderr
        assert "Order=" in result.stderr and "Order=" not in result.stdout
        piped = case_dir / "piped.dense"
        piped.write_text(result.stdout)
        compare(expected, piped)
        longer = case_dir / "longer.dense"  # an older, longer file must be truncated, not overwritten in place
        longer.write_text("x" * (read_matrix(expected)[0][0] * 4000))
        result = launch(4, files, longer, "cost", "replicate", 2)
        assert result.returncode == 0, result.stderr
        compare(expected, longer)
        print("PASS output: three arguments (file, named file, stdout) and truncation of an older file")
        runs += 4

        # 5. Bad input must stop every rank with an error, not hang or write a wrong answer.
        for how, which in (("truncate", "x"), ("letters", "x"), ("header_rows", "x"), ("letters", "w"),
                           ("decreasing", "a"), ("column_range", "a")):
            bdir = case_dir / ("bad-%s-%s" % (how, which))
            bdir.mkdir(exist_ok=True)
            copies = {}
            for key, src in (("a", a), ("x", x), ("w", w)):
                dst = bdir / src.name
                dst.write_bytes(src.read_bytes())
                copies[key] = dst
            mutate(copies[which], how)
            out = bdir / "bad.dense"
            result = launch(3, [str(copies[k]) for k in "axw"], out, "cost", "replicate", 2)
            assert result.returncode != 0, "bad input (%s %s) was accepted" % (how, which)
        result = launch(3, [str(a), str(x), str(case_dir / "missing.dense")], case_dir / "bad.dense",
                        "cost", "replicate", 0)
        assert result.returncode != 0
        for var, value in (("SCALE_PARTITION", "bogus"), ("SCALE_XW", "bogus")):
            env = {"SCALE_PARTITION": "cost", "SCALE_XW": "replicate", var: value}
            result = run(launcher + ["-n", "2", exe] + files + [str(case_dir / "bad.dense")], env)
            assert result.returncode != 0, var
        result = run(launcher + ["-n", "2", exe] + files + ["a", "b"])
        assert result.returncode != 0
        print("PASS malformed input, missing file, bad options and bad usage stop with an error")
    print("ALL PASSED: %d program runs matched sequential v21" % runs)


if __name__ == "__main__":
    main()
