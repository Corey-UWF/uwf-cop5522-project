#!/usr/bin/env python3
"""Summarise omp_bench.py CSV files into markdown tables and figures.

  python3 scripts/analyze_omp.py expanse-benchmarks/*.csv --out results

Writes <out>/summary.md and PNG figures (if matplotlib is available).
Every number is the median over rounds of the per-process measurement;
the number of rounds (n) is shown so thin data is visible.
Only rows with status 'ok' are used; invalid or failed rows are listed.
"""
import argparse
import collections
import csv
import statistics
import sys
from pathlib import Path


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                r["_file"] = str(p)
                rows.append(r)
    return rows


def med(rows, col):
    vals = [fnum(r.get(col)) for r in rows]
    vals = [v for v in vals if v is not None]
    return (statistics.median(vals), len(vals)) if vals else (None, 0)


def group(rows, *keys):
    g = collections.defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def fmt(v, digits=3):
    return "-" if v is None else ("%.*f" % (digits, v))


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(out) + "\n"


def thread_key(t):
    return int(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.csv)
    ok = [r for r in rows if r["status"] == "ok"]
    bad = [r for r in rows if r["status"] != "ok"]
    md = ["# OpenMP benchmark summary\n",
          "Sources: %s\n" % ", ".join(sorted(set(r["_file"] for r in rows))),
          "%d measurements ok, %d failed/invalid.\n" % (len(ok), len(bad))]
    if bad:
        c = collections.Counter((r["exp"], r["variant"], r["status"]) for r in bad)
        md.append("Failed or invalid configurations:\n")
        md.append(table(["exp", "variant", "status", "count"],
                        [list(k) + [n] for k, n in sorted(c.items())]))

    figs = {}

    # ---- sequential reference (from h2h) ----
    seq = {}
    for (ds,), g in group([r for r in ok if r["variant"] == "seq_v21"], "dataset").items():
        seq[ds] = med(g, "first_ms")[0]

    # ---- scaling ----
    sc = [r for r in ok if r["exp"] == "scaling"]
    if sc:
        md.append("\n## Thread scaling (recommended configuration)\n")
        md.append("Compute time = median of in-process repetitions (warm), then median "
                  "over rounds. Speedup is relative to omp-spmm with 1 thread"
                  + (" and to sequential v21 (cold, from the h2h runs)" if seq else "")
                  + ". Efficiency = speedup / threads.\n")
        for (ds,), g in sorted(group(sc, "dataset").items()):
            base = med([r for r in g if r["threads"] == "1"], "compute_ms")[0]
            body = []
            pts = []
            for (t,), gg in sorted(group(g, "threads").items(), key=lambda kv: thread_key(kv[0][0])):
                m, n = med(gg, "compute_ms")
                busy = med(gg, "busy_ratio")[0]
                sp = base / m if base and m else None
                row = [t, fmt(m, 3), n, fmt(sp, 2), fmt(sp / int(t) if sp else None, 2),
                       fmt(seq[ds] / m if seq.get(ds) and m else None, 2), fmt(busy, 3)]
                body.append(row)
                if sp:
                    pts.append((int(t), sp))
            md.append("### %s\n" % ds)
            md.append(table(["threads", "compute ms", "n", "speedup vs 1 thr", "efficiency",
                             "speedup vs seq v21", "busy max/mean"], body))
            figs.setdefault("scaling", {})[ds] = pts

    # ---- generic variant tables ----
    titles = {"sched": "Work distribution and heavy-row splitting",
              "kernel": "Kernels, fusion, chunk size and cost model",
              "numa": "Thread binding and memory placement",
              "io": "Serial vs parallel text I/O (end-to-end)"}
    for exp, title in titles.items():
        sub = [r for r in ok if r["exp"] == exp]
        if not sub:
            continue
        md.append("\n## %s\n" % title)
        value = "wall_s" if exp == "io" else "compute_ms"
        md.append("Values: %s (median over rounds)%s; lower is better; * marks the best "
                  "variant in each column.\n" % (
                      "external wall seconds" if exp == "io" else "compute ms",
                      "" if exp == "io" else ", with thread busy max/mean in brackets"))
        for (ds,), g in sorted(group(sub, "dataset").items()):
            threads = sorted(set(r["threads"] for r in g), key=thread_key)
            variants = sorted(set(r["variant"] for r in g))
            cell = {}
            for v in variants:
                for t in threads:
                    gg = [r for r in g if r["variant"] == v and r["threads"] == t]
                    m, n = med(gg, value)
                    b = med(gg, "busy_ratio")[0]
                    cell[(v, t)] = (m, b)
            best = {t: min((cell[(v, t)][0] for v in variants if cell[(v, t)][0] is not None),
                           default=None) for t in threads}
            body = []
            for v in variants:
                row = [v]
                for t in threads:
                    m, b = cell[(v, t)]
                    s = fmt(m, 3 if exp != "io" else 2)
                    if m is not None and m == best[t]:
                        s += "*"
                    if exp != "io" and b is not None:
                        s += " (%.2f)" % b
                    row.append(s)
                body.append(row)
            md.append("### %s\n" % ds)
            md.append(table(["variant"] + ["%s thr" % t for t in threads], body))

    # ---- head to head ----
    hh = [r for r in ok if r["exp"] == "h2h"]
    if hh:
        md.append("\n## Head to head (fresh process per measurement, cold single shot)\n")
        md.append("`compute` is each program's own timer (sequential: X*W + A*T; MPI: "
                  "'MPI elapsed time'; OpenMP: first repetition, so page faults and cold "
                  "caches are included as in the other programs).  `wall` is an external "
                  "timer around the whole process including parallel/serial text I/O.  "
                  "omp_basic = row-static, no heavy-row splitting, serial I/O; omp_best = "
                  "defaults.\n")
        for (ds,), g in sorted(group(hh, "dataset").items()):
            variants = ["seq_v21", "mpi_nodeshared", "omp_basic", "omp_best"]
            threads = sorted(set(int(r["threads"]) for r in g))
            body = []
            for t in threads:
                row = [t]
                for v in variants:
                    gg = [r for r in g if r["variant"] == v and int(r["threads"]) == (1 if v == "seq_v21" else t)]
                    c, _ = med(gg, "first_ms")
                    w, n = med(gg, "wall_s")
                    row.append("%s / %s" % (fmt(c, 2), fmt(w, 2)) if c is not None else "-")
                bc = med([r for r in g if r["variant"] == "omp_best" and int(r["threads"]) == t], "first_ms")[0]
                mc = med([r for r in g if r["variant"] == "mpi_nodeshared" and int(r["threads"]) == t], "first_ms")[0]
                bw = med([r for r in g if r["variant"] == "omp_best" and int(r["threads"]) == t], "wall_s")[0]
                mw = med([r for r in g if r["variant"] == "mpi_nodeshared" and int(r["threads"]) == t], "wall_s")[0]
                row.append(fmt(mc / bc if mc and bc else None, 2))
                row.append(fmt(mw / bw if mw and bw else None, 2))
                body.append(row)
            md.append("### %s  (cells: compute ms / wall s)\n" % ds)
            md.append(table(["threads/ranks"] + variants +
                            ["MPI/omp_best compute", "MPI/omp_best wall"], body))
            figs.setdefault("h2h", {})[ds] = {
                v: [(t, med([r for r in g if r["variant"] == v and int(r["threads"]) == t],
                            "first_ms")[0]) for t in threads] for v in variants[1:]}

    (args.out / "summary.md").write_text("\n".join(md))
    print("wrote", args.out / "summary.md")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: no figures written")
        return
    from matplotlib.ticker import FuncFormatter, NullFormatter

    def plain_axes(ax, xticks, yticks=None):
        """Label log axes with the actual numbers (1, 2, 4 ... 128; 0.5, 1, 10) instead of 2^n / 10^n."""
        fmt = FuncFormatter(lambda v, _: "%g" % v)
        ax.set_xticks(sorted(set(xticks)))
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
        if yticks is not None:
            ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(NullFormatter())

    if "scaling" in figs:
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for ds, pts in sorted(figs["scaling"].items()):
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=ds)
        top = max([p[0] for pts in figs["scaling"].values() for p in pts] or [1])
        ax.plot([1, top], [1, top], "k--", lw=0.8, label="ideal")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        plain_axes(ax, [p[0] for pts in figs["scaling"].values() for p in pts],
                   [1, 2, 4, 8, 16, 32, 64, 128])
        ax.set_xlabel("OpenMP threads")
        ax.set_ylabel("speedup vs 1 thread")
        ax.set_title("omp-spmm strong scaling")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out / "scaling.png", dpi=150)
    if "h2h" in figs:
        for ds, series in figs["h2h"].items():
            fig, ax = plt.subplots(figsize=(6, 4.2))
            for v, pts in series.items():
                pts = [p for p in pts if p[1] is not None]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=v)
            if seq.get(ds):
                ax.axhline(seq[ds], color="k", ls="--", lw=0.8, label="sequential v21")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            plain_axes(ax, [p[0] for pts in series.values() for p in pts],
                       [0.5, 1, 2, 5, 10, 20, 30])
            ax.set_ylim(0.5, 35)
            ax.set_xlabel("threads / MPI ranks (one node)")
            ax.set_ylabel("compute ms (cold, lower is better)")
            ax.set_title("head to head: %s" % ds)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(args.out / ("h2h-%s.png" % ds), dpi=150)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
