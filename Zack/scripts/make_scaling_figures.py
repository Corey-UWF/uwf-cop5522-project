#!/usr/bin/env python3
"""Figures for the Expanse scaling study (jobs 56170406, 56170407, 56170408).

Reads expanse-benchmarks/scaling-{1,2,4}nodes-*.csv (written by scripts/scaling_study.py)
and writes PNGs to figures/scaling/. Every figure says which timer it uses:

  wall          whole program as launched by mpirun: start-up, text input, compute, output.
                The sequential reference is sequential-v21 timed the same way.
  MPI elapsed   the timed section only (after input, before output). mpi_scalable leaves
                data distribution out of this timer because every node reads the files
                itself (that time is in "read"); the node-shared programs include it.
                Do not compare this timer between those two families across nodes.
  sequential    sequential-v21's own compute timer (no file I/O) for the MPI-timer figures.

Every value is the median of 10 runs. Usage (from the Zack directory):
  python3 scripts/make_scaling_figures.py
"""
import argparse
import csv
import sys
import textwrap
from collections import defaultdict
from pathlib import Path
from statistics import median

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is not installed: python3 -m pip install matplotlib")

ZACK = Path(__file__).resolve().parent.parent
DATASETS = ["regular_AXW", "clustered_AXW", "regular_AX_W", "clustered_AX_W"]
TITLES = {"regular_AXW": "Regular, A(XW)", "clustered_AXW": "Clustered, A(XW)",
          "regular_AX_W": "Regular, (AX)W", "clustered_AX_W": "Clustered, (AX)W"}
STYLE = {  # Okabe-Ito colors; distinct markers so black-and-white prints still work
    "nodeshared": dict(label="nodeshared (original)", color="#0072B2", marker="o"),
    "nodeshared-spec": dict(label="nodeshared-spec", color="#56B4E9", marker="s"),
    "nodeshared-proposal": dict(label="nodeshared-proposal", color="#CC3311", marker="D"),
    "scalable": dict(label="scalable (parallel I/O)", color="#009E73", marker="^"),
}
CONFIGS = [(1, 1), (1, 2), (1, 4), (1, 8), (1, 16), (2, 8), (2, 16), (2, 32),
           (4, 16), (4, 32), (4, 64)]
SEQ_STYLE = dict(color="black", linestyle="--", linewidth=1.2, label="sequential v21")


class Study:
    def __init__(self, paths):
        self.cells = defaultdict(list)
        for path in paths:
            for r in csv.DictReader(Path(path).open(newline="")):
                key = (r["dataset"], int(r["nodes"]), int(r["ranks"]), r["variant"])
                self.cells[key].append(r)

    def med(self, dataset, nodes, ranks, variant, field):
        values = [float(r[field]) for r in self.cells.get((dataset, nodes, ranks, variant), [])
                  if r[field] not in ("", "-")]
        return median(values) if values else None

    def sequential(self, dataset, field):
        values = [float(r[field]) for (d, _, _, v), rows in self.cells.items()
                  if d == dataset and v == "sequential-v21" for r in rows
                  if r[field] not in ("", "-")]
        return median(values)


def frame(rows, cols, title, note, width=None):
    w = width or 4.6 * cols + 0.8
    h = 3.7 * rows + 1.7
    fig, axes = plt.subplots(rows, cols, figsize=(w, h), constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(rect=(0, 0.75 / h, 1, 1 - 1.8 / h))
    fig.text(0.5, 1 - 0.12 / h, title, ha="center", va="top", fontsize=14, weight="bold")
    fig.text(0.5, 0.35 / h, textwrap.fill(note, width=int(w * 13)), ha="center",
             va="center", fontsize=8.5, color="dimgray")
    fig._h = h
    return fig, axes


def top_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for handle, label in zip(handles, labels):
        seen.setdefault(label, handle)
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center",
               bbox_to_anchor=(0.5, 1 - 0.55 / fig._h), ncol=len(seen), frameon=False,
               fontsize=9.5)


def config_axis(ax, ylabel=None):
    """Categorical x axis: one slot per (nodes, ranks), grouped by node count."""
    ax.set_xticks(range(len(CONFIGS)))
    ax.set_xticklabels([str(r) for _, r in CONFIGS], fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    ax.set_xlim(-0.6, len(CONFIGS) - 0.4)
    first = {}
    for i, (nodes, _) in enumerate(CONFIGS):
        first.setdefault(nodes, [i, i])[1] = i
    for k, (nodes, (a, b)) in enumerate(first.items()):
        if k:
            ax.axvline(a - 0.5, color="gray", linestyle=":", linewidth=0.8)
        ax.annotate("%d node%s" % (nodes, "" if nodes == 1 else "s"), xy=((a + b) / 2, 0),
                    xycoords=("data", "axes fraction"), xytext=(0, -26),
                    textcoords="offset points", ha="center", fontsize=8.5, color="dimgray")
    ax.set_xlabel("MPI ranks (total)", fontsize=9.5, labelpad=16)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5)


def series(study, dataset, variant, field):
    xs, ys = [], []
    for i, (nodes, ranks) in enumerate(CONFIGS):
        value = study.med(dataset, nodes, ranks, variant, field)
        if value is not None:
            xs.append(i)
            ys.append(value)
    return xs, ys


def fig_wall(study, out):
    fig, axes = frame(2, 2, "End-to-end wall time (whole program)",
                      "Timer: wall clock of the whole mpirun command, medians of 10 runs, "
                      "N=40000. Dashed line: sequential v21 timed the same way (it reads and "
                      "writes its own text files serially). Below the dashed line is faster than "
                      "sequential.")
    for ax, ds in zip(axes.flat, DATASETS):
        for variant, style in STYLE.items():
            xs, ys = series(study, ds, variant, "wall_s")
            ax.plot(xs, ys, color=style["color"], marker=style["marker"], label=style["label"],
                    linewidth=1.5, markersize=5)
        ax.axhline(study.sequential(ds, "wall_s"), **SEQ_STYLE)
        ax.set_title(TITLES[ds], fontsize=11)
        ax.set_ylim(bottom=0)
        config_axis(ax, "Wall time (s)")
    top_legend(fig, axes[0][0])
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_speedup(study, out):
    fig, axes = frame(2, 2, "Strong scaling on one node (MPI timer)",
                      "Timer: MPI elapsed (timed section only). Speedup is sequential v21's "
                      "compute time divided by the program's time; efficiency is speedup divided "
                      "by ranks. Fixed problem, N=40000, medians of 10 runs. Black dotted line: "
                      "ideal.")
    ranks = [1, 2, 4, 8, 16]
    for col, ds in enumerate(["regular_AXW", "clustered_AXW"]):
        seq = study.sequential(ds, "elapsed_ms")
        for variant, style in STYLE.items():
            speed = [seq / study.med(ds, 1, r, variant, "elapsed_ms") for r in ranks]
            axes[0][col].plot(ranks, speed, color=style["color"], marker=style["marker"],
                              label=style["label"], linewidth=1.5, markersize=5)
            axes[1][col].plot(ranks, [100 * s / r for s, r in zip(speed, ranks)],
                              color=style["color"], marker=style["marker"], linewidth=1.5,
                              markersize=5)
        axes[0][col].plot(ranks, ranks, color="black", linestyle=":", linewidth=1, label="ideal")
        axes[0][col].set_yscale("log", base=2)
        axes[0][col].set_ylabel("Speedup vs sequential compute", fontsize=9.5)
        axes[1][col].axhline(100, color="black", linestyle=":", linewidth=1)
        axes[1][col].set_ylabel("Parallel efficiency (%)", fontsize=9.5)
        axes[1][col].set_ylim(0, 120)
        axes[0][col].set_title(TITLES[ds], fontsize=11)
        for row in (0, 1):
            ax = axes[row][col]
            ax.set_xscale("log", base=2)
            ax.set_xticks(ranks)
            ax.set_xticklabels([str(r) for r in ranks])
            ax.minorticks_off()
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=9)
            ax.set_xlabel("MPI ranks (1 node)", fontsize=9.5)
    top_legend(fig, axes[0][0])
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_mpi_timer(study, out):
    fig, axes = frame(2, 2, "MPI-timer time across 1, 2 and 4 nodes",
                      "Timer: MPI elapsed (timed section only), log scale. CAUTION: the node-"
                      "shared programs include broadcasting A and the dense data between nodes; "
                      "scalable does not, because every node reads the files itself (that time is "
                      "in the read timer, see the wall-time figure). Compare these families only "
                      "on wall time.")
    for ax, ds in zip(axes.flat, DATASETS):
        for variant, style in STYLE.items():
            xs, ys = series(study, ds, variant, "elapsed_ms")
            ax.plot(xs, ys, color=style["color"], marker=style["marker"], label=style["label"],
                    linewidth=1.5, markersize=5)
        ax.axhline(study.sequential(ds, "elapsed_ms"), **SEQ_STYLE)
        ax.set_yscale("log")
        ax.set_title(TITLES[ds], fontsize=11)
        config_axis(ax, "MPI elapsed (ms)")
    top_legend(fig, axes[0][0])
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_breakdown(study, out):
    fig, axes = frame(1, 2, "Where scalable's time goes (whole program)",
                      "Timer: wall clock split into the program's own read, MPI elapsed "
                      "(compute) and write timers; 'other' is wall time minus the program's "
                      "total (mpirun start-up, MPI initialisation, window setup, shutdown) and "
                      "was not measured separately. Medians of 10 runs, N=40000.", width=11.5)
    parts = [("read_ms", "read (parallel)", "#56B4E9"), ("elapsed_ms", "compute (MPI elapsed)",
             "#0072B2"), ("write_ms", "format + write (parallel)", "#E69F00"),
             ("other", "other (start-up etc.)", "#999999")]
    for ax, ds in zip(axes.flat, ["regular_AXW", "clustered_AXW"]):
        bottoms = [0.0] * len(CONFIGS)
        for field, label, color in parts:
            heights = []
            for nodes, ranks in CONFIGS:
                wall = study.med(ds, nodes, ranks, "scalable", "wall_s") * 1000
                if field == "other":
                    used = sum(study.med(ds, nodes, ranks, "scalable", f) for f in
                               ("read_ms", "elapsed_ms", "write_ms"))
                    heights.append(max(wall - used, 0))
                else:
                    heights.append(study.med(ds, nodes, ranks, "scalable", field))
            ax.bar(range(len(CONFIGS)), heights, bottom=bottoms, color=color, label=label,
                   width=0.75)
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        ax.axhline(study.sequential(ds, "wall_s") * 1000, **SEQ_STYLE)
        ax.set_title(TITLES[ds], fontsize=11)
        config_axis(ax, "Time (ms)")
    top_legend(fig, axes[0][0])
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_partition(study, out):
    fig, axes = frame(1, 3, "Partitioning on the clustered matrix (one node, scalable)",
                      "equal = same rows per rank; nnz = same nonzeros per rank; cost = nonzeros "
                      "plus per-row cost (the default when these runs were made). Left: slowest "
                      "rank's compute (timed section). Middle and right: whole program. "
                      "Balancing nonzeros speeds the compute phase but unbalances output "
                      "formatting, which is proportional to rows. Medians of 10 runs, A(XW).",
                      width=14.5)
    modes = [("scalable-equal", "equal rows", "#E69F00", "s"),
             ("scalable-nnz", "equal nonzeros", "#CC3311", "D"),
             ("scalable", "cost (default then)", "#009E73", "^")]
    ranks = [1, 2, 4, 8, 16]
    fields = [("compute_ms", "Slowest rank's compute (ms)"), ("write_ms", "Format + write (ms)"),
              ("wall_s", "Wall time (s)")]
    for ax, (field, ylabel) in zip(axes.flat, fields):
        for variant, label, color, marker in modes:
            ax.plot(ranks, [study.med("clustered_AXW", 1, r, variant, field) for r in ranks],
                    color=color, marker=marker, label=label, linewidth=1.5, markersize=5)
        if field == "wall_s":
            ax.axhline(study.sequential("clustered_AXW", "wall_s"), **SEQ_STYLE)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ranks)
        ax.set_xticklabels([str(r) for r in ranks])
        ax.minorticks_off()
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=9)
        ax.set_xlabel("MPI ranks (1 node)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_ylim(bottom=0)
    top_legend(fig, axes[0][0])
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_xw(study, out):
    fig, axes = frame(1, 2, "Replicating vs distributing the dense XW (scalable)",
                      "Timer: MPI elapsed phases, regular A(XW), medians of 10 runs. replicate: "
                      "every node computes all of XW (no network). distribute: each node computes "
                      "a slice and the nodes exchange it with MPI_Allgatherv. Distributing "
                      "shrinks the XW phase but the exchange costs more than it saves.",
                      width=11.5)
    for ax, nodes in zip(axes.flat, (2, 4)):
        ranks_list = [r for n, r in CONFIGS if n == nodes]
        width = 0.38
        for k, (variant, label) in enumerate((("scalable", "replicate"),
                                              ("scalable-dist", "distribute"))):
            bottoms = [0.0] * len(ranks_list)
            for field, name, color in (("xw_ms", "XW", "#CC79A7"),
                                       ("exchange_ms", "exchange", "#56B4E9"),
                                       ("compute_ms", "sparse compute", "#0072B2")):
                heights = [study.med("regular_AXW", nodes, r, variant, field) for r in ranks_list]
                xs = [i + (k - 0.5) * width for i in range(len(ranks_list))]
                ax.bar(xs, heights, width, bottom=bottoms, color=color,
                       label=name if k == 0 else None, hatch="//" if k else None,
                       edgecolor="white", linewidth=0.5)
                bottoms = [b + h for b, h in zip(bottoms, heights)]
            for i, top in enumerate(bottoms):
                ax.text(i + (k - 0.5) * width, top, label[:3], ha="center", va="bottom",
                        fontsize=7.5)
        ax.set_xticks(range(len(ranks_list)))
        ax.set_xticklabels([str(r) for r in ranks_list])
        ax.set_xlabel("MPI ranks (%d nodes)" % nodes, fontsize=9.5)
        ax.set_ylabel("Time (ms)", fontsize=9.5)
        ax.set_title("%d nodes (rep = replicate, dis = distribute; hatched = distribute)" % nodes,
                     fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(labelsize=9)
    top_legend(fig, axes[0][0])
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_partition_rerun(study, rerun, out):
    """Same comparison as fig_partition, plus the I/O-aware partition, all from one job set."""
    fig, axes = frame(1, 3, "Partitioning, rerun with the I/O-aware partition (clustered, A(XW))",
                      "One node, mpi_scalable, jobs 56179449-56179451 (all three partitions "
                      "measured in the same jobs). io = nonzeros + per-row cost + the cost of "
                      "formatting and writing the row; cost = nonzeros + per-row cost; equal = "
                      "same rows per rank. Left: slowest rank's compute (timed section). Middle "
                      "and right: whole program; dashed line is sequential v21. Medians of 10 "
                      "runs.", width=14.5)
    modes = [("scalable-equal", "equal rows", "#E69F00", "s"),
             ("scalable-cost", "cost", "#CC3311", "D"),
             ("scalable", "io (new default)", "#009E73", "^")]
    ranks = [1, 2, 4, 8, 16]
    fields = [("compute_ms", "Slowest rank's compute (ms)"), ("write_ms", "Format + write (ms)"),
              ("wall_s", "Wall time (s)")]
    for ax, (field, ylabel) in zip(axes.flat, fields):
        for variant, label, color, marker in modes:
            ax.plot(ranks, [rerun.med("clustered_AXW", 1, r, variant, field) for r in ranks],
                    color=color, marker=marker, label=label, linewidth=1.5, markersize=5)
        if field == "wall_s":
            ax.axhline(study.sequential("clustered_AXW", "wall_s"), **SEQ_STYLE)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ranks)
        ax.set_xticklabels([str(r) for r in ranks])
        ax.minorticks_off()
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=9)
        ax.set_xlabel("MPI ranks (1 node)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_ylim(bottom=0)
    top_legend(fig, axes[0][0])
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bench-dir", type=Path, default=ZACK / "expanse-benchmarks")
    parser.add_argument("--out-dir", type=Path, default=ZACK / "figures" / "scaling")
    args = parser.parse_args()
    paths = []
    for n in (1, 2, 4):
        found = sorted(args.bench_dir.glob("scaling-%dnodes-*.csv" % n))
        if not found:
            sys.exit("Missing scaling-%dnodes-*.csv in %s" % (n, args.bench_dir))
        paths.append(found[-1])
    study = Study(paths)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, function in (("1_wall_time.png", fig_wall), ("2_strong_scaling_1node.png", fig_speedup),
                           ("3_mpi_timer_all_nodes.png", fig_mpi_timer),
                           ("4_scalable_breakdown.png", fig_breakdown),
                           ("5_partitioning.png", fig_partition), ("6_xw_replicate_vs_distribute.png", fig_xw)):
        function(study, args.out_dir / name)
        print("wrote", args.out_dir / name)
    rerun_files = sorted(args.bench_dir.glob("partition-1nodes-*.csv"))
    if rerun_files:
        fig_partition_rerun(study, Study(rerun_files[-1:]), args.out_dir / "7_partitioning_rerun.png")
        print("wrote", args.out_dir / "7_partitioning_rerun.png")


if __name__ == "__main__":
    main()
