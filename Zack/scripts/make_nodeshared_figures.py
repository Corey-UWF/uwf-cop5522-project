#!/usr/bin/env python3
"""Final figures for the node-shared MPI study (COP5522, Expanse).

Reads the raw benchmark CSVs in expanse-benchmarks/ and writes PNGs to figures/final/.
Every variant keeps one color and marker in every figure. Each figure says which
timer it uses, because the timers measure different work:

  MPI elapsed      starts after the input is read; excludes communicator and
                   shared-window setup.
  setup-inclusive  MPI elapsed plus that setup (not recorded in the 1-node sweep).
  wall             whole program, including serial text input and output.
  sequential       v21 compute-only median; no MPI setup and no file I/O.

Usage (from the Zack directory):
  python3 scripts/make_nodeshared_figures.py
Requires matplotlib 3.4 or newer.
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
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
except ImportError:
    sys.exit("matplotlib is not installed: python3 -m pip install matplotlib")

ZACK = Path(__file__).resolve().parent.parent

VARIANTS = ["nodeshared", "nodeaware", "replicated", "hybrid"]
STYLE = {  # Okabe-Ito colors; distinct markers so black-and-white prints still work
    "nodeshared": dict(label="Node-shared", color="#0072B2", marker="o"),
    "nodeaware": dict(label="Node-aware", color="#E69F00", marker="s"),
    "replicated": dict(label="Replicated CSR", color="#009E73", marker="^"),
    "hybrid": dict(label="Original hybrid", color="#CC3311", marker="D"),
}
DATASETS = ["regular_AXW", "clustered_AXW", "regular_AX_W", "clustered_AX_W"]
TITLES = {"regular_AXW": "Regular, A(XW)", "clustered_AXW": "Clustered, A(XW)",
          "regular_AX_W": "Regular, (AX)W", "clustered_AX_W": "Clustered, (AX)W"}
SEQ_KEY = {"regular_AXW": ("large_regular", "A(XW)"),
           "clustered_AXW": ("clustered_strong", "A(XW)"),
           "regular_AX_W": ("large_regular", "(AX)W"),
           "clustered_AX_W": ("clustered_strong", "(AX)W")}
PHASES = [("distribution", "CSR distribution"), ("xw", "Root-node XW"),
          ("broadcast", "Dense broadcast"), ("compute", "Local compute"),
          ("gather", "Output gather")]
PHASE_COLORS = ["#999999", "#CC79A7", "#56B4E9", "#0072B2", "#F0E442"]
SEQ_STYLE = dict(color="black", linestyle="--", linewidth=1.2)


class Table:
    """Rows of one benchmark CSV, with medians by (dataset, ranks, variant)."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows = list(csv.DictReader(self.path.open(newline="")))
        if not self.rows:
            raise SystemExit("No measurements in %s" % path)
        self.fields = set(self.rows[0].keys())

    def values(self, dataset, ranks, variant, field):
        out = [float(r[field]) for r in self.rows
               if r["dataset"] == dataset and int(r["ranks"]) == ranks
               and r["variant"] == variant]
        if not out:
            raise KeyError("%s: no %s/%d/%s" % (self.path.name, dataset, ranks, variant))
        return out

    def med(self, dataset, ranks, variant, field):
        return median(self.values(dataset, ranks, variant, field))

    def has(self, field):
        return field in self.fields


def load_sequential(path):
    groups = defaultdict(list)
    for r in csv.DictReader(open(path, newline="")):
        groups[(r["dataset"], r["order"])].append(float(r["time_ms"]))
    return {d: median(groups[k]) for d, k in SEQ_KEY.items()}


def find(bench, pattern):
    matches = sorted(bench.glob(pattern))
    if not matches:
        sys.exit("Missing input matching %s in %s" % (pattern, bench))
    return matches[-1]


def new_figure(rows, cols, title, note, legend_keys=None, size=None):
    """Axes grid with fixed bands above (title, legend) and below (note) it."""
    w, h = size or (4.2 * cols + 0.8, 3.7 * rows + 1.7)
    top_in, bottom_in = 1.05, 0.7
    fig, axes = plt.subplots(rows, cols, figsize=(w, h), constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(rect=(0, bottom_in / h, 1, 1 - (top_in + bottom_in) / h))
    fig.text(0.5, 1 - 0.12 / h, title, ha="center", va="top", fontsize=14, weight="bold")
    fig.text(0.5, 0.22 / h, textwrap.fill(note, width=int(w * 13)), ha="center", va="center",
             fontsize=8.5, color="dimgray")
    fig._band_h = h
    return fig, axes


def legend(fig, handles_from, extra=None):
    handles, labels = handles_from.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center",
               bbox_to_anchor=(0.5, 1 - 0.55 / fig._band_h), ncol=len(seen),
               frameon=False, fontsize=9.5)


def tidy(ax, ylabel=None, xlabel=None):
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5)


def log2_ranks(ax, ranks):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ranks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(r) for r in ranks]))
    ax.xaxis.set_minor_locator(NullLocator())


def save(fig, out, name):
    path = out / name
    fig.savefig(str(path), dpi=200)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- figures

def fig_single_node_scaling(sweep, seq, out):
    ranks = [1, 2, 4, 8, 16]
    fig, axes = new_figure(2, 2, "Single node: MPI elapsed time vs MPI ranks",
                           "Lower is better. Median of 10 runs; MPI elapsed excludes setup and file I/O. "
                           "Dashed line: sequential v21 (compute only).")
    for ax, ds in zip(axes.flat, DATASETS):
        for v in ["hybrid", "nodeshared"]:
            ax.plot(ranks, [sweep.med(ds, r, v, "elapsed") for r in ranks],
                    linewidth=2, markersize=6, **STYLE[v])
        ax.axhline(seq[ds], label="Sequential v21 (compute only)", **SEQ_STYLE)
        log2_ranks(ax, ranks)
        ax.set_title(TITLES[ds], fontsize=11, weight="bold")
        ax.set_ylim(bottom=0)
        tidy(ax, "MPI elapsed (ms)", "MPI ranks")
    legend(fig, axes[0][0])
    save(fig, out, "fig01_single_node_elapsed.png")


def fig_single_node_efficiency(sweep, out):
    ranks = [1, 2, 4, 8, 16]
    fig, axes = new_figure(2, 2, "Single node: parallel efficiency",
                           "Efficiency = T(1 rank) / (P x T(P ranks)), using each program's own 1-rank time. "
                           "Dotted line: ideal (1.0).")
    for ax, ds in zip(axes.flat, DATASETS):
        for v in ["hybrid", "nodeshared"]:
            t1 = sweep.med(ds, 1, v, "elapsed")
            ax.plot(ranks, [t1 / (r * sweep.med(ds, r, v, "elapsed")) for r in ranks],
                    linewidth=2, markersize=6, **STYLE[v])
        ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.2, label="Ideal")
        log2_ranks(ax, ranks)
        ax.set_ylim(0, 1.08)
        ax.set_title(TITLES[ds], fontsize=11, weight="bold")
        tidy(ax, "Parallel efficiency", "MPI ranks")
    legend(fig, axes[0][0])
    save(fig, out, "fig02_single_node_efficiency.png")


def fig_single_node_phases(sweep, out):
    ranks = [1, 2, 4, 8, 16]
    fig, axes = new_figure(2, 2, "Node-shared on one node: time per phase vs MPI ranks",
                           "Each phase time is the maximum over ranks, so phases need not sum to MPI elapsed. "
                           "Distribution, broadcast and gather are ~0 on one node. (AX)W has no separate XW phase.")
    for ax, ds in zip(axes.flat, DATASETS):
        ax.plot(ranks, [sweep.med(ds, r, "nodeshared", "elapsed") for r in ranks],
                color="black", marker="o", linewidth=2, markersize=6, label="MPI elapsed")
        if ds.endswith("AXW"):  # (AX)W has no separate XW phase
            ax.plot(ranks, [sweep.med(ds, r, "nodeshared", "xw") for r in ranks],
                    color=PHASE_COLORS[1], marker="s", linewidth=2, markersize=6, label="Root-node XW")
        ax.plot(ranks, [sweep.med(ds, r, "nodeshared", "compute") for r in ranks],
                color=PHASE_COLORS[3], marker="^", linewidth=2, markersize=6, label="Local compute")
        log2_ranks(ax, ranks)
        ax.set_ylim(bottom=0)
        ax.set_title(TITLES[ds], fontsize=11, weight="bold")
        tidy(ax, "Time (ms)", "MPI ranks")
    legend(fig, axes[0][0])
    save(fig, out, "fig03_single_node_phases.png")


def fig_fixed16_placement(fixed, seq, out):
    nodes = sorted(fixed)
    fig, axes = new_figure(2, 4, "Same 16 MPI ranks spread over 1, 2 and 4 nodes",
                           "Not strong scaling: the rank count is fixed and nodes are added, so each node holds fewer ranks. "
                           "Median of 10 runs. Dashed line: sequential v21 (compute only, no setup or I/O).",
                           size=(17, 8.2))
    for row, (field, ylabel, name) in enumerate([("elapsed", "MPI elapsed (ms)", "MPI elapsed"),
                                                 ("setup_inclusive", "Setup-inclusive (ms)", "Setup-inclusive")]):
        for ax, ds in zip(axes[row], DATASETS):
            for v in VARIANTS:
                ax.plot(nodes, [fixed[n].med(ds, 16, v, field) for n in nodes],
                        linewidth=2, markersize=6, **STYLE[v])
            ax.axhline(seq[ds], label="Sequential v21 (compute only)", **SEQ_STYLE)
            ax.set_xticks(nodes)
            ax.set_ylim(bottom=0)
            ax.set_title("%s\n%s" % (TITLES[ds], name), fontsize=10.5, weight="bold")
            tidy(ax, ylabel if ax is axes[row][0] else None, "Physical nodes")
    legend(fig, axes[0][0])
    save(fig, out, "fig04_fixed16_placement.png")


def fig_fixed16_speedup(fixed, seq, out):
    nodes = sorted(fixed)
    fig, axes = new_figure(1, 4, "Fixed 16 ranks: speedup over sequential depends on the timer",
                           "Speedup = sequential v21 compute-only median / node-shared time. Above 1 means faster than sequential. "
                           "Setup-inclusive adds communicator and shared-window setup.",
                           size=(17, 4.9))
    for ax, ds in zip(axes[0], DATASETS):
        c = STYLE["nodeshared"]["color"]
        ax.plot(nodes, [seq[ds] / fixed[n].med(ds, 16, "nodeshared", "elapsed") for n in nodes],
                color=c, marker="o", linewidth=2, markersize=6, label="Node-shared, MPI elapsed")
        ax.plot(nodes, [seq[ds] / fixed[n].med(ds, 16, "nodeshared", "setup_inclusive") for n in nodes],
                color=c, marker="o", linewidth=2, markersize=6, linestyle="--",
                markerfacecolor="white", label="Node-shared, setup-inclusive")
        ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.2, label="Same as sequential")
        ax.set_xticks(nodes)
        ax.set_ylim(0, 3.4)
        ax.set_title(TITLES[ds], fontsize=11, weight="bold")
        tidy(ax, "Speedup over sequential" if ax is axes[0][0] else None, "Physical nodes")
    legend(fig, axes[0][0])
    save(fig, out, "fig05_fixed16_speedup_by_timer.png")


def fig_wall(fixed, out):
    nodes = sorted(fixed)
    fig, axes = new_figure(1, 3, "End-to-end wall time (whole program, including text input and output)",
                           "Median of 10 runs, 16 ranks. The axis starts at zero: whole-program time is dominated by serial text "
                           "input/output and process startup, and the largest gap between variants in any panel is about 0.9 s.",
                           size=(15.5, 5.2))
    width = 0.2
    for ax, n in zip(axes[0], nodes):
        for i, v in enumerate(VARIANTS):
            xs = [k + (i - 1.5) * width for k in range(len(DATASETS))]
            ax.bar(xs, [fixed[n].med(ds, 16, v, "wall") for ds in DATASETS], width=width,
                   color=STYLE[v]["color"], label=STYLE[v]["label"])
        ax.set_xticks(range(len(DATASETS)))
        ax.set_xticklabels([TITLES[d].replace(", ", "\n") for d in DATASETS], fontsize=9)
        ax.set_title("%d node%s" % (n, "" if n == 1 else "s"), fontsize=11, weight="bold")
        tidy(ax, "Wall time (s)" if ax is axes[0][0] else None)
        ax.set_ylim(0, 5)
    legend(fig, axes[0][0])
    save(fig, out, "fig06_end_to_end_wall_time.png")


def fig_nodeshared_phases_by_node(fixed, out):
    nodes = sorted(fixed)
    fig, axes = new_figure(2, 2, "Node-shared, fixed 16 ranks: where the time goes as nodes are added",
                           "Each phase is the maximum over ranks, so phases need not sum to MPI elapsed. "
                           "Median of 10 runs.", size=(12.8, 8.2))
    width = 0.15
    for ax, ds in zip(axes.flat, DATASETS):
        for i, ((field, label), color) in enumerate(zip(PHASES, PHASE_COLORS)):
            xs = [k + (i - 2) * width for k in range(len(nodes))]
            ax.bar(xs, [fixed[n].med(ds, 16, "nodeshared", field) for n in nodes], width=width,
                   color=color, label=label, edgecolor="white", linewidth=0.4)
        ax.set_xticks(range(len(nodes)))
        ax.set_xticklabels(["%d node%s" % (n, "" if n == 1 else "s") for n in nodes])
        ax.set_title(TITLES[ds], fontsize=11, weight="bold")
        tidy(ax, "Phase time (ms)")
    legend(fig, axes[0][0])
    save(fig, out, "fig07_nodeshared_phases_by_node.png")


def fig_16_per_node(sweep, multi, seq, out):
    node_ranks = [(1, 16), (2, 32), (4, 64)]
    nodes = [n for n, _ in node_ranks]
    tables = {1: sweep, 2: multi[2], 4: multi[4]}
    fig, axes = new_figure(1, 4, "16 ranks per node: adding nodes (and ranks) on a fixed problem",
                           "Solid: MPI elapsed. Dashed: setup-inclusive (not recorded in the 1-node job, so it starts at 2 nodes). "
                           "Black dashed: sequential v21 compute-only. The original hybrid is far slower at 2 nodes than at 4; "
                           "that has not been investigated, so do not read it as a trend.", size=(17, 5.2))
    for ax, ds in zip(axes[0], DATASETS):
        for v in ["hybrid", "nodeshared"]:
            ax.plot(nodes, [tables[n].med(ds, r, v, "elapsed") for n, r in node_ranks],
                    linewidth=2, markersize=6, **STYLE[v])
            ax.plot([2, 4], [tables[n].med(ds, r, v, "setup_inclusive") for n, r in node_ranks[1:]],
                    linewidth=1.6, markersize=6, linestyle="--", color=STYLE[v]["color"],
                    marker=STYLE[v]["marker"], markerfacecolor="white")
        ax.axhline(seq[ds], label="Sequential v21 (compute only)", **SEQ_STYLE)
        ax.set_xticks(nodes)
        ax.set_xticklabels(["%d\n(%d ranks)" % (n, r) for n, r in node_ranks], fontsize=9)
        ax.set_ylim(bottom=0)
        ax.set_title(TITLES[ds], fontsize=11, weight="bold")
        tidy(ax, "Time (ms)" if ax is axes[0][0] else None, "Nodes")
    legend(fig, axes[0][0])
    save(fig, out, "fig08_16_ranks_per_node.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench-dir", type=Path, default=ZACK / "expanse-benchmarks")
    parser.add_argument("--output-dir", type=Path, default=ZACK / "figures" / "final")
    args = parser.parse_args()
    bench = args.bench_dir

    sweep = Table(find(bench, "nodeshared-1nodes-*.csv"))
    multi = {2: Table(find(bench, "nodeshared-2nodes-*.csv")),
             4: Table(find(bench, "nodeshared-4nodes-*.csv"))}
    fixed = {n: Table(find(bench, "mpi-fixed16-%dnodes-*.csv" % n)) for n in (1, 2, 4)}
    seq = load_sequential(find(bench, "sequential-baseline-*.csv"))
    for name, table in [("2-node", multi[2]), ("4-node", multi[4])] + \
                       [("fixed16 %d-node" % n, t) for n, t in fixed.items()]:
        if not table.has("setup_inclusive"):
            sys.exit("%s CSV has no setup_inclusive column" % name)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig_single_node_scaling(sweep, seq, args.output_dir)
    fig_single_node_efficiency(sweep, args.output_dir)
    fig_single_node_phases(sweep, args.output_dir)
    fig_fixed16_placement(fixed, seq, args.output_dir)
    fig_fixed16_speedup(fixed, seq, args.output_dir)
    fig_wall(fixed, args.output_dir)
    fig_nodeshared_phases_by_node(fixed, args.output_dir)
    fig_16_per_node(sweep, multi, seq, args.output_dir)


if __name__ == "__main__":
    main()
