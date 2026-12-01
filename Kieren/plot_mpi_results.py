#!/usr/bin/env python3
"""Recreate MPI scaling figures from the committed Expanse JSON results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
GRAPHS = ROOT / "graphs"
INPUTS = {
    "one-node": RESULTS / "mpi-one-node-56167652.json",
    "two-node": RESULTS / "mpi-two-node-56168145.json",
}
COLORS = {"regular": "#C65A1E", "irregular": "#F4A261"}


def draw(data, metric, ylabel, title, filename, multiplier=1):
    fig, ax = plt.subplots(figsize=(8, 5))
    for workload in ("regular", "irregular"):
        rows = data["summary"][workload]
        ranks = sorted(map(int, rows))
        values = [rows[str(p)][metric] * multiplier for p in ranks]
        ax.plot(ranks, values, marker="o", linewidth=2.5,
                color=COLORS[workload], label=workload.capitalize())
    ax.set(title=title, xlabel="MPI ranks", ylabel=ylabel)
    ax.set_xticks(ranks)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    if metric == "parallel_efficiency":
        ax.set_ylim(0, 110)
    else:
        ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAPHS / filename, dpi=200)
    plt.close(fig)


def main():
    GRAPHS.mkdir(exist_ok=True)
    for name, path in INPUTS.items():
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        draw(data, "median_seconds", "Median time (ms)",
             f"MPI runtime: {name.replace('-', ' ')}",
             f"mpi-{name}-runtime.png", 1000)
        if name == "two-node":
            draw(data, "speedup_vs_one_rank", "Speedup vs one rank",
                 "MPI scaling: two-node allocation",
                 "mpi-two-node-speedup.png")
            draw(data, "parallel_efficiency", "Efficiency (%)",
                 "MPI efficiency: two-node allocation",
                 "mpi-two-node-efficiency.png", 100)
    print(f"Saved four figures in {GRAPHS}")


if __name__ == "__main__":
    main()
