"""FlatIP throughput against batch size under three FAISS BLAS thresholds on two CPUs, styled
as plot_metrics.py. Both runs come from scripts/run_flatip_blas.sh of the team repository.

    python plot_blas_two_cpus.py --amd SUMMARY.csv --intel SUMMARY.csv --out DIR

Threshold 1 sends every batch to the BLAS matrix product, 20 is the FAISS default, and 33
keeps the per-query loop up to batch 32.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_metrics import BLUE, decades, draw, figure, finish, log_axis, size_name  # noqa: E402

LOOK = {
    20: ("Default (BLAS from batch 20)", dict(color=BLUE, marker="o")),
    1: ("BLAS product at every batch", dict(color="#8c8c8c", marker="v", ls=(0, (3, 1.6)), mfc="white", mew=0.9)),
    33: ("Per-query loop up to batch 32", dict(color="#3d3d3d", marker="D", ms=3.2, ls=(0, (1, 1.2)))),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--amd", type=Path, required=True)
    p.add_argument("--intel", type=Path, required=True)
    p.add_argument("--names", nargs=2, default=["AMD EPYC 9354", "Intel Xeon Gold 6338"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runs = [pd.read_csv(args.amd), pd.read_csv(args.intel)]
    sizes = sorted(runs[0].catalog_size.unique())
    batches = sorted(runs[0].batch_size.unique())
    fig, axes = figure(2, len(sizes), 3.6, sharex=True, sharey="col")
    for row, (table, cpu) in enumerate(zip(runs, args.names)):
        for ax, size in zip(axes[row], sizes):
            ax.axvline(20, color="#555555", lw=0.6, zorder=2)
            for threshold, (_, look) in LOOK.items():
                rows = table[(table.catalog_size == size) & (table.blas_threshold == threshold)]
                rows = rows.sort_values("batch_size")
                draw(ax, rows.batch_size, rows.qps_median, look)
            log_axis(ax.xaxis, batches)
            ax.set_xlim(0.7, 512 / 0.7)
            if row == 0:
                ax.set_title(size_name(size))
        axes[row][0].set_ylabel(f"{cpu}\nFlatIP QPS")
    for col, size in enumerate(sizes):
        seen = pd.concat([t[t.catalog_size == size].qps_median for t in runs])
        decades(axes[0][col].yaxis, seen.min(), seen.max())
    finish(fig, args.out, "02_amd_vs_intel", list(LOOK.values()), "Batch size (vertical line: default threshold 20)")


if __name__ == "__main__":
    main()
