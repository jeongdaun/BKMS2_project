"""Single-column (3.5 in) versions of the CPU figures for a two-column paper.

    python plot_compact.py --base RUN --out DIR

fig1_qps_compact      QPS against batch size at 10K, 100K and 1M candidate items
fig2_quality_compact  Recall@10, Robustness-0.9@10, zero-hit queries and score loss@10
                      against catalog size

Same run, settings and colors as 01_qps_vs_batch and 03_quality_vs_size of
plot_metrics.py, which draws the full-width versions.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_metrics import BATCHES, K, decades, draw, entries, log_axis, methods, shown, size_axis, size_name, tables

COLUMN = 3.5  # width of one column in a two-column paper, inches
SMALL = 7.5
LABEL = dict(fontsize=SMALL, fontweight="normal")  # --bold switches to the full-width style


def finish(fig, out, name, legend, ncols, rows, xlabel=None):
    """Legend above the panels in `rows` rows, one x label below, then save PDF and PNG."""
    if xlabel:
        fig.supxlabel(xlabel, y=0.02, **LABEL)
    top = 1 - (0.17 + 0.15 * rows) / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, top), pad=0.3, w_pad=0.5, h_pad=0.6)
    handles = [Line2D([], [], label=text, **style) for text, style in legend]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncols=ncols,
        frameon=True, fancybox=False, edgecolor="#9a9a9a", framealpha=1, borderpad=0.3,
        handlelength=2.2, columnspacing=1.0, labelspacing=0.3, fontsize=SMALL,
    ).get_frame().set_linewidth(0.5)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}")
    plt.close(fig)
    print(out / f"{name}.pdf")


def qps(serving, out, sizes=(10_000, 100_000, 1_000_000)):
    names = methods(serving)
    fig, axes = plt.subplots(1, len(sizes), figsize=(COLUMN, 1.95), sharey=True)
    seen = []
    for ax, size in zip(axes, sizes):
        for method in names:
            rows = shown(serving[serving.dataset_size == size], method).sort_values("batch_size")
            draw(ax, rows.batch_size, rows.qps, method, ms=3)
            seen += list(rows.qps)
        log_axis(ax.xaxis, BATCHES)
        ax.tick_params(axis="x", labelsize=6.3)
        ax.set_xlim(0.7, 512 / 0.7)
        ax.set_title(size_name(size))
    decades(axes[0].yaxis, min(seen), max(seen))
    axes[0].set_ylabel("Queries per second", labelpad=1.5, **LABEL)
    finish(fig, out, "fig1_qps_compact", entries(names), ncols=2, rows=2, xlabel="Batch size")


PANELS = [
    ("recall", f"Recall@{K}", True),
    ("robust_0.9", f"Robustness-0.9@{K}", True),
    ("zero_hit", "Zero-hit queries", False),
    ("score_loss", f"Score loss@{K}", False),
]


def quality(table, out):
    q = table[(table.k == K) & (table.batch_size == 32)]
    sizes, names = sorted(q.dataset_size.unique()), methods(q)
    fig, axes = plt.subplots(2, 2, figsize=(COLUMN, 3.0), sharex=True)
    for ax, (column, title, unit) in zip(axes.ravel(), PANELS):
        top = 0
        for method in names:
            rows = shown(q, method).sort_values("dataset_size")
            draw(ax, rows.dataset_size, rows[column], method, ms=3)
            top = max(top, rows[column].max())
        size_axis(ax, sizes)
        if unit:
            ax.set_ylim(-0.04, 1.06)
            ax.set_yticks([0, 0.5, 1.0])
        else:
            ax.set_ylim(-0.04 * top, top * 1.12)
        ax.set_title(title)
    finish(fig, out, "fig2_quality_compact", entries(names), ncols=2, rows=2, xlabel="Candidate items")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bold", action="store_true", help="bold 8.5 pt axis labels, as in the full-width figures")
    args = p.parse_args()
    if args.bold:
        LABEL.update(fontsize=8.5, fontweight="bold")
    base = tables(args.base)
    qps(base["serving"], args.out)
    quality(base["quality"], args.out)


if __name__ == "__main__":
    main()
