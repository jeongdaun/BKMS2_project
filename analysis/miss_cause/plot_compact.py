"""Single-column (3.5 in) versions of the miss figures for a two-column paper.

    python plot_compact.py --tables DIR --run RUN --out DIR

fig3_miss_compact       missed share of exact top-10 pairs by fifth of item norm,
                        query-item cosine and item popularity (HNSW efSearch 200,
                        IVF-Flat nprobe 64)
fig4_mechanism_compact  2 x 2: HNSW reachable items by item-norm tenth, HNSW reachable
                        exact top-10 pairs by catalog size, IVF lists to probe by cosine
                        fifth, IVF Recall@10 against the share of items scanned

Color names the index as in plot_metrics.py. Solid lines with filled markers search the
original vectors by inner product, dashed lines with open markers the MIPS-to-L2
reduction. The full-width versions are plot.py.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from plot import K, at_shown, look, present
from plot_metrics import STYLE, draw, joined, size_axis, tables

COLUMN = 3.5  # width of one column in a two-column paper, inches
GRAY = "#555555"
SMALL = 7.5
LABEL = dict(fontsize=SMALL, fontweight="normal")  # --bold switches to the full-width style


def finish(fig, out, name, legend, ncols, rows):
    """Legend above the panels in `rows` rows, then save PDF and PNG."""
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


def small_label(ax, x=None, y=None):
    if x:
        ax.set_xlabel(x, labelpad=1.5, **LABEL)
    if y:
        ax.set_ylabel(y, labelpad=1.5, **LABEL)


def unit(ax, top=1.0):
    ax.set_ylim(-0.04 * top, top * 1.06)


def miss(by_band, out, size):
    rows = by_band[by_band.dataset_size == size]
    methods = present(rows, reduced=(False,))
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN, 1.75), sharey=True)
    for ax, (axis, title) in zip(axes, (("norm", "Item norm"), ("cosine", "Cosine"), ("popularity", "Popularity"))):
        for method in methods:
            part = at_shown(rows[rows.axis == axis], method).sort_values("band")
            draw(ax, part.band, part.miss_rate, look(method), ms=3.2)
        ax.set_xlim(0.6, 5.4)
        ax.set_xticks(range(1, 6))
        ax.set_title(title)
    unit(axes[0])
    axes[0].set_yticks([0, 0.5, 1.0])
    small_label(axes[0], y="Missed share")
    fig.supxlabel("Fifth of exact top-10 pairs, low to high", y=0.02, **LABEL)
    legend = [("HNSW (efSearch 200)", look("HNSW")), ("IVF-Flat (nprobe 64)", look("IVF-Flat"))]
    finish(fig, out, "fig3_miss_compact", legend, ncols=2, rows=1)


def mechanism(t, points, out, size):
    fig, axes = plt.subplots(2, 2, figsize=(COLUMN, 3.15))
    (a, b), (c, d) = axes

    # (a) HNSW: items a search can reach, by item-norm tenth.
    rows = t["graph_by_item_norm"][t["graph_by_item_norm"].dataset_size == size]
    for method in ("HNSW", "HNSW-L2"):
        part = rows[rows.method == method].sort_values("band")
        draw(a, part.band, part.reachable, look(method), ms=3)
    a.set_xlim(0.4, 10.6)
    a.set_xticks([1, 5, 10])
    unit(a)
    a.set_title("HNSW: reachable items")
    small_label(a, "Item-norm tenth", "Share of items")

    # (b) HNSW: exact top-10 pairs that can be reached, and Recall@10 at the widest efSearch.
    graph = t["graph"]
    sizes = sorted(graph.dataset_size.unique())
    q = points[(points.k == K) & (points.batch_size == 32) & points.dataset_size.isin(sizes)]
    for method in ("HNSW", "HNSW-L2"):
        part = graph[graph.method == method].sort_values("dataset_size")
        draw(b, part.dataset_size, part.true_pairs_reachable_from_upper_layers, look(method), ms=3)
        best = q[q.method == method]
        best = best[best.ef_search == best.ef_search.max()].sort_values("dataset_size")
        draw(b, best.dataset_size, best.recall, dict(look(method), marker="x", ms=4, lw=0, mew=1.0))
    size_axis(b, sizes)
    unit(b)
    b.set_title("HNSW: reachable pairs")
    small_label(b, "Catalog items", "Share of pairs")

    # (c) IVF: share of lists a query must probe to reach an exact top-10 item, by cosine fifth.
    lists = t["lists_by_band"]
    lists = lists[(lists.dataset_size == size) & (lists.axis == "cosine")]
    for method in ("IVF-Flat", "IVF-Flat-L2"):
        part = lists[lists.method == method].sort_values("band")
        draw(c, part.band, part.needed_share_of_lists, look(method), ms=3)
    c.set_xlim(0.6, 5.4)
    c.set_xticks(range(1, 6))
    unit(c, max(0.05, lists.needed_share_of_lists.max()))
    c.set_title("IVF: lists to probe")
    small_label(c, "Query-item cosine fifth", "Share of lists")

    # (d) IVF: Recall@10 against the share of items scanned along nprobe.
    totals = t["lists"][t["lists"].dataset_size == size]
    probes = sorted(int(col.rsplit("_", 1)[1]) for col in totals.columns if col.startswith("recall_at_nprobe_"))
    for method in ("IVF-Flat", "IVF-Flat-L2"):
        one = totals[totals.method == method].iloc[0]
        x = [one[f"scanned_share_at_nprobe_{p}"] for p in probes]
        y = [one[f"recall_at_nprobe_{p}"] for p in probes]
        draw(d, x, y, look(method), ms=3)
    d.set_xlim(-0.02, 0.4)
    d.set_xticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
    unit(d)
    d.set_title("IVF: recall vs. scan")
    small_label(d, "Share of items scanned", "Recall@10")

    for ax in (a, b, d):
        ax.set_yticks([0, 0.5, 1.0])
    legend = [
        ("HNSW", STYLE["HNSW"]),
        ("IVF-Flat", STYLE["IVF-Flat"]),
        (r"After MIPS$\to$L2", dict(color=GRAY, marker="o", ms=3.4, ls=(0, (3, 1.6)), mfc="white", mew=0.9)),
        ("Recall@10, efSearch 3200", dict(color=GRAY, marker="x", ms=4, lw=0, mew=1.0)),
    ]
    finish(fig, out, "fig4_mechanism_compact", legend, ncols=2, rows=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bold", action="store_true", help="bold 8.5 pt axis labels, as in the full-width figures")
    args = p.parse_args()
    if args.bold:
        LABEL.update(fontsize=8.5, fontweight="bold")
    t = {f.stem: pd.read_csv(f) for f in args.tables.glob("*.csv")}
    size = int(t["misses"].dataset_size.max())
    miss(t["misses_by_band"], args.out, size)
    mechanism(t, joined(tables(args.run)), args.out, size)


if __name__ == "__main__":
    main()
