"""Figures for the miss analysis, in the paper style of figures/plot_metrics.py.

    python plot.py --tables DIR --run RUN --out DIR

`--tables` holds the CSV files of analyze.py and `--run` is the search run they describe,
with its extended metrics. Color and marker name the index type as in plot_metrics.py. A
solid line with filled markers searches the original vectors by inner product, a dashed
line with open markers searches their MIPS-to-L2 reduction.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figures"))
from plot_metrics import (  # noqa: E402
    BLUE,
    K,
    STYLE,
    compact,
    decades,
    draw,
    figure,
    finish,
    joined,
    log_axis,
    size_axis,
    size_name,
    tables,
    unit_axis,
)

REDUCED = "-L2"
KNOB = {"HNSW": "ef_search", "IVF-Flat": "nprobe"}
KNOB_NAME = {"ef_search": "efSearch", "nprobe": "nprobe"}
SHOWN = {"HNSW": 200, "IVF-Flat": 64}  # setting drawn where a figure does not sweep it
BAND_NAME = {"norm": "Item norm", "cosine": "Query-item cosine", "popularity": "Item popularity"}


def family(method):
    return method.removesuffix(REDUCED)


def look(method):
    style = dict(STYLE[family(method)])
    if method.endswith(REDUCED):
        style.update(ls=(0, (3, 1.6)), mfc="white", mew=0.9)
    return style


def name(method, setting=True):
    kind = family(method)
    text = f"{kind}, L2 reduction" if method.endswith(REDUCED) else kind
    return f"{text} ({KNOB_NAME[KNOB[kind]]} {SHOWN[kind]})" if setting else text


def at_shown(table, method):
    kind = family(method)
    return table[(table.method == method) & (table[KNOB[kind]] == SHOWN[kind])]


def present(table, kinds=("HNSW", "IVF-Flat"), reduced=(False, True)):
    order = [k + (REDUCED if r else "") for k in kinds for r in reduced]
    return [m for m in order if m in set(table.method)]


def quintile_axis(ax):
    ax.set_xlim(0.6, 5.4)
    ax.set_xticks(range(1, 6), ["Q1", "Q2", "Q3", "Q4", "Q5"])


def miss_by_band(by_band, out, size, methods, filename):
    """Miss rate of exact top-K pairs split into fifths by norm, cosine and popularity."""
    rows = by_band[by_band.dataset_size == size]
    fig, axes = figure(1, 3, 2.05, sharey=True)
    for ax, axis in zip(axes[0], BAND_NAME):
        for method in methods:
            part = at_shown(rows[rows.axis == axis], method).sort_values("band")
            draw(ax, part.band, part.miss_rate, look(method))
        quintile_axis(ax)
        ax.set_title(BAND_NAME[axis])
    unit_axis(axes[0][0], True, 1)
    axes[0][0].set_ylabel(f"Missed share of exact top-{K}")
    legend = [(name(m), look(m)) for m in methods]
    finish(fig, out, filename, legend, f"Fifth of the exact top-{K} pairs, low to high ({compact(size)} items)")


def hnsw_graph(totals, by_norm, points, out, size):
    """Bottom-layer links by item norm, and the recall ceiling they imply at every size."""
    methods = present(totals, kinds=("HNSW",))
    fig, axes = figure(1, 3, 2.05)
    rows = by_norm[by_norm.dataset_size == size]
    panels = [("incoming_mean", "Incoming links (mean)"), ("reachable", "Reachable items")]
    for ax, (column, title) in zip(axes[0], panels):
        for method in methods:
            part = rows[rows.method == method].sort_values("band")
            draw(ax, part.band, part[column], look(method))
        ax.set_xlim(0.4, 10.6)
        ax.set_xticks(range(1, 11), [str(b) if b in (1, 5, 10) else "" for b in range(1, 11)])
        ax.set_xlabel(f"Item-norm tenth, low to high ({compact(size)} items)", fontsize=7.5, fontweight="normal")
        ax.set_title(title)
    seen = rows.incoming_mean
    decades(axes[0][0].yaxis, max(seen.min(), 0.1), seen.max(), pad=1.8)
    unit_axis(axes[0][1], True, 1)
    ax = axes[0][2]
    sizes = sorted(totals.dataset_size.unique())
    top = points[(points.k == K) & (points.batch_size == 32) & points.dataset_size.isin(sizes)]
    for method in methods:
        part = totals[totals.method == method].sort_values("dataset_size")
        draw(ax, part.dataset_size, part.true_pairs_reachable_from_upper_layers, look(method))
        best = top[top.method == method]
        best = best[best.ef_search == best.ef_search.max()].sort_values("dataset_size")
        draw(ax, best.dataset_size, best.recall, dict(look(method), marker="x", ms=4.5, lw=0, mew=1.1))
    size_axis(ax, sizes)
    unit_axis(ax, True, 1)
    ax.set_xlabel("Candidate items", fontsize=7.5, fontweight="normal")
    ax.set_title(f"Reachable exact top-{K} pairs")
    ceiling = int(top.ef_search.max())
    legend = [(name(m, setting=False), look(m)) for m in methods]
    legend.append((f"Recall@{K} at efSearch {ceiling}", dict(color="#444444", marker="x", ms=4.5, lw=0, mew=1.1)))
    finish(fig, out, "02_hnsw_graph", legend)


def ivf_lists(totals, by_band, out, size):
    """Lists that must be probed before the list of an exact top-K item is visited."""
    methods = present(totals, kinds=("IVF-Flat",))
    rows = by_band[by_band.dataset_size == size]
    fig, axes = figure(1, 3, 2.05)
    for ax, axis in zip(axes[0], ("norm", "cosine")):
        for method in methods:
            part = rows[(rows.method == method) & (rows.axis == axis)].sort_values("band")
            draw(ax, part.band, part.needed_share_of_lists, look(method))
        quintile_axis(ax)
        ax.set_xlabel(f"Fifth of the exact pairs, by {BAND_NAME[axis].lower()}", fontsize=7.5, fontweight="normal")
        ax.set_title("Lists needed (median share)")
    top = max(rows.needed_share_of_lists.max(), 0.05)
    for ax in axes[0][:2]:
        ax.set_ylim(-0.04 * top, top * 1.15)
    ax = axes[0][2]
    probes = sorted(int(c.rsplit("_", 1)[1]) for c in totals.columns if c.startswith("recall_at_nprobe_"))
    row = totals[totals.dataset_size == size]
    for method in methods:
        one = row[row.method == method].iloc[0]
        draw(ax, [one[f"scanned_share_at_nprobe_{p}"] for p in probes], [one[f"recall_at_nprobe_{p}"] for p in probes], look(method))
    ax.set_xlim(-0.03, max(0.4, ax.get_xlim()[1]))
    unit_axis(ax, True, 1)
    ax.set_xlabel("Share of items scanned", fontsize=7.5, fontweight="normal")
    ax.set_title(f"Recall@{K} along nprobe")
    finish(fig, out, "03_ivf_lists", [(name(m, setting=False), look(m)) for m in methods])


def sweeps(points, out, size, batch=32):
    """Recall and cost along efSearch and nprobe, before and after the reduction."""
    q = points[(points.k == K) & (points.batch_size == batch) & (points.dataset_size == size)]
    flat = q[q.method == "FlatIP"].iloc[0]
    fig, axes = figure(2, 3, 3.5, sharex="row")
    columns = [("recall", f"Recall@{K}", True), ("qps", "Queries per second", None), ("distances_per_query", "Distances per query", None)]
    for r, kind in enumerate(("HNSW", "IVF-Flat")):
        knob = KNOB[kind]
        methods = present(q, kinds=(kind,))
        values = sorted(q[q.method.isin(methods)][knob].unique())
        for ax, (column, title, unit) in zip(axes[r], columns):
            ax.axhline(flat[column], color=BLUE, lw=1.5, zorder=2)
            seen = [flat[column]]
            for method in methods:
                part = q[q.method == method].sort_values(knob)
                draw(ax, part[knob], part[column], look(method))
                seen += list(part[column])
            log_axis(ax.xaxis, values)
            ax.tick_params(axis="x", labelsize=6.2)
            ax.set_xlim(min(values) * 0.8, max(values) * 1.25)
            if unit is None:
                decades(ax.yaxis, min(seen), max(seen), pad=2)
            else:
                unit_axis(ax, unit, max(seen))
            if r == 0:
                ax.set_title(title)
            ax.set_xlabel(KNOB_NAME[knob], fontsize=7.5, fontweight="normal")
    methods = present(q)
    legend = [("FlatIP (exact)", dict(color=BLUE)), *[(name(m, setting=False), look(m)) for m in methods]]
    finish(fig, out, "05_sweeps_after_reduction", legend)


def tradeoff(points, out, batch=32):
    """QPS against recall along each sweep, at every candidate size."""
    q = points[(points.k == K) & (points.batch_size == batch)]
    sizes, methods = sorted(q.dataset_size.unique()), present(q)
    fig, axes = figure(1, len(sizes), 1.95, sharey=True, sharex=True)
    for ax, size in zip(axes[0], sizes):
        rows = q[q.dataset_size == size]
        flat = rows[rows.method == "FlatIP"]
        draw(ax, flat.recall, flat.qps, STYLE["FlatIP"], ls="")
        for method in methods:
            part = rows[rows.method == method].sort_values(KNOB[family(method)])
            draw(ax, part.recall, part.qps, look(method))
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
        ax.set_title(size_name(size))
    decades(axes[0][0].yaxis, q.qps.min(), q.qps.max())
    axes[0][0].set_ylabel("Queries per second")
    legend = [("FlatIP", dict(STYLE["FlatIP"], ls="")), *[(name(m, setting=False).replace(" reduction", ""), look(m)) for m in methods]]
    finish(fig, out, "06_recall_qps_tradeoff", legend, f"Recall@{K}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    t = {f.stem: pd.read_csv(f) for f in args.tables.glob("*.csv")}
    size = int(t["misses"].dataset_size.max())
    points = joined(tables(args.run))
    before = present(t["misses_by_band"], reduced=(False,))
    miss_by_band(t["misses_by_band"], args.out, size, before, "01_miss_by_norm")
    hnsw_graph(t["graph"], t["graph_by_item_norm"], points, args.out, size)
    ivf_lists(t["lists"], t["lists_by_band"], args.out, size)
    miss_by_band(t["misses_by_band"], args.out, size, present(t["misses_by_band"]), "04_miss_after_reduction")
    sweeps(points, args.out, size)
    tradeoff(points, args.out)


if __name__ == "__main__":
    main()
