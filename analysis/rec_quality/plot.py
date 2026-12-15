"""Figures for the held-out recommendation quality, in the paper style of
figures/plot_metrics.py.

    python plot.py --table OUT/quality.csv --out DIR

Color and marker name the index type as in plot_metrics.py. A solid line with filled
markers searches the original vectors by inner product, a dashed line with open markers
searches their MIPS-to-L2 reduction.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "figures"))
from plot_metrics import (  # noqa: E402
    BLUE,
    STYLE,
    compact,
    draw,
    figure,
    finish,
    log_axis,
    size_axis,
    size_name,
    unit_axis,
)

REDUCED = "-L2"
ORDER = ["HNSW", "HNSW-L2", "IVF-Flat", "IVF-Flat-L2", "IVF-PQ"]
SHOWN = {"HNSW": 200, "IVF-Flat": 64, "IVF-PQ": 64}  # setting drawn where a figure does not sweep it
K = 10


def family(method):
    return method.removesuffix(REDUCED)


def knob(method):
    return "ef_search" if family(method) == "HNSW" else "nprobe"


def look(method):
    style = dict(STYLE[family(method)])
    if method.endswith(REDUCED):
        style.update(ls=(0, (3, 1.6)), mfc="white", mew=0.9)
    return style


def name(method, setting=False):
    text = method.replace(REDUCED, ", L2")
    if setting:
        text += f" ({'efSearch' if family(method) == 'HNSW' else 'nprobe'} {SHOWN[family(method)]})"
    return text


def present(table):
    return [m for m in ORDER if m in set(table.method)]


def kept_against_recall(table, out):
    """Share of the exact HR@10 an index keeps, against its Recall@10, along each sweep."""
    sizes, methods = sorted(table.dataset_size.unique()), present(table)
    fig, axes = figure(1, len(sizes), 1.95, sharey=True, sharex=True)
    for ax, size in zip(axes[0], sizes):
        ax.plot([0, 1], [0, 1], color="#555555", lw=0.6, zorder=2)
        ax.plot([1], [1], clip_on=False, zorder=3, ls="", **STYLE["FlatIP"])
        for method in methods:
            rows = table[(table.dataset_size == size) & (table.method == method)].sort_values(knob(method))
            style = look(method)
            ax.errorbar(rows.recall_10, rows.hr_ratio, yerr=2 * rows.hr_diff_se / rows.exact_hr_10,
                        fmt="none", ecolor=style["color"], elinewidth=0.6, zorder=2)
            draw(ax, rows.recall_10, rows.hr_ratio, style)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
        ax.set_title(size_name(size))
    axes[0][0].set_ylim(-0.05, 1.25)
    axes[0][0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0][0].set_ylabel(f"HR@{K} relative to exact")
    legend = [("FlatIP", dict(STYLE["FlatIP"], ls="")), *[(name(m), look(m)) for m in methods]]
    finish(fig, out, "01_hr_vs_recall", legend, f"Recall@{K}")


def by_size(table, out):
    """Recall, HR and NDCG at the default setting of each index, by candidate size."""
    sizes, methods = sorted(table.dataset_size.unique()), present(table)
    exact = table[table.method == "FlatIP"].sort_values("dataset_size")
    panels = [("recall_10", f"Recall@{K}", True), ("hr_10", f"HR@{K}", False), ("ndcg_10", f"NDCG@{K}", False)]
    fig, axes = figure(1, 3, 2.05)
    for ax, (column, title, unit) in zip(axes[0], panels):
        draw(ax, exact.dataset_size, exact[column], "FlatIP")
        for method in methods:
            rows = table[(table.method == method) & (table[knob(method)] == SHOWN[family(method)])]
            rows = rows.sort_values("dataset_size")
            draw(ax, rows.dataset_size, rows[column], look(method))
        size_axis(ax, sizes)
        unit_axis(ax, unit, exact[column].max())
        ax.set_title(title)
    legend = [("FlatIP (exact)", STYLE["FlatIP"]), *[(name(m), look(m)) for m in methods]]
    note = f"Candidate items (efSearch {SHOWN['HNSW']}, nprobe {SHOWN['IVF-Flat']})"
    finish(fig, out, "02_quality_by_size", legend, note)


def sweeps(table, out):
    """Recall, HR and NDCG along efSearch and nprobe at the largest candidate size."""
    size = table.dataset_size.max()
    q = table[table.dataset_size == size]
    flat = q[q.method == "FlatIP"].iloc[0]
    panels = [("recall_10", f"Recall@{K}", True), ("hr_10", f"HR@{K}", False), ("ndcg_10", f"NDCG@{K}", False)]
    fig, axes = figure(2, 3, 3.5, sharex="row")
    for r, column_name in enumerate(("ef_search", "nprobe")):
        methods = [m for m in present(q) if knob(m) == column_name]
        values = sorted(q[q.method.isin(methods)][column_name].unique())
        for ax, (column, title, unit) in zip(axes[r], panels):
            ax.axhline(flat[column], color=BLUE, lw=1.5, zorder=2)
            top = flat[column]
            for method in methods:
                rows = q[q.method == method].sort_values(column_name)
                draw(ax, rows[column_name], rows[column], look(method))
                top = max(top, rows[column].max())
            log_axis(ax.xaxis, values)
            ax.tick_params(axis="x", labelsize=6.2)
            ax.set_xlim(min(values) * 0.8, max(values) * 1.25)
            unit_axis(ax, unit, top)
            if r == 0:
                ax.set_title(title)
            ax.set_xlabel({"ef_search": "efSearch", "nprobe": "nprobe"}[column_name], fontsize=7.5, fontweight="normal")
    legend = [("FlatIP (exact)", dict(color=BLUE)), *[(name(m), look(m)) for m in present(q)]]
    finish(fig, out, "03_quality_sweeps", legend)
    return compact(size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    table = pd.read_csv(args.table)
    kept_against_recall(table, args.out)
    by_size(table, args.out)
    sweeps(table, args.out)


if __name__ == "__main__":
    main()
