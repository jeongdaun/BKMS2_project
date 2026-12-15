"""Speedup over exact search at Recall@10 >= 0.9 after the MIPS-to-L2 reduction, by batch size.

    python plot_speedup_l2.py --run RUN --out DIR

RUN is the CPU run with HNSW-L2 and IVF-Flat-L2 (configs/cpu-l2.json). At 1M items the
fastest settings that reach Recall@10 0.9 are efSearch 1,600 and nprobe 256. With --check the
script stops if a rounded value differs from the table quoted in the paper. Without it a
difference is only printed, since a new run on another machine measures other speeds.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_metrics import BATCHES, BLUE, STYLE, draw, joined, log_axis, tables  # noqa: E402

SIZE = 1_000_000
SETTINGS = {"HNSW-L2": ("ef_search", 1600), "IVF-Flat-L2": ("nprobe", 256)}
LABELS = {"HNSW-L2": "HNSW, L2 (efSearch 1,600)", "IVF-Flat-L2": "IVF-Flat, L2 (nprobe 256)"}
PAPER = {"HNSW-L2": [5.8, 12.1, 12.5, 6.8, 3.6], "IVF-Flat-L2": [5.9, 9.6, 8.5, 4.0, 2.3]}
# Values quoted in the text get a label: where it sits relative to its marker.
NOTE = {"HNSW-L2": {1: "below", 32: "above", 512: "right"}, "IVF-Flat-L2": {8: "below", 512: "right"}}
OFFSET = {"above": ((0, 4), "center", "bottom"), "below": ((0, -5), "center", "top"), "right": ((5, 0), "left", "center")}
SMALL = 7.5


def look(method):
    family = method.removesuffix("-L2")
    return dict(STYLE[family], ls=(0, (3, 1.6)), mfc="white", mew=0.9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bold", action="store_true", help="bold 8.5 pt axis labels, as in the full-width figures")
    p.add_argument("--name", default="speedup_l2")
    p.add_argument("--check", action="store_true", help="stop unless the values match the paper")
    args = p.parse_args()
    label = dict(fontsize=8.5, fontweight="bold") if args.bold else dict(fontsize=SMALL, fontweight="normal")
    points = joined(tables(args.run))
    q = points[(points.k == 10) & (points.dataset_size == SIZE)]
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    ax.axhline(1, color=BLUE, lw=1.5, zorder=2)
    for method, (knob, value) in SETTINGS.items():
        rows = q[(q.method == method) & (q[knob] == value)].sort_values("batch_size")
        assert rows.batch_size.tolist() == BATCHES and (rows.recall >= 0.9).all(), method
        speedup = rows.speedup_vs_exact.round(1).tolist()
        if speedup != PAPER[method]:
            message = f"{method}: speedups {speedup} differ from the paper's {PAPER[method]}"
            if args.check:
                raise SystemExit(message)
            print("note:", message)
        draw(ax, rows.batch_size, rows.speedup_vs_exact, look(method), ms=3.6)
        for batch, value in zip(rows.batch_size, rows.speedup_vs_exact):
            where = NOTE[method].get(batch)
            if where:
                shift, ha, va = OFFSET[where]
                ax.annotate(f"{value:.1f}×", (batch, value), xytext=shift, textcoords="offset points",
                            ha=ha, va=va, fontsize=6.8, color="#333333")
    log_axis(ax.xaxis, BATCHES)
    ax.set_xlim(0.7, 512 * 1.9)
    ax.set_ylim(0, 15)
    ax.set_yticks([1, 4, 8, 12])
    ax.set_xlabel("Batch size", labelpad=1.5, **label)
    ax.set_ylabel("Speedup over exact", labelpad=1.5, **label)
    handles = [
        *[Line2D([], [], label=LABELS[m], **look(m)) for m in SETTINGS],
        Line2D([], [], label="Exact search (FlatIP) = 1", color=BLUE, lw=1.5),
    ]
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()), pad=0.3)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=True,
               fancybox=False, edgecolor="#9a9a9a", framealpha=1, borderpad=0.3, handlelength=2.2,
               columnspacing=1.0, labelspacing=0.3, fontsize=6.8).get_frame().set_linewidth(0.5)
    args.out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(args.out / f"{args.name}.{suffix}")
    print(args.out / f"{args.name}.pdf", {m: PAPER[m] for m in SETTINGS})


if __name__ == "__main__":
    main()
