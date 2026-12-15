"""CPU and GPU runs of the batch-size benchmark on shared axes, styled as plot_metrics.py.

    python plot_gpu.py --gpu RUN --cpu RUN [--efsearch RUN] --out DIR [--name NAME]

`--gpu` is a GPU run of FlatIP and IVF-Flat with an nprobe sweep, `--cpu` a CPU run that
holds the same two methods at the same nprobe values, and `--efsearch` the CPU efSearch
sweep of HNSW. Every figure is saved as PDF and PNG in DIR/<name of the GPU run>/ (or
DIR/NAME), so figures of an earlier run are never overwritten.

Color and marker name the method as in plot_metrics.py. A solid line with filled markers
is the GPU, a dashed line with open markers is the CPU.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_metrics import (  # noqa: E402
    BATCHES,
    K,
    SHOWN,
    STYLE,
    decades,
    draw,
    figure,
    finish,
    joined,
    log_axis,
    shown,
    size_name,
    tables,
)

BOTH = ["FlatIP", "IVF-Flat"]  # measured on both devices
KNOB = {"FlatIP": "exact", "IVF-Flat": f"nprobe {SHOWN['IVF-Flat'][1]}"}


def look(method, device):
    style = dict(STYLE[method])
    if device == "cpu":
        style.update(ls=(0, (3, 1.6)), mfc="white", mew=0.9)
    return style


def device_legend(names, sweep=False):
    """One entry per (method, device) that a figure draws, GPU first."""
    text = {m: m if sweep else f"{m} ({KNOB[m]})" for m in names}
    return [
        (f"{text[m]}, {d.upper()}", dict(look(m, d), **({"ls": ""} if sweep and m == "FlatIP" else {})))
        for m in names
        for d in ("gpu", "cpu")
    ]


def by_batch(runs, column, ylabel, out, name):
    """One panel per candidate size: `column` against batch size on both devices."""
    sizes = sorted(runs["gpu"].dataset_size.unique())
    fig, axes = figure(1, len(sizes), 1.85, sharey=True)
    seen = []
    for ax, size in zip(axes[0], sizes):
        for method in BOTH:
            for device in ("cpu", "gpu"):
                table = runs[device]
                rows = shown(table[table.dataset_size == size], method).sort_values("batch_size")
                draw(ax, rows.batch_size, rows[column], look(method, device))
                seen += list(rows[column])
        log_axis(ax.xaxis, BATCHES)
        ax.set_xlim(0.7, 512 / 0.7)
        ax.set_title(size_name(size))
    decades(axes[0][0].yaxis, min(seen), max(seen))
    axes[0][0].set_ylabel(ylabel)
    finish(fig, out, name, device_legend(BOTH), "Batch size")


def speedup(runs, out):
    """GPU throughput over CPU throughput of the same method, size and batch."""
    keys = ["dataset_size", "batch_size"]
    sizes = sorted(runs["gpu"].dataset_size.unique())
    fig, axes = figure(1, len(sizes), 1.85, sharey=True)
    seen = [1.0]
    for ax, size in zip(axes[0], sizes):
        ax.axhline(1, color="#555555", lw=0.7, zorder=2)
        for method in BOTH:
            pair = [shown(runs[d][runs[d].dataset_size == size], method)[[*keys, "qps"]] for d in ("gpu", "cpu")]
            rows = pair[0].merge(pair[1], on=keys, suffixes=("_gpu", "_cpu")).sort_values("batch_size")
            ratio = rows.qps_gpu / rows.qps_cpu
            draw(ax, rows.batch_size, ratio, method)
            seen += list(ratio)
        log_axis(ax.xaxis, BATCHES)
        ax.set_xlim(0.7, 512 / 0.7)
        ax.set_title(size_name(size))
    decades(axes[0][0].yaxis, min(seen), max(seen))
    axes[0][0].set_ylabel("GPU QPS / CPU QPS")
    legend = [(f"{m} ({KNOB[m]})", STYLE[m]) for m in BOTH]
    finish(fig, out, "03_gpu_over_cpu", legend, "Batch size")


def tradeoff(points, out, batches=(1, 32, 512)):
    """QPS against recall along each search-parameter sweep, one row per batch size.

    `points` maps a device to joined quality and serving rows. HNSW has no GPU index in
    FAISS, so it appears for the CPU only.
    """
    sizes = sorted(points["gpu"].dataset_size.unique())
    cpu_only = [m for m in ("HNSW",) if m in set(points["cpu"].method)]
    fig, axes = figure(len(batches), len(sizes), 1.55 * len(batches) + 0.3, sharex=True, sharey="row")
    for row, batch in enumerate(batches):
        seen = []
        for ax, size in zip(axes[row], sizes):
            for device in ("cpu", "gpu"):
                q = points[device]
                q = q[(q.k == K) & (q.batch_size == batch) & (q.dataset_size == size)]
                for method in [*BOTH, *cpu_only] if device == "cpu" else BOTH:
                    rows = q[q.method == method]
                    if method == "FlatIP":
                        draw(ax, rows.recall, rows.qps, look(method, device), ls="")
                    else:
                        rows = rows.sort_values(SHOWN[method][0])
                        draw(ax, rows.recall, rows.qps, look(method, device))
                    seen += list(rows.qps)
            ax.set_xlim(-0.04, 1.04)
            ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
            if row == 0:
                ax.set_title(size_name(size))
        decades(axes[row][0].yaxis, min(seen), max(seen))
        axes[row][0].set_ylabel(f"QPS, batch {batch}")
    legend = device_legend(BOTH, sweep=True) + [(f"{m}, CPU", look(m, "cpu")) for m in cpu_only]
    finish(fig, out, "04_recall_qps_tradeoff", legend, f"Recall@{K}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=Path, required=True)
    p.add_argument("--cpu", type=Path, required=True)
    p.add_argument("--efsearch", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", help="folder under --out (default: name of the GPU run)")
    args = p.parse_args()
    out = args.out / (args.name or args.gpu.resolve().name)
    gpu, cpu = tables(args.gpu), tables(args.cpu)
    serving = {"gpu": gpu["serving"], "cpu": cpu["serving"]}
    by_batch(serving, "qps", "Queries per second", out, "01_qps_vs_batch")
    by_batch(serving, "batch_ms_p50", "Batch latency p50 (ms)", out, "02_latency_vs_batch")
    speedup(serving, out)
    points = {"gpu": joined(gpu), "cpu": joined(cpu)}
    if args.efsearch:
        # The efSearch sweep replaces the single HNSW setting of the CPU run.
        sweep = joined(tables(args.efsearch))
        points["cpu"] = pd.concat([points["cpu"][points["cpu"].method != "HNSW"], sweep[sweep.method == "HNSW"]])
    tradeoff(points, out)


if __name__ == "__main__":
    main()
