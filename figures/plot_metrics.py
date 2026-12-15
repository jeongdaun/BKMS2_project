"""Paper-style figures for the batch-size benchmark, drawn from the metric tables of runs.

    python plot_metrics.py --base RUN --efsearch RUN --threads RUN --other RUN --out DIR

Each RUN is a result directory that already holds `metrics/extended/k-*/` (written by
`src/eval_metrics`). `--base` may hold any of FlatIP, HNSW, IVF-Flat and IVF-PQ. `--other`
is a second machine's run of the base configuration. Every figure is saved as PDF and PNG
in DIR/<name of the base run>/ (or DIR/NAME with --name), so figures of an earlier run
are never overwritten.

Blue circles = FlatIP (exact), orange squares = HNSW, green triangles = IVF-Flat, purple
diamonds = IVF-PQ. The four colors pass the all-pairs color-vision checks together.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

BLUE, ORANGE, GREEN, PURPLE, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#7b2d8e", "#8c8c8c"
STYLE = {
    "FlatIP": dict(color=BLUE, marker="o"),
    "HNSW": dict(color=ORANGE, marker="s"),
    "IVF-Flat": dict(color=GREEN, marker="^"),
    "IVF-PQ": dict(color=PURPLE, marker="D", ms=3.4),
}
OTHER = dict(color=GRAY, marker="v")
# The one setting shown for each method where a figure does not sweep its search parameter.
SHOWN = {"HNSW": ("ef_search", 200), "IVF-Flat": ("nprobe", 64), "IVF-PQ": ("nprobe", 64)}
BATCHES = [1, 8, 32, 128, 512]
KEYS = ["dataset_size", "method", "batch_size", "threads", "ef_search", "nprobe"]
K = 10
WIDTH = 7.0  # full text width of a two-column paper, in inches

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 4,
        "axes.labelsize": 8.5,
        "axes.labelweight": "bold",
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#b5b5b5",
        "grid.linestyle": (0, (4, 3)),
        "grid.linewidth": 0.45,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "lines.linewidth": 1.5,
        "lines.markersize": 3.8,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    }
)


def compact(v, _=None):
    """1234 -> 1.2K, 19352 -> 19K, 0.5 -> 0.5."""
    if v == 0:
        return "0"
    for unit, scale in (("M", 1e6), ("K", 1e3)):
        if abs(v) >= scale:
            return f"{v / scale:.3g}{unit}"
    return f"{v:.3g}"


def tables(run, k=K):
    """Extended metric tables of a run, from the first metrics directory that covers depth k."""
    for folder in sorted((run / "metrics" / "extended").iterdir()):
        if k in json.loads((folder / "settings.json").read_text())["k"]:
            out = {p.stem: pd.read_csv(p) for p in folder.glob("*.csv")}
            out["folder"] = folder
            return out
    raise ValueError(f"No extended metrics at k={k} in {run}")


def methods(table):
    return [m for m in STYLE if m in set(table.method)]


def shown(table, method):
    """Rows of one method at the setting in SHOWN."""
    rows = table[table.method == method]
    if method in SHOWN:
        column, value = SHOWN[method]
        rows = rows[rows[column] == value]
    return rows


def label(method, sweep=False):
    if method == "FlatIP":
        return "FlatIP (exact)"
    column, value = SHOWN[method]
    name = {"ef_search": "efSearch", "nprobe": "nprobe"}[column]
    return f"{method}, {name} sweep" if sweep else f"{method} ({name} {value})"


def entries(names, sweep=False):
    return [(label(m, sweep), STYLE[m]) for m in names]


def log_axis(axis, ticks, labels=None):
    """Log scale with exactly the given ticks. `labels` overrides the text of some ticks."""
    scale = axis.axes.set_xscale if axis.axis_name == "x" else axis.axes.set_yscale
    scale("log")
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: (labels or {}).get(v, compact(v))))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def decades(axis, low, high, pad=1.6):
    """Decade ticks covering [low, high] on a log axis, with a little room around the data."""
    first, last = int(np.floor(np.log10(low))), int(np.ceil(np.log10(high)))
    log_axis(axis, [10.0**e for e in range(first, last + 1)])
    (axis.axes.set_xlim if axis.axis_name == "x" else axis.axes.set_ylim)(low / pad, high * pad)


def draw(ax, x, y, look, **kw):
    look = STYLE[look] if isinstance(look, str) else look
    return ax.plot(x, y, clip_on=False, zorder=3, **{**look, **kw})[0]


def figure(rows, cols, height, **kw):
    return plt.subplots(rows, cols, figsize=(WIDTH, height), squeeze=False, **kw)


def finish(fig, out, name, legend, xlabel=None):
    """Shared legend above the panels, one x label below them, then save PDF and PNG."""
    handles = [Line2D([], [], label=text, **look) for text, look in legend]
    if xlabel:
        fig.supxlabel(xlabel, fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.27 / fig.get_figheight()), pad=0.4, w_pad=0.9, h_pad=1.0)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=len(handles),
        frameon=True,
        fancybox=False,
        edgecolor="#9a9a9a",
        framealpha=1,
        borderpad=0.35,
        handlelength=2.6,
        columnspacing=1.4,
    ).get_frame().set_linewidth(0.5)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}")
    plt.close(fig)
    print(out / f"{name}.pdf")


def size_name(n):
    return compact(n) + " items"


def size_axis(ax, sizes):
    ticks = {n: compact(n) if np.log10(n) % 1 == 0 else "" for n in sizes}
    log_axis(ax.xaxis, sizes, ticks)
    ax.set_xlim(min(sizes) * 0.7, max(sizes) * 1.45)


def unit_axis(ax, unit, top):
    """0-1 scale for agreement measures, a tight range from zero for the others."""
    if unit:
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    else:
        ax.set_ylim(-0.04 * top, top * 1.15)


def by_batch(serving, column, ylabel, out, name):
    """One panel per candidate size: `column` against batch size for every method."""
    sizes, names = sorted(serving.dataset_size.unique()), methods(serving)
    fig, axes = figure(1, len(sizes), 1.85, sharey=True)
    used = pd.concat([shown(serving, m) for m in names])
    for ax, size in zip(axes[0], sizes):
        for method in names:
            rows = shown(serving[serving.dataset_size == size], method).sort_values("batch_size")
            draw(ax, rows.batch_size, rows[column], method)
        log_axis(ax.xaxis, BATCHES)
        ax.set_xlim(0.7, 512 / 0.7)
        ax.set_title(size_name(size))
    decades(axes[0][0].yaxis, used[column].min(), used[column].max())
    axes[0][0].set_ylabel(ylabel)
    finish(fig, out, name, entries(names), "Batch size")


QUALITY = [
    ("recall", f"Recall@{K}", True),
    ("recall_eps_0.01", rf"$\varepsilon$-Recall@{K} ($\varepsilon$=0.01)", True),
    ("ndcg", f"nDCG@{K}", True),
    ("mrr", f"MRR@{K}", True),
    ("rbo", f"RBO@{K} (p=0.9)", True),
    ("robust_0.9", f"Robustness-0.9@{K}", True),
    ("zero_hit", "Zero-hit queries", False),
    ("score_loss", f"Score loss@{K}", False),
]


def quality_by_size(quality, out):
    q = quality[(quality.k == K) & (quality.batch_size == 32)]
    sizes, names = sorted(q.dataset_size.unique()), methods(q)
    used = pd.concat([shown(q, m) for m in names])
    fig, axes = figure(2, 4, 3.25, sharex=True)
    for ax, (column, title, unit) in zip(axes.ravel(), QUALITY):
        for method in names:
            rows = shown(q, method).sort_values("dataset_size")
            draw(ax, rows.dataset_size, rows[column], method)
        size_axis(ax, sizes)
        unit_axis(ax, unit, used[column].max())
        ax.set_title(title)
    finish(fig, out, "03_quality_vs_size", entries(names), "Candidate items")


def robustness(folder, out):
    per_query = pd.read_parquet(folder / "quality_by_query.parquet")
    q = per_query[(per_query.k == K) & (per_query.batch_size == 32) & (per_query.repeat == 0)]
    sizes, names = sorted(q.dataset_size.unique()), methods(q)
    floors = np.arange(1, K + 1) / K
    fig, axes = figure(1, len(sizes), 1.85, sharey=True)
    for ax, size in zip(axes[0], sizes):
        for method in names:
            hit = shown(q[q.dataset_size == size], method).recall.to_numpy()
            draw(ax, floors, [(hit >= d - 1e-9).mean() for d in floors], method)
        ax.set_xlim(0.04, 1.06)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(size_name(size))
    unit_axis(axes[0][0], True, 1)
    axes[0][0].set_ylabel("Share of queries")
    finish(fig, out, "04_robustness_curve", entries(names), rf"Recall@{K} floor $\delta$")


def tradeoff(points, out, batch=32):
    """QPS against recall along each method's search-parameter sweep. `points` joins quality
    and serving rows and may combine runs."""
    q = points[(points.k == K) & (points.batch_size == batch)]
    sizes, names = sorted(q.dataset_size.unique()), methods(q)
    fig, axes = figure(1, len(sizes), 1.85, sharey=True, sharex=True)
    for ax, size in zip(axes[0], sizes):
        for method in names:
            rows = q[(q.dataset_size == size) & (q.method == method)]
            if method == "FlatIP":
                draw(ax, rows.recall, rows.qps, method, ls="")
            else:
                rows = rows.sort_values(SHOWN[method][0])
                draw(ax, rows.recall, rows.qps, method)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
        ax.set_title(size_name(size))
    decades(axes[0][0].yaxis, q.qps.min(), q.qps.max())
    axes[0][0].set_ylabel("Queries per second")
    legend = [(label(m, sweep=True), dict(STYLE[m], ls="") if m == "FlatIP" else STYLE[m]) for m in names]
    finish(fig, out, "05_recall_qps_tradeoff", legend, f"Recall@{K}")


SWEEP = [
    ("recall", f"Recall@{K}", True),
    ("recall_eps_0.01", rf"$\varepsilon$-Recall@{K} ($\varepsilon$=0.01)", True),
    ("ndcg", f"nDCG@{K}", True),
    ("robust_0.9", f"Robustness-0.9@{K}", True),
    ("zero_hit", "Zero-hit queries", False),
    ("qps", "Queries per second", None),
    ("distances_per_query", "Distances per query", None),
    ("speedup_vs_exact", "Speedup over exact", None),
]


def sweep_panels(points, knob, xlabel, out, name, batch=32):
    """Eight measures against one search parameter at the largest candidate size."""
    size = points.dataset_size.max()
    q = points[(points.k == K) & (points.batch_size == batch) & (points.dataset_size == size)]
    names = [m for m in methods(q) if SHOWN.get(m, ("",))[0] == knob]
    flat = q[q.method == "FlatIP"].iloc[0]
    values = sorted(q[q.method.isin(names)][knob].unique())
    fig, axes = figure(2, 4, 3.25, sharex=True)
    for ax, (column, title, unit) in zip(axes.ravel(), SWEEP):
        ax.axhline(flat[column], color=BLUE, lw=1.5, zorder=2)
        seen = [flat[column]]
        for method in names:
            rows = q[q.method == method].sort_values(knob)
            draw(ax, rows[knob], rows[column], method)
            seen += list(rows[column])
        log_axis(ax.xaxis, values)
        ax.tick_params(axis="x", labelsize=6.2)
        ax.set_xlim(min(values) * 0.8, max(values) * 1.25)
        if unit is None:
            decades(ax.yaxis, min(seen), max(seen), pad=2)
        else:
            unit_axis(ax, unit, max(seen))
        ax.set_title(title)
    legend = [("FlatIP (exact)", dict(color=BLUE)), *[(m, STYLE[m]) for m in names]]
    finish(fig, out, name, legend, f"{xlabel} ({compact(size)} items)")


EFFORT = [
    ("recall", f"Recall@{K}", True),
    ("recall_eps_0.01", rf"$\varepsilon$-Recall@{K} ($\varepsilon$=0.01)", True),
    ("recall_in_100", f"Recall {K}@100", True),
    ("ndcg", f"nDCG@{K}", True),
    ("robust_0.9", f"Robustness-0.9@{K}", True),
    ("zero_hit", "Zero-hit queries", False),
    ("qps", "Queries per second", None),
    ("speedup_vs_exact", "Speedup over exact", None),
]


def effort_panels(points, out, batch=32):
    """Every method on one axis: measures against the distance computations a query costs.

    efSearch (HNSW) and nprobe (IVF) are different parameters, so their sweeps are placed
    by the search effort they cause, at the largest candidate size.
    """
    size = points.dataset_size.max()
    q = points[(points.k == K) & (points.batch_size == batch) & (points.dataset_size == size)]
    q = q[q.distances_per_query.notna()]
    names = methods(q)
    fig, axes = figure(2, 4, 3.25, sharex=True)
    for ax, (column, title, unit) in zip(axes.ravel(), EFFORT):
        for method in names:
            rows = q[q.method == method].sort_values("distances_per_query")
            draw(ax, rows.distances_per_query, rows[column], method, **({"ls": ""} if method == "FlatIP" else {}))
        decades(ax.xaxis, q.distances_per_query.min(), q.distances_per_query.max(), pad=1.8)
        if unit is None:
            decades(ax.yaxis, q[column].min(), q[column].max(), pad=2)
        else:
            unit_axis(ax, unit, q[column].max())
        ax.set_title(title)
    legend = [(label(m, sweep=True), dict(STYLE[m], ls="") if m == "FlatIP" else STYLE[m]) for m in names]
    finish(fig, out, "12_effort_metrics", legend, f"Distance computations per query ({compact(size)} items)")


def threads(serving, out):
    s = serving[serving.dataset_size == serving.dataset_size.max()]
    counts, names = sorted(s.threads.unique()), methods(s)
    used = pd.concat([shown(s, m) for m in names])
    fig, axes = figure(2, len(BATCHES), 3.25, sharex=True, sharey="row")
    for col, batch in enumerate(BATCHES):
        for row, column in enumerate(("qps", "thread_efficiency")):
            ax = axes[row][col]
            for method in names:
                rows = shown(s[s.batch_size == batch], method).sort_values("threads")
                draw(ax, rows.threads, rows[column], method)
            log_axis(ax.xaxis, counts)
            ax.set_xlim(min(counts) * 0.75, max(counts) / 0.75)
            if row == 0:
                ax.set_title(f"Batch {batch}")
    decades(axes[0][0].yaxis, used.qps.min(), used.qps.max())
    axes[1][0].set_ylim(0, 1.15)
    axes[1][0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0][0].set_ylabel("Queries per second")
    axes[1][0].set_ylabel("Thread efficiency")
    finish(fig, out, "07_thread_scaling", entries(names), "Search threads")


def latency_limit(limits, out):
    sizes, names = sorted(limits.dataset_size.unique()), methods(limits)
    values = sorted(limits.limit_ms.unique())
    used = pd.concat([shown(limits, m) for m in names]).qps.dropna()
    fig, axes = figure(1, len(sizes), 1.85, sharey=True)
    for ax, size in zip(axes[0], sizes):
        for method in names:
            rows = shown(limits[limits.dataset_size == size], method).sort_values("limit_ms").dropna(subset=["qps"])
            draw(ax, [values.index(v) for v in rows.limit_ms], rows.qps, method)
        ax.set_xticks(range(len(values)), [f"{v:g}" for v in values])
        ax.set_xlim(-0.4, len(values) - 0.6)
        ax.set_title(size_name(size))
    decades(axes[0][0].yaxis, used.min(), used.max())
    axes[0][0].set_ylabel("Max. queries per second")
    finish(fig, out, "08_latency_limit", entries(names), "Batch latency limit (ms)")


def exposure(table, out):
    e = table[table.k == K]
    exact = e[e.method == "exact"].sort_values("dataset_size")
    approx = e[e.batch_size == 32]
    names = [m for m in methods(approx) if m != "FlatIP"]
    sizes = sorted(exact.dataset_size.unique())
    panels = [
        ("distinct_items", "Distinct items shown"),
        ("top10_share", "Share of 10 most shown"),
        ("entropy_bits", "Exposure entropy (bits)"),
        ("hub_skewness", "Hubness (skewness)"),
        ("popularity_median", "Median popularity, shown"),
        ("missed_popularity_median", "Median popularity, missed"),
    ]
    # Popularity panels need the item mapping, which only some runs ship.
    panels = [(c, t) for c, t in panels if c in approx and approx[c].notna().any()]
    cols = 3 if len(panels) > 4 else len(panels)
    rows = -(-len(panels) // cols)
    fig, axes = figure(rows, cols, 1.75 * rows, sharex=True)
    for ax in axes.ravel()[len(panels) :]:
        ax.set_visible(False)
    for ax, (column, title) in zip(axes.ravel(), panels):
        top = 0
        if column in exact and exact[column].notna().any():
            draw(ax, exact.dataset_size, exact[column], "FlatIP")
            top = exact[column].max()
        for method in names:
            rows = shown(approx, method).sort_values("dataset_size")
            draw(ax, rows.dataset_size, rows[column], method)
            top = max(top, rows[column].max())
        size_axis(ax, sizes)
        ax.set_ylim(0, top * 1.15)
        ax.yaxis.set_major_formatter(FuncFormatter(compact))
        ax.set_title(title)
    legend = [("Exact", STYLE["FlatIP"]), *entries(names)]
    finish(fig, out, "09_exposure", legend, "Candidate items")


def machines(ours, theirs, names, out):
    sizes = sorted(theirs.dataset_size.unique())
    both = [m for m in methods(theirs) if m in set(ours.method)]
    fig, axes = figure(len(both), len(sizes), 3.25, sharex=True, sharey="row")
    for row, method in enumerate(both):
        for ax, size in zip(axes[row], sizes):
            for table, look in ((theirs, OTHER), (ours, method)):
                rows = shown(table[table.dataset_size == size], method).sort_values("batch_size")
                draw(ax, rows.batch_size, rows.qps, look)
            log_axis(ax.xaxis, BATCHES)
            ax.set_xlim(0.7, 512 / 0.7)
            if row == 0:
                ax.set_title(size_name(size))
        used = pd.concat([shown(t, method) for t in (ours, theirs)])
        decades(axes[row][0].yaxis, used.qps.min(), used.qps.max())
        axes[row][0].set_ylabel(f"{method} QPS")
    legend = [(f"{m} ({names[0]})", STYLE[m]) for m in both] + [(names[1], OTHER)]
    finish(fig, out, "10_two_machines", legend, "Batch size")


def joined(run):
    """Quality rows of a run with the throughput columns of the same condition."""
    return run["quality"].merge(run["serving"], on=KEYS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--efsearch", type=Path)
    p.add_argument("--threads", type=Path)
    p.add_argument("--other", type=Path, help="base configuration measured on another machine")
    p.add_argument("--names", nargs=2, default=["EPYC 9354", "Xeon Gold 6338"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", help="folder under --out (default: name of the base run)")
    args = p.parse_args()
    args.out = args.out / (args.name or args.base.resolve().name)
    base = tables(args.base)
    by_batch(base["serving"], "qps", "Queries per second", args.out, "01_qps_vs_batch")
    by_batch(base["serving"], "batch_ms_p50", "Batch latency p50 (ms)", args.out, "02_latency_vs_batch")
    quality_by_size(base["quality"], args.out)
    if (base["folder"] / "quality_by_query.parquet").is_file():
        robustness(base["folder"], args.out)
    latency_limit(base["latency_limit"], args.out)
    exposure(base["exposure"], args.out)
    points = joined(base)
    if args.efsearch:
        # The efSearch sweep replaces the single HNSW setting of the base run.
        sweep = joined(tables(args.efsearch))
        points = pd.concat([points[points.method != "HNSW"], sweep[sweep.method == "HNSW"]])
        sweep_panels(sweep, "ef_search", "efSearch", args.out, "06_efsearch_metrics")
    tradeoff(points, args.out)
    if points.nprobe.notna().any():
        sweep_panels(points, "nprobe", "nprobe", args.out, "11_nprobe_metrics")
    if points[points.method != "FlatIP"].distances_per_query.notna().any():
        effort_panels(points, args.out)
    if args.threads:
        threads(tables(args.threads)["serving"], args.out)
    if args.other:
        machines(base["serving"], tables(args.other)["serving"], args.names, args.out)


if __name__ == "__main__":
    main()
