"""Throughput, latency and search effort of each condition, from its timed trials."""

import numpy as np
import pandas as pd

from .loading import EXACT

# Quantile and the number of timed batches needed to observe it at least once.
TAILS = {"p50": (0.5, 2), "p95": (0.95, 20), "p99": (0.99, 100), "p999": (0.999, 1000)}
INDEX = ["device", "dataset_size", "method", "threads", "ef_search", "nprobe"]


def describe(latencies, specs, size):
    """Timing of one condition from one latency table and one trial spec per repeat."""
    pooled = pd.concat(latencies, ignore_index=True)
    counts = pooled.actual_size.to_numpy()
    ms = pooled.latency_ns.to_numpy() / 1e6
    qps = np.array([t.actual_size.sum() * 1e9 / t.latency_ns.sum() for t in latencies])
    out = dict(
        repeats=len(latencies),
        queries=int(counts.sum()),
        batches=len(ms),
        qps=counts.sum() * 1000 / ms.sum(),
        qps_repeat_min=qps.min(),
        qps_repeat_max=qps.max(),
        qps_repeat_cv=qps.std() / qps.mean(),
        per_query_ms=ms.sum() / counts.sum(),
        ns_per_candidate=ms.sum() * 1e6 / (counts.sum() * size),
        batch_ms_mean=ms.mean(),
        batch_ms_cv=ms.std() / ms.mean(),
        batch_ms_max=ms.max(),
    )
    for name, (q, needed) in TAILS.items():
        out[f"batch_ms_{name}"] = np.quantile(ms, q)
        out[f"{name}_supported"] = len(ms) >= needed
    out["tail_ratio"] = out["batch_ms_p99"] / out["batch_ms_p50"]
    # Search effort is recorded by newer runs only (`search_stats` in trial.json).
    effort = [s.get("search_stats") for s in specs]
    if all(effort):
        out["distances_per_query"] = sum(e["distance_computations"] for e in effort) / counts.sum()
        if all("hops" in e for e in effort):
            out["hops_per_query"] = sum(e["hops"] for e in effort) / counts.sum()
    return out


def qps_ratio(table, same, reference):
    """QPS relative to the `reference` row that shares the `same` columns."""
    base = table.loc[reference, [*same, "qps"]].rename(columns={"qps": "base"})
    joined = table[same].merge(base, on=same, how="left", validate="many_to_one")
    return table.qps.to_numpy() / joined.base.to_numpy()


def relate(table):
    """Add ratios against exact search, the smallest batch and the fewest threads."""
    table = table.reset_index(drop=True)
    exact = table.method == EXACT
    table["speedup_vs_exact"] = qps_ratio(
        table, ["device", "dataset_size", "batch_size", "threads"], exact
    )
    table["batching_gain"] = qps_ratio(table, INDEX, table.batch_size == table.batch_size.min())
    fewest = table.threads.min()
    scale = ["device", "dataset_size", "method", "batch_size", "ef_search", "nprobe"]
    table["thread_speedup"] = qps_ratio(table, scale, table.threads == fewest)
    table["thread_efficiency"] = table.thread_speedup * fewest / table.threads
    for column in ("distances_per_query", "hops_per_query"):
        if column not in table:
            table[column] = np.nan
    # Exact search scores every candidate.
    table.loc[exact, "distances_per_query"] = table.loc[exact, "dataset_size"]
    table["scanned_fraction"] = table.distances_per_query / table.dataset_size
    return table


def under_limit(table, limits, stat):
    """Highest-throughput batch size of each index setting under a batch-latency limit (ms)."""
    column = f"batch_ms_{stat}"
    settings = table[INDEX].drop_duplicates()
    out = []
    for limit in limits:
        allowed = table[table[column] <= limit]
        best = allowed.loc[allowed.groupby(INDEX, dropna=False).qps.idxmax()]
        picked = settings.merge(best[[*INDEX, "batch_size", "qps", column]], on=INDEX, how="left")
        out.append(picked.assign(limit_ms=limit, statistic=stat))
    return pd.concat(out, ignore_index=True)
