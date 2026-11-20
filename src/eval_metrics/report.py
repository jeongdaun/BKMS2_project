"""Compute every extended metric of a completed search run and write the tables."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from common import read, write

from .exposure import exposure, missed_popularity
from .loading import KNOBS, frame, over_repeats, popularity, trials
from .operating import operating_points
from .quality import per_query, positions, summarize
from .serving import describe, relate, under_limit

CONDITION = ["device", "dataset_size", "method", *KNOBS]


def evaluate(run, args):
    cfg = read(run / "run.json")["config"]
    ks = sorted(set(args.k or cfg["eval_k"]))
    depths = sorted(set(args.depths or [cfg["save_k"]]))
    if min(ks) < 1 or max(ks + depths) > cfg["save_k"]:
        raise ValueError(f"Saved depth is {cfg['save_k']}; k and depths must be within it")
    quality, shown, queries = [], [], []
    latencies, specs, popular = defaultdict(list), defaultdict(list), {}
    for condition, path, spec, arrays in trials(run):
        size = condition["dataset_size"]
        first_of_size = size not in popular
        if first_of_size:
            popular[size] = popularity(run, size)
        pop = popular[size]
        timing = pq.read_table(path / "latencies.parquet").to_pandas()
        if timing.actual_size.sum() != len(arrays["ids"]) or (timing.latency_ns <= 0).any():
            raise ValueError(f"Invalid timing rows in {path}")
        key = tuple(condition.values())
        latencies[key].append(timing)
        specs[key].append(spec)
        ranks = positions(arrays["ids"], arrays["exact_ids"])
        for k in ks:
            values = per_query(arrays, ranks, k, depths, args.eps, args.rbo_p)
            quality.append(dict(**condition, k=k, **summarize(values, args.delta)))
            items = exposure(arrays["ids"][:, :k], size, pop)
            if pop is not None:
                items.update(missed_popularity(arrays["exact_ids"], ranks[1], k, pop))
            shown.append(dict(**condition, k=k, **items))
            if first_of_size:
                # Exposure of exact search, the reference for every method at this size.
                reference = dict(condition, method="exact", **dict.fromkeys(KNOBS))
                items = exposure(arrays["exact_ids"][:, :k], size, pop)
                shown.append(dict(**reference, k=k, **items))
            if args.per_query:
                tags = dict(**condition, repeat=spec["repeat"], k=k, query_id=arrays["query_id"])
                queries.append(pd.DataFrame(dict(**tags, **values)))
    quality = over_repeats(quality, [*CONDITION, "k"])
    shown = over_repeats(shown, [*CONDITION, "k"])
    serving = relate(
        frame(
            dict(zip(CONDITION, key), **describe(tables, specs[key], key[1]))
            for key, tables in latencies.items()
        )
    )
    points = operating_points(
        quality[[*CONDITION, "k", "recall"]].merge(serving[[*CONDITION, "qps"]], on=CONDITION),
        args.recall_targets,
        args.qps_targets,
    )
    dest = run / "metrics" / "extended" / ("k-" + "-".join(map(str, ks)))
    dest.mkdir(parents=True, exist_ok=True)
    quality.to_csv(dest / "quality.csv", index=False)
    shown.to_csv(dest / "exposure.csv", index=False)
    serving.to_csv(dest / "serving.csv", index=False)
    limits = under_limit(serving, args.limit_ms, args.limit_stat)
    limits.to_csv(dest / "latency_limit.csv", index=False)
    points.to_csv(dest / "operating_points.csv", index=False)
    if args.per_query:
        pd.concat(queries, ignore_index=True).to_parquet(
            dest / "quality_by_query.parquet", compression="zstd", index=False
        )
    write(dest / "settings.json", dict(vars(args), run=None, k=ks, depths=depths))
    print(dest)
    return dest


def main():
    p = argparse.ArgumentParser(description="Extended offline metrics for a completed search run")
    p.add_argument("run", type=Path)
    p.add_argument("--k", type=int, nargs="+", help="evaluation depths (default: run eval_k)")
    p.add_argument("--depths", type=int, nargs="+", help="R of recall k@R (default: saved depth)")
    p.add_argument("--eps", type=float, nargs="*", default=[0.01, 0.1], help="score tolerances")
    p.add_argument(
        "--delta",
        type=float,
        nargs="*",
        default=[0.5, 0.9, 1.0],
        help="recall floors of Robustness-delta@K",
    )
    p.add_argument("--rbo-p", type=float, default=0.9, help="persistence of rank-biased overlap")
    p.add_argument(
        "--limit-ms",
        type=float,
        nargs="*",
        default=[1, 5, 10, 50, 100],
        help="batch-latency limits",
    )
    p.add_argument("--limit-stat", choices=["mean", "p50", "p95", "p99", "max"], default="p95")
    p.add_argument("--recall-targets", type=float, nargs="*", default=[0.8, 0.9, 0.95, 0.99])
    p.add_argument("--qps-targets", type=float, nargs="*", default=[])
    p.add_argument("--per-query", action="store_true", help="also write one row per query")
    args = p.parse_args()
    evaluate(args.run, args)
