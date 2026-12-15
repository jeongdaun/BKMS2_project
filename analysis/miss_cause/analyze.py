"""Why do HNSW and IVF miss different items? Tables that relate misses to the item norm.

    python analyze.py RUN --out OUT [--sizes 10000 ...] [--parts misses graph lists]
                      [--probe 256] [--probe-l2 256]

RUN is a finished CPU search run of this repository that holds HNSW and IVF-Flat, with or
without their "-L2" variants (the MIPS-to-L2 reduction). Three parts, each written as CSV
files in OUT:

misses  From the saved results. Every (query, exact top-K item) pair is found or missed by
        a method. Miss rates are given by item norm, by query-item cosine and by item
        popularity, with the medians of found and missed pairs.
graph   Rebuilds each HNSW index with the code and settings of the run and reads its bottom
        layer: incoming links of every item and the items a search can reach at all.
lists   Rebuilds each IVF-Flat index the same way and finds, for every pair, how many
        lists must be probed before the list of the item is visited.

Rebuilt indexes are checked against the saved results of the run before they are used.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from eval_metrics.loading import popularity  # noqa: E402
from plan import family  # noqa: E402
from records import hits  # noqa: E402
from worker import build  # noqa: E402

K = 10
BATCH = 32  # results do not depend on the batch size, so one batch size is read
THREADS = 32  # for everything except index construction, which follows the run


class Data:
    """Vectors, exact results and popularity of one candidate size of a run."""

    def __init__(self, run, size):
        self.run, self.size = run, size
        meta = json.loads((run / "run.json").read_text())
        self.cfg = meta["config"]
        model = Path(meta["model_dir"])
        self.items = np.array(np.load(model / "items.npy", mmap_mode="r")[:size], order="C")
        queries = np.load(model / "queries.npy")[: self.cfg["query_count"]]
        ids = np.load(model / "query_ids.npy")[: len(queries)]
        # Everything below follows the query order of the exact result file.
        self.labels, exact, _ = hits(run / f"items-{size}/truth/topk.parquet")
        where = {q: i for i, q in enumerate(ids)}
        self.queries = np.ascontiguousarray(queries[[where[q] for q in self.labels]])
        self.true = exact[:, :K]
        self.norm = np.linalg.norm(self.items, axis=1)
        self.pop = popularity(run, size)
        pair = self.items[self.true]
        self.cos = np.einsum("qd,qkd->qk", self.queries, pair) / (
            np.linalg.norm(self.queries, axis=1)[:, None] * self.norm[self.true]
        )

    def methods(self):
        return [p.name for p in sorted((self.run / f"items-{self.size}").iterdir()) if p.name != "truth"]

    def trials(self, method):
        """(setting, returned ids in the query order of the exact results) at BATCH, repeat 0."""
        base = self.run / f"items-{self.size}" / method / f"batch-{BATCH:04d}"
        for spec in sorted(base.rglob("repeat-00/trial.json")):
            trial = json.loads(spec.read_text())
            labels, ids, _ = hits(spec.parent / "hits.parquet")
            order = np.argsort(labels)
            ids = ids[order][np.searchsorted(labels[order], self.labels)]
            yield dict(ef_search=trial["ef_search"], nprobe=trial["nprobe"]), ids

    def found(self, ids):
        return (self.true[:, :, None] == ids[:, None, :K]).any(-1)


def bands(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def catalog(data):
    """How item norm, popularity and the exact results relate, before any index."""
    rank = np.argsort(np.argsort(data.norm)) / data.size  # norm percentile of each item
    top = rank[data.true]
    row = dict(
        dataset_size=data.size,
        spearman_norm_popularity=spearmanr(data.norm, data.pop).statistic,
        norm_median=np.median(data.norm),
        norm_p99=np.quantile(data.norm, 0.99),
        norm_max=data.norm.max(),
        true_norm_median=np.median(data.norm[data.true]),
        true_cosine_median=np.median(data.cos),
        distinct_true_items=len(np.unique(data.true)),
    )
    for share in (0.01, 0.05, 0.10):
        row[f"true_from_top_{share:.0%}_norm"] = (top >= 1 - share).mean()
    # Catalog split by norm percentile: who is popular and who fills the exact results.
    cuts = [0, 0.5, 0.9, 0.99, 1.0]
    band, slots = bands(rank, cuts), bands(top, cuts)
    by_norm = [
        dict(dataset_size=data.size, low_pct=cuts[b], high_pct=cuts[b + 1], items=int((band == b).sum()),
             norm_low=data.norm[band == b].min(), norm_high=data.norm[band == b].max(),
             popularity_median=np.median(data.pop[band == b]), true_pair_share=(slots == b).mean())
        for b in range(len(cuts) - 1)
    ]
    return row, by_norm


def misses(data):
    """Miss rate of every method setting by norm, cosine and popularity of the exact pairs."""
    axes = dict(norm=data.norm[data.true], cosine=data.cos, popularity=data.pop[data.true].astype(float))
    edges = {name: np.quantile(v, np.linspace(0, 1, 6)) for name, v in axes.items()}
    by_band, summary = [], []
    for method in data.methods():
        if method == "FlatIP":
            continue
        for setting, ids in data.trials(method):
            found = data.found(ids)
            tag = dict(dataset_size=data.size, method=method, **setting)
            row = dict(tag, recall=found.mean())
            for name, v in axes.items():
                row[f"{name}_found"] = np.median(v[found]) if found.any() else np.nan
                row[f"{name}_missed"] = np.median(v[~found]) if (~found).any() else np.nan
                band = bands(v, edges[name])
                for b in range(5):
                    inside = band == b
                    by_band.append(
                        dict(tag, axis=name, band=b + 1, low=edges[name][b], high=edges[name][b + 1],
                             pairs=int(inside.sum()), miss_rate=1 - found[inside].mean())
                    )
            summary.append(row)
    return summary, by_band


def rebuilt(data, method):
    """Index of the run, built again by the worker code with the settings of the run."""
    with threadpool_limits(limits=data.cfg["build_threads"]):
        faiss.omp_set_num_threads(data.cfg["build_threads"])
        index, _, detail = build(data.cfg, method, data.items, None)
    faiss.omp_set_num_threads(THREADS)
    queries = data.queries
    if "max_norm" in detail:
        queries = np.ascontiguousarray(np.pad(queries, ((0, 0), (0, 1))))
    return index, queries


def agreement(data, method, index, queries, knob, value):
    """Share of saved top-K ids that the rebuilt index returns at the same setting."""
    for setting, ids in data.trials(method):
        if setting[knob] == value:
            _, again = index.search(queries, K)
            return float((again == ids[:, :K]).mean())
    return float("nan")


def bottom_layer(index):
    """Outgoing links of every node in layer 0 (-1 marks an unused slot), entry point and
    the number of layers each node belongs to."""
    hnsw = index.hnsw
    width = hnsw.nb_neighbors(0)
    start = faiss.vector_to_array(hnsw.offsets)[: index.ntotal].astype(np.int64)
    links = faiss.vector_to_array(hnsw.neighbors)[start[:, None] + np.arange(width)]
    return links, hnsw.entry_point, faiss.vector_to_array(hnsw.levels)


def visit_all(index, queries):
    """Top-K ids of a search that keeps every candidate it meets, so it ends only when
    nothing reachable is left. FAISS runs so wide a search one query at a time, which is
    why the queries are spread over threads here."""
    index.hnsw.efSearch = index.ntotal
    with ThreadPoolExecutor(THREADS) as pool:
        found = pool.map(lambda i: index.search(queries[i : i + 1], K)[1], range(len(queries)))
        return np.vstack(list(found))


def reachable(links, sources):
    """Nodes that directed layer-0 links connect to any of `sources`."""
    n = len(links)
    rows, cols = np.nonzero(links >= 0)
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, links[rows, cols])), shape=(n + 1, n + 1))
    extra = csr_matrix((np.ones(len(sources), dtype=np.int8), (np.full(len(sources), n), sources)), shape=(n + 1, n + 1))
    order = breadth_first_order(graph + extra, n, directed=True, return_predecessors=False)
    mask = np.zeros(n + 1, dtype=bool)
    mask[order] = True
    return mask[:n]


def graph(data, asked, asked_reduced):
    """Incoming links and reachability in the HNSW graphs of the run."""
    totals, by_norm, by_pair = [], [], []
    decile = np.quantile(data.norm, np.linspace(0, 1, 11))
    item_band = bands(data.norm, decile)
    pair_edges = np.quantile(data.norm[data.true], np.linspace(0, 1, 6))
    pair_band = bands(data.norm[data.true], pair_edges)
    for method in data.methods():
        if family(method) != "HNSW":
            continue
        index, queries = rebuilt(data, method)
        index.hnsw.efSearch = 200
        same = agreement(data, method, index, queries, "ef_search", 200)
        links, entry, levels = bottom_layer(index)
        incoming = np.bincount(links[links >= 0], minlength=data.size)
        from_entry = reachable(links, np.array([entry]))
        from_upper = reachable(links, np.flatnonzero(levels > 1))
        # A search that keeps every candidate visits all it can reach: the recall ceiling.
        # It is costly where everything is reachable, so the reduction may get fewer queries.
        probe = asked_reduced if method != family(method) else asked
        everything = visit_all(index, queries[:probe])
        ceiling = (data.true[:probe, :, None] == everything[:, None, :]).any(-1).mean()
        tag = dict(dataset_size=data.size, method=method)
        totals.append(
            dict(
                tag,
                rebuilt_matches_run=same,
                links_per_item=(links >= 0).sum(1).mean(),
                spearman_norm_incoming=spearmanr(data.norm, incoming).statistic,
                items_without_incoming=(incoming == 0).mean(),
                items_reachable_from_entry=from_entry.mean(),
                items_reachable_from_upper_layers=from_upper.mean(),
                true_pairs_reachable_from_entry=from_entry[data.true].mean(),
                true_pairs_reachable_from_upper_layers=from_upper[data.true].mean(),
                probe_pairs_reachable=from_upper[data.true[:probe]].mean(),
                recall_at_ef_all=ceiling,
                probe_queries=min(probe, len(queries)),
                incoming_top_1pct_share=np.sort(incoming)[-data.size // 100 :].sum() / incoming.sum(),
            )
        )
        for b in range(10):
            inside = item_band == b
            by_norm.append(
                dict(tag, band=b + 1, low=decile[b], high=decile[b + 1], items=int(inside.sum()),
                     incoming_median=np.median(incoming[inside]), incoming_mean=incoming[inside].mean(),
                     without_incoming=(incoming[inside] == 0).mean(), reachable=from_upper[inside].mean(),
                     popularity_median=np.median(data.pop[inside]))
            )
        for b in range(5):
            inside = pair_band == b
            by_pair.append(
                dict(tag, band=b + 1, low=pair_edges[b], high=pair_edges[b + 1], pairs=int(inside.sum()),
                     reachable=from_upper[data.true][inside].mean(),
                     incoming_median=np.median(incoming[data.true][inside]))
            )
        print(f"graph {data.size} {method}: matches run {same:.4f}, ceiling {ceiling:.4f}", flush=True)
    return totals, by_norm, by_pair


def lists(data):
    """Lists that must be probed before an exact top-K item is visited, for IVF-Flat."""
    totals, by_band = [], []
    axes = dict(norm=data.norm[data.true], cosine=data.cos)
    edges = {name: np.quantile(v, np.linspace(0, 1, 6)) for name, v in axes.items()}
    for method in data.methods():
        if family(method) != "IVF-Flat":
            continue
        index, queries = rebuilt(data, method)
        probes = [p for p in data.cfg["nprobe"] if p <= index.nlist]
        index.nprobe = max(probes)
        same = agreement(data, method, index, queries, "nprobe", max(probes))
        # The quantizer ranks lists for a query exactly as it assigned the items to them.
        _, ranked = index.quantizer.search(queries, index.nlist)
        position = np.empty_like(ranked)
        np.put_along_axis(position, ranked, np.arange(index.nlist)[None, :], axis=1)
        own = np.concatenate([assign(index, l) for l in range(index.nlist)])
        item_list = np.empty(data.size, dtype=np.int64)
        item_list[own[:, 0]] = own[:, 1]
        needed = np.take_along_axis(position, item_list[data.true], axis=1) + 1
        sizes = np.bincount(item_list, minlength=index.nlist)
        scanned = np.cumsum(sizes[ranked], axis=1)
        tag = dict(dataset_size=data.size, method=method)
        row = dict(
            tag,
            rebuilt_matches_run=same,
            nlist=index.nlist,
            list_size_max_over_mean=sizes.max() / sizes.mean(),
            items_in_largest_1pct_lists=np.sort(sizes)[-max(1, index.nlist // 100) :].sum() / data.size,
            needed_median=np.median(needed),
            spearman_needed_norm=spearmanr(needed.ravel(), axes["norm"].ravel()).statistic,
            spearman_needed_cosine=spearmanr(needed.ravel(), axes["cosine"].ravel()).statistic,
        )
        for p in probes:
            row[f"recall_at_nprobe_{p}"] = (needed <= p).mean()
            row[f"scanned_share_at_nprobe_{p}"] = scanned[:, p - 1].mean() / data.size
        totals.append(row)
        for name, v in axes.items():
            band = bands(v, edges[name])
            for b in range(5):
                inside = band == b
                by_band.append(
                    dict(tag, axis=name, band=b + 1, low=edges[name][b], high=edges[name][b + 1],
                         pairs=int(inside.sum()), needed_median=np.median(needed[inside]),
                         needed_share_of_lists=np.median(needed[inside]) / index.nlist,
                         **{f"within_{p}": (needed[inside] <= p).mean() for p in probes})
                )
        print(f"lists {data.size} {method}: matches run {same:.4f}", flush=True)
    return totals, by_band


def assign(index, number):
    """(item id, list number) rows of one inverted list."""
    size = index.invlists.list_size(number)
    ids = faiss.rev_swig_ptr(index.invlists.get_ids(number), size).copy() if size else np.empty(0, dtype=np.int64)
    return np.column_stack([ids, np.full(size, number, dtype=np.int64)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+")
    p.add_argument("--parts", nargs="+", default=["misses", "graph", "lists"])
    p.add_argument("--probe", type=int, default=256, help="queries of the search that visits everything")
    p.add_argument("--probe-l2", type=int, help="the same for the -L2 indexes (default: --probe)")
    args = p.parse_args()
    cfg = json.loads((args.run / "run.json").read_text())["config"]
    faiss.omp_set_num_threads(THREADS)
    tables = {}
    for size in args.sizes or cfg["dataset_sizes"]:
        data = Data(args.run.resolve(), size)
        row, by_norm = catalog(data)
        tables.setdefault("catalog", []).append(row)
        tables.setdefault("catalog_by_norm", []).extend(by_norm)
        if "misses" in args.parts:
            summary, by_band = misses(data)
            tables.setdefault("misses", []).extend(summary)
            tables.setdefault("misses_by_band", []).extend(by_band)
        if "graph" in args.parts:
            totals, by_norm, by_pair = graph(data, args.probe, args.probe_l2 or args.probe)
            tables.setdefault("graph", []).extend(totals)
            tables.setdefault("graph_by_item_norm", []).extend(by_norm)
            tables.setdefault("graph_by_pair_norm", []).extend(by_pair)
        if "lists" in args.parts:
            totals, by_band = lists(data)
            tables.setdefault("lists", []).extend(totals)
            tables.setdefault("lists_by_band", []).extend(by_band)
        print(f"size {size} done", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)
    print(args.out)


if __name__ == "__main__":
    main()
