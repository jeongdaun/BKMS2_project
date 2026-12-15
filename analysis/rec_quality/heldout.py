"""Recommendation quality on held-out interactions: HR@10 and NDCG@10 of exact search and
of every index, by candidate size.

    python heldout.py train OUT [--queries 20000]
    python heldout.py truth OUT
    python heldout.py eval OUT --size N --method M
    python heldout.py merge OUT

train  Leave-one-out split. Each evaluation user loses one positive item, drawn at random
       among the user's positives inside the smallest candidate size, so the same users and
       the same held-out items are valid at every size. BPR is trained on the rest with the
       settings of configs/train-full.json.
truth  Exact top-100 of the evaluation users at every candidate size (FlatIP).
eval   Builds one index with the worker code of the benchmark, searches once per setting and
       scores it. Timing is not measured, so jobs may run side by side.
merge  Collects the per-job tables into quality.csv.

A returned list is scored after the items the user already has in training are removed.
HR@10 is the share of users whose held-out item is in the first ten that remain, NDCG@10
gives such a hit at rank r the value 1 / log2(r + 1). Recall@10 is the overlap of the
returned top-10 with the exact top-10, as in the benchmark.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, load_npz, save_npz
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from common import read  # noqa: E402
from plan import IVF, config, family, nlist  # noqa: E402
from prepare import dataset_path  # noqa: E402
from worker import build  # noqa: E402

K, DEPTH, THREADS = 10, 100, 8
METHODS = ["FlatIP", "HNSW", "HNSW-L2", "IVF-Flat", "IVF-Flat-L2", "IVF-PQ"]


def search_config():
    return config(REPO / "configs/cpu-l2.json")


def train(out, queries, seed):
    from implicit.cpu.bpr import BayesianPersonalizedRanking

    cfg = read(REPO / "configs/train-full.json")
    base = min(search_config()["dataset_sizes"])
    pairs = pq.read_table(dataset_path() / "positives.parquet", filters=[("item_id", "<", cfg["items"])])
    item = pairs["item_id"].combine_chunks().to_numpy()
    users, user = np.unique(pairs["query_id"].combine_chunks().to_numpy(), return_inverse=True)
    degree = np.bincount(user, minlength=len(users))
    # One random positive inside the smallest candidate size, for users who keep another one.
    rng = np.random.default_rng(seed)
    candidates = rng.permutation(np.flatnonzero((item < base) & (degree[user] >= 2)))
    _, first = np.unique(user[candidates], return_index=True)
    one_per_user = candidates[first]
    held = one_per_user[rng.choice(len(one_per_user), size=queries, replace=False)]
    keep = np.ones(len(item), dtype=bool)
    keep[held] = False
    ui = csr_matrix(
        (np.ones(keep.sum(), dtype=np.float32), (user[keep], item[keep])), shape=(len(users), cfg["items"])
    )
    model = BayesianPersonalizedRanking(
        factors=cfg["factors"],
        iterations=cfg["epochs"],
        learning_rate=cfg["learning_rate"],
        regularization=cfg["regularization"],
        verify_negative_samples=True,
        num_threads=cfg["threads"],
        random_state=cfg["seed"],
    )
    start = time.perf_counter()
    model.fit(ui, show_progress=False)
    out.mkdir(parents=True, exist_ok=True)
    rows = user[held]
    np.save(out / "items.npy", np.ascontiguousarray(model.item_factors))
    np.save(out / "queries.npy", np.ascontiguousarray(model.user_factors[rows]))
    np.save(out / "heldout.npy", item[held].astype(np.int64))
    save_npz(out / "seen.npz", ui[rows].tocsr())
    meta = dict(
        queries=queries,
        seed=seed,
        heldout_below=base,
        eligible_users=len(one_per_user),
        pairs_total=len(item),
        pairs_train=int(keep.sum()),
        pairs_below_base=int((item < base).sum()),
        users=len(users),
        train_positives_per_query_median=float(np.median(np.diff(ui[rows].indptr))),
        fit_s=time.perf_counter() - start,
        training=cfg,
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


class Model:
    def __init__(self, out, size):
        self.items = np.array(np.load(out / "items.npy", mmap_mode="r")[:size], order="C")
        self.queries = np.load(out / "queries.npy")
        self.heldout = np.load(out / "heldout.npy")
        self.seen = load_npz(out / "seen.npz").tocsr()


def score(ids, model, exact):
    """Quality of one result table (queries x DEPTH ids, -1 for an empty slot)."""
    n = len(ids)
    filled = ids >= 0
    rows = np.repeat(np.arange(n), ids.shape[1])
    known = np.asarray(model.seen[rows, np.where(filled, ids, 0).ravel()]).reshape(ids.shape) > 0
    known &= filled
    hit = ids == model.heldout[:, None]
    found = hit.any(1)
    position = hit.argmax(1)
    # Rank among the items the user has not seen (1 = first).
    rank = position - np.take_along_axis(np.cumsum(known, axis=1), position[:, None], axis=1)[:, 0] + 1
    out = {}
    for k in (K, DEPTH):
        inside = found & (rank <= k)
        out[f"hr_{k}"] = inside.mean()
        out[f"ndcg_{k}"] = np.where(inside, 1 / np.log2(np.maximum(rank, 1) + 1.0), 0).mean()
    out["hits_10"] = found & (rank <= K)
    if exact is not None:
        out["recall_10"] = (exact[:, :K, None] == ids[:, None, :K]).any(-1).mean()
    return out


def truth(out):
    cfg = search_config()
    faiss.omp_set_num_threads(32)
    for size in cfg["dataset_sizes"]:
        model = Model(out, size)
        index = faiss.IndexFlatIP(model.items.shape[1])
        index.add(model.items)
        _, ids = index.search(model.queries, DEPTH)
        np.save(out / f"exact_{size}.npy", ids.astype(np.int32))
        print(size, "exact HR@10", round(float(score(ids, model, None)["hr_10"]), 4), flush=True)


def evaluate(out, size, method):
    cfg = search_config()
    model = Model(out, size)
    exact = np.load(out / f"exact_{size}.npy")
    reference = score(exact, model, exact)
    kind = family(method)
    with threadpool_limits(limits=cfg["build_threads"]):
        faiss.omp_set_num_threads(cfg["build_threads"])
        start = time.perf_counter()
        index, _, detail = build(cfg, method, model.items, None)
        build_s = time.perf_counter() - start
    faiss.omp_set_num_threads(THREADS)
    queries = model.queries
    if "max_norm" in detail:
        queries = np.ascontiguousarray(np.pad(queries, ((0, 0), (0, 1))))
    if kind == "HNSW":
        settings = [("ef_search", v) for v in cfg["ef_search"]]
    elif kind in IVF:
        settings = [("nprobe", v) for v in cfg["nprobe"] if v <= nlist(cfg, size)]
    else:
        settings = [(None, None)]
    rows = []
    for knob, value in settings:
        if knob == "ef_search":
            index.hnsw.efSearch = value
        elif knob == "nprobe":
            index.nprobe = value
        _, ids = index.search(queries, DEPTH)
        s = score(ids, model, exact)
        both = (s["hits_10"] & reference["hits_10"]).sum()
        rows.append(
            dict(
                dataset_size=size,
                method=method,
                ef_search=value if knob == "ef_search" else None,
                nprobe=value if knob == "nprobe" else None,
                queries=len(ids),
                recall_10=s["recall_10"],
                hr_10=s["hr_10"],
                ndcg_10=s["ndcg_10"],
                hr_100=s["hr_100"],
                ndcg_100=s["ndcg_100"],
                exact_hr_10=reference["hr_10"],
                exact_ndcg_10=reference["ndcg_10"],
                # Paired counts against exact search, for the uncertainty of the difference.
                hits=int(s["hits_10"].sum()),
                exact_hits=int(reference["hits_10"].sum()),
                hits_both=int(both),
                build_s=build_s,
            )
        )
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(parts / f"{size}-{method}.csv", index=False)
    print(f"{size} {method}: {len(rows)} settings, built in {build_s:.1f}s", flush=True)


def merge(out):
    table = pd.concat([pd.read_csv(p) for p in sorted((out / "parts").glob("*.csv"))], ignore_index=True)
    table["hr_ratio"] = table.hr_10 / table.exact_hr_10
    table["ndcg_ratio"] = table.ndcg_10 / table.exact_ndcg_10
    lost, gained = table.exact_hits - table.hits_both, table.hits - table.hits_both
    table["hr_diff"] = (gained - lost) / table.queries
    # Standard error of a paired difference of proportions (discordant pairs only).
    table["hr_diff_se"] = np.sqrt(np.maximum(lost + gained - (gained - lost) ** 2 / table.queries, 0)) / table.queries
    table = table.sort_values(["dataset_size", "method", "ef_search", "nprobe"])
    table.to_csv(out / "quality.csv", index=False)
    print(out / "quality.csv", len(table), "rows")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["train", "truth", "eval", "merge"])
    p.add_argument("out", type=Path)
    p.add_argument("--queries", type=int, default=20000)
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--size", type=int)
    p.add_argument("--method", choices=METHODS)
    args = p.parse_args()
    if args.step == "train":
        train(args.out, args.queries, args.seed)
    elif args.step == "truth":
        truth(args.out)
    elif args.step == "eval":
        evaluate(args.out, args.size, args.method)
    else:
        merge(args.out)


if __name__ == "__main__":
    main()
