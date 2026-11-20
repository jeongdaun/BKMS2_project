import sys
from pathlib import Path

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from common import DATA, artifact, digest, key, manifest, read
from records import save_hits


def ground_truth(model, size, nq, k):
    model = Path(model)
    hashes = read(model / "manifest.json")["sha256"]
    recipe = dict(
        items=hashes["items.npy"],
        queries=hashes["queries.npy"],
        query_ids=hashes["query_ids.npy"],
        size=size,
        query_count=nq,
        k=k,
        algorithm="CPU IndexFlatIP float32, block 128, 1 thread",
        faiss=faiss.__version__,
        faiss_build=faiss.get_compile_options(),
        program=digest(__file__),
    )
    dest = DATA / "ground_truth" / key(recipe)
    with artifact(dest, recipe) as out:
        if out is not None:
            items = np.load(model / "items.npy", mmap_mode="r")[:size]
            q = np.load(model / "queries.npy")[:nq]
            labels = np.load(model / "query_ids.npy")[:nq]
            if len(items) != size or len(q) != nq or len(labels) != nq:
                raise ValueError("Requested size or query count exceeds embedding artifact")
            with threadpool_limits(limits=1):
                faiss.omp_set_num_threads(1)
                idx = faiss.IndexFlatIP(items.shape[1])
                idx.add(items)
                scores, ids = [], []
                for start in range(0, nq, 128):
                    d, i = idx.search(q[start : start + 128], k)
                    scores.append(d)
                    ids.append(i)
            save_hits(out / "topk.parquet", labels, np.vstack(ids), np.vstack(scores))
            manifest(out, recipe)
    return dest


if __name__ == "__main__":
    print(ground_truth(sys.argv[1], *map(int, sys.argv[2:])))
