"""Walk a completed search run and align every timed trial with its exact reference."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import read
from records import hits

KNOBS = ("batch_size", "threads", "ef_search", "nprobe")
EXACT = "FlatIP"


def popularity(run, size):
    """Positive users of the first `size` items, or None when the run ships no item mapping."""
    path = run / "mappings/items.parquet"
    if not path.is_file():
        return None
    table = pq.read_table(path, columns=["item_id", "positive_users"]).to_pandas()
    values = np.zeros(size, dtype=np.int64)
    kept = table[table.item_id < size]
    values[kept.item_id.to_numpy()] = kept.positive_users.to_numpy()
    return values


def trials(run):
    """Yield (condition, trial directory, trial spec, aligned arrays) in run order.

    Arrays follow the execution order of the trial: `query_id`, returned `ids` and `scores`,
    and the exact `exact_ids` and `exact_scores` of the same queries.
    """
    if not (run / "complete.json").is_file():
        raise ValueError("Incomplete search run")
    meta = read(run / "run.json")
    cfg = meta["config"]
    for group in meta["groups"]:
        parent = run / group["path"]
        labels, exact_ids, exact_scores = hits(parent.parent / "truth/topk.parquet")
        order = np.argsort(labels)
        for spec_path in sorted(parent.rglob("trial.json")):
            spec = read(spec_path)
            query_id, ids, scores = hits(spec_path.parent / "hits.parquet")
            rows = order[np.searchsorted(labels[order], query_id)]
            if ids.shape != exact_ids.shape or not np.array_equal(labels[rows], query_id):
                raise ValueError(f"Query set or search depth mismatch in {spec_path.parent}")
            condition = dict(
                device=cfg["device"],
                dataset_size=group["dataset_size"],
                method=group["method"],
                **{knob: spec[knob] for knob in KNOBS},
            )
            arrays = dict(
                query_id=query_id,
                ids=ids,
                scores=scores,
                exact_ids=exact_ids[rows],
                exact_scores=exact_scores[rows],
            )
            yield condition, spec_path.parent, spec, arrays


def frame(rows):
    """Table of condition rows. Unused search parameters become NaN in numeric columns."""
    table = pd.DataFrame(rows)
    return table.astype({knob: "float64" for knob in ("ef_search", "nprobe")})


def over_repeats(rows, keys):
    """Average numeric columns over the repeats of each condition."""
    return frame(rows).groupby(keys, dropna=False, sort=False).mean(numeric_only=True).reset_index()
