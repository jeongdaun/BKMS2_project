"""Agreement between a returned ranking and the exact top-k, one value per query.

Every function takes ranks from `positions`. All measures use the exact inner-product
ranking as the reference, so they describe search fidelity, not recommendation accuracy.
"""

import numpy as np


def positions(ids, exact_ids):
    """Rank of each returned item in the exact list, and of each exact item in the returned list.

    Both arrays are (queries, depth). The value `depth` marks an item absent from the other
    list. Unfilled slots (`-1`) never match.
    """
    depth = ids.shape[1]
    same = (ids[:, :, None] == exact_ids[:, None, :]) & (ids >= 0)[:, :, None]
    in_exact = np.where(same.any(2), same.argmax(2), depth)
    in_returned = np.where(same.any(1), same.argmax(1), depth)
    return in_exact, in_returned


def true_scores(arrays, in_exact):
    """Exact score of each returned item.

    An index that keeps the original vectors already returns it. A compressed index returns
    an approximation, so the score is read from the exact list instead. A returned item
    outside the saved exact depth has an unknown score no higher than the last saved one
    and takes that upper bound.
    """
    scores, exact = arrays["scores"], arrays["exact_scores"]
    depth = scores.shape[1]
    found = in_exact < depth
    known = np.take_along_axis(exact, np.minimum(in_exact, depth - 1), axis=1)
    if found.any() and np.allclose(scores[found], known[found], rtol=1e-4, atol=1e-6):
        return scores
    return np.where(found, known, exact[:, -1:])


def recall(in_exact, k):
    """Share of the exact top-k found in the returned top-k."""
    return (in_exact[:, :k] < k).mean(1)


def recall_within(in_returned, k, depth):
    """Recall k@R: share of the exact top-k found in the returned top-`depth`."""
    return (in_returned[:, :k] < depth).mean(1)


def reciprocal_rank(in_returned, k):
    """1 / rank of the exact best item in the returned top-k, 0 when it is missing."""
    rank = in_returned[:, 0]
    return np.where(rank < k, 1.0 / (rank + 1), 0.0)


def ndcg(in_exact, k):
    """nDCG@k with graded relevance k, k-1, ..., 1 for the exact ranks 1..k and 0 below."""
    discount = 1.0 / np.log2(np.arange(k) + 2)
    gain = np.clip(k - in_exact[:, :k], 0, None)
    return (gain * discount).sum(1) / ((k - np.arange(k)) * discount).sum()


def rbo(in_exact, k, p):
    """Extrapolated rank-biased overlap of the two top-k lists (Webber et al., 2010, eq. 32)."""
    rank = np.arange(k)
    shared = in_exact[:, :k] < k
    # A shared item enters the overlap at the deeper of its two ranks.
    enters = np.where(shared, np.maximum(rank, in_exact[:, :k]), k)
    overlap = (enters[:, :, None] <= rank).sum(1)
    agreement = overlap / (rank + 1)
    return agreement[:, -1] * p**k + (1 - p) / p * (agreement * p ** (rank + 1)).sum(1)


def recall_tolerant(ids, scores, exact_scores, k, eps):
    """Share of the returned top-k scoring within `eps` of the exact k-th score.

    Inner-product form of the (1+eps)-approximate recall of ANN-Benchmarks.
    """
    kth = exact_scores[:, k - 1]
    bar = kth - eps * np.abs(kth)
    return ((scores[:, :k] >= bar[:, None]) & (ids[:, :k] >= 0)).mean(1)


def score_loss(ids, scores, exact_scores, k):
    """Relative loss in total top-k score. NaN for a query with an unfilled slot."""
    lost = exact_scores[:, :k].sum(1, dtype=np.float64) - scores[:, :k].sum(1, dtype=np.float64)
    lost /= np.abs(exact_scores[:, :k]).sum(1, dtype=np.float64)
    return np.where((ids[:, :k] >= 0).all(1), lost, np.nan)


def per_query(arrays, ranks, k, depths, eps, rbo_p):
    """All per-query measures at depth k as a dict of arrays."""
    in_exact, in_returned = ranks
    ids, exact_scores = arrays["ids"], arrays["exact_scores"]
    scores = true_scores(arrays, in_exact)
    out = dict(
        recall=recall(in_exact, k),
        top1=(in_returned[:, 0] < k).astype(float),
        mrr=reciprocal_rank(in_returned, k),
        ndcg=ndcg(in_exact, k),
        rbo=rbo(in_exact, k, rbo_p),
        score_loss=score_loss(ids, scores, exact_scores, k),
        unfilled=(ids[:, :k] < 0).mean(1),
    )
    for depth in depths:
        if depth >= k:
            out[f"recall_in_{depth}"] = recall_within(in_returned, k, depth)
    for e in eps:
        out[f"recall_eps_{e:g}"] = recall_tolerant(ids, scores, exact_scores, k, e)
    return out


def summarize(values, deltas):
    """Mean of each measure plus the per-query distribution of recall."""
    hit = values["recall"]
    out = {name: np.nanmean(v) for name, v in values.items()}
    out.update(
        recall_min=hit.min(),
        recall_p05=np.quantile(hit, 0.05),
        recall_p50=np.quantile(hit, 0.5),
        zero_hit=(hit == 0).mean(),
    )
    # Robustness-delta@K: share of queries whose recall reaches delta.
    out.update({f"robust_{d:g}": (hit >= d - 1e-9).mean() for d in deltas})
    return out
