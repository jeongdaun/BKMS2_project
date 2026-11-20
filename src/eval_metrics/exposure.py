"""Which items the returned top-k lists expose, compared with exact search."""

import numpy as np


def exposure(ids, size, popularity=None):
    """Concentration of exposure over the `size` candidate items for (queries, k) item ids."""
    shown = ids[ids >= 0]
    counts = np.sort(np.unique(shown, return_counts=True)[1]).astype(np.float64)
    slots, distinct = counts.sum(), len(counts)
    share = counts / slots
    # Moments over all candidates: the `size - distinct` unexposed items count as zeros.
    mean = slots / size
    spread = (((counts - mean) ** 2).sum() + (size - distinct) * mean**2) / size
    skew = (((counts - mean) ** 3).sum() - (size - distinct) * mean**3) / size
    out = dict(
        distinct_items=distinct,
        coverage=distinct / size,
        entropy_bits=-(share * np.log2(share)).sum(),
        # Gini index over all candidates. Near 1 whenever queries * k is far below `size`.
        gini=2 * ((size - distinct + np.arange(1, distinct + 1)) * counts).sum() / (size * slots)
        - (size + 1) / size,
        top10_share=counts[-10:].sum() / slots,
        # Hubness: skewness of the k-occurrence distribution (Radovanovic et al., 2010).
        hub_skewness=skew / spread**1.5 if spread else np.nan,
    )
    if popularity is not None:
        out.update(
            popularity_mean=popularity[shown].mean(),
            popularity_median=np.median(popularity[shown]),
        )
    return out


def missed_popularity(exact_ids, in_returned, k, popularity):
    """Median popularity of the exact top-k items the search returned and of those it missed."""
    found = in_returned[:, :k] < k
    pop = popularity[exact_ids[:, :k]]
    return dict(
        found_popularity_median=np.median(pop[found]) if found.any() else np.nan,
        missed_popularity_median=np.median(pop[~found]) if (~found).any() else np.nan,
    )
