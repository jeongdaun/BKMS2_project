"""Operating points: the best measured search-parameter setting under a requirement."""

import pandas as pd

GROUP = ["device", "dataset_size", "method", "batch_size", "threads", "k"]


def operating_points(table, recall_targets, qps_targets):
    """QPS at a recall floor and recall at a QPS floor, per method.

    `table` has one row per condition and k with `recall` and `qps`. Only measured settings
    are considered, without interpolation. Rows stay empty when no setting qualifies.
    """
    groups = table[GROUP].drop_duplicates()
    out = []
    for criterion, targets, need, want in (
        ("qps_at_recall", recall_targets, "recall", "qps"),
        ("recall_at_qps", qps_targets, "qps", "recall"),
    ):
        for target in targets:
            allowed = table[table[need] >= target - 1e-9]
            best = allowed.loc[allowed.groupby(GROUP)[want].idxmax()]
            picked = groups.merge(
                best[[*GROUP, "ef_search", "nprobe", "recall", "qps"]], on=GROUP, how="left"
            )
            out.append(picked.assign(criterion=criterion, target=target))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
