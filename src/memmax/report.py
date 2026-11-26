"""Summary tables: per-category means with CIs, and paired tests vs a target method."""
from __future__ import annotations

import pandas as pd

from .stats import cluster_bootstrap_ci, paired_permutation_p


def summary_table(df: pd.DataFrame, metric: str = "recall") -> pd.DataFrame:
    """Mean metric by (k, method) x category, plus 'all'."""
    t = (pd.concat([df, df.assign(category="all")]).groupby(["k", "method", "category"])[metric]
         .mean().unstack("category"))
    cols = [c for c in t.columns if c != "all"] + ["all"]
    return t[cols].round(3)


def paired_comparisons(df: pd.DataFrame, k: int, target: str = "im",
                       baselines=("topk", "mmr", "ppr", "onehop", "hybrid_onehop"), metric: str = "recall",
                       n_boot: int = 10_000, n_perm: int = 10_000) -> pd.DataFrame:
    """target - baseline on `metric` at k, overall and per category.

    CIs resample `cluster` (LoCoMo: conversation; otherwise: question).
    """
    sub = df[df.k == k]
    wide = sub.pivot_table(index=["q_id", "cluster", "category"], columns="method",
                           values=metric).reset_index()
    out = []
    for b in baselines:
        if b not in wide or target not in wide:
            continue
        for cat in ["all", *sorted(wide.category.unique())]:
            w = wide if cat == "all" else wide[wide.category == cat]
            d = (w[target] - w[b]).to_numpy()
            mean, lo, hi = cluster_bootstrap_ci(d, w.cluster.to_numpy(), n_boot)
            out.append({"comparison": f"{target} - {b}", "category": cat, "n": len(d),
                        "diff": mean, "ci_lo": lo, "ci_hi": hi,
                        "p_perm": paired_permutation_p(d, n_perm)})
    return pd.DataFrame(out).round(4)
