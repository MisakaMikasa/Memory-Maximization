"""Summary tables: per-category means with CIs, and paired tests vs the IM method."""
from __future__ import annotations

import pandas as pd

from .stats import cluster_bootstrap_ci, paired_permutation_p


def summary_table(df: pd.DataFrame, metric: str = "recall") -> pd.DataFrame:
    """Mean metric by (k, method) x category, plus 'all'."""
    allcat = df.assign(category_name="all")
    t = (pd.concat([df, allcat]).groupby(["k", "method", "category_name"])[metric]
         .mean().unstack("category_name"))
    cols = [c for c in ["single-hop", "multi-hop", "temporal", "open-domain", "all"] if c in t.columns]
    return t[cols].round(3)


def paired_comparisons(df: pd.DataFrame, k: int, target: str = "im",
                       baselines=("topk", "ppr", "onehop", "mmr"), metric: str = "recall",
                       n_boot: int = 10_000, n_perm: int = 10_000) -> pd.DataFrame:
    """target - baseline on `metric` at k, overall and per category."""
    sub = df[df.k == k]
    wide = sub.pivot_table(index=["q_id", "conv_id", "category_name"], columns="method",
                           values=metric).reset_index()
    out = []
    for b in baselines:
        if b not in wide or target not in wide:
            continue
        for cat in ["all", *sorted(wide.category_name.unique())]:
            w = wide if cat == "all" else wide[wide.category_name == cat]
            d = (w[target] - w[b]).to_numpy()
            mean, lo, hi = cluster_bootstrap_ci(d, w.conv_id.to_numpy(), n_boot)
            out.append({"comparison": f"{target} - {b}", "category": cat, "n": len(d),
                        "diff": mean, "ci_lo": lo, "ci_hi": hi,
                        "p_perm": paired_permutation_p(d, n_perm)})
    return pd.DataFrame(out).round(4)
