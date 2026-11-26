"""Exploratory comparison runs (not the frozen primary setting).

Each run overrides configs/primary.yaml; prints overall recall@5/@10, multi-hop
recall@5 and redundancy@5 per method, and saves results/explore_summary.csv.

    python scripts/explore.py hubs      # graph fixes: mutual kNN, specificity
    python scripts/explore.py mmr       # MMR lambda sweep
    python scripts/explore.py hybrid    # hybrid alpha sweep
"""
import logging
import sys

import pandas as pd

from memmax.config import Config
from memmax.pipeline import run, save

ALL = ["topk", "mmr", "ppr", "onehop", "im", "hybrid"]
BASE = {"gamma": 2.0, "weight_threshold": 0.5, "methods": ALL, "n_boot": 2000, "n_perm": 2000}

SUITES = {
    "hubs": [
        ("union", {}),
        ("mutual", {"knn_mode": "mutual"}),
        ("union_spec", {"specificity": True}),
        ("mutual_spec", {"knn_mode": "mutual", "specificity": True}),
        ("mutual_spec_nothr", {"knn_mode": "mutual", "specificity": True, "weight_threshold": 0.0}),
    ],
    "mmr": [(f"mmr{l}", {"methods": ["topk", "mmr"], "mmr_lambda": l}) for l in [0.5, 0.6, 0.7, 0.8, 0.9]],
    "hybrid": [(f"hyb{a}", {"methods": ["topk", "hybrid"], "hybrid_alpha": a})
               for a in [0.25, 0.5, 0.75, 0.9]],
}


def summarize(name, res):
    k5, k10 = res[res.k == 5], res[res.k == 10]
    out = pd.DataFrame({
        "recall@5": k5.groupby("method").recall.mean(),
        "recall@10": k10.groupby("method").recall.mean(),
        "multihop@5": k5[k5.category_name == "multi-hop"].groupby("method").recall.mean(),
        "redund@5": k5.groupby("method").redundancy.mean(),
    }).reset_index()
    out.insert(0, "run", name)
    return out


def main():
    logging.basicConfig(level=logging.WARNING)
    rows = []
    for suite in sys.argv[1:] or list(SUITES):
        for name, ov in SUITES[suite]:
            cfg = Config.load("configs/primary.yaml", name=f"explore_{name}", **{**BASE, **ov})
            res, sel, meta = run(cfg)
            save(cfg, res, sel, meta)
            s = summarize(name, res)
            conv = meta["conversations"]
            s["deg_mean"] = sum(c["deg_mean"] for c in conv) / len(conv)
            s["deg_max"] = max(c["deg_max"] for c in conv)
            s["edge_param"] = meta.get("edge_param")
            rows.append(s)
            print(s.round(3).to_string(index=False), "\n", flush=True)
    out = pd.concat(rows)
    out.to_csv("results/explore_summary.csv", mode="a", index=False,
               header=not pd.io.common.file_exists("results/explore_summary.csv"))


if __name__ == "__main__":
    main()
