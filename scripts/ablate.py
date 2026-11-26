"""Run the ablation grid: one factor at a time around the primary setting.

    python scripts/ablate.py                 # all factors
    python scripts/ablate.py edge gamma      # selected factors
"""
import logging
import sys

import pandas as pd

from memmax.config import Config
from memmax.pipeline import prepare, run, save

GRID = {
    "edge": [{"edge_scheme": s} for s in ["raw_cos", "uniform", "wc"]],
    "gamma": [{"gamma": g} for g in [1.0, 4.0]],
    "knn": [{"k_nn": k} for k in [5, 20]],
    "depth": [{"max_depth": d} for d in [1, 2, 3]],
    "R": [{"R": r} for r in [100, 500]],
}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    factors = sys.argv[1:] or list(GRID)
    summary = []
    base = Config.load("configs/primary.yaml")
    prep = prepare(base)  # embeddings/graphs shared unless k_nn changes
    for f in factors:
        for ov in GRID[f]:
            name = "abl_" + "_".join(f"{k}{v}" for k, v in ov.items())
            cfg = Config.load("configs/primary.yaml", name=name, **ov)
            res, sel, meta = run(cfg, None if "k_nn" in ov else prep)
            save(cfg, res, sel, meta)
            t = res.groupby(["method", "k"]).recall.mean().unstack("k")
            t.insert(0, "run", name)
            summary.append(t.reset_index())
    out = pd.concat(summary)
    out.to_csv(f"{base.results_dir}/ablation_summary.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
