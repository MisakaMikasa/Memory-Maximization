"""Stage 2: calibrate edge parameters and report single-seed spread for every scheme.

    python scripts/calibrate.py --config configs/multihop_rag.yaml
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np

from memmax.config import Config
from memmax.diffusion import mean_spread, sample_uniforms
from memmax.graph import edge_probs, graph_stats
from memmax.pipeline import prepare, resolve_edge_param


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/primary.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    base = Config.load(args.config)
    prep = prepare(base)
    n = len(prep.stores)
    idx = np.unique(np.linspace(0, n - 1, min(n, base.calib_max_stores)).astype(int))
    graphs = [prep.graph(int(i), base) for i in idx]
    report = {}
    for scheme in ["lambda_cos", "uniform", "wc", "raw_cos"]:
        cfg = Config.load(args.config, edge_scheme=scheme)
        param, _ = resolve_edge_param(cfg, prep)
        spreads, branching = [], []
        for i, g in enumerate(graphs):
            p = edge_probs(g, scheme, param)
            s, m = mean_spread(g.indptr, g.indices, p, sample_uniforms(g.E, cfg.R_calib, [cfg.seed, i]))
            spreads.append(s / m)
            branching.append(graph_stats(g, p)["branching"])
        report[scheme] = {"param": param, "mean_spread": float(np.mean(spreads)),
                          "mean_branching": float(np.mean(branching))}
        print(f"{scheme:11s} param={param}  spread={np.mean(spreads):8.2f}  branching={np.mean(branching):.3f}")
    stats = [graph_stats(g, np.zeros(g.E)) for g in graphs]
    report["graph"] = {"N_mean": float(np.mean([g.N for g in graphs])),
                       "deg_mean": float(np.mean([s["deg_mean"] for s in stats])),
                       "deg_max": int(max(s["deg_max"] for s in stats)),
                       "cos_mean": float(np.mean([s["cos_mean"] for s in stats]))}
    print(report["graph"])
    out = Path(base.results_dir) / f"calibration_{base.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
