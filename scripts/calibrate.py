"""Stage 2: calibrate edge parameters and report single-seed spread for every scheme."""
import json
import logging
from pathlib import Path

import numpy as np

from memmax.config import Config
from memmax.diffusion import mean_spread, sample_uniforms
from memmax.graph import edge_probs, graph_stats
from memmax.pipeline import prepare, resolve_edge_param


def main():
    logging.basicConfig(level=logging.INFO)
    base = Config.load("configs/primary.yaml")
    prep = prepare(base)
    report = {}
    for scheme in ["lambda_cos", "uniform", "wc", "raw_cos"]:
        cfg = Config.load("configs/primary.yaml", edge_scheme=scheme)
        param, _ = resolve_edge_param(cfg, prep.graphs)
        spreads, branching = [], []
        for i, g in enumerate(prep.graphs):
            p = edge_probs(g, scheme, param)
            s, n = mean_spread(g.indptr, g.indices, p, sample_uniforms(g.E, cfg.R_calib, [cfg.seed, i]))
            spreads.append(s / n)
            branching.append(graph_stats(g, p)["branching"])
        report[scheme] = {"param": param, "mean_spread": float(np.mean(spreads)),
                          "spread_per_conv": [round(x, 2) for x in spreads],
                          "mean_branching": float(np.mean(branching))}
        print(f"{scheme:11s} param={param}  spread={np.mean(spreads):7.2f}  "
              f"branching={np.mean(branching):.3f}")
    deg = [graph_stats(g, np.zeros(g.E))["deg_mean"] for g in prep.graphs]
    report["graph"] = {"N": [g.N for g in prep.graphs], "deg_mean": float(np.mean(deg)),
                       "cos_mean": float(np.mean([g.cos.mean() for g in prep.graphs]))}
    out = Path(base.results_dir) / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
