"""Run one experiment config and print the summary.

    python scripts/run.py --config configs/primary.yaml
    python scripts/run.py --config configs/primary.yaml --set edge_scheme=wc name=edge_wc
"""
import argparse
import logging

import pandas as pd
import yaml

from memmax.config import Config
from memmax.pipeline import run, save
from memmax.report import paired_comparisons, summary_table


def parse_overrides(items):
    return {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in items or [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/primary.yaml")
    ap.add_argument("--set", nargs="*", help="key=value overrides")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = Config.load(args.config, **parse_overrides(args.set))
    results, selections, meta = run(cfg)
    out = save(cfg, results, selections, meta)

    pd.set_option("display.width", 160)
    print(f"\nedge param: {meta.get('edge_param')}  results -> {out}\n")
    print("Evidence recall@k by category:\n", summary_table(results, "recall"), "\n")
    print("Full-evidence hit rate@k:\n", summary_table(results, "full_hit"), "\n")
    print("Mean selection latency (ms):\n",
          (results.groupby("method").latency_s.mean() * 1e3).round(2), "\n")
    if "im" in cfg.methods:
        comp = paired_comparisons(results, cfg.primary_k, n_boot=cfg.n_boot, n_perm=cfg.n_perm)
        comp.to_csv(out / f"comparisons_k{cfg.primary_k}.csv", index=False)
        print(f"Paired comparisons at k={cfg.primary_k} (CI resamples clusters: conversation for LoCoMo, question otherwise):\n", comp)


if __name__ == "__main__":
    main()
