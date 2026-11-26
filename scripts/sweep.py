"""Run several variants of one config and print a compact comparison.

    python scripts/sweep.py --config configs/multihop_rag.yaml \
        --run "top100 weight_top_m=100" --run "thr05 weight_threshold=0.5"

For each run: recall@k per method, and paired tests (bootstrap over clusters) for the
graph-method comparisons at primary_k: im vs onehop and hybrid vs hybrid_onehop.
Appends to results/sweep_summary.csv.
"""
import argparse
import logging
import shlex
from pathlib import Path

import pandas as pd
import yaml

from memmax.config import Config
from memmax.pipeline import prepare, run, save
from memmax.report import paired_comparisons

METHODS = ["topk", "mmr", "ppr", "onehop", "im", "hybrid_onehop", "hybrid"]
PAIRS = [("im", "onehop"), ("im", "ppr"), ("hybrid", "hybrid_onehop"), ("hybrid", "mmr"), ("hybrid", "topk")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", action="append", required=True, help='"name key=val ..."')
    ap.add_argument("--set", nargs="*", default=[], help="key=val overrides applied to every run")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    pd.set_option("display.width", 200)

    common = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}
    base = Config.load(args.config, **{"methods": METHODS, **common})
    prep = prepare(base)
    summary = []
    for spec in args.run:
        name, *kv = shlex.split(spec)
        ov = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in kv)}
        cfg = Config.load(args.config, **{"methods": METHODS, **common, **ov, "name": f"{base.name}_{name}"})
        res, sel, meta = run(cfg, None if {"k_nn", "knn_mode", "chunk_words"} & set(ov) else prep)
        save(cfg, res, sel, meta)
        t = res.groupby(["method", "k"]).recall.mean().unstack("k").reindex(METHODS)
        print(f"\n=== {name}  {ov}  edge_param={meta.get('edge_param')}")
        print("recall@k:\n", t.round(3).to_string())
        k = cfg.primary_k
        tests = []
        for a, b in PAIRS:
            c = paired_comparisons(res, k, target=a, baselines=(b,), n_boot=2000, n_perm=2000)
            tests.append(c[c.category == "all"])
        tests = pd.concat(tests)
        print(f"paired tests at k={k} (all categories):\n", tests.drop(columns="category").to_string(index=False))
        t = t.reset_index()
        t.insert(0, "run", name)
        t.insert(0, "dataset", cfg.dataset)
        summary.append(t)
    out = Path(base.results_dir) / "sweep_summary.csv"
    pd.concat(summary).to_csv(out, mode="a", index=False, header=not out.exists())


if __name__ == "__main__":
    main()
