"""Time each component on the largest store of a dataset.

    python scripts/bench.py --config configs/multihop_rag.yaml
"""
import argparse
import time

import numpy as np

from memmax.config import Config
from memmax.diffusion import compute_reach
from memmax.graph import edge_probs
from memmax.pipeline import prepare, resolve_edge_param
from memmax.selection import OneHopOracle, celf, im_oracle, naive_greedy, ppr_scores
from memmax.weights import candidate_pools, query_weights


def timeit(fn, n=1):
    t0 = time.perf_counter()
    for _ in range(n):
        out = fn()
    return out, (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/primary.yaml")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    prep = prepare(cfg)
    param, _ = resolve_edge_param(cfg, prep)
    i = int(np.argmax([s.N for s in prep.stores]))
    g, E, Qe = prep.graph(i, cfg), prep.E[i], prep.Qe[i]
    p = edge_probs(g, cfg.edge_scheme, param)
    nq = min(len(Qe), 200)
    print(f"store {prep.stores[i].store_id}: N={g.N} E={g.E} Q={len(Qe)} param={param}")

    compute_reach(g.indptr, g.indices, p, 10, 0)  # warm up numba
    reach, t = timeit(lambda: compute_reach(g.indptr, g.indices, p, cfg.R, 0, max_csr_entries=cfg.max_csr_entries))
    print(f"reach (R={cfg.R}):  {t:.2f}s  kind={reach.kind}  spread={reach.mean_spread:.2f}")

    W, t = timeit(lambda: query_weights(Qe, E, cfg.gamma), 3)
    print(f"weights all queries: {t*1e3:.2f}ms")
    pools = candidate_pools(W, cfg.pool_size)
    _, t = timeit(lambda: ppr_scores(g.N, g.src, g.indices, p, W[:nq]))
    print(f"ppr: {t/nq*1e3:.3f}ms/query (batched)")

    for name, mk in [("onehop", lambda w: OneHopOracle(g.indptr, g.indices, p, w)),
                     ("im", lambda w: im_oracle(reach, w))]:
        ts = [timeit(lambda: celf(mk(W[q]), pools[q], cfg.k_max, W[q]))[1] for q in range(nq)]
        tn = [timeit(lambda: naive_greedy(mk(W[q]), pools[q], cfg.k_max, W[q]))[1] for q in range(min(nq, 20))]
        print(f"{name:6s} CELF {np.mean(ts)*1e3:.2f}ms/query   naive greedy {np.mean(tn)*1e3:.2f}ms/query")


if __name__ == "__main__":
    main()
