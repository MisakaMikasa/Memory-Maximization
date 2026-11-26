"""Time each component on the largest LoCoMo conversation."""
import time

import numpy as np

from memmax.config import Config
from memmax.diffusion import compute_reach
from memmax.graph import dense_probs, edge_probs
from memmax.pipeline import prepare, resolve_edge_param
from memmax.selection import OneHopOracle, celf, im_oracle, naive_greedy, ppr_scores
from memmax.weights import candidate_pools, query_weights


def timeit(fn, n=1):
    t0 = time.perf_counter()
    for _ in range(n):
        out = fn()
    return out, (time.perf_counter() - t0) / n


def main():
    cfg = Config.load("configs/primary.yaml")
    prep = prepare(cfg)
    param, _ = resolve_edge_param(cfg, prep.graphs)
    i = int(np.argmax([g.N for g in prep.graphs]))
    g, E, Qe = prep.graphs[i], prep.E[i], prep.Qe[i]
    p = edge_probs(g, cfg.edge_scheme, param)
    print(f"conv {prep.convs[i].conv_id}: N={g.N} E={g.E} Q={len(Qe)} lambda={param:.4f}")

    compute_reach(g.indptr, g.indices, p, 10, 0)  # warm up numba
    reach, t = timeit(lambda: compute_reach(g.indptr, g.indices, p, cfg.R, 0))
    print(f"reach (R={cfg.R}):  {t:.2f}s  nnz={reach.indices.size:,}  spread={reach.mean_spread:.2f}")

    W, t = timeit(lambda: query_weights(Qe, E, cfg.gamma), 10)
    print(f"weights all queries: {t*1e3:.2f}ms")
    pools = candidate_pools(W, cfg.pool_size)
    _, t = timeit(lambda: ppr_scores(g.N, g.src, g.indices, p, W), 3)
    print(f"ppr all queries: {t*1e3:.1f}ms ({t/len(Qe)*1e3:.3f}ms/query)")
    P = dense_probs(g, p)

    for name, mk in [("onehop", lambda w: OneHopOracle(P, w)), ("im", lambda w: im_oracle(reach, w))]:
        ts = [timeit(lambda: celf(mk(W[q]), pools[q], cfg.k_max, W[q]))[1] for q in range(len(Qe))]
        tn = [timeit(lambda: naive_greedy(mk(W[q]), pools[q], cfg.k_max, W[q]))[1] for q in range(20)]
        print(f"{name:6s} CELF {np.mean(ts)*1e3:.2f}ms/query   naive greedy {np.mean(tn)*1e3:.2f}ms/query")


if __name__ == "__main__":
    main()
