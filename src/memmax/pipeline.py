"""End-to-end run: data -> embeddings -> graph -> reachability -> selection -> metrics.

Works over a list of MemoryStores: LoCoMo (10 conversations), MultiHop-RAG (one shared
corpus), LongMemEval (one haystack per question).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import MemoryStore, load_dataset
from .diffusion import calibrate, compute_reach, reach_cached
from .embed import embed
from .graph import Graph, build_knn_graph, edge_probs, graph_stats
from .metrics import selection_metrics
from .selection import HybridOracle, OneHopOracle, celf, im_oracle, mmr, ppr_scores, rank_by_score
from .weights import candidate_pools, query_weights

log = logging.getLogger(__name__)


@dataclass
class Prepared:
    stores: list[MemoryStore]
    E: list[np.ndarray]      # memory embeddings per store
    Qe: list[np.ndarray]     # question embeddings per store

    def graph(self, i: int, cfg: Config) -> Graph:
        return build_knn_graph(self.E[i], cfg.k_nn, cfg.knn_mode)


def _split(X: np.ndarray, sizes: list[int]) -> list[np.ndarray]:
    return np.split(X, np.cumsum(sizes)[:-1])


def prepare(cfg: Config) -> Prepared:
    stores = load_dataset(cfg)
    kw = dict(model=cfg.embed_model, cache_dir=cfg.cache_dir, batch_size=cfg.embed_batch_size,
              max_seq_len=cfg.embed_max_seq_len)
    E = embed([t for s in stores for t in s.texts], **kw)
    Qe = embed([q["question"] for s in stores for q in s.questions], prefix=cfg.query_prefix, **kw)
    log.info("%s: %d stores, %d memories, %d questions", cfg.dataset, len(stores), len(E), len(Qe))
    return Prepared(stores, _split(E, [s.N for s in stores]), _split(Qe, [len(s.questions) for s in stores]))


def resolve_edge_param(cfg: Config, prep: Prepared) -> tuple[float | None, dict]:
    """Return the edge parameter, calibrating it if cfg.edge_param == 'auto'."""
    if cfg.edge_scheme in ("raw_cos", "wc"):
        return None, {}
    if cfg.edge_param != "auto":
        return float(cfg.edge_param), {}
    n = len(prep.stores)
    idx = np.unique(np.linspace(0, n - 1, min(n, cfg.calib_max_stores)).astype(int))
    graphs = [prep.graph(int(i), cfg) for i in idx]
    hi = 1.0 / max(float(g.cos.max()) for g in graphs) if cfg.edge_scheme == "lambda_cos" else 1.0
    param, achieved = calibrate(graphs, lambda g, x: edge_probs(g, cfg.edge_scheme, x),
                                cfg.target_spread, cfg.R_calib, cfg.seed, hi, cfg.max_depth)
    log.info("calibrated %s param=%.5f (spread %.2f, target %.1f, %d stores)",
             cfg.edge_scheme, param, achieved, cfg.target_spread, len(graphs))
    return param, {"calibrated_param": param, "calibrated_spread": achieved}


def run(cfg: Config, prep: Prepared | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    prep = prep or prepare(cfg)
    param, meta = resolve_edge_param(cfg, prep)
    meta.update({"edge_param": param, "stores": []})
    rows, sel_rows = [], []
    needs_reach = "im" in cfg.methods or "hybrid" in cfg.methods

    for si, (store, E, Qe) in enumerate(zip(prep.stores, prep.E, prep.Qe)):
        g = prep.graph(si, cfg)
        p = edge_probs(g, cfg.edge_scheme, param)
        W = query_weights(Qe, E, cfg.gamma, cfg.normalize, cfg.weight_threshold,
                          g.specificity(cfg.k_nn) if cfg.specificity else None)
        Craw = Qe @ E.T if "mmr" in cfg.methods else None  # MMR uses raw cosines, as is standard
        pools = candidate_pools(W, cfg.pool_size)
        if cfg.weight_top_m:
            keep = candidate_pools(W, cfg.weight_top_m)
            Wt = np.zeros_like(W)
            np.put_along_axis(Wt, keep, np.take_along_axis(W, keep, axis=1), axis=1)
            W = Wt
        costs = store.n_words.astype(np.float64)
        budget = cfg.token_budget
        k_sel = cfg.k_max if budget is None else store.N
        smeta = {"store_id": store.store_id, **graph_stats(g, p)}

        reach = None
        if needs_reach:
            t0 = time.perf_counter()
            kw = dict(indptr=g.indptr, indices=g.indices, p=p, R=cfg.R, seed=[cfg.seed, si],
                      max_depth=cfg.max_depth, max_csr_entries=cfg.max_csr_entries)
            if cfg.cache_reach:
                key = {"dataset": cfg.dataset, "store": store.store_id, "model": cfg.embed_model,
                       "date": cfg.include_date, "knn": cfg.k_nn, "knn_mode": cfg.knn_mode,
                       "scheme": cfg.edge_scheme, "param": param, "R": cfg.R, "seed": cfg.seed,
                       "depth": cfg.max_depth, "chunk": cfg.chunk_words}
                reach = reach_cached(cfg.cache_dir, key, **kw)
            else:
                reach = compute_reach(**kw)
            smeta.update(reach_seconds=time.perf_counter() - t0, reach_kind=reach.kind,
                         reach_mean_spread=reach.mean_spread)
        ppr_batch_s = 0.0
        PPR = None
        if "ppr" in cfg.methods:
            t0 = time.perf_counter()
            PPR = ppr_scores(g.N, g.src, g.indices, p, W, cfg.ppr_alpha, cfg.ppr_tol, cfg.ppr_max_iter)
            ppr_batch_s = (time.perf_counter() - t0) / max(len(store.questions), 1)
        meta["stores"].append(smeta)

        for qi, q in enumerate(store.questions):
            w, cands = W[qi], pools[qi]
            for m in cfg.methods:
                t0 = time.perf_counter()
                if m == "topk":
                    sel = rank_by_score(w, cands, k_sel, None, costs, budget)
                elif m == "ppr":
                    sel = rank_by_score(PPR[qi], cands, k_sel, w, costs, budget)
                elif m == "onehop":
                    sel, _ = celf(OneHopOracle(g.indptr, g.indices, p, w), cands, k_sel, w, costs, budget)
                elif m == "im":
                    sel, _ = celf(im_oracle(reach, w), cands, k_sel, w, costs, budget)
                elif m == "hybrid":
                    o = HybridOracle(im_oracle(reach, w), w, cands, cfg.hybrid_alpha)
                    sel, _ = celf(o, cands, k_sel, w, costs, budget)
                elif m == "hybrid_onehop":  # same alpha mix on one-hop coverage, for a fair comparison
                    o = HybridOracle(OneHopOracle(g.indptr, g.indices, p, w), w, cands, cfg.hybrid_alpha)
                    sel, _ = celf(o, cands, k_sel, w, costs, budget)
                elif m == "mmr":
                    if budget is not None:
                        raise NotImplementedError("mmr with token_budget")
                    sel = mmr(Craw[qi], g.S, cands, k_sel, cfg.mmr_lambda)
                else:
                    raise ValueError(f"unknown method {m!r}")
                dt = time.perf_counter() - t0 + (ppr_batch_s if m == "ppr" else 0.0)
                sel_rows.append({"q_id": q["q_id"], "method": m, "selected": json.dumps(sel)})
                for k in (cfg.ks if budget is None else [len(sel)]):
                    rows.append({
                        "store_id": store.store_id, "q_id": q["q_id"], "cluster": q["cluster"],
                        "category": q["category"], "n_evidence": len(q["evidence"]),
                        "method": m, "k": k, "latency_s": dt,
                        **selection_metrics(sel[:k], q["evidence"], g.S, store.group, store.n_words),
                    })
        if len(prep.stores) <= 20 or si % 50 == 0:
            log.info("store %d/%d %s done (%d questions)", si + 1, len(prep.stores),
                     store.store_id, len(store.questions))

    return pd.DataFrame(rows), pd.DataFrame(sel_rows), meta


def save(cfg: Config, results: pd.DataFrame, selections: pd.DataFrame, meta: dict) -> Path:
    out = Path(cfg.results_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    results.to_parquet(out / "results.parquet", index=False)
    selections.to_parquet(out / "selections.parquet", index=False)
    cfg.dump(out / "config.yaml")
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=float)
    return out
