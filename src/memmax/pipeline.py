"""End-to-end run: data -> embeddings -> graph -> reachability -> selection -> metrics."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data.locomo import CATEGORY_NAMES, Conversation, load_locomo
from .diffusion import calibrate, reach_cached
from .embed import embed
from .graph import Graph, build_knn_graph, dense_probs, edge_probs, graph_stats
from .metrics import selection_metrics
from .selection import HybridOracle, OneHopOracle, celf, im_oracle, mmr, ppr_scores, rank_by_score
from .weights import candidate_pools, query_weights

log = logging.getLogger(__name__)


@dataclass
class Prepared:
    convs: list[Conversation]
    E: list[np.ndarray]      # memory embeddings per conversation
    Qe: list[np.ndarray]     # question embeddings per conversation
    graphs: list[Graph]


def prepare(cfg: Config) -> Prepared:
    convs = load_locomo(cfg.data_path, cfg.include_date, cfg.include_caption)
    E, Qe, graphs = [], [], []
    for c in convs:
        e = embed(c.texts, cfg.embed_model, cfg.cache_dir, batch_size=cfg.embed_batch_size)
        q = embed([x["question"] for x in c.questions], cfg.embed_model, cfg.cache_dir,
                  prefix=cfg.query_prefix, batch_size=cfg.embed_batch_size)
        E.append(e)
        Qe.append(q)
        graphs.append(build_knn_graph(e, cfg.k_nn, cfg.knn_mode))
    return Prepared(convs, E, Qe, graphs)


def resolve_edge_param(cfg: Config, graphs: list[Graph]) -> tuple[float | None, dict]:
    """Return the edge parameter, calibrating it if cfg.edge_param == 'auto'."""
    if cfg.edge_scheme in ("raw_cos", "wc"):
        return None, {}
    if cfg.edge_param != "auto":
        return float(cfg.edge_param), {}
    hi = 1.0 / max(float(g.cos.max()) for g in graphs) if cfg.edge_scheme == "lambda_cos" else 1.0
    param, achieved = calibrate(graphs, lambda g, x: edge_probs(g, cfg.edge_scheme, x),
                                cfg.target_spread, cfg.R_calib, cfg.seed, hi, cfg.max_depth)
    log.info("calibrated %s param=%.5f (spread %.2f, target %.1f)",
             cfg.edge_scheme, param, achieved, cfg.target_spread)
    return param, {"calibrated_param": param, "calibrated_spread": achieved}


def run(cfg: Config, prep: Prepared | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    prep = prep or prepare(cfg)
    param, meta = resolve_edge_param(cfg, prep.graphs)
    meta.update({"edge_param": param, "conversations": []})
    rows, sel_rows = [], []

    for ci, (conv, E, Qe, g) in enumerate(zip(prep.convs, prep.E, prep.Qe, prep.graphs)):
        p = edge_probs(g, cfg.edge_scheme, param)
        W = query_weights(Qe, E, cfg.gamma, cfg.normalize, cfg.weight_threshold,
                          g.specificity(cfg.k_nn) if cfg.specificity else None)
        Craw = Qe @ E.T if "mmr" in cfg.methods else None  # MMR uses raw cosines, as is standard
        pools = candidate_pools(W, cfg.pool_size)
        costs = conv.n_words.astype(np.float64)
        budget = cfg.token_budget
        k_sel = cfg.k_max if budget is None else conv.N
        cmeta = {"conv_id": conv.conv_id, **graph_stats(g, p)}

        reach = None
        if "im" in cfg.methods or "hybrid" in cfg.methods:
            t0 = time.perf_counter()
            reach = reach_cached(
                cfg.cache_dir,
                {"conv": conv.conv_id, "model": cfg.embed_model, "date": cfg.include_date,
                 "cap": cfg.include_caption, "knn": cfg.k_nn, "knn_mode": cfg.knn_mode,
                 "scheme": cfg.edge_scheme,
                 "param": param, "R": cfg.R, "seed": cfg.seed, "depth": cfg.max_depth},
                indptr=g.indptr, indices=g.indices, p=p, R=cfg.R, seed=[cfg.seed, ci],
                max_depth=cfg.max_depth, max_csr_entries=cfg.max_csr_entries)
            cmeta.update(reach_seconds=time.perf_counter() - t0, reach_kind=reach.kind,
                         reach_mean_spread=reach.mean_spread)
        P = dense_probs(g, p) if "onehop" in cfg.methods else None
        PPR = None
        if "ppr" in cfg.methods:
            t0 = time.perf_counter()
            PPR = ppr_scores(g.N, g.src, g.indices, p, W, cfg.ppr_alpha, cfg.ppr_tol, cfg.ppr_max_iter)
            ppr_batch_s = (time.perf_counter() - t0) / max(len(conv.questions), 1)
        meta["conversations"].append(cmeta)

        for qi, q in enumerate(conv.questions):
            w, cands = W[qi], pools[qi]
            for m in cfg.methods:
                t0 = time.perf_counter()
                if m == "topk":
                    sel = rank_by_score(w, cands, k_sel, None, costs, budget)
                elif m == "ppr":
                    sel = rank_by_score(PPR[qi], cands, k_sel, w, costs, budget)
                elif m == "onehop":
                    sel, _ = celf(OneHopOracle(P, w), cands, k_sel, w, costs, budget)
                elif m == "im":
                    sel, _ = celf(im_oracle(reach, w), cands, k_sel, w, costs, budget)
                elif m == "hybrid":
                    o = HybridOracle(im_oracle(reach, w), w, cands, cfg.hybrid_alpha)
                    sel, _ = celf(o, cands, k_sel, w, costs, budget)
                elif m == "mmr":
                    if budget is not None:
                        raise NotImplementedError("mmr with token_budget")
                    sel = mmr(Craw[qi], g.S, cands, k_sel, cfg.mmr_lambda)
                else:
                    raise ValueError(f"unknown method {m!r}")
                dt = time.perf_counter() - t0 + (ppr_batch_s if m == "ppr" else 0.0)
                sel_rows.append({"q_id": q["q_id"], "method": m, "selected": json.dumps(sel)})
                prefixes = cfg.ks if budget is None else [len(sel)]
                for k in prefixes:
                    rows.append({
                        "conv_id": conv.conv_id, "q_id": q["q_id"], "category": q["category"],
                        "category_name": CATEGORY_NAMES[q["category"]], "n_evidence": len(q["evidence"]),
                        "method": m, "k": k, "latency_s": dt,
                        **selection_metrics(sel[:k], q["evidence"], g.S, conv.session, conv.n_words),
                    })
        log.info("conv %s done (%d questions)", conv.conv_id, len(conv.questions))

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
