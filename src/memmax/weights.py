"""Query weights w_q(v) and candidate pools."""
from __future__ import annotations

import numpy as np


def query_weights(Qe: np.ndarray, E: np.ndarray, gamma: float, normalize: str = "minmax",
                  threshold: float = 0.0, specificity: np.ndarray | None = None) -> np.ndarray:
    """(Q, N) float64 weights: max(0, cos_norm(q, v)) ** gamma, all queries at once.

    If given, `specificity` (N,) multiplies every query's weights. Weights below
    `threshold` are then set to 0, so only clearly relevant memories count.
    """
    C = (Qe @ E.T).astype(np.float64)
    if normalize == "minmax":
        lo = C.min(axis=1, keepdims=True)
        span = C.max(axis=1, keepdims=True) - lo
        C = (C - lo) / np.where(span > 0, span, 1.0)
    elif normalize != "none":
        raise ValueError(f"unknown normalize {normalize!r}")
    W = np.maximum(C, 0.0) ** gamma
    if specificity is not None:
        W = W * specificity[None, :]
    if threshold > 0:
        W[W < threshold] = 0.0
    return W


def candidate_pools(W: np.ndarray, M: int) -> np.ndarray:
    """(Q, M) int64 indices of each query's top-M memories, sorted by weight desc."""
    M = min(M, W.shape[1])
    top = np.argpartition(-W, M - 1, axis=1)[:, :M]
    order = np.argsort(-np.take_along_axis(W, top, axis=1), axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1)
