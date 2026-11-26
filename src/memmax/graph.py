"""Symmetrized kNN memory graph and edge-probability schemes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Graph:
    N: int
    S: np.ndarray        # (N, N) float32 cosine similarity
    indptr: np.ndarray   # (N+1,) int64, CSR row pointers by source
    indices: np.ndarray  # (E,) int32, edge targets (CSR order)
    src: np.ndarray      # (E,) int32, edge sources (CSR order)
    cos: np.ndarray      # (E,) float32, cosine of each edge
    kocc: np.ndarray | None = None  # (N,) k-occurrence: how many kNN lists contain v (hubness)

    @property
    def E(self) -> int:
        return int(self.indices.size)

    def specificity(self, k: int) -> np.ndarray:
        """(N,) in (0, 1]: k / k-occurrence, capped at 1. Hubs (generic memories that
        appear in many neighbour lists) get small values."""
        return np.minimum(1.0, k / np.maximum(self.kocc, 1)).astype(np.float64)


def from_adjacency(A: np.ndarray, S: np.ndarray, kocc: np.ndarray | None = None) -> Graph:
    """Build a Graph from a boolean adjacency matrix (directed edges i->j where A[i, j])."""
    N = A.shape[0]
    src, dst = np.nonzero(A)  # row-major => already sorted by source
    indptr = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=N), out=indptr[1:])
    return Graph(N=N, S=S, indptr=indptr, indices=dst.astype(np.int32),
                 src=src.astype(np.int32), cos=S[src, dst].astype(np.float32), kocc=kocc)


def build_knn_graph(E: np.ndarray, k: int, mode: str = "union") -> Graph:
    """kNN graph. mode="union": edge if either memory is in the other's top k (hubs can
    collect many edges). mode="mutual": edge only if each is in the other's top k
    (degree <= k; the standard hubness fix)."""
    S = (E @ E.T).astype(np.float32)
    N = S.shape[0]
    k = min(k, N - 1)
    M = S.copy()
    np.fill_diagonal(M, -np.inf)
    nbr = np.argpartition(-M, k - 1, axis=1)[:, :k]
    A = np.zeros((N, N), dtype=bool)
    A[np.repeat(np.arange(N), k), nbr.ravel()] = True
    kocc = A.sum(axis=0).astype(np.int32)
    if mode == "union":
        A |= A.T
    elif mode == "mutual":
        A &= A.T
    else:
        raise ValueError(f"unknown knn mode {mode!r}")
    return from_adjacency(A, S, kocc)


def edge_probs(g: Graph, scheme: str, param: float | None = None) -> np.ndarray:
    """Activation probability for each edge, aligned with g.indices."""
    if scheme == "lambda_cos":
        p = param * np.clip(g.cos, 0.0, None)
    elif scheme == "raw_cos":
        p = g.cos
    elif scheme == "uniform":
        p = np.full(g.E, param, dtype=np.float32)
    elif scheme == "wc":  # weighted cascade: 1 / indegree of the target
        indeg = np.bincount(g.indices, minlength=g.N)
        p = 1.0 / indeg[g.indices]
    else:
        raise ValueError(f"unknown edge scheme {scheme!r}")
    return np.clip(p, 0.0, 1.0).astype(np.float32)


def dense_probs(g: Graph, p: np.ndarray, self_loops: bool = True) -> np.ndarray:
    """(N, N) float64 matrix P[s, v] = p_sv; diagonal 1 means a seed covers itself."""
    P = np.zeros((g.N, g.N), dtype=np.float64)
    P[g.src, g.indices] = p
    if self_loops:
        np.fill_diagonal(P, 1.0)
    return P


def graph_stats(g: Graph, p: np.ndarray) -> dict:
    deg = np.diff(g.indptr)
    return {
        "N": g.N, "E": g.E,
        "deg_mean": float(deg.mean()), "deg_max": int(deg.max()),
        "isolated": int((deg == 0).sum()),
        "cos_mean": float(g.cos.mean()), "p_mean": float(p.mean()),
        "branching": float((np.bincount(g.src, weights=p, minlength=g.N)).mean()),
    }
