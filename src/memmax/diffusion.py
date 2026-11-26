"""Independent Cascade via live-edge sampling.

Each edge's coin is flipped once per sample (live = U < p). The nodes a seed set
activates in sample r are exactly the nodes reachable from it over live edges.
Reachability is query-independent, so it is computed once per (graph, scheme) for
every node and reused by every query.

Two storage layouts for "which nodes c reaches in which samples":
  csr  : indptr (N+1,) and indices into a flat (R*N) space, position = r*N + v.
         Small when cascades are small (calibrated schemes).
  bits : (N, R, ceil(N/64)) uint64 bitsets. Fixed size; used when cascades are large.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- sampling

def sample_uniforms(n_edges: int, R: int, seed) -> np.ndarray:
    """(R, E) float32 uniforms. Edge e is live in sample r iff U[r, e] < p[e].

    Keeping U (rather than the boolean mask) means every edge scheme / parameter value
    reuses the same coin flips (common random numbers), so spread is monotone in lambda.
    """
    return np.random.default_rng(seed).random((R, n_edges), dtype=np.float32)


# ----------------------------------------------------------------------------- BFS kernels

@njit(cache=True)
def _bfs(c, indptr, indices, lv, max_depth, visited, queue, depth):
    """BFS from c over live edges; fills queue[:n] with reached nodes, returns n."""
    head = 0
    tail = 1
    queue[0] = c
    depth[0] = 0
    visited[c] = c
    while head < tail:
        u = queue[head]
        du = depth[head]
        head += 1
        if max_depth >= 0 and du >= max_depth:
            continue
        for e in range(indptr[u], indptr[u + 1]):
            if lv[e]:
                v = indices[e]
                if visited[v] != c:
                    visited[v] = c
                    queue[tail] = v
                    depth[tail] = du + 1
                    tail += 1
    return tail


@njit(parallel=True, cache=True)
def _reach_counts(indptr, indices, live, max_depth):
    R = live.shape[0]
    N = indptr.size - 1
    counts = np.zeros((N, R), np.int32)
    for r in prange(R):
        visited = np.full(N, -1, np.int32)
        queue = np.empty(N, np.int32)
        depth = np.empty(N, np.int32)
        lv = live[r]
        for c in range(N):
            counts[c, r] = _bfs(c, indptr, indices, lv, max_depth, visited, queue, depth)
    return counts


@njit(parallel=True, cache=True)
def _reach_fill(indptr, indices, live, max_depth, offsets, out):
    R = live.shape[0]
    N = indptr.size - 1
    for r in prange(R):
        visited = np.full(N, -1, np.int32)
        queue = np.empty(N, np.int32)
        depth = np.empty(N, np.int32)
        lv = live[r]
        base = r * N
        for c in range(N):
            n = _bfs(c, indptr, indices, lv, max_depth, visited, queue, depth)
            o = offsets[c, r]
            for t in range(n):
                out[o + t] = base + queue[t]


@njit(parallel=True, cache=True)
def _reach_bits(indptr, indices, live, max_depth, n_words):
    R = live.shape[0]
    N = indptr.size - 1
    bits = np.zeros((N, R, n_words), np.uint64)
    one = np.uint64(1)
    for r in prange(R):
        visited = np.full(N, -1, np.int32)
        queue = np.empty(N, np.int32)
        depth = np.empty(N, np.int32)
        lv = live[r]
        for c in range(N):
            n = _bfs(c, indptr, indices, lv, max_depth, visited, queue, depth)
            for t in range(n):
                v = queue[t]
                bits[c, r, v >> 6] |= one << np.uint64(v & 63)
    return bits


# ----------------------------------------------------------------------------- Reach

@dataclass
class Reach:
    N: int
    R: int
    kind: str                         # "csr" | "bits"
    mean_spread: float                # mean nodes reached by one seed in one sample
    indptr: np.ndarray | None = None  # csr: (N+1,) int64
    indices: np.ndarray | None = None # csr: (nnz,) int32, values r*N + v
    bits: np.ndarray | None = None    # bits: (N, R, W) uint64

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in (("indptr", self.indptr), ("indices", self.indices),
                                    ("bits", self.bits)) if v is not None}
        np.savez(path, N=self.N, R=self.R, kind=self.kind, mean_spread=self.mean_spread, **arrays)

    @classmethod
    def load(cls, path: Path) -> "Reach":
        z = np.load(path)
        return cls(N=int(z["N"]), R=int(z["R"]), kind=str(z["kind"]),
                   mean_spread=float(z["mean_spread"]),
                   indptr=z["indptr"] if "indptr" in z else None,
                   indices=z["indices"] if "indices" in z else None,
                   bits=z["bits"] if "bits" in z else None)


def compute_reach(indptr, indices, p, R, seed, max_depth=-1,
                  max_csr_entries=50_000_000, force_kind: str | None = None) -> Reach:
    N = indptr.size - 1
    live = sample_uniforms(indices.size, R, seed) < p[None, :]
    counts = _reach_counts(indptr, indices, live, max_depth)
    total = int(counts.sum(dtype=np.int64))
    mean_spread = total / (N * R)
    kind = force_kind or ("csr" if total <= max_csr_entries else "bits")
    if kind == "bits":
        n_bytes = N * R * ((N + 63) // 64) * 8
        if n_bytes > 4e9:
            raise MemoryError(f"bitset reachability needs {n_bytes / 1e9:.1f} GB; lower R")
        log.info("reach: %d entries > %d, using bitsets", total, max_csr_entries)
        bits = _reach_bits(indptr, indices, live, max_depth, (N + 63) // 64)
        return Reach(N=N, R=R, kind="bits", mean_spread=mean_spread, bits=bits)
    flat = counts.ravel().astype(np.int64)           # node-major: (c, r)
    offsets = np.zeros(flat.size, dtype=np.int64)
    np.cumsum(flat[:-1], out=offsets[1:])
    offsets = offsets.reshape(N, R)
    out = np.empty(total, dtype=np.int32)
    _reach_fill(indptr, indices, live, max_depth, offsets, out)
    r_indptr = np.append(offsets[:, 0], total).astype(np.int64)
    return Reach(N=N, R=R, kind="csr", mean_spread=mean_spread, indptr=r_indptr, indices=out)


def reach_cached(cache_dir, key_parts: dict, **kwargs) -> Reach:
    key = hashlib.sha1(repr(sorted(key_parts.items())).encode()).hexdigest()[:16]
    path = Path(cache_dir) / "reach" / f"{key}.npz"
    if path.exists():
        return Reach.load(path)
    reach = compute_reach(**kwargs)
    reach.save(path)
    return reach


def reach_reference(indptr, indices, live, max_depth=-1) -> list[list[set]]:
    """Slow pure-Python reachability, for tests: out[c][r] = set of reached nodes."""
    N = indptr.size - 1
    out = [[None] * live.shape[0] for _ in range(N)]
    for r in range(live.shape[0]):
        for c in range(N):
            seen, frontier, d = {c}, [c], 0
            while frontier and (max_depth < 0 or d < max_depth):
                nxt = []
                for u in frontier:
                    for e in range(indptr[u], indptr[u + 1]):
                        if live[r, e] and indices[e] not in seen:
                            seen.add(int(indices[e]))
                            nxt.append(int(indices[e]))
                frontier, d = nxt, d + 1
            out[c][r] = seen
    return out


# ----------------------------------------------------------------------------- calibration

def mean_spread(indptr, indices, p, U, max_depth=-1) -> tuple[float, int]:
    """(sum of reach sizes over all seeds and samples, N*R) for one graph."""
    counts = _reach_counts(indptr, indices, U < p[None, :], max_depth)
    return float(counts.sum(dtype=np.int64)), counts.size


def calibrate(graphs, prob_fn, target: float, R: int, seed: int, hi: float,
              max_depth: int = -1, iters: int = 30) -> tuple[float, float]:
    """Bisection for the parameter whose pooled mean single-seed spread equals `target`.

    prob_fn(graph, param) -> edge probabilities. With fixed coin flips, spread is
    monotone in the parameter, so bisection is exact up to `iters` halvings.
    Returns (param, achieved spread).
    """
    Us = [sample_uniforms(g.E, R, [seed, 10_000 + i]) for i, g in enumerate(graphs)]

    def spread(param):
        tot = n = 0
        for g, U in zip(graphs, Us):
            s, m = mean_spread(g.indptr, g.indices, prob_fn(g, param), U, max_depth)
            tot += s
            n += m
        return tot / n

    s_hi = spread(hi)
    if s_hi < target:
        log.warning("calibration: max spread %.2f < target %.2f; using param=%g", s_hi, target, hi)
        return hi, s_hi
    lo = 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if spread(mid) < target:
            lo = mid
        else:
            hi = mid
    param = 0.5 * (lo + hi)
    return param, spread(param)
