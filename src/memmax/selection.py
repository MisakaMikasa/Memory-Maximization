"""Seed-selection methods. All return a ranked list of up to k_max memory indices.

M1 topk   : highest query weight.
M2 ppr    : Personalized PageRank (restart = query weights), highest score.
M3 onehop : greedy exact one-hop coverage, sum_v w(v) * (1 - prod_{s in S} (1 - p_sv)), CELF.
M4 im     : greedy weighted Independent Cascade on precomputed live-edge reachability, CELF.

Greedy/CELF output is nested, so k_max selections give every smaller k as a prefix.
(Named selection.py because `select` and `selectors` are stdlib modules.)
"""
from __future__ import annotations

import heapq

import numpy as np
from numba import njit, prange
from scipy import sparse

from .diffusion import Reach


# ----------------------------------------------------------------------------- gain oracles
# An oracle answers: gains(cands) for many candidates at once (vectorized),
# gain(c) for one candidate, and commit(s) after s is selected.

@njit(cache=True)
def _csr_gain(ip, ix, uw, c):
    s = 0.0
    for j in range(ip[c], ip[c + 1]):
        s += uw[ix[j]]
    return s


@njit(parallel=True, cache=True)
def _csr_gains(ip, ix, uw, cands):
    out = np.empty(cands.size)
    for i in prange(cands.size):
        out[i] = _csr_gain(ip, ix, uw, cands[i])
    return out


@njit(cache=True)
def _csr_commit(ip, ix, uw, s):
    for j in range(ip[s], ip[s + 1]):
        uw[ix[j]] = 0.0


class IMCsrOracle:
    """Weighted IC spread on CSR reachability. State: uncovered weight per (sample, node).

    gain(c) = sum of uw over c's reached positions / R. Fused numba loops avoid the
    temporary index arrays a pure-NumPy gather/reduceat would allocate.
    """

    def __init__(self, reach: Reach, w: np.ndarray):
        self.ip, self.ix, self.R = reach.indptr, reach.indices, reach.R
        self.uw = np.tile(w.astype(np.float64), reach.R)  # position r*N + v

    def gains(self, cands: np.ndarray) -> np.ndarray:
        return _csr_gains(self.ip, self.ix, self.uw, np.ascontiguousarray(cands, dtype=np.int64)) / self.R

    def gain(self, c: int) -> float:
        return _csr_gain(self.ip, self.ix, self.uw, c) / self.R

    def commit(self, s: int) -> None:
        _csr_commit(self.ip, self.ix, self.uw, s)


@njit(cache=True)
def _bits_gain(bc, uncov, w):
    R, W = bc.shape
    one = np.uint64(1)
    s = 0.0
    for r in range(R):
        for j in range(W):
            x = bc[r, j] & uncov[r, j]
            if x != 0:
                base = j * 64
                for b in range(64):
                    if (x >> np.uint64(b)) & one:
                        s += w[base + b]
    return s


@njit(parallel=True, cache=True)
def _bits_gains(bits, cands, uncov, w):
    out = np.empty(cands.size)
    for i in prange(cands.size):
        out[i] = _bits_gain(bits[cands[i]], uncov, w)
    return out


class IMBitsOracle:
    """Weighted IC spread on bitset reachability (used for saturating edge schemes)."""

    def __init__(self, reach: Reach, w: np.ndarray):
        self.bits, self.R = reach.bits, reach.R
        n_words = reach.bits.shape[2]
        self.w = np.zeros(n_words * 64)
        self.w[:w.size] = w
        self.uncov = np.full((reach.R, n_words), np.iinfo(np.uint64).max, dtype=np.uint64)

    def gains(self, cands):
        return _bits_gains(self.bits, np.ascontiguousarray(cands, dtype=np.int64),
                           self.uncov, self.w) / self.R

    def gain(self, c):
        return _bits_gain(self.bits[c], self.uncov, self.w) / self.R

    def commit(self, s):
        np.bitwise_and(self.uncov, ~self.bits[s], out=self.uncov)


def im_oracle(reach: Reach, w: np.ndarray):
    return IMCsrOracle(reach, w) if reach.kind == "csr" else IMBitsOracle(reach, w)


class HybridOracle:
    """F(S) = alpha * sum_{s in S} w(s) / w_max  +  (1 - alpha) * spread(S) / spread_max.

    w_max is the largest candidate weight and spread_max the largest single-seed
    spread, so each term contributes at most ~1 per seed. Modular + submodular, so
    still submodular and CELF applies. alpha=1 -> top-k, alpha=0 -> the inner method.
    """

    def __init__(self, inner, w: np.ndarray, cands: np.ndarray, alpha: float):
        self.inner, self.alpha = inner, alpha
        self._g0 = inner.gains(np.asarray(cands, dtype=np.int64))
        self.rel = w / max(float(w[cands].max()), 1e-12)
        self.spread_max = max(float(self._g0.max()), 1e-12)
        self._cands = np.asarray(cands, dtype=np.int64)

    def _mix(self, rel, spread):
        return self.alpha * rel + (1.0 - self.alpha) * spread / self.spread_max

    def gains(self, cands):
        cands = np.asarray(cands, dtype=np.int64)
        if np.array_equal(cands, self._cands):  # reuse the gains computed in __init__
            return self._mix(self.rel[cands], self._g0)
        return self._mix(self.rel[cands], self.inner.gains(cands))

    def gain(self, c):
        return self._mix(self.rel[c], self.inner.gain(c))

    def commit(self, s):
        self.inner.commit(s)


def mmr(rel: np.ndarray, S: np.ndarray, cands: np.ndarray, k: int, lam: float) -> list[int]:
    """Maximal Marginal Relevance: greedily maximize lam * rel(v) - (1 - lam) * max_{s in S} sim(v, s)."""
    cands = np.asarray(cands, dtype=np.int64)
    r = rel[cands]
    Ssub = S[np.ix_(cands, cands)]
    maxsim = np.zeros(cands.size)
    alive = np.ones(cands.size, dtype=bool)
    out = []
    for step in range(min(k, cands.size)):
        score = lam * r - (1.0 - lam) * (maxsim if step else 0.0)
        score[~alive] = -np.inf
        i = int(np.argmax(score))
        out.append(int(cands[i]))
        alive[i] = False
        maxsim = Ssub[i] if step == 0 else np.maximum(maxsim, Ssub[i])
    return out


@njit(cache=True)
def _onehop_gain(ip, ix, p, wq, c):
    s = wq[c]                                  # a seed covers itself with probability 1
    for e in range(ip[c], ip[c + 1]):
        s += p[e] * wq[ix[e]]
    return s


@njit(parallel=True, cache=True)
def _onehop_gains(ip, ix, p, wq, cands):
    out = np.empty(cands.size)
    for i in prange(cands.size):
        out[i] = _onehop_gain(ip, ix, p, wq, cands[i])
    return out


@njit(cache=True)
def _onehop_commit(ip, ix, p, w, q, wq, s):
    q[s] = 0.0
    wq[s] = 0.0
    for e in range(ip[s], ip[s + 1]):
        v = ix[e]
        q[v] *= 1.0 - p[e]
        wq[v] = w[v] * q[v]


class OneHopOracle:
    """Exact one-hop coverage on the sparse graph: sum_v w(v) * (1 - prod_{s in S} (1 - p_sv)).

    q[v] = probability v is still uncovered; wq = w * q.
    """

    def __init__(self, indptr: np.ndarray, indices: np.ndarray, p: np.ndarray, w: np.ndarray):
        self.ip, self.ix, self.p = indptr, indices, p.astype(np.float64)
        self.w = w.astype(np.float64)
        self.q = np.ones(w.size)
        self.wq = self.w.copy()

    def gains(self, cands):
        return _onehop_gains(self.ip, self.ix, self.p, self.wq, np.ascontiguousarray(cands, dtype=np.int64))

    def gain(self, c):
        return _onehop_gain(self.ip, self.ix, self.p, self.wq, c)

    def commit(self, s):
        _onehop_commit(self.ip, self.ix, self.p, self.w, self.q, self.wq, s)


# ----------------------------------------------------------------------------- greedy drivers

def celf(oracle, cands: np.ndarray, k: int, tiebreak: np.ndarray | None = None,
         costs: np.ndarray | None = None, budget: float | None = None):
    """Lazy greedy (CELF). Returns (selected, marginal gains).

    Stale gains are upper bounds (submodularity), so a candidate whose gain was
    computed after the latest selection and is on top of the heap is the true argmax.
    Ties broken by higher `tiebreak`, then lower index. With `budget`, candidates whose
    cost exceeds the remaining budget are dropped.
    """
    cands = np.asarray(cands, dtype=np.int64)
    tb = tiebreak[cands] if tiebreak is not None else np.zeros(cands.size)
    g0 = oracle.gains(cands)
    heap = [(-float(g), -float(t), int(c), 0) for g, t, c in zip(g0, tb, cands)]
    heapq.heapify(heap)
    selected, gains = [], []
    remaining = budget if budget is not None else np.inf
    while heap and len(selected) < k:
        neg_g, neg_t, c, evaluated_at = heapq.heappop(heap)
        if costs is not None and costs[c] > remaining:
            continue
        if evaluated_at == len(selected):
            selected.append(c)
            gains.append(-neg_g)
            oracle.commit(c)
            if costs is not None:
                remaining -= costs[c]
        else:
            heapq.heappush(heap, (-oracle.gain(c), neg_t, c, len(selected)))
    return selected, gains


def naive_greedy(oracle, cands: np.ndarray, k: int, tiebreak: np.ndarray | None = None):
    """Non-lazy greedy; recomputes every gain each round. For tests only."""
    cands = np.asarray(cands, dtype=np.int64)
    tb = tiebreak[cands] if tiebreak is not None else np.zeros(cands.size)
    alive = np.ones(cands.size, dtype=bool)
    selected, gains = [], []
    for _ in range(min(k, cands.size)):
        g = np.array([oracle.gain(int(c)) for c in cands])
        order = np.lexsort((cands, -tb, -g))  # gain desc, tiebreak desc, index asc
        i = next(i for i in order if alive[i])
        alive[i] = False
        selected.append(int(cands[i]))
        gains.append(float(g[i]))
        oracle.commit(int(cands[i]))
    return selected, gains


# ----------------------------------------------------------------------------- ranked methods

def rank_by_score(scores: np.ndarray, cands: np.ndarray, k: int, tiebreak: np.ndarray | None = None,
                  costs: np.ndarray | None = None, budget: float | None = None) -> list[int]:
    tb = tiebreak[cands] if tiebreak is not None else np.zeros(cands.size)
    order = cands[np.lexsort((cands, -tb, -scores[cands]))]
    if budget is None:
        return [int(c) for c in order[:k]]
    out, remaining = [], budget
    for c in order:
        if len(out) >= k:
            break
        if costs[c] <= remaining:
            out.append(int(c))
            remaining -= costs[c]
    return out


def ppr_scores(N: int, src: np.ndarray, dst: np.ndarray, p: np.ndarray, W: np.ndarray,
               alpha: float = 0.85, tol: float = 1e-8, max_iter: int = 100) -> np.ndarray:
    """Personalized PageRank for all queries at once. Returns (Q, N), rows sum to 1.

    Transitions T[u, v] = p_uv / sum_v p_uv; restart distribution = query weights.
    Mass at nodes with no outgoing probability restarts.
    """
    rowsum = np.bincount(src, weights=p, minlength=N)
    ok = rowsum[src] > 0
    vals = np.where(ok, p / np.where(rowsum[src] > 0, rowsum[src], 1.0), 0.0)
    Tt = sparse.csr_matrix((vals, (dst, src)), shape=(N, N))   # Tt[v, u] = T[u, v]
    dangling = rowsum == 0
    restart = (W / W.sum(axis=1, keepdims=True)).T              # (N, Q)
    X = restart.copy()
    for _ in range(max_iter):
        Xn = alpha * (Tt @ X) + (1.0 - alpha) * restart
        if dangling.any():
            Xn += alpha * X[dangling].sum(axis=0, keepdims=True) * restart
        delta = np.abs(Xn - X).sum(axis=0).max()
        X = Xn
        if delta < tol:
            break
    return X.T
