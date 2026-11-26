import itertools

import numpy as np
import pytest

from memmax.data.locomo import parse_evidence
from memmax.diffusion import compute_reach, reach_reference, sample_uniforms
from memmax.graph import build_knn_graph, edge_probs, from_adjacency
from memmax.selection import (HybridOracle, IMBitsOracle, IMCsrOracle, OneHopOracle, celf,
                              im_oracle, mmr, naive_greedy, ppr_scores)
from memmax.weights import candidate_pools, query_weights


def random_graph(N=60, k=5, seed=0, lam=0.3):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(N, 16)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    g = build_knn_graph(E, k)
    p = edge_probs(g, "lambda_cos", lam) if lam is not None else edge_probs(g, "raw_cos")
    w = rng.random(N)
    return g, p, w


def toy_graph():
    """6 nodes, 8 directed edges with hand-set probabilities."""
    N = 6
    edges = [(0, 1, .5), (1, 2, .5), (0, 3, .3), (3, 4, .6), (2, 4, .4), (4, 5, .7), (5, 0, .2), (1, 3, .5)]
    A = np.zeros((N, N), bool)
    for s, d, _ in edges:
        A[s, d] = True
    g = from_adjacency(A, np.eye(N, dtype=np.float32))
    pmap = {(s, d): pr for s, d, pr in edges}
    p = np.array([pmap[(int(s), int(d))] for s, d in zip(g.src, g.indices)], np.float32)
    return g, p


def exact_spread(g, p, S, w, max_depth=-1):
    """Enumerate all 2^E live-edge graphs."""
    total = 0.0
    for mask in itertools.product([0, 1], repeat=g.E):
        live = np.array(mask, bool)[None, :]
        prob = np.prod(np.where(live[0], p, 1 - p))
        sets = reach_reference(g.indptr, g.indices, live, max_depth)
        reached = set().union(*(sets[s][0] for s in S))
        total += prob * sum(w[v] for v in reached)
    return total


# 1. Monte Carlo IC matches exact enumeration
@pytest.mark.parametrize("S", [[0], [0, 4], [2, 5]])
def test_mc_matches_exact(S):
    g, p = toy_graph()
    w = np.array([1.0, 0.5, 0.8, 0.2, 0.9, 0.3])
    exact = exact_spread(g, p, S, w)
    reach = compute_reach(g.indptr, g.indices, p, 40_000, 1)
    o = IMCsrOracle(reach, w)
    est = 0.0
    for s in S:
        est += o.gain(s)
        o.commit(s)
    assert abs(est - exact) < 0.02, (est, exact)


# 3. depth-1 IC equals exact one-hop coverage
def test_depth1_matches_onehop():
    g, p, w = random_graph(N=40, lam=0.5)
    S = [3, 17, 25]
    reach = compute_reach(g.indptr, g.indices, p, 20_000, 2, max_depth=1)
    o_im, o_1h = IMCsrOracle(reach, w), OneHopOracle(g.indptr, g.indices, p, w)
    for s in S:
        assert abs(o_im.gain(s) - o_1h.gain(s)) < 0.05 * max(o_1h.gain(s), 1)
        o_im.commit(s)
        o_1h.commit(s)


# 7. numba reachability matches the pure-Python reference; csr and bits agree
@pytest.mark.parametrize("depth", [-1, 1, 2])
def test_reach_matches_reference(depth):
    g, p, _ = random_graph(N=30, lam=0.6)
    R = 7
    reach = compute_reach(g.indptr, g.indices, p, R, 3, max_depth=depth)
    live = sample_uniforms(g.E, R, 3) < p[None, :]
    ref = reach_reference(g.indptr, g.indices, live, depth)
    for c in range(g.N):
        pos = reach.indices[reach.indptr[c]:reach.indptr[c + 1]]
        for r in range(R):
            got = set((pos[pos // g.N == r] % g.N).tolist())
            assert got == ref[c][r]


def test_bits_matches_csr():
    g, p, w = random_graph(N=70, lam=None)  # raw cos: dense cascades
    rc = compute_reach(g.indptr, g.indices, p, 50, 4, force_kind="csr")
    rb = compute_reach(g.indptr, g.indices, p, 50, 4, force_kind="bits")
    cands = np.arange(g.N)
    a, b = IMCsrOracle(rc, w), IMBitsOracle(rb, w)
    np.testing.assert_allclose(a.gains(cands), b.gains(cands), rtol=1e-9)
    a.commit(5), b.commit(5)
    np.testing.assert_allclose(a.gains(cands), b.gains(cands), rtol=1e-9)
    assert celf(IMCsrOracle(rc, w), cands, 10, w)[0] == celf(IMBitsOracle(rb, w), cands, 10, w)[0]


# vectorized gains == per-candidate gains
def test_vectorized_gains():
    g, p, w = random_graph()
    reach = compute_reach(g.indptr, g.indices, p, 200, 5)
    o = IMCsrOracle(reach, w)
    o.commit(7)
    cands = np.array([0, 3, 7, 11, 59])
    np.testing.assert_allclose(o.gains(cands), [o.gain(c) for c in cands], rtol=1e-12)


# 2. CELF == naive greedy;  4. gains non-increasing;  5. prefix consistency
@pytest.mark.parametrize("kind", ["im", "onehop"])
def test_celf_equals_greedy(kind):
    for seed in range(3):
        g, p, w = random_graph(seed=seed)
        reach = compute_reach(g.indptr, g.indices, p, 300, seed)
        mk = (lambda: im_oracle(reach, w)) if kind == "im" else (lambda: OneHopOracle(g.indptr, g.indices, p, w))
        cands = np.arange(g.N)
        s_celf, g_celf = celf(mk(), cands, 15, w)
        s_naive, g_naive = naive_greedy(mk(), cands, 15, w)
        assert s_celf == s_naive
        np.testing.assert_allclose(g_celf, g_naive, rtol=1e-9)
        assert all(a >= b - 1e-12 for a, b in zip(g_celf, g_celf[1:]))
        assert celf(mk(), cands, 5, w)[0] == s_celf[:5]


def test_celf_budget():
    g, p, w = random_graph()
    reach = compute_reach(g.indptr, g.indices, p, 100, 0)
    costs = np.random.default_rng(0).integers(1, 20, g.N).astype(float)
    sel, _ = celf(im_oracle(reach, w), np.arange(g.N), g.N, w, costs, 50.0)
    assert costs[sel].sum() <= 50.0 and len(sel) > 0


# 6. PPR
def test_ppr():
    g, p, _ = random_graph()
    W = np.random.default_rng(1).random((4, g.N))
    X = ppr_scores(g.N, g.src, g.indices, p, W)
    np.testing.assert_allclose(X.sum(axis=1), 1.0, atol=1e-6)
    X0 = ppr_scores(g.N, g.src, g.indices, p, W, alpha=0.0)
    np.testing.assert_allclose(X0, W / W.sum(axis=1, keepdims=True), atol=1e-12)


def test_weights_and_pools():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(50, 8)); E /= np.linalg.norm(E, axis=1, keepdims=True)
    Q = rng.normal(size=(3, 8)); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    W = query_weights(Q, E, 2.0)
    assert W.min() == 0.0 and np.isclose(W.max(axis=1), 1.0).all()
    pools = candidate_pools(W, 10)
    for q in range(3):
        assert set(pools[q]) == set(np.argsort(-W[q])[:10])
        assert np.all(np.diff(W[q, pools[q]]) <= 0)


def test_knn_graph_symmetric():
    g, _, _ = random_graph()
    pairs = set(zip(g.src.tolist(), g.indices.tolist()))
    assert all((d, s) in pairs for s, d in pairs)
    assert np.diff(g.indptr).min() >= 5


def test_mutual_knn_and_specificity():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(80, 16)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    gu, gm = build_knn_graph(E, 5, "union"), build_knn_graph(E, 5, "mutual")
    assert np.diff(gm.indptr).max() <= 5
    assert set(zip(gm.src.tolist(), gm.indices.tolist())) <= set(zip(gu.src.tolist(), gu.indices.tolist()))
    assert gu.kocc.sum() == 80 * 5
    spec = gu.specificity(5)
    assert spec.max() <= 1 and np.allclose(spec[gu.kocc > 5], 5 / gu.kocc[gu.kocc > 5])


def test_hybrid_limits():
    g, p, w = random_graph()
    reach = compute_reach(g.indptr, g.indices, p, 200, 0)
    cands = np.arange(g.N)
    s1, _ = celf(HybridOracle(im_oracle(reach, w), w, cands, 1.0), cands, 10, w)
    assert s1 == list(np.argsort(-w)[:10])               # alpha=1 -> top-k
    s0, _ = celf(HybridOracle(im_oracle(reach, w), w, cands, 0.0), cands, 10, w)
    assert s0 == celf(im_oracle(reach, w), cands, 10, w)[0]  # alpha=0 -> IM
    sh, _ = celf(HybridOracle(im_oracle(reach, w), w, cands, 0.5), cands, 10, w)
    sn, _ = naive_greedy(HybridOracle(im_oracle(reach, w), w, cands, 0.5), cands, 10, w)
    assert sh == sn


def test_mmr():
    g, _, w = random_graph()
    cands = np.arange(g.N)
    assert mmr(w, g.S, cands, 10, 1.0) == list(np.argsort(-w)[:10])
    sel = mmr(w, g.S, cands, 10, 0.5)
    assert sel[0] == int(np.argmax(w)) and len(set(sel)) == 10


# 8. data
def test_parse_evidence():
    assert parse_evidence(["D8:6; D9:17"]) == ["D8:6", "D9:17"]
    assert parse_evidence(["D:11:26", "D30:05", "D"]) == ["D11:26", "D30:5"]
    assert parse_evidence(["D9:1 D4:4 D4:6"]) == ["D9:1", "D4:4", "D4:6"]


def test_chunk_article():
    from memmax.data.multihop_rag import chunk_article
    body = " ".join(f"Sentence number {i} has five words." for i in range(10))  # 6 words each
    spans = chunk_article(body, 13)
    assert all(len(body[s:e].split()) <= 13 for s, e in spans)
    assert " ".join(body[s:e] for s, e in spans) == body  # covers the body exactly, in order


def test_metrics_alternatives():
    from memmax.metrics import selection_metrics
    S = np.eye(10)
    group = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    nw = np.ones(10, dtype=int)
    ev = [[1, 2], [7]]                              # item 1 satisfied by row 1 or 2
    m = selection_metrics([2, 5], ev, S, group, nw)
    assert m["recall"] == 0.5 and m["full_hit"] == 0.0
    m = selection_metrics([0, 8], ev, S, group, nw)
    assert m["recall"] == 0.0 and m["recall_lenient"] == 1.0 and m["recall_group"] == 1.0
