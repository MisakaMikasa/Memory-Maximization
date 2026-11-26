"""Conversation-level bootstrap CIs and paired permutation tests (vectorized)."""
from __future__ import annotations

import numpy as np


def cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = 10_000,
                         alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and (1-alpha) CI, resampling whole clusters (conversations) with replacement."""
    values = np.asarray(values, dtype=np.float64)
    labels, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=labels.size)
    counts = np.bincount(inv, minlength=labels.size).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, labels.size, size=(n_boot, labels.size))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)


def paired_permutation_p(diffs: np.ndarray, n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided sign-flip test on paired per-question differences."""
    diffs = np.asarray(diffs, dtype=np.float64)
    obs = abs(diffs.mean())
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, diffs.size))
    null = np.abs((signs * diffs).mean(axis=1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))
