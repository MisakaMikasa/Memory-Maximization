"""Retrieval metrics against gold evidence turns."""
from __future__ import annotations

import numpy as np


def selection_metrics(sel: list[int], gold: list[int], S: np.ndarray, session: np.ndarray,
                      n_words: np.ndarray) -> dict:
    sel_a = np.asarray(sel, dtype=np.int64)
    gold_a = np.asarray(gold, dtype=np.int64)
    hit = np.isin(gold_a, sel_a)
    # lenient: a selected turn in the same session within +-1 of a gold turn
    if sel_a.size:
        near = (np.abs(gold_a[:, None] - sel_a[None, :]) <= 1) & (session[gold_a][:, None] == session[sel_a][None, :])
        lenient = near.any(axis=1)
    else:
        lenient = np.zeros(gold_a.size, dtype=bool)
    if sel_a.size >= 2:
        sub = S[np.ix_(sel_a, sel_a)]
        iu = np.triu_indices(sel_a.size, 1)
        redundancy = float(sub[iu].mean())
    else:
        redundancy = np.nan
    return {
        "recall": float(hit.mean()),
        "full_hit": float(hit.all()),
        "recall_lenient": float(lenient.mean()),
        "redundancy": redundancy,
        "n_selected": int(sel_a.size),
        "n_words": int(n_words[sel_a].sum()) if sel_a.size else 0,
    }
