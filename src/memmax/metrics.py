"""Retrieval metrics against gold evidence.

Evidence is a list of items; each item is a list of alternative rows and counts as
retrieved if any alternative is selected.
"""
from __future__ import annotations

import numpy as np


def selection_metrics(sel: list[int], evidence: list[list[int]], S: np.ndarray,
                      group: np.ndarray, n_words: np.ndarray) -> dict:
    sel_a = np.asarray(sel, dtype=np.int64)
    sel_set = set(sel)
    sel_groups = set(group[sel_a].tolist()) if sel_a.size else set()
    hit, lenient, group_hit = [], [], []
    for alts in evidence:
        alts_a = np.asarray(alts, dtype=np.int64)
        hit.append(any(a in sel_set for a in alts))
        # lenient: a selected unit within +-1 row of an alternative, in the same group
        if sel_a.size:
            near = (np.abs(alts_a[:, None] - sel_a[None, :]) <= 1) & (group[alts_a][:, None] == group[sel_a][None, :])
            lenient.append(bool(near.any()))
        else:
            lenient.append(False)
        # group: any selected unit from the same session / article
        group_hit.append(bool(set(group[alts_a].tolist()) & sel_groups))
    hit = np.asarray(hit)
    if sel_a.size >= 2:
        sub = S[np.ix_(sel_a, sel_a)]
        redundancy = float(sub[np.triu_indices(sel_a.size, 1)].mean())
    else:
        redundancy = np.nan
    return {
        "recall": float(hit.mean()),
        "full_hit": float(hit.all()),
        "recall_lenient": float(np.mean(lenient)),
        "recall_group": float(np.mean(group_hit)),
        "redundancy": redundancy,
        "n_selected": int(sel_a.size),
        "n_words": int(n_words[sel_a].sum()) if sel_a.size else 0,
    }
