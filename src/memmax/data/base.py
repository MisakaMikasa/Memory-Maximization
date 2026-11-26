"""Dataset-independent memory store: units (memories) plus the questions asked of them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MemoryStore:
    store_id: str
    unit_ids: list[str]        # row i -> dataset-specific id (dia_id, article:chunk, session:turn)
    group: np.ndarray          # row i -> session (LoCoMo, LongMemEval) or article (MultiHop-RAG)
    texts: list[str]           # formatted memory text (what gets embedded)
    n_words: np.ndarray        # row i -> whitespace word count
    questions: list[dict]
    # each question: q_id, question, answer, category (str), cluster (bootstrap unit),
    # evidence: list of evidence items; each item is a list of alternative rows, and the
    # item counts as retrieved if any alternative is selected.

    @property
    def N(self) -> int:
        return len(self.texts)


def word_counts(texts: list[str]) -> np.ndarray:
    return np.asarray([len(t.split()) for t in texts], dtype=np.int32)
