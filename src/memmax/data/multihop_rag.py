"""MultiHop-RAG loader: one shared store of article chunks; 2-4 evidence facts per query.

Articles are split into sentence-aligned chunks of at most `chunk_words` words. Each
evidence fact appears verbatim in its article (verified: 6084/6084), so a chunk is gold
for that fact if it overlaps the fact's character span. Null queries (no evidence) are
dropped.
"""
from __future__ import annotations

import json
import logging
import re

import numpy as np

from .base import MemoryStore, word_counts

log = logging.getLogger(__name__)

_SENT_END = re.compile(r"(?<=[.!?])\s+")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def chunk_article(body: str, chunk_words: int) -> list[tuple[int, int]]:
    """Sentence-aligned (start, end) char spans of the normalized body."""
    spans, starts = [], [0] + [m.end() for m in _SENT_END.finditer(body)]
    ends = [m.start() for m in _SENT_END.finditer(body)] + [len(body)]
    cur_start, cur_words, prev_end = None, 0, 0
    for s, e in zip(starts, ends):
        n = len(body[s:e].split())
        if cur_start is not None and cur_words + n > chunk_words:
            spans.append((cur_start, prev_end))
            cur_start, cur_words = None, 0
        if cur_start is None:
            cur_start = s
        cur_words += n
        prev_end = e
    if cur_start is not None:
        spans.append((cur_start, prev_end))
    return spans


def load_multihop_rag(corpus_path: str, queries_path: str, chunk_words: int = 150,
                      include_meta: bool = True) -> list[MemoryStore]:
    with open(corpus_path, encoding="utf-8") as f:
        corpus = json.load(f)
    with open(queries_path, encoding="utf-8") as f:
        queries = json.load(f)

    unit_ids, group, texts, spans_of = [], [], [], {}
    for ai, art in enumerate(corpus):
        body = _norm(art["body"])
        header = f"[{art['source']}, {art['published_at'][:10]}] {art['title']}: " if include_meta else ""
        rows = []
        for ci, (s, e) in enumerate(chunk_article(body, chunk_words)):
            rows.append((len(texts), s, e))
            unit_ids.append(f"A{ai}:C{ci}")
            group.append(ai)
            texts.append(header + body[s:e])
        spans_of[art["url"]] = (body, rows)

    questions, n_missing = [], 0
    for qi, q in enumerate(queries):
        evidence = []
        for ev in q["evidence_list"]:
            body, rows = spans_of[ev["url"]]
            pos = body.find(_norm(ev["fact"]))
            if pos < 0:
                n_missing += 1
                continue
            end = pos + len(_norm(ev["fact"]))
            alts = [r for r, s, e in rows if s < end and e > pos]
            if alts:
                evidence.append(alts)
        if not evidence:
            continue
        questions.append({
            "q_id": f"mhr_q{qi}", "question": q["query"], "answer": str(q["answer"]),
            "category": q["question_type"].replace("_query", ""), "cluster": f"mhr_q{qi}",
            "evidence": evidence,
        })
    if n_missing:
        log.warning("%d evidence facts not found in their article", n_missing)
    return [MemoryStore(store_id="multihop_rag", unit_ids=unit_ids,
                        group=np.asarray(group, dtype=np.int32), texts=texts,
                        n_words=word_counts(texts), questions=questions)]
