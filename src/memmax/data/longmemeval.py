"""LongMemEval loader: each question has its own store of chat turns (its haystack).

Memory unit = one turn, "[session date] User/Assistant: text". One evidence item per
answer session; its alternatives are that session's turns flagged `has_answer`.
Abstention questions (question_id ending in _abs) and questions with no flagged turn
are dropped.
"""
from __future__ import annotations

import ast
import json
import logging

import numpy as np

from .base import MemoryStore, word_counts

log = logging.getLogger(__name__)


def _as_list(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_longmemeval(path: str, include_date: bool = True, max_items: int | None = None) -> list[MemoryStore]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    stores, n_dropped = [], 0
    for inst in raw:
        qid = inst["question_id"]
        if qid.endswith("_abs"):
            continue
        sessions = inst["haystack_sessions"]
        dates = _as_list(inst["haystack_dates"])
        sids = _as_list(inst["haystack_session_ids"])
        answer_sids = set(_as_list(inst["answer_session_ids"]))
        unit_ids, group, texts, evidence = [], [], [], []
        for si, (sess, date, sid) in enumerate(zip(sessions, dates, sids)):
            flagged = []
            for ti, turn in enumerate(sess):
                text = f"{turn['role'].capitalize()}: {turn['content']}"
                if include_date:
                    text = f"[{date}] {text}"
                if sid in answer_sids and turn.get("has_answer"):
                    flagged.append(len(texts))
                unit_ids.append(f"{sid}:{ti}")
                group.append(si)
                texts.append(text)
            if flagged:
                evidence.append(flagged)
        if not evidence:
            n_dropped += 1
            continue
        stores.append(MemoryStore(
            store_id=qid, unit_ids=unit_ids, group=np.asarray(group, dtype=np.int32),
            texts=texts, n_words=word_counts(texts),
            questions=[{"q_id": qid, "question": inst["question"], "answer": str(inst["answer"]),
                        "category": inst["question_type"], "cluster": qid, "evidence": evidence}],
        ))
        if max_items and len(stores) >= max_items:
            break
    if n_dropped:
        log.warning("%d questions without has_answer turns were dropped", n_dropped)
    return stores
