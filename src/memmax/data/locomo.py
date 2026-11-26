"""LoCoMo loader: turns become memories, QA evidence IDs become row indices."""
from __future__ import annotations

import json
import logging
import re

import numpy as np

from .base import MemoryStore, word_counts

log = logging.getLogger(__name__)

# Verified against the data: category 2 questions are "When did ...", category 5
# carries `adversarial_answer`, category 1 needs evidence across turns.
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

_SESSION_RE = re.compile(r"session_(\d+)")
_EVID_RE = re.compile(r"D:?(\d+):0*(\d+)")


def parse_evidence(raw: list[str]) -> list[str]:
    """Normalize messy evidence strings ('D8:6; D9:17', 'D:11:26', 'D30:05') to 'D<s>:<t>'."""
    out = []
    for item in raw:
        for tok in re.split(r"[;,\s]+", str(item).strip()):
            m = _EVID_RE.fullmatch(tok)
            if m:
                out.append(f"D{int(m.group(1))}:{int(m.group(2))}")
    return out


def _format_turn(turn: dict, date: str, include_date: bool, include_caption: bool) -> str:
    text = f"{turn['speaker']}: {turn['text']}"
    if include_caption and turn.get("blip_caption"):
        text += f" [shares an image: {turn['blip_caption']}]"
    if include_date:
        text = f"[{date}] {text}"
    return text


def load_locomo(path: str, include_date: bool = True, include_caption: bool = True,
                drop_adversarial: bool = True) -> list[MemoryStore]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    stores = []
    n_unmatched = 0
    for sample in raw:
        c = sample["conversation"]
        sessions = sorted(int(m.group(1)) for k in c if (m := _SESSION_RE.fullmatch(k)))
        dia_ids, session, texts = [], [], []
        for s in sessions:
            date = c.get(f"session_{s}_date_time", "")
            for turn in c[f"session_{s}"]:
                dia_ids.append(turn["dia_id"])
                session.append(s)
                texts.append(_format_turn(turn, date, include_date, include_caption))
        row_of = {d: i for i, d in enumerate(dia_ids)}

        questions = []
        for qi, q in enumerate(sample["qa"]):
            if drop_adversarial and q["category"] == 5:
                continue
            ev_rows = set()
            for e in parse_evidence(q.get("evidence", [])):
                if e in row_of:
                    ev_rows.add(row_of[e])
                else:
                    n_unmatched += 1
                    log.info("unmatched evidence %s in %s q%d", e, sample["sample_id"], qi)
            if not ev_rows:
                continue  # nothing to score retrieval against
            questions.append({
                "q_id": f"{sample['sample_id']}_q{qi}",
                "question": q["question"],
                "answer": str(q.get("answer", "")),
                "category": CATEGORY_NAMES[int(q["category"])],
                "cluster": sample["sample_id"],
                "evidence": [[r] for r in sorted(ev_rows)],
            })

        stores.append(MemoryStore(
            store_id=sample["sample_id"], unit_ids=dia_ids,
            group=np.asarray(session, dtype=np.int32), texts=texts,
            n_words=word_counts(texts), questions=questions,
        ))
    if n_unmatched:
        log.warning("%d evidence IDs did not match any turn and were dropped", n_unmatched)
    return stores
