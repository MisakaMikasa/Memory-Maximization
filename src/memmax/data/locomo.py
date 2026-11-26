"""LoCoMo loader: turns become memories, QA evidence IDs become row indices."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

# Verified against the data: category 2 questions are "When did ...", category 5
# carries `adversarial_answer`, category 1 needs evidence across turns.
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

_SESSION_RE = re.compile(r"session_(\d+)")
_EVID_RE = re.compile(r"D:?(\d+):0*(\d+)")


@dataclass
class Conversation:
    conv_id: str
    dia_ids: list[str]          # row i -> "D<session>:<turn>"
    session: np.ndarray         # row i -> session number
    texts: list[str]            # formatted memory text (what gets embedded)
    n_words: np.ndarray         # row i -> whitespace word count of texts[i]
    questions: list[dict]       # q_id, question, answer, category, evidence (row indices)

    @property
    def N(self) -> int:
        return len(self.texts)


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
                drop_adversarial: bool = True) -> list[Conversation]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    convs = []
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
            ev_rows = []
            for e in parse_evidence(q.get("evidence", [])):
                if e in row_of:
                    ev_rows.append(row_of[e])
                else:
                    n_unmatched += 1
                    log.info("unmatched evidence %s in %s q%d", e, sample["sample_id"], qi)
            ev_rows = sorted(set(ev_rows))
            if not ev_rows:
                continue  # nothing to score retrieval against
            questions.append({
                "q_id": f"{sample['sample_id']}_q{qi}",
                "question": q["question"],
                "answer": str(q.get("answer", "")),
                "category": int(q["category"]),
                "evidence": ev_rows,
            })

        convs.append(Conversation(
            conv_id=sample["sample_id"],
            dia_ids=dia_ids,
            session=np.asarray(session, dtype=np.int32),
            texts=texts,
            n_words=np.asarray([len(t.split()) for t in texts], dtype=np.int32),
            questions=questions,
        ))
    if n_unmatched:
        log.warning("%d evidence IDs did not match any turn and were dropped", n_unmatched)
    return convs
