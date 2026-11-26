"""Sentence embeddings with an on-disk cache keyed by (model, settings, texts)."""
from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _model(name: str, max_seq_len: int):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name)
    m.max_seq_length = max_seq_len
    return m


def embed(texts: list[str], model: str, cache_dir: str = "cache", prefix: str = "",
          batch_size: int = 64, max_seq_len: int = 256) -> np.ndarray:
    """Return L2-normalized float32 embeddings, shape (len(texts), d).

    Duplicate texts are embedded once. Results are cached on disk.
    """
    uniq, inv = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
    h = hashlib.sha1(f"{model}|{prefix}|{max_seq_len}".encode())
    for t in uniq:
        h.update(b"\x00" + t.encode("utf-8"))
    path = Path(cache_dir) / "emb" / f"{model.replace('/', '__')}_{h.hexdigest()[:16]}.npy"
    if path.exists():
        U = np.load(path)
    else:
        log.info("embedding %d unique texts (%d total) with %s", len(uniq), len(texts), model)
        U = _model(model, max_seq_len).encode(
            [prefix + t for t in uniq], batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=len(uniq) > 20_000).astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, U)
    return U[inv]
