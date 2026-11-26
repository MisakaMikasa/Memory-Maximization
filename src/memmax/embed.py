"""Sentence embeddings with an on-disk cache keyed by (model, texts)."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def embed(texts: list[str], model: str, cache_dir: str = "cache", prefix: str = "",
          batch_size: int = 64) -> np.ndarray:
    """Return L2-normalized float32 embeddings, shape (len(texts), d)."""
    h = hashlib.sha1()
    h.update(model.encode())
    h.update(prefix.encode())
    for t in texts:
        h.update(b"\x00" + t.encode("utf-8"))
    path = Path(cache_dir) / "emb" / f"{model.replace('/', '__')}_{h.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    E = _model(model).encode([prefix + t for t in texts], batch_size=batch_size,
                             normalize_embeddings=True, convert_to_numpy=True,
                             show_progress_bar=False).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, E)
    return E
