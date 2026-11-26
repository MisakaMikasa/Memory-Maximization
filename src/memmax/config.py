"""Experiment configuration. Defaults are the frozen primary setting (see plan.md)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    name: str = "primary"

    # data
    dataset: str = "locomo"            # locomo | multihop_rag | longmemeval
    data_path: str = "data/raw/locomo10.json"
    include_date: bool = True          # prefix memories with date (MultiHop-RAG: source, date, title)
    include_caption: bool = True       # LoCoMo: append image captions to image turns
    chunk_words: int = 150             # MultiHop-RAG: max words per chunk
    max_stores: int | None = None      # LongMemEval: limit number of questions (debugging)

    # embeddings
    embed_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    embed_batch_size: int = 64
    embed_max_seq_len: int = 256       # tokens; longer texts are truncated

    # graph
    k_nn: int = 10                     # neighbours per node before symmetrization
    knn_mode: str = "union"            # union | mutual

    # edge probabilities: lambda_cos | raw_cos | uniform | wc
    edge_scheme: str = "lambda_cos"
    edge_param: float | str = "auto"   # lambda (lambda_cos) or c (uniform); "auto" = calibrate
    target_spread: float = 10.0        # calibration target: mean single-seed spread (incl. seed)
    R_calib: int = 200                 # live-edge samples used for calibration
    calib_max_stores: int = 50         # calibrate on at most this many stores (LongMemEval has 470)

    # diffusion
    R: int = 1000                      # live-edge samples for selection
    seed: int = 0
    max_depth: int = -1                # cascade depth cap; -1 = unlimited
    max_csr_entries: int = 100_000_000 # above this, switch reachability to packed bitsets
    cache_reach: bool = False          # reachability takes ~0.1-1 s per store; caching costs disk

    # query weights
    gamma: float = 2.0
    normalize: str = "minmax"          # minmax | none
    weight_threshold: float = 0.0      # zero out weights below this (after gamma)
    weight_top_m: int | None = None    # keep weights only for each query's top-M memories
    specificity: bool = False          # multiply weights by k / k-occurrence (down-weight hubs)

    # selection
    methods: list[str] = field(default_factory=lambda: ["topk", "ppr", "onehop", "im"])
    pool_size: int = 100               # candidate seeds per query (top-M by weight)
    k_max: int = 20
    ks: list[int] = field(default_factory=lambda: [3, 5, 10, 20])
    token_budget: int | None = None    # if set, select by word budget instead of k
    mmr_lambda: float = 0.7            # MMR: lambda * rel - (1 - lambda) * max sim to selected
    hybrid_alpha: float = 0.5          # hybrid: alpha * seed relevance + (1 - alpha) * IM spread
    ppr_alpha: float = 0.85            # probability of following an edge (1 - restart)
    ppr_tol: float = 1e-8
    ppr_max_iter: int = 100

    # stats
    primary_k: int = 5
    n_boot: int = 10_000
    n_perm: int = 10_000

    # io
    cache_dir: str = "cache"
    results_dir: str = "results"

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides) -> "Config":
        data = {}
        if path is not None:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        data.update(overrides)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)

    def dump(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
