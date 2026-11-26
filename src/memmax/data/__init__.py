from .base import MemoryStore


def load_dataset(cfg) -> list[MemoryStore]:
    if cfg.dataset == "locomo":
        from .locomo import load_locomo
        return load_locomo(cfg.data_path, cfg.include_date, cfg.include_caption)
    if cfg.dataset == "multihop_rag":
        from .multihop_rag import load_multihop_rag
        return load_multihop_rag(f"{cfg.data_path}/corpus.json", f"{cfg.data_path}/MultiHopRAG.json",
                                 cfg.chunk_words, cfg.include_date)
    if cfg.dataset == "longmemeval":
        from .longmemeval import load_longmemeval
        return load_longmemeval(cfg.data_path, cfg.include_date, cfg.max_stores)
    raise ValueError(f"unknown dataset {cfg.dataset!r}")


__all__ = ["MemoryStore", "load_dataset"]
