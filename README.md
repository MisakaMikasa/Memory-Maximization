# Memory Maximization

Query-weighted influence maximization for LLM memory selection. See [plan.md](plan.md) for the research design.

## Setup

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python scripts/download_locomo.py
.venv/Scripts/python -m pytest -q
```

## Run

```bash
python scripts/headroom.py                      # stage 1: top-k recall vs k, by category
python scripts/calibrate.py                     # stage 2: edge parameters and spread per scheme
python scripts/run.py --config configs/primary.yaml
python scripts/run.py --set gamma=4 name=g4     # override any config key
python scripts/ablate.py edge gamma depth       # ablation grid
python scripts/explore.py hubs mmr hybrid       # exploratory suites (not the frozen primary setting)
python scripts/sweep.py --config configs/multihop_rag.yaml --run "top20 weight_top_m=20" --run "thr05 weight_threshold=0.5"
python scripts/bench.py                         # timing per component
```

Datasets (`dataset` in the config): `locomo` ([configs/primary.yaml](configs/primary.yaml)), `multihop_rag` ([configs/multihop_rag.yaml](configs/multihop_rag.yaml)), `longmemeval` ([configs/longmemeval.yaml](configs/longmemeval.yaml)). Download sources are listed in [HANDOFF.md](HANDOFF.md).

Methods (`methods` in the config): `topk`, `mmr`, `ppr`, `onehop`, `im`, `hybrid`, `hybrid_onehop`.

Exploratory options, all off by default so the primary setting is unchanged:

| Option | Effect |
|---|---|
| `knn_mode: mutual` | Keep an edge only if both memories are in each other's top k (caps degree, removes hubs) |
| `specificity: true` | Multiply query weights by k / k-occurrence (down-weights generic hub memories) |
| `weight_threshold` | Zero out query weights below this value |
| `mmr_lambda` | MMR relevance-diversity trade-off |
| `hybrid_alpha` | Hybrid objective: alpha * seed relevance + (1 - alpha) * IM spread |

Outputs are written to `results/<name>/`: `results.parquet` (one row per question, method and k), `selections.parquet`, `config.yaml`, `meta.json`, and the paired comparisons as CSV. Embeddings and reachability are cached in `cache/`.

## Layout

| Module | Role |
|---|---|
| `data/locomo.py` | Turns become memories; evidence IDs are normalized to row indices |
| `embed.py` | Sentence-transformer embeddings with a disk cache |
| `graph.py` | Symmetrized kNN graph and edge schemes (`lambda_cos`, `raw_cos`, `uniform`, `wc`) |
| `diffusion.py` | Live-edge sampling, numba BFS reachability (CSR or bitset layout), calibration by bisection |
| `weights.py` | Query weights `max(0, minmax(cos))^gamma` and top-M candidate pools |
| `selection.py` | Top-k, MMR, PPR (batched over queries), and one-hop coverage, IM and hybrid, all three with CELF |
| `metrics.py`, `stats.py`, `report.py` | Recall, full-evidence hit rate, redundancy; conversation-level bootstrap and permutation tests |
