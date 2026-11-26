# Handoff: Memory Maximization, state as of 2026-11-26

This document is for an agent continuing this project, possibly on a GPU machine. Read [plan.md](plan.md) for the original research design and [README.md](README.md) for commands. This file covers what has been built, every decision made along the way, all results so far, and what to do next.

---

## 1. The research question (current framing)

**Idea.** Memory retrieval as **query-weighted influence maximization (IM)**. Memories are nodes in a similarity graph. Selecting a memory "covers" its neighbours with some probability (Independent Cascade diffusion). For a query, choose k seeds that maximize

```
sigma_q(S) = sum_v  w_q(v) * Pr(v activated | S)
```

Only the seeds are returned to the LLM. The hypothesis is that one memory can stand in for a cluster of overlapping memories, so IM picks a less redundant, more informative set.

**Claim being tested (refined with the user).** The user's target is **not** "IM beats cosine top-k". It is:

> On the same graph, with the same query weights and budget, IM-style seed selection beats other graph-based selection methods.

The decisive comparison is **IM vs one-hop coverage**, because both use identical edge probabilities and differ only in hop depth. That isolates whether multi-hop influence adds anything. PPR is a second graph baseline, but a weak one. Top-k and MMR are reference lines, not the opponent. However, if every graph method loses badly to top-k, a graph-vs-graph win is less convincing, so always report top-k.

---

## 2. Environment and setup

- The original machine ran Windows 11 with Python 3.12 in a venv (`py -3.12 -m venv .venv`). Python 3.14 is also installed there but was avoided, because Numba and PyTorch builds for 3.14 are uncertain.
- Install: `pip install -e ".[dev]"`. Dependencies are numpy, scipy, numba, pandas, pyarrow, pyyaml, matplotlib, sentence-transformers and pytest.
- Tests: `python -m pytest -q`. 21 tests, all passing.
- Lint: `python -m pyflakes src scripts tests` reports nothing.
- `data/raw/`, `cache/` and `results/` are gitignored. **Nothing in them is in the repo.**

### Data downloads (all public)

| Dataset | Source | Local path |
|---|---|---|
| LoCoMo | `python scripts/download_locomo.py` (GitHub snap-research/locomo, `data/locomo10.json`) | `data/raw/locomo10.json` |
| MultiHop-RAG | `https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json` and `.../MultiHopRAG.json` (the GitHub raw URL 404s) | `data/raw/multihop_rag/{corpus.json,MultiHopRAG.json}` |
| LongMemEval-S, **cleaned** release | `https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json` (277 MB) | `data/raw/longmemeval/longmemeval_s_cleaned.json` |

The cleaned LongMemEval replaces the original and removes noisy history sessions. A `longmemeval_m_cleaned.json` also exists, with about 10× more sessions per question.

### GPU notes

- **Only embedding uses the GPU.** sentence-transformers picks up CUDA automatically, with no code change. Raise `embed_batch_size` (e.g. `--set embed_batch_size=512`).
- Everything else (graph building, Numba BFS, CELF, PPR) is CPU-bound and already fast (minutes per run).
- **The embedding cache is portable.** `cache/emb/<model>_<hash>.npy`, where the hash covers the model name, query prefix, `max_seq_len` and the sorted unique texts. Copying the `.npy` files between machines works as long as the texts and settings match.
- Expected times:
  - LongMemEval: 189,515 unique turns. On the original CPU the progress bar estimated about 2 hours, so it was stopped and never finished. On an A100 or T4 it should take minutes.
  - MultiHop-RAG: 8,095 chunks, about 4.5 minutes on CPU.
  - LoCoMo: 5,882 turns, under a minute.

---

## 3. Code map (`src/memmax/`)

| File | What it does |
|---|---|
| `config.py` | `Config` dataclass. YAML configs plus `--set key=value` overrides. Unknown keys raise an error. |
| `data/base.py` | `MemoryStore`: `store_id`, `unit_ids`, `group` (session or article id per unit), `texts`, `n_words`, `questions`. |
| `data/locomo.py` | 10 stores (conversations). Unit = turn, formatted `"[session date] Speaker: text [shares an image: caption]"`. Evidence IDs are normalized (handles `"D8:6; D9:17"`, `"D:11:26"`, `"D30:05"`). 2 IDs match no turn and are dropped. Adversarial category removed. 1,536 questions. |
| `data/multihop_rag.py` | One store (shared corpus). Articles are split into sentence-aligned chunks of at most 150 words, giving **8,095 units**. Header is `"[source, YYYY-MM-DD] title: "`. A chunk is gold if it overlaps the fact's character span; all 6,084 facts appear verbatim. Null queries dropped. **2,255 questions.** Categories: comparison, inference, temporal. |
| `data/longmemeval.py` | One store per question. Unit = turn, `"[date] User/Assistant: text"`, about 490 turns per store. One evidence item per answer session; its alternatives are that session's `has_answer` turns. `_abs` questions are dropped (30), as are questions with no flagged turn. The ID fields may be stringified lists (handled with `ast.literal_eval`). About 470 questions. |
| `data/__init__.py` | `load_dataset(cfg)` dispatches on `cfg.dataset`. |
| `embed.py` | Deduplicates texts, embeds once, caches. `max_seq_len` defaults to 256 tokens. |
| `graph.py` | `build_knn_graph(E, k, mode)` with mode union or mutual, stored as a CSR graph. `kocc` is the k-occurrence count used as a hubness score. `edge_probs` supports `lambda_cos`, `raw_cos`, `uniform` and `wc` (weighted cascade). `graph_stats` reports degree, isolated nodes and branching factor. |
| `diffusion.py` | Live-edge sampling (`U < p`, with the same uniforms shared across schemes as common random numbers). Numba parallel BFS computes reachability for **all** nodes in all R samples. Layout is CSR (flat positions `r*N + v`) or bitsets for saturating schemes, with a guard above 4 GB. `calibrate()` bisects the edge parameter to hit a target mean single-seed spread; this is exact, because spread is monotone given fixed uniforms. `reach_reference` is the slow pure-Python version, used in tests. |
| `weights.py` | `w = max(0, minmax(cos))^gamma`, then an optional specificity multiplier, then an optional threshold. `candidate_pools` returns the top-M per query. |
| `selection.py` | Gain oracles: `IMCsrOracle` (Numba fused gain, commit and vectorized initial gains), `IMBitsOracle`, sparse `OneHopOracle` (exact), and `HybridOracle` (wraps any oracle). Also `celf` (lazy greedy with heap, tie-break and optional token budget), `naive_greedy` (tests only), `rank_by_score`, `mmr`, and `ppr_scores` (batched over all queries of a store). Named `selection.py` because `select` and `selectors` are standard-library modules. |
| `metrics.py` | Per-question metrics over evidence items, where each item has alternatives: `recall`, `full_hit`, `recall_lenient` (±1 unit in the same group), `recall_group` (any unit from the same session or article), `redundancy` (mean pairwise cosine of the selection), `n_words`. |
| `stats.py` | `cluster_bootstrap_ci` (resamples clusters: conversation for LoCoMo, question elsewhere) and `paired_permutation_p` (sign flip). |
| `report.py` | `summary_table` and `paired_comparisons(df, k, target, baselines)`. |
| `pipeline.py` | `prepare(cfg)` loads and embeds. `run(cfg, prep)` calibrates, then for each store builds the graph, edge probabilities, weights, pools, reachability and PPR, then runs every method and computes metrics. `save()` writes `results/<name>/{results.parquet, selections.parquet, config.yaml, meta.json}`. |

### Scripts (`scripts/`)

- `run.py --config X [--set k=v ...]`: one run, printing tables and paired comparisons.
- `sweep.py --config X [--set k=v ...] --run "name k=v ..." [--run ...]`: several variants with a compact table, plus paired tests at `primary_k` for im−onehop, im−ppr, hybrid−hybrid_onehop, hybrid−mmr and hybrid−topk. Appends to `results/sweep_summary.csv`. **This is the main tool now.**
- `headroom.py --config X`: cosine top-k recall against k for each category, with a plot.
- `calibrate.py --config X`: calibrated parameters and spread for every edge scheme.
- `explore.py`: LoCoMo-only exploratory suites (hubs, mmr, hybrid); hard-codes `configs/primary.yaml`.
- `ablate.py`: one-factor ablation grid around the primary setting.
- `bench.py --config X`: timings on the largest store.

### Configs

`configs/primary.yaml` (LoCoMo, frozen primary setting), `configs/multihop_rag.yaml` and `configs/longmemeval.yaml`. Both new configs have all six base methods and `primary_k: 10`; `sweep.py` adds `hybrid_onehop`.

---

## 4. Method details and hyperparameters

| Group | Setting |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5`. The query prefix `"Represent this sentence for searching relevant passages: "` goes on questions only. Normalized embeddings. |
| Graph | kNN with `k_nn = 10`, `knn_mode = union` (symmetrized). Built once per store, query-independent. |
| Edges (primary) | `p = lambda * cos`. **lambda is calibrated** (bisection, `R_calib = 200`, up to 50 stores) so that the mean single-seed spread, counting the seed, is 10 nodes. Calibrated values: LoCoMo λ = 0.0635 (uniform c = 0.0558); LoCoMo mutual-kNN λ = 0.236; MultiHop-RAG λ = 0.0936. Weighted cascade on LoCoMo spreads to 7.6 nodes; raw cosine to 588 of about 600, i.e. saturated. |
| Diffusion | R = 1000 live-edge samples, seed 0, no depth cap. |
| Query weights | `w = max(0, minmax_over_store(cos(q, v)))^gamma`, with gamma = 2. Options: `weight_threshold` (zero out weights below a value), `weight_top_m` (keep only the top M), `specificity` (multiply by `min(1, k / k-occurrence)`). |
| Candidate pool | Top 100 by weight. The same pool is used for every method. Seeds come from the pool; influence can reach any node. |
| Methods | `topk`; `mmr` (raw cosines, λ = 0.7); `ppr` (restart distribution = w, transitions = row-normalized p, α = 0.85); `onehop` (exact one-hop coverage, CELF); `im` (weighted IC, CELF); `hybrid`; `hybrid_onehop`. |
| Hybrid | `F = alpha * sum_{s in S} w(s) / w_max + (1 - alpha) * spread(S) / spread_max`, where spread_max is the largest single-seed gain in the pool. alpha = 0.5. At alpha = 1 it reduces to top-k, at alpha = 0 to the inner method (both tested). |
| Budgets | k_max = 20, reported at k ∈ {3, 5, 10, 20}. Greedy selections are nested, so smaller k values are prefixes of the k = 20 selection. |
| Stats | Paired by question, bootstrap over clusters, sign-flip permutation test. |

**Performance** (largest LoCoMo conversation, N = 689):
- reachability at R = 1000: 0.09 s;
- IM with CELF: 8.8 ms per query (naive greedy: 35 ms);
- one-hop with CELF: 0.34 ms;
- PPR: 0.4 ms per query.

On MultiHop-RAG (N = 8,095), IM takes about 25 ms per query and a full run takes about 5.5 minutes.

---

## 5. Results so far

### 5.1 LoCoMo (1,536 questions, turn-level gold)

**Headroom.** Cosine top-k recall:

| k | All | Multi-hop |
|---|---|---|
| 5 | 0.498 | 0.292 |
| 10 | 0.593 | 0.405 |
| 20 | 0.688 | 0.512 |

**Frozen primary setting** (γ = 2, no truncation), recall at k = 5: top-k 0.498, one-hop 0.275, IM 0.085, PPR 0.041.

**Diagnosis.**
- With minmax and γ = 2, the weight mass (about 147) is spread across about 467 weakly relevant memories. IM chases hubs: its seeds have a median relevance rank of about 49, against 2 for top-k.
- The graph methods' selections were **more** redundant than top-k's.
- IM's most-picked seeds were generic small talk with up to 93 neighbours ("Thanks, Melanie! Really glad to have you as a friend…"). This is kNN hubness.
- The embedding space is compressed: the median pairwise cosine is 0.75.

**γ sweep** (recall at k = 5; IM approaches top-k from below and never passes it):

| γ | IM | One-hop | Top-k |
|---|---|---|---|
| 2 | 0.085 | 0.275 | 0.498 |
| 4 | 0.337 | 0.428 | 0.498 |
| 8 | 0.464 | 0.484 | 0.498 |
| 16 | 0.492 | 0.495 | 0.498 |

**Threshold 0.5 with γ = 2:** IM 0.373, one-hop 0.398, top-k 0.496. With γ = 1 the threshold keeps a median of 248 memories, which doesn't help.

**Hub fixes** (threshold 0.5, recall at k = 5):

| Setting | IM | Hybrid | One-hop | MMR | Top-k |
|---|---|---|---|---|---|
| Union graph | 0.373 | 0.467 | 0.398 | 0.475 | 0.496 |
| Mutual kNN | 0.316 | 0.458 | 0.358 | 0.475 | 0.496 |
| Union + specificity | 0.422 | 0.453 | 0.441 | 0.467 | 0.460 |
| Mutual + specificity | 0.382 | 0.440 | 0.396 | 0.467 | 0.460 |

Specificity helps IM but hurts top-k by about the same amount, so the net gain is zero.

**MMR and hybrid sweeps** (recall at k = 5):

| Dial | Values | Recall |
|---|---|---|
| MMR λ | 0.5 / 0.6 / 0.7 / 0.8 / 0.9 | 0.383 / 0.441 / 0.475 / 0.490 / **0.500** |
| Hybrid α | 0.25 / 0.5 / 0.75 / 0.9 | 0.432 / 0.467 / 0.487 / 0.491 |

MMR at λ = 0.9 against top-k: +0.004 at k = 5 (not significant), +0.009 at k = 10 (p = 0.01), no gain on multi-hop.

**Conclusion.** LoCoMo, scored by exact turns, rewards pure relevance. 73% of questions have one gold turn and there's little real redundancy. **No method beats top-k**, so LoCoMo can't distinguish the graph methods. The user decided to move to other benchmarks.

### 5.2 MultiHop-RAG (2,255 questions, 8,095 chunks, 2–4 evidence items each)

**Headroom.** Top-k recall: 0.305 at k = 5, 0.418 at k = 10, 0.560 at k = 20. Inference questions are hardest (0.303 at k = 10).

**No truncation** (γ = 2), recall at k = 10:
- IM about 0.04 (catastrophic, the same weak-mass problem);
- one-hop about 0.12;
- hybrid 0.355;
- MMR 0.347;
- top-k 0.418.

**Truncation sweep**, recall at k = 10:

| Weight setting | Top-k | MMR | PPR | One-hop | IM | Hybrid one-hop | Hybrid IM |
|---|---|---|---|---|---|---|---|
| `weight_top_m = 100` | 0.418 | 0.345 | 0.197 | 0.275 | 0.223 | 0.369 | **0.395** |
| `weight_top_m = 20` | 0.418 | 0.345 | 0.309 | 0.390 | 0.394 | 0.414 | **0.423** |
| `weight_threshold = 0.5` | 0.418 | 0.347 | 0.174 | 0.232 | 0.175 | 0.354 | **0.387** |

Paired tests at k = 10 (95% CIs, all p ≤ 0.0005 unless noted):

| Comparison | Top 100 | Top 20 | Threshold 0.5 |
|---|---|---|---|
| **hybrid − hybrid_onehop** | **+0.025** [0.019, 0.033] | **+0.010** [0.005, 0.015] | **+0.033** [0.026, 0.040] |
| hybrid − MMR | +0.050 | +0.079 | +0.040 |
| hybrid − top-k | −0.023 | **+0.006** [−0.000, 0.011], p = 0.07 | −0.031 |
| im − onehop | −0.052 | +0.004 (not significant) | −0.057 |
| im − ppr | +0.026 | +0.085 | +0.001 (not significant) |

**Key finding, and the first evidence for the claim.** With the relevance term included, **multi-hop IM beats one-hop coverage in all three weight settings, significantly.** Pure IM without the relevance term still loses to one-hop except with top-20 truncation. The hybrid also beats MMR in every setting, and slightly beats top-k with top-20 truncation (borderline).

**Caveats.**
- With top-20 truncation, k = 20 is degenerate: only 20 memories have nonzero weight, so every method converges to the same set (all 0.560).
- Three weight settings were tried; the top-k comparison depends on which, but hybrid > hybrid_onehop is consistent.
- α = 0.5 was never tuned. Both hybrids share it, which is fair, but choosing α should follow a dev/test protocol.
- Graph and edge settings (k_nn = 10, λ·cos, target spread 10) were frozen from LoCoMo and not re-tuned.

### 5.3 LongMemEval: NOT RUN YET

Configured and loader-tested on structure. The embedding step was stopped after about 2% (CPU too slow) and nothing is cached.

---

## 6. Next steps, in priority order

1. **Run LongMemEval on the GPU machine.**
   ```bash
   python -u scripts/sweep.py --config configs/longmemeval.yaml --set embed_batch_size=512 \
     --run "top20 weight_top_m=20" --run "top100 weight_top_m=100" --run "thr05 weight_threshold=0.5"
   ```
   `--set` applies to every run, including the embedding in `prepare()`. `embed_batch_size` doesn't affect the embedding cache key. Report results by `category` (the question type). Multi-session and knowledge-update questions matter most for the hypothesis. Also look at `recall_group`, which is session-level recall, the standard LongMemEval retrieval metric. The sweep prints overall paired tests only; for per-category tests, load `results/lme_primary_<run>/results.parquet` and call `memmax.report.paired_comparisons`.
2. **Adopt a dev/test protocol for α and the truncation setting.** For example, choose α ∈ {0.25, 0.5, 0.75} and `weight_top_m` ∈ {20, 50, 100} on one benchmark (or a split of MultiHop-RAG), then freeze them and report on the others. This avoids the appearance of picking results.
3. **Stress test S2 (chain injection; plan.md §7):** a controlled test where multi-hop should beat one-hop. Not implemented.
4. **Duplicate injection (S1):** postponed by the user.
5. **Robustness:** a second, larger embedding model (e.g. `bge-large-en-v1.5`), now feasible on GPU. Also check hubness and compression there; the median cosine 0.75 with bge-small may be part of the problem.
6. **Downstream QA stage** (LLM answers from the selected memories): only once the retrieval results are settled.
7. **2WikiMultiHopQA / MuSiQue** (HippoRAG's benchmarks): needs an entity-edge graph and about 10k passages. Later.

## 7. Gotchas

- When piping output, use `python -u`, or stdout buffers and the log stays empty until the end.
- `explore.py` and `ablate.py` hard-code `configs/primary.yaml` (LoCoMo).
- In `run.py` output, the CI resamples clusters: conversations for LoCoMo, questions for the others.
- Numba compiles on the first call (a few seconds) and caches in `__pycache__`.
- Reachability caching is off by default (`cache_reach: false`). For LongMemEval it would write about 20 MB × 470 stores.
- Edge cases handled: dense schemes switch to bitsets automatically, with a MemoryError above 4 GB (lower R in that case); PPR handles dangling nodes.
- The LoCoMo category mapping was verified from the data: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial.
- Old result folders in `results/` from before the refactor (`primary`, `explore_*`, `probe_*`, `thr05_*`) use the column names `conv_id` and `category_name`. Newer ones use `store_id`, `cluster` and `category`.
