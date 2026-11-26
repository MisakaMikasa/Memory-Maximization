# Memory Maximization: Query-Weighted Influence Maximization for LLM Memory Selection

## 1. Research idea

Standard memory retrieval scores each memory independently (cosine top-k) and often returns redundant memories while missing complementary ones.

We frame memory selection as **query-weighted influence maximization (IM)** on a memory graph:

- Memories are nodes; edges connect similar memories.
- Connected memories are assumed to contain overlapping information, so selecting one memory partially "covers" its neighbours.
- Given a query and a budget k, select the seed set S that maximizes query-weighted coverage:

```
S*(q) = argmax_{|S| <= k}  sum_v  w_q(v) * Pr(v activated | S)
```

- Diffusion model: Independent Cascade (IC). The objective is monotone submodular, so greedy/CELF gives a (1 - 1/e) approximation.
- Only the selected seeds are passed to the LLM; activation is a proxy for "information already represented by the seeds".

**Main claim to test:** on a fixed graph with fixed query weights, IM-style seed selection covers the needed evidence better than other node-selection rules under the same budget.

**Where we expect it to help:** memory stores with many similar / overlapping memories (recurring topics, repeated or updated facts). Expected not to help on simple single-hop lookups.

## 2. Hypotheses

- **H1 (coverage):** weighted IM gets higher evidence recall than top-k, most on questions that need several pieces of evidence and at small k.
- **H2 (multi-hop):** weighted IM beats greedy one-hop coverage, so spreading influence beyond direct neighbours adds value.
- **H3 (redundancy):** IM's advantage over top-k grows as redundancy in the memory store increases.
- **Expected null:** on single-hop questions, top-k matches or beats IM.

## 3. Initial setup

### Data

- **Benchmark:** LoCoMo (start here), LongMemEval later.
- **Memory unit:** one dialogue turn, formatted as `[session date] Speaker: text`.
- **One graph per conversation**, never mixing memories across conversations.
- **Ground truth:** the evidence turn IDs given for each question (e.g. `D3:12`). Adversarial (unanswerable) questions are excluded.
- **Embeddings:** one fixed embedding model for memories and queries; a second model later as a robustness check.

### Graph

- kNN graph, k_nn = 10, symmetrized.
- Built once and fixed across all queries.

### Edge probabilities

| Role | Scheme | Notes |
|---|---|---|
| **Primary** | `p_ij = lambda * cos(e_i, e_j)` | Decay factor, as in spreading activation |
| Ablation | `p_ij = cos` | Original proposal / IDEAL-style; expected to saturate |
| Ablation | `p_ij = c` (uniform) | Graph structure only, ignores similarity |
| Ablation | `p_ij = 1 / indegree(j)` | Weighted cascade, the standard IM default |

- **Calibration, not tuning:** choose lambda (and c) so that the mean expected spread from a single seed is about 10 memories. Use a small grid, e.g. {0.05, 0.1, 0.2, 0.3, 0.5}, and freeze the value before looking at recall.
- **Held in reserve:** sharpened similarity `((cos - tau)/(1 - tau))^beta`, only if lambda * cos turns out too blunt.

### Query weights

- `w_q(v) = max(0, cos_norm(q, v))^gamma`, where `cos_norm` is cosine min-max normalized over the conversation's memories.
- **Primary:** gamma = 2. **Ablation:** gamma in {1, 2, 4}.
- Softmax or top-M truncation only if gamma turns out to matter a lot.

### Selection methods

All four methods use the same graph, edge probabilities, w_q, and budget.

| ID | Method | Definition | Isolates |
|---|---|---|---|
| M1 | Top-k | k highest w_q | Relevance only |
| M2 | PPR top-k | Personalized PageRank (restart = w_q, transitions = row-normalized p_ij, damping 0.85), top k | Diffusion, but nodes scored one at a time |
| M3 | Greedy one-hop coverage | Greedily maximize `sum_v w_q(v) * (1 - prod_{s in S}(1 - p_sv))` | Set selection, one hop |
| M4 | Weighted IM | CELF on weighted IC, R live-edge samples (common random numbers) | Set selection, multiple hops |

- **Key comparison: M4 vs M3.** They share p_ij and differ only in hop depth.
- **Bridge ablation:** IC with cascade depth capped at d in {1, 2, 3, inf}; d = 1 equals M3 and d = inf equals M4.
- **Candidate pool:** seeds come from the top-100 memories by w_q (the same pool for every method). Influence can still reach nodes outside the pool.

## 4. Evaluation

LoCoMo itself only grades final answers. We use its evidence labels to score retrieval directly, with no LLM needed.

**Primary metrics**

- **Evidence recall@k:** fraction of a question's gold evidence turns that appear in the selected set.
- **Full-evidence hit rate@k:** fraction of questions with all their evidence retrieved.

**Secondary metrics**

- Redundancy (mean pairwise cosine within the selected set).
- Token cost of the selected set.
- Selection latency.
- Lenient recall: count a hit within +/-1 turn of a gold turn.

**Budgets:** k in {3, 5, 10, 20}, plus a variant that caps the selection by tokens instead of by k.

**Reporting:** always broken down by question category, never only pooled.

**Statistics**

- Comparisons are paired by question.
- 95% bootstrap confidence intervals, resampling at the **conversation** level (there are only 10 conversations).
- Paired permutation tests for M4 vs M1 and M4 vs M3.
- The primary setting (k = 5, lambda * cos, gamma = 2, k_nn = 10) is fixed in advance.

## 5. Experiment stages

1. **Headroom check:** plot top-k recall against k for each category. Focus on the settings where top-k recall is between about 30% and 80%.
2. **Calibration:** pick lambda (and c for the uniform scheme) using the spread rule. Report the distribution of single-seed spread for each edge scheme.
3. **Main comparison:** M1 to M4 at the primary setting.
4. **Ablations:**
   - Edge scheme
   - gamma
   - k
   - k_nn
   - Cascade depth d
   - Number of live-edge samples R in {100, 500, 1000} (stability check)
5. **Stress tests (controlled redundancy):**
   - **S1, duplicate injection:** add r in {0, 1, 2, 4} paraphrases of each evidence turn and of matched non-evidence turns. Any copy of a gold turn counts as a hit. Tests H3 against top-k.
   - **S2, chain injection:** replace each evidence turn with a drifting chain of length L in {2, 3, 4}, where neighbours in the chain overlap but the endpoints do not. This is where M4 should beat M3.
   - Paraphrases are generated once by an LLM, cached, and checked to still answer the question.
6. **Downstream QA** (only if stages 3 to 5 look promising): give the selected memories to a fixed LLM under the same token budget; score with LoCoMo F1 and an LLM judge.
7. **Generalization:** LongMemEval, focusing on its multi-session and knowledge-update questions.

## 6. Decision criteria

| Outcome | Reading | Next step |
|---|---|---|
| M4 > M3 on multi-hop questions or on S2 | Multi-hop spread adds value | Go to LongMemEval and downstream QA |
| M4 ~ M3 > M1 | Coverage helps, multi-hop doesn't | Reframe around coverage, or add non-embedding edges (time, session, entities) |
| M4 ~ M1 everywhere | No benefit | Check calibration and S1; stop if still flat |

## 7. Known risks

- **Similarity is not information overlap.** A cosine-only graph may add little beyond the embeddings; edges from other signals (same session, time adjacency, shared entities) are the fallback.
- **Representativeness versus specific facts.** Coverage favours central, generic memories, while many questions need one specific detail.
- **Saturation.** If edge probabilities are too high, every seed covers most of the graph; the calibration step guards against this.
- **Label noise.** Some LoCoMo evidence labels are reportedly wrong; spot-check about 50 before trusting small differences.
- **Headroom.** Top-k may already be near ceiling on easy categories.

## 8. Related work

| Group | Work |
|---|---|
| IM foundations | Kempe et al. 2003 (IC, weighted cascade); Leskovec et al. 2007 / CELF; Goyal et al. 2010 (learned edge probabilities) |
| Targeted / topic-aware IM | Barbieri et al. 2012; Li et al. 2014 |
| Embedding-graph selection | IDEAL (arXiv 2310.10873); Vote-k (Su et al. 2022) |
| Graph memory / RAG | HippoRAG and HippoRAG 2 (PPR); GraphRAG; RAPTOR; A-MEM; Zep / Graphiti; Mem0 |
| Spreading activation | Collins & Loftus 1975; Crestani 1997; Synapse (arXiv 2601.02744) |
| Submodular coverage | Lin & Bilmes 2011; GeoRAG (arXiv 2606.29328) |

**To verify:** the exact edge-weight rule in IDEAL, the update rule in Synapse, and both 2026 arXiv IDs.
