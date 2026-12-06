# Task 4.2H — Comparative Evaluation: TF-IDF vs. Semantic Retrieval Report

## 1. Objective & Research Questions

Conduct a fair, reproducible, quantitative comparison between:
1. **Frozen TF-IDF Retriever (`src/rag/retriever.py`, Task 4.2B):** Sparse `(1, 2)`-gram TF-IDF + cosine similarity.
2. **Experimental Semantic Retriever (`src/rag/semantic_retriever.py`, Task 4.2G):** Dense `sentence-transformers/all-MiniLM-L6-v2` (384-d) + FAISS `IndexFlatIP` cosine similarity.

Research questions:
- Does dense semantic retrieval improve `Recall@1/3/5` and `MRR` over TF-IDF on the frozen 60-query benchmark?
- How do both retrievers compare across query types (paraphrases, spelling noise, short, ambiguous, multi-complaint) and domains?
- Are observed differences statistically reliable at `n = 55` answerable queries?
- What are the latency, build-time, and downstream Task 4.2D/4.2E pipeline trade-offs?

---

## 2. Environment & Model Versions

- **Python:** `3.13.5` (`.venv` on `D:`)
- **Packages:** `sentence-transformers==6.3.0`, `faiss-cpu==1.16.1`, `torch==2.15.0+cpu`, `transformers==5.26.0`, `scikit-learn==1.6.1`, `numpy==2.1.3`
- **Dense Model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, L2-normalized, cached offline at `HF_HOME=D:\huggingface_cache`, `HF_HUB_OFFLINE=1`)
- **FAISS Index:** `IndexFlatIP` (exact cosine similarity over normalized vectors)

---

## 3. Benchmark Dataset & KB Snapshot

- **Knowledge Base:** `data/knowledge_base/knowledge_base.jsonl` (`18` frozen documents across `Billing`, `Technical`, `Account`, `Service`, `General`)
- **Evaluation Benchmark:** `data/knowledge_base/retrieval_eval.jsonl` (`60` frozen queries: `55` answerable, `5` `in_domain_unsupported`)
- **Machine-Readable Results:** `reports/rag/task_4_2h_comparison_results.json`

---

## 4. Experimental Methodology & Metric Definitions

- Both retrievers receive identical KB documents (`18`), identical query strings (`60`), identical relevance labels, and identical `(-score, document_id)` tie-breaking.
- **Recall@K (`K ∈ {1, 3, 5}`):** Mean over `55` answerable queries of `1` if any relevant document appears in top-`K`, else `0`. Unsupported queries (`5`) are excluded and reported separately.
- **MRR:** Mean reciprocal rank (`1 / rank` of first relevant document) over `55` answerable queries.
- **Latency:** Warm query latency measured over `10` repetitions × `60` queries (`600` timed calls per retriever at `top_k=5`) after a 5-query warm-up. Semantic warm timing includes query encoding + FAISS search (excluding model download and model load).
- **Statistical Reliability:** Paired query-level win/tie/loss counts and paired bootstrap 95% confidence intervals (`2,000` resamples, `seed=42`).

---

## 5. Overall Results (`n = 55` Answerable Queries)

| Metric | TF-IDF | Semantic | Difference (Semantic − TF-IDF) |
|---|---:|---:|---:|
| **Recall@1** (`n=55`) | `0.8545` | **`0.9273`** | `+0.0727` |
| **Recall@3** (`n=55`) | `0.9636` | **`1.0000`** | `+0.0364` |
| **Recall@5** (`n=55`) | `0.9636` | **`1.0000`** | `+0.0364` |
| **MRR** (`n=55`) | `0.9060` | **`0.9576`** | `+0.0516` |
| **Mean warm latency** (`600` queries) | **`0.6666 ms`** | `8.0008 ms` | `+7.3342 ms` (~12.0× slower) |
| **Median warm latency** (`600` queries) | **`0.6380 ms`** | `7.8437 ms` | `+7.2057 ms` (~12.3× slower) |
| **P95 warm latency** (`600` queries) | **`0.9253 ms`** | `10.2145 ms` | `+9.2892 ms` (~11.0× slower) |

- **Build & Cold-Start Times:**
  - TF-IDF vectorizer + matrix build: `6.5768 ms`
  - Semantic model load + FAISS index build: `6762.0976 ms` (~6.76 s)
  - Semantic first-query latency (post-build): `13.1026 ms`

---

## 6. Per-Domain Results (`n = 55` Answerable Queries)

| Domain | Count | TF-IDF R@1 / R@3 / R@5 (MRR) | Semantic R@1 / R@3 / R@5 (MRR) | Better R@1 |
|---|---:|---|---|---|
| **Billing** | 15 | **`1.0000` / `1.0000` / `1.0000` (`1.0000`)** | `0.8667` / `1.0000` / `1.0000` (`0.9111`) | **TF-IDF** (`+0.1333`) |
| **Technical** | 11 | `0.9091` / `1.0000` / `1.0000` (`0.9545`) | **`1.0000` / `1.0000` / `1.0000` (`1.0000`)** | **Semantic** (`+0.0909`) |
| **Account** | 11 | `0.9091` / `1.0000` / `1.0000` (`0.9394`) | **`1.0000` / `1.0000` / `1.0000` (`1.0000`)** | **Semantic** (`+0.0909`) |
| **Service** | 11 | `0.5455` / `0.8182` / `0.8182` (`0.6814`) | **`1.0000` / `1.0000` / `1.0000` (`1.0000`)** | **Semantic** (`+0.4545`) |
| **General** | 7 | **`0.8571` / `1.0000` / `1.0000` (`0.9286`)** | `0.7143` / `1.0000` / `1.0000` (`0.8571`) | **TF-IDF** (`+0.1428`) |

---

## 7. Query-Type Results (`n = 55` Answerable Queries)

| Query Type | Count | TF-IDF R@1 / R@3 / R@5 (MRR) | Semantic R@1 / R@3 / R@5 (MRR) | Better R@1 |
|---|---:|---|---|---|
| `direct` | 15 | `0.9333` / `1.0000` / `1.0000` (`0.9667`) | **`1.0000` / `1.0000` / `1.0000` (`1.0000`)** | Semantic (`+0.0667`) |
| `paraphrase` | 15 | `0.8000` / `0.8667` / `0.8667` (`0.8442`) | **`0.9333` / `1.0000` / `1.0000` (`0.9667`)** | **Semantic** (`+0.1333`) |
| `spelling_noisy` | 8 | `0.7500` / `1.0000` / `1.0000` (`0.8542`) | `0.7500` / `1.0000` / `1.0000` (`0.8542`) | **Tie** (`0.0000`) |
| `short` | 7 | `1.0000` / `1.0000` / `1.0000` (`1.0000`) | `1.0000` / `1.0000` / `1.0000` (`1.0000`) | **Tie** (`0.0000`) |
| `multi_complaint` | 5 | **`1.0000` / `1.0000` / `1.0000` (`1.0000`)** | `0.8000` / `1.0000` / `1.0000` (`0.8667`) | **TF-IDF** (`+0.2000`) |
| `ambiguous_answerable` | 5 | `0.6000` / `1.0000` / `1.0000` (`0.7667`) | **`1.0000` / `1.0000` / `1.0000` (`1.0000`)** | **Semantic** (`+0.4000`) |

---

## 8. Unsupported-Query Analysis (`n = 5`)

| Metric | TF-IDF | Semantic |
|---|---:|---:|
| Returning `score > 0` | `5 / 5` | `5 / 5` |
| Returning `score <= 0` | `0 / 5` | `0 / 5` |
| Top-1 Score Min / Median / Max | `0.086816` / `0.139166` / `0.183693` | `0.325506` / `0.341420` / `0.406033` |

**Key finding:** Semantic retrieval assigns substantially higher absolute cosine scores (`0.3255–0.4060`) to in-domain unsupported queries than TF-IDF (`0.0868–0.1837`). High cosine similarity does **not** indicate evidence sufficiency; Task 4.2D abstention remains essential.

---

## 9. Statistical Uncertainty (`n = 55`, Paired Bootstrap `2,000` Resamples)

- **Paired Win / Tie / Loss (`Recall@1` and `MRR`):** Semantic wins `7`, Ties `45`, TF-IDF wins `3`.
- **Bootstrap 95% CIs of Difference (`Semantic − TF-IDF`):**
  - `Recall@1`: `diff = +0.0727`, 95% CI `[-0.0364, +0.1818]` -> **Not statistically significant** (CI includes `0`).
  - `Recall@3`: `diff = +0.0364`, 95% CI `[0.0000, +0.0909]` -> **Not statistically significant** (lower bound `0.0`).
  - `Recall@5`: `diff = +0.0364`, 95% CI `[0.0000, +0.0909]` -> **Not statistically significant** (lower bound `0.0`).
  - `MRR`: `diff = +0.0516`, 95% CI `[-0.0182, +0.1287]` -> **Not statistically significant** (CI includes `0`).

Because `n = 55` is small and `45 / 55` queries tie, universal superiority cannot be claimed from this benchmark alone.

---

## 10. Pipeline Diagnostic Results (Separate Experiment, `n = 60`)

| Pipeline Metric | TF-IDF Pipeline | Semantic Pipeline |
|---|---:|---:|
| `ANSWERED` / `ABSTAINED` / `ESCALATED` | `23` / `34` / `3` | `24` / `34` / `2` |
| Correct Answers (`out of 55`) | `23` | `24` |
| Incorrect Answers (`out of 5`) | `0` | `0` |
| Correct Abstentions (`out of 5`) | `5` | `5` |
| Incorrect Abstentions (`out of 55`) | `32` | `31` |
| Citation Validity | `1.0000` (`24/24`) | `1.0000` (`26/26`) |
| Unsupported Claims | `0` | `0` |
| Avg Pipeline Latency | **`1.5798 ms`** | `17.4657 ms` |

**Why +4 Rank-1 hits yielded only +1 `ANSWERED`:** Frozen Task 4.2D `EvidenceAssessor` uses lexical OOV and content-token coverage rules (`max_oov_ratio = 0.40`, `min_content_coverage = 0.50`). Even when Semantic retrieval surfaces the exact right KB document for a paraphrase (`RAG-Q025`, `RAG-Q026`, `RAG-Q027`), the lexical evidence gate still abstains when the query's words are out-of-vocabulary for that article.

---

## 11. Failure Analysis

- **7 queries where Semantic beat TF-IDF at Rank-1:** `RAG-Q010` (Service direct), `RAG-Q025` (Service paraphrase), `RAG-Q026` (Service paraphrase: TF-IDF rank 16 -> Semantic rank 1), `RAG-Q027` (Service paraphrase: TF-IDF rank 10 -> Semantic rank 1), `RAG-Q037` (Service typo), `RAG-Q051` (Technical ambiguous), `RAG-Q053` (Account ambiguous).
- **3 queries where TF-IDF beat Semantic at Rank-1:** `RAG-Q024` (General paraphrase: Semantic ranked `KB-SERV-003` #1 over `KB-GEN-003`), `RAG-Q033` (Billing typo `"chargd twise ... refnd"`: Semantic ranked `KB-SERV-002` #1 over `KB-BILL-001`), `RAG-Q046` (Billing multi-complaint: Semantic ranked `KB-BILL-002` #1 over `KB-BILL-001` / `KB-ACCT-002`).

---

## 12. Limitations

1. Small benchmark (`55` answerable, `5` unsupported) — wide confidence intervals prevent claiming statistical significance at 95%.
2. Small KB (`18` documents) — FAISS scalability advantages are not exercised at 18 docs; `~8 ms` query encoding dominates latency.
3. Frozen lexical Task 4.2D `EvidenceAssessor` bottlenecks end-to-end gains from semantic retrieval on paraphrases.

---

## 13. Final Production Decision

- **Default Production Retriever:** **TF-IDF (`src/rag/retriever.py`) remains the default production retriever** (`RAGPipeline` defaults to `retrieval_backend="tfidf"`).
- **Experimental Alternative Retained:** **Semantic retrieval (`src/rag/semantic_retriever.py`) remains available as an experimental alternative** (`retrieval_backend="semantic"`), is **not deleted**, and **must not be loaded by default**.

### Rationale Based on Measured Findings

1. **Performance vs. Latency Trade-Off:**
   - TF-IDF achieved `Recall@5 = 0.9636` (`Recall@1 = 0.8545`, `MRR = 0.9060`) at **`0.6666 ms` (~0.67 ms)** warm mean query latency (`6.58 ms` build time, zero heavy ML dependencies).
   - Semantic retrieval achieved `Recall@5 = 1.0000` (`Recall@1 = 0.9273`, `MRR = 0.9576`) at **`8.0008 ms` (~8.00 ms)** warm mean query latency (~12× slower, plus `6762.10 ms` / ~6.76 s model load and FAISS index build).
   - Semantic retrieval improved `paraphrase` (`0.9333` vs `0.8000`), `ambiguous_answerable` (`1.0000` vs `0.6000`), and `Service` (`1.0000` vs `0.5455`), whereas TF-IDF outperformed Semantic on `Billing` (`1.0000` vs `0.8667`), `General` (`0.8571` vs `0.7143`), and `multi_complaint` (`1.0000` vs `0.8000`).
2. **Lack of Statistically Conclusive Overall Superiority:**
   - Across the `55` answerable queries (`45` ties, `7` Semantic wins, `3` TF-IDF wins), paired bootstrap 95% confidence intervals of `(Semantic − TF-IDF)` include `0` for `Recall@1` (`[-0.0364, +0.1818]`), `Recall@3` (`[0.0000, +0.0909]`), `Recall@5` (`[0.0000, +0.0909]`), and `MRR` (`[-0.0182, +0.1287]`). Statistical superiority of semantic retrieval was **not established** on this benchmark.
3. **Retrieval Similarity vs. Evidence Sufficiency vs. Final Answer Correctness:**
   - High cosine similarity does not establish evidence sufficiency or final answer correctness: all `5` unsupported queries returned positive scores in both systems (`0.0868–0.1837` TF-IDF; `0.3255–0.4060` Semantic).
   - In the end-to-end pipeline diagnostic (`n=60`), frozen Task 4.2D `EvidenceAssessor` and Task 4.2E `GroundedGenerator` kept incorrect answers at `0` on both backends (`23` `ANSWERED` for TF-IDF vs `24` `ANSWERED` for Semantic), showing that retrieval rank improvements alone do not bypass evidence-sufficiency gating.
4. **Practical Selection (Not Universal Superiority):**
   - TF-IDF is **not** claimed to be universally superior to dense semantic retrieval. Rather, given the current 18-document KB, comparable statistical accuracy, ~12× lower warm latency, zero model-startup overhead, and full offline determinism, **retaining TF-IDF as the default production retriever while keeping semantic retrieval as an explicit experimental option** is the practical engineering choice for this project's current requirements.
