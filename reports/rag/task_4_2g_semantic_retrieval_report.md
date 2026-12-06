# Task 4.2G — Experimental Semantic Retrieval (Sentence Transformers + FAISS) Report

## 1. Objective & Motivation

Implement an experimental dense semantic retrieval backend (`SemanticRetriever` in `src/rag/semantic_retriever.py`) using Sentence Transformers and FAISS cosine similarity.

> **Baseline Preservation:** The frozen Task 4.2B TF-IDF retriever (`src/rag/retriever.py`) remains **completely unchanged** and remains the default backend in `RAGPipeline`. No claim is made here that semantic retrieval outperforms TF-IDF; fair head-to-head evaluation belongs to **Task 4.2H**.

---

## 2. TF-IDF vs. Dense Semantic Retrieval

| Dimension | TF-IDF (`src/rag/retriever.py`, Frozen Baseline) | Dense Semantic (`src/rag/semantic_retriever.py`, Experimental) |
|---|---|---|
| Representation | Sparse n-gram (`1, 2`) lexical vectors | Dense fixed-width float32 embeddings |
| Synonym / Paraphrase Handling | Exact token/n-gram overlap required | Maps semantically related phrases to nearby vectors |
| Scoring | `linear_kernel` over L2-normalized TF-IDF | `faiss.IndexFlatIP` over L2-normalized dense embeddings |
| Runtime Dependencies | `scikit-learn`, `numpy` | `sentence-transformers`, `faiss-cpu`, `numpy` |
| External API / Key | None | **None** (runs locally) |

---

## 3. Selected Model & Justification

- **Default Model:** `sentence-transformers/all-MiniLM-L6-v2` (configurable via `model_name`).
- **Justification:** Compact 384-dimensional general-purpose English sentence embedding model (~90 MB weights), fast CPU inference, widely used for short-to-medium support articles and queries, and requires no hosted LLM API or API key.

---

## 4. FAISS Index Configuration

- **Index Type:** `faiss.IndexFlatIP(embedding_dim)` (exact inner-product search).
- **Similarity Equivalence:** All document and query vectors are L2-normalized (`float32`) via `normalize_embeddings(...)` before indexing/querying, making inner product mathematically equivalent to **cosine similarity**.
- **Safety & Determinism:**
  - Non-finite (`NaN`/`Inf`) or near-zero-norm (`<= 1e-12`) document embeddings are safely excluded and recorded in `excluded_document_ids`.
  - Empty or whitespace-only queries return deterministic `0.0` scores sorted by `document_id` ascending.
  - Ties are broken deterministically by `(-round(score, 6), document_id)`.

---

## 5. Embedding & Retrieval Workflow

1. Load frozen KB (`data/knowledge_base/knowledge_base.jsonl`, 18 documents) via `load_knowledge_base`.
2. Build document text using `build_document_representation(doc)` (`title + summary + content + keywords`).
3. Encode with `SentenceTransformerEncoder` (lazy-loaded & cached on the instance; pluggable `TextEncoder` protocol for offline testing).
4. Normalize embeddings (`L2`) and populate `faiss.IndexFlatIP`.
5. On `retrieve(query, top_k=5)`: normalize query text -> encode & L2-normalize -> `index.search` -> map internal FAISS row IDs back to KB `document_id`s -> sort by `(-score, document_id)`.

---

## 6. Environment Audit, Installation & Reproduction

### Environment Audit Findings
- **Python:** `3.13.5`
- **`sentence-transformers` / `faiss`:** Not installed in the current Python environment (`False` / `False`).
- **Disk Space:** `C:` drive had `1.40 GB` free; `D:` drive had `204.32 GB` free. To avoid filling `C:`, `sentence-transformers` / `torch` and HuggingFace model caches were not auto-installed onto `C:`.

### Installation (Optional, for Live Dense Inference)

```powershell
# Recommended on Windows when C: space is tight: point caches to D:
$env:HF_HOME = "D:\hf_cache"
pip install sentence-transformers faiss-cpu
```

> **No External API Key Required:** Once `sentence-transformers` and `faiss-cpu` are installed (and the model is downloaded/cached locally), all inference runs 100% locally with no API keys.

### Reproduction Commands

```powershell
# Offline unit tests (mocked deterministic encoder + FAISS-compatible test index)
pytest -q tests/test_rag_semantic_retriever.py

# Existing RAG regression tests
pytest -q tests/test_rag_knowledge_base.py tests/test_rag_retriever.py tests/test_rag_evidence.py tests/test_rag_generator.py tests/test_rag_pipeline.py

# Full test suite
pytest -q
```

---

## 7. Index Storage & Caching Approach

- Default index directory: `models/rag_faiss/` (already ignored via `models/` in `.gitignore` — never committed to Git).
- `save_index(index_dir)` writes:
  - `index.faiss`: serialized FAISS index
  - `metadata.json`: `model_name`, `embedding_dim`, `document_count`, `indexed_document_ids`, `excluded_document_ids`, `index_type`, `similarity_metric`, `kb_path`
- `load_index(index_dir)` strictly validates file existence, JSON integrity, `model_name`, `embedding_dim == index.d`, `document_count == index.ntotal`, and exact KB document-ID alignment, raising `FileNotFoundError` or `ValueError` on mismatch/corruption.

---

## 8. Pipeline Compatibility (Phase 5)

- `RAGPipeline` (`src/rag/pipeline.py`) now accepts `retrieval_backend="tfidf"` (default, unchanged) or `"semantic"`, as well as direct `retriever=SemanticRetriever(...)` injection.
- Reuses frozen `EvidenceAssessor` (`src/rag/evidence.py`) and `GroundedGenerator` (`src/rag/generator.py`) without modifying any frozen Task 4.2D/4.2E thresholds or logic.

---

## 9. Test Results

- `tests/test_rag_semantic_retriever.py`: **`9 passed, 1 skipped`** in `2.55s` (the 1 skipped test is the optional live `SentenceTransformer` + `faiss` integration check, skipped because those packages are not installed locally).
- Existing RAG tests (`test_rag_knowledge_base.py`, `test_rag_retriever.py`, `test_rag_evidence.py`, `test_rag_generator.py`, `test_rag_pipeline.py`): **`48 passed`** in `3.12s`.

---

## 10. Known Limitations

1. **Optional runtime dependencies not pre-installed:** Live `all-MiniLM-L6-v2` + `faiss-cpu` inference requires installing `sentence-transformers` and `faiss-cpu` and caching the model locally (offline environments without pre-cached weights cannot download from HuggingFace).
2. **Evidence gate coupling:** Even with semantic retrieval, frozen Task 4.2D `EvidenceAssessor` still applies lexical OOV/coverage rules; Task 4.2H must evaluate whether Task 4.2D behaves differently with semantic top-`k` candidates.
3. **No comparative benchmark claim yet:** Semantic vs. TF-IDF retrieval quality (Recall@K, MRR, latency) is deferred to **Task 4.2H**.
