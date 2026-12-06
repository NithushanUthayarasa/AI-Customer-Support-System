# Task 4.2F — End-to-End RAG Pipeline Integration Report

## 1. Objective & Architecture

Integrate the frozen Task 4.2A–4.2E RAG components into a single deterministic, auditable customer-support resolution pipeline (`RAGPipeline` in `src/rag/pipeline.py`) without introducing any vector database, semantic embeddings, or external LLM API dependencies.

> **No External API Key Required:** All retrieval, evidence assessment, response extraction, grounding verification, and citation validation run 100% locally and deterministically with zero network calls or API keys.

```text
Customer Query
  ↓
[Stage 1] Input Validation (type, empty/whitespace check)
  ↓
[Stage 2] TF-IDF Retrieval (Task 4.2B: TFIDFRetriever, top_k=5)
  ↓
[Stage 3] Evidence Sufficiency Assessment (Task 4.2D: EvidenceAssessor)
  ↓
[Stage 4] Grounded Response Generation (Task 4.2E: GroundedGenerator)
  ↓
[Stage 5] Final Citation & Evidence-Gate Verification (validate_citations)
  ↓
RAGPipelineResult (ANSWERED | ABSTAINED | ESCALATED)
```

---

## 2. Components Integrated

| Stage | Module | Role |
|---|---|---|
| Knowledge Base | `src/rag/knowledge_base.py`, `src/rag/schemas.py` | Frozen 18-document KB (`data/knowledge_base/knowledge_base.jsonl`) |
| Retriever | `src/rag/retriever.py` | Frozen `TFIDFRetriever` with deterministic `(-score, document_id)` ranking |
| Evidence Gate | `src/rag/evidence.py` | Frozen `EvidenceAssessor` (`ANSWER` / `ABSTAIN` / `ESCALATE`) |
| Generator & Validators | `src/rag/generator.py` | Frozen `GroundedGenerator`, `validate_claim_grounding`, `validate_citations` |
| Pipeline Orchestrator | `src/rag/pipeline.py` (`src/rag/__init__.py`) | `RAGPipeline.resolve(query) -> RAGPipelineResult` and `evaluate_pipeline` |

All components are wired via constructor dependency injection (`retriever`, `assessor`, `generator`) for independent unit testing and mocking.

---

## 3. Pipeline Execution Flow & Input/Output Schema

- **Public Entrypoint:** `RAGPipeline.resolve(query: str) -> RAGPipelineResult`
- **Output Fields (`RAGPipelineResult`):**
  - `query`: Original raw input string
  - `normalized_query`: NFKC/lowercased/whitespace-normalized query
  - `retrieved_documents`: Top-`k` retrieved entries (`document_id`, `title`, `domain`, `score`)
  - `evidence_decision`: `"ANSWER" | "ABSTAIN" | "ESCALATE"`
  - `status`: `"ANSWERED" | "ABSTAINED" | "ESCALATED"`
  - `response`: Grounded response with inline sources, or safe abstention/escalation text
  - `citations`: List of `{"document_id", "document_title", "source"}` (always `[]` unless `ANSWERED`)
  - `used_document_ids`: Cited KB document IDs
  - `grounding_confidence`: Confidence score (`0.0` when abstained/escalated)
  - `supported_claims`: Validated `{"claim", "document_id"}` units
  - `unsupported_claims`: Any rejected statements
  - `abstention_reason`: Reason code (`None` when `ANSWERED`)
  - `latency_ms`: End-to-end wall-clock execution time in milliseconds

Safety invariants enforced at the pipeline boundary:
1. Non-string, empty, or whitespace-only queries immediately return `ABSTAINED` (`invalid_or_empty_query`).
2. `ABSTAIN` and `ESCALATE` decisions from `EvidenceAssessor` can never be overridden into `ANSWERED`.
3. Every emitted citation is re-verified against `retrieved_documents`, `assessment.selected_document_ids`, and the loaded KB; if none remain valid, the pipeline falls back to `ABSTAINED` (`pipeline_citation_validation_failed`).

---

## 4. Test Coverage & Results (`tests/test_rag_pipeline.py`)

`11 / 11` end-to-end and mocked safety-gate tests pass (`pytest -q tests/test_rag_pipeline.py`):
1. Direct billing question -> `ANSWERED` with `KB-BILL-001` citation.
2. Technical POS terminal failure -> `ANSWERED` with `KB-TECH-001` citation.
3. Unsupported in-domain question -> `ABSTAINED`, `citations=[]`.
4. Ambiguous question -> `ABSTAINED` or `ESCALATED`, `citations=[]`.
5. Multi-complaint question -> `ESCALATED` or `ABSTAINED`, `citations=[]`.
6. Empty query -> `ABSTAINED` (`invalid_or_empty_query`).
7. Whitespace-only query -> `ABSTAINED` (`invalid_or_empty_query`).
8. Retrieved doc not selected by assessor -> stripped from `citations` and `used_document_ids`.
9. Nonexistent citation ID from generator -> rejected (`pipeline_citation_validation_failed`).
10. Insufficient evidence (`ABSTAIN`) with mocked `ANSWERED` generator -> blocked (`ABSTAINED`).
11. Determinism across repeated calls and `None` input safety.

---

## 5. Integration Evaluation Methodology & Results

Evaluated `RAGPipeline` end-to-end using `evaluate_pipeline` across:
1. A **Representative Cross-Dataset Sample (`n=60`)**: first 20 records each from `retrieval_eval.jsonl`, `evidence_eval.jsonl`, and `generation_eval.jsonl`.
2. Full integration runs over each frozen benchmark (`retrieval_eval.jsonl` `n=60`, `evidence_eval.jsonl` `n=85`, `generation_eval.jsonl` `n=78`) to verify consistency without modifying any dataset or prior Task 4.2B/4.2D/4.2E metrics.

| Evaluation Suite | Total | `ANSWERED` | `ABSTAINED` | `ESCALATED` | Correct Ans | Correct Abst | Incorrect Ans | Incorrect Abst | Citation Validity | Unsupported Claims | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Representative Sample** | **60** | 42 | 16 | 2 | 42 / 51 | 9 / 9 | **0** | 9 | **1.0000** (44/44) | **0** | **1.5956** |
| Retrieval Integration | 60 | 23 | 34 | 3 | 23 / 55 | 5 / 5 | **0** | 32 | **1.0000** (24/24) | **0** | **1.5372** |
| Evidence Integration | 85 | 38 | 44 | 3 | 32 / 35 | 44 / 50 | 6 | 3 | **1.0000** (40/40) | **0** | **1.5537** |
| Generation Integration | 78 | 36 | 37 | 5 | 32 / 39 | 35 / 39 | 4 | 7 | **1.0000** (36/36) | **0** | **1.5321** |

---

## 6. Failure Analysis & Known Limitations

1. **Paraphrase & spelling-noise abstentions:** In the representative sample (`9` incorrect abstentions out of `51` answerable cases), `RAG-Q016..Q020`, `EV-002`, `EV-019`, `GEN-008`, and `GEN-009` abstained because lexical TF-IDF + Task 4.2D's OOV safety gate (`max_oov_ratio = 0.40`) conservatively rejects queries whose synonyms or typos are out-of-vocabulary. In `Retrieval Integration`, `32 / 55` answerable stress-test queries (zero-overlap paraphrases and severe typos) abstained for the same reason, while producing **`0` incorrect answers**.
2. **Refund ambiguity (`RAG-Q006`):** `"How long does it take to receive a refund?"` triggered `ESCALATED` because both `KB-BILL-001` (duplicate charge refund) and `KB-BILL-003` (general refund eligibility) competed closely.
3. **Sub-fact & multi-complaint edge cases:** Inherited from frozen Task 4.2D (`6` incorrect answers in `evidence_eval.jsonl` from 1–2 token underspecified queries and unstated sub-facts; `4` in `generation_eval.jsonl` from multi-complaint queries where one topic dominated TF-IDF).
4. **Lexical grounding only:** No semantic embeddings, vector store, or LLM paraphrase synthesis is included in this frozen deterministic baseline.

---

## 7. Reproduction Instructions

```powershell
# Run Task 4.2F pipeline tests
pytest -q tests/test_rag_pipeline.py

# Run all RAG tests (4.2A-4.2F)
pytest -q tests/test_rag_knowledge_base.py tests/test_rag_retriever.py tests/test_rag_evidence.py tests/test_rag_generator.py tests/test_rag_pipeline.py

# Run full test suite
pytest -q
```
