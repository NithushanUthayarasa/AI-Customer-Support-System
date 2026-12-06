# Task 4.5A — Final Evaluation & Assessment Compliance Audit

**Project:** Neirah AI Customer Support System  
**Date:** 2026-12-06  
**Scope:** Read-only, evidence-based compliance audit against the Neirah Tech Solution AI/ML Engineering Internship Technical Assessment requirements.

---

## 1. Executive Summary

The core engineering stack—leakage-safe ML pipeline, deterministic Decision Engine, evidence-gated RAG pipeline, FastAPI backend, PII-free SQLite history store, and 5-tab Streamlit dashboard—is implemented, integrated, and verified end-to-end (`226 passed in 46.96s` in `pytest -q`, live HTTP verification across all 7 endpoints, and 5-tab Streamlit `AppTest`).

However, **one mandatory assessment requirement remains `BLOCKED`**: while the reproducible LLM evaluation harness (`scripts/evaluate_llm_baseline.py`) and mocked unit tests (`tests/test_llm_baseline.py`) are implemented and passing, **0/600 held-out test cases were evaluated** because no usable local generative LLM runtime/weights were available (`Qwen/Qwen2.5-0.5B-Instruct` download was attempted but incomplete at ~53 KB/s). Additionally, documentation updates (`docs/api.md`, `README.md`, `requirements.txt`) were identified and addressed in Task 4.5C.

---

## 2. Overall Readiness

**NOT READY — MANDATORY GAPS REMAIN**

---

## 3. Full Requirements Compliance Matrix

| Assessment Requirement | Status | Evidence | Gap / Risk | Recommended Action |
|---|---|---|---|---|
| Dataset >= 500 tickets, documented source, leakage-safe grouped split | **PASS** | `reports/data_quality_report.md` (`8,469` raw rows, SHA-256 `b06a9cde...`), `customer_support_sentiment_labeled_v2.csv` (`4,000` sampled rows), `task_3_1_ml_split_report.md` (`2,799` train / `601` val / `600` test, `0` cross-split overlap) | Raw CSV resides in `raw/` (not `data/raw/`); `General` (`5.60%`) and `Positive` (`1.98%`) class imbalance | Document `raw/` location in `README.md`; no code fix needed |
| >= 2 trained classifiers used in production | **PASS** | `models/intent/` (`LogisticRegression`), `models/sentiment/` (`LinearSVC`), `models/priority/` (`LogisticRegression`, supporting-only) loaded by `ModelRegistry` & `DecisionEngine` | Weak-supervision labels; Intent falls back to `Technical` on non-template `General` queries; Sentiment `Positive` recall = `0.3077`; Priority `macro_f1 = 0.2686` | Keep Priority as supporting-only; expand human-labeled data in future iteration |
| **LLM baseline comparison on held-out examples** | **MISSING** | `scripts/evaluate_llm_baseline.py` & `tests/test_llm_baseline.py` implemented and unit-tested, but `reports/llm/task_4_5b_llm_baseline_report.md` is **BLOCKED** (`0/600` evaluated; no local generative LLM runtime/weights available; `Qwen/Qwen2.5-0.5B-Instruct` download incomplete) | Mandatory assessment comparison remains unavailable without local LLM weights or authorized hosted API | Run `scripts/evaluate_llm_baseline.py --local-files-only` once local weights or Ollama are available |
| Deterministic Decision Engine + Routing + Escalation semantics | **PASS** | `src/decision/decision_engine.py`, `decision_schemas.py`: `Billing->Finance`, `Technical->Technical Support`, `Account->Account Support`, `Service->Service Operations`, `General->Customer Support`; `escalation_reason_type` (`BUSINESS_ESCALATION`, `ML_CONFIDENCE_REVIEW`, `NONE`) | `escalation_level="Human Review"` remains shared for backward compatibility, disambiguated by `escalation_reason_type` | None required; contract is documented and tested |
| RAG KB (18 docs) + TF-IDF vs Semantic retrieval + Evidence/Grounded Generation | **PASS** | `data/knowledge_base/knowledge_base.jsonl` (`18` docs across 5 domains), `task_4_2h_comparison_results.json`, `task_4_2e_generation_metrics.json`, `src/rag/` | Lexical/extractive grounding only (no NLI/LLM); TF-IDF OOV sensitivity on out-of-KB phrasing | Acceptable documented limitation; optionally promote semantic retriever later |
| Required Assessment Examples 1 & 2 | **PASS** | Verified live in `task_4_4i_final_live_dashboard_verification_report.md`: Billing duplicate charge -> `Finance`/`High`/`BUSINESS_ESCALATION`/`KB-BILL-001`; POS outage -> `Technical Support`/`Critical`/`Immediate Human Escalation`/`KB-TECH-001` | Example 1 raw ML Intent predicts `Technical` (`0.7428`), safely overridden by `financial_risk` rule to `Billing`/`Finance`; Example 1 raw ML Sentiment is `Neutral` (`0.5861` margin) | Document raw ML vs rule override clearly (already done) |
| FastAPI 7 endpoints + validation + error sanitization | **PASS** | Live `200` on all 7 endpoints, `422` validation, `503` unavailable, sanitized `500`, `extra="forbid"` | `docs/api.md` omits `/analytics/summary`, `/analytics/tickets`, and persistent SQLite history | Update `docs/api.md` in a quick doc-sync task |
| Privacy & PII-free persistence + idempotency + test isolation | **PASS** | `src/api/services/history_store.py`, `audit_logger.py`, `tests/conftest.py`: 15 PII-free columns, `correlation_id` idempotency, `tmp_path` test isolation | `data/runtime/ticket_history.db` retains `108` synthetic/demo rows from prior runs (including pre-4.4G duplicates) | Keep untouched during audit; note synthetic origin in reports |
| 5-Tab Streamlit Dashboard + canonical zero-count rendering + isolation | **PASS** | `src/dashboard/` verified via `AppTest` against live `127.0.0.1:8000` (`5` tabs, canonical zero-count preservation, `Business Escalations` vs `ML Confidence Reviews`, zero direct ML/RAG/SQLite imports) | Verified via `HTTP 200` + `AppTest`, not interactive browser click-through; `requirements.txt` omits `streamlit` | Add `streamlit>=1.45.0` to `requirements.txt` |
| Reproducibility & Documentation | **PARTIAL** | Frozen model hashes, `random_state=42`, `pytest -q` (`226 passed`), offline `HF_HOME` instructions verified | `README.md`, `requirements.txt`, and `docs/api.md` are partially stale relative to Tasks 4.3–4.4H | Update `README.md`, `requirements.txt`, and `docs/api.md` |

---

## 4. Dataset & Leakage Audit

Verified directly from `data/processed/customer_support_sentiment_labeled_v2.csv`, `reports/data_quality_report.md`, `reports/task_3_1_ml_split_report.md`, and `models/*_metadata.json`:
- **Raw Dataset:** `8,469` rows, `17` columns (`customer_support_tickets.csv`, SHA-256 `b06a9cde84da65db388bd964d75f88ee1eed96607cf75d0c35f09c3f11bf8bea`).
- **Sampled Dataset:** `4,000` rows (`2,799` train / `601` validation / `600` test; `random_state=42`).
- **Duplicate & Leakage Controls:** `25` exact-duplicate groups and `89` multi-record groups (TF-IDF cosine `>= 0.85`) grouped prior to splitting (`0` cross-split overlap). Vectorizers fitted strictly on `train`. Leakage-prone columns (`Customer Email`, `Customer Name`, `Customer Satisfaction Rating`, `First Response Time`, `Resolution`, `Ticket ID`, `Ticket Status`, `Ticket Type`, `Time to Resolution`) excluded.
- **Verified Class Distributions (`n = 4,000`):**
  - **Intent:** `Technical: 2,470`, `Billing: 493`, `Service: 444`, `Account: 369`, `General: 224`
  - **Sentiment:** `Neutral: 2,303`, `Negative: 1,618`, `Positive: 79`
  - **Priority (original dataset labels):** `Medium: 1,035`, `High: 1,001`, `Low: 986`, `Critical: 978`

---

## 5. ML Model Audit

Verified from `models/*_metadata.json`, `reports/ml/final_model_selection.json`, and SHA-256 hashes:
1. **Intent (`EXP_05`):** `LogisticRegression` (`C=4.0`), Word TF-IDF `(1, 2)`, `intent_model.joblib` (`dbb84e5c03f0139c`). Test (`n=600`): `accuracy=0.9967`, `macro_precision=0.9944`, `macro_recall=0.9968`, `macro_f1=0.9955`. *Limitation:* Weak-supervision policy reproduction; `Technical` (`61.75%`) acts as fallback on natural-language `General` queries.
2. **Sentiment (`EXP_40`):** `LinearSVC` (`C=4.0`, `class_weight="balanced"`), Char TF-IDF `(3, 5)`, `sentiment_model.joblib` (`2bef03daa8ec4b23`). Test (`n=600`): `accuracy=0.9717`, `macro_precision=0.9823`, `macro_recall=0.7594`, `macro_f1=0.8097`, **`positive_recall=0.3077`** (`positive_f1=0.4706`, only `79/4,000` `Positive` records).
3. **Priority (`EXP_08`):** `LogisticRegression` (`C=1.0`, `class_weight="balanced"`), Word TF-IDF `(1, 2)`, `priority_model.joblib` (`f6b1f3408b32391c`). Test (`n=600`): `accuracy=0.2717`, `macro_precision=0.2697`, `macro_recall=0.2707`, `macro_f1=0.2686`. Correctly restricted to `supporting_only=True`.

---

## 6. Decision Engine Audit

Verified in `src/decision/decision_schemas.py` and `src/decision/decision_engine.py`:
- **Canonical Intents:** `Billing`, `Technical`, `Account`, `Service`, `General`.
- **Canonical Routing (`INTENT_TO_TEAM`):** `Billing -> Finance`, `Technical -> Technical Support`, `Account -> Account Support`, `Service -> Service Operations`, `General -> Customer Support`.
- **Operational Priority:** `Low`, `Medium`, `High`, `Critical` (governed by deterministic outage, financial-risk, prolonged-unresolved, service-cancellation, and general-info rules).
- **Escalation & Review Contract:** `escalation_required` (business-rule escalation), `needs_review` (ML intent confidence `< 0.55` without deterministic rule override), and `escalation_reason_type` (`BUSINESS_ESCALATION`, `ML_CONFIDENCE_REVIEW`, `NONE`) cleanly separate business escalation from ML triage.

---

## 7. RAG Audit

Verified from `data/knowledge_base/knowledge_base.jsonl`, `reports/rag/task_4_2h_comparison_results.json`, and `reports/rag/task_4_2e_generation_metrics.json`:
- **Knowledge Base:** `18` structured articles (`Billing: 4`, `Service: 4`, `Technical: 4`, `Account: 3`, `General: 3`).
- **Retrieval Benchmark (`60` queries: `55` answerable, `5` unsupported):**
  - **TF-IDF (Production Default):** `Recall@1=0.8545`, `Recall@3=0.9636`, `Recall@5=0.9636`, `MRR=0.9060` (`tfidf_build_ms=6.58`).
  - **Semantic (`all-MiniLM-L6-v2` + `IndexFlatIP`, Experimental):** `Recall@1=0.9273`, `Recall@3=1.0`, `Recall@5=1.0`, `MRR=0.9576` (`semantic_model_load_and_index_build_ms=6762.10`). Keeping TF-IDF as default is justified by zero-cold-start latency and offline determinism.
- **Evidence Gating (Task 4.2D, held-out `n=40`):** `accuracy=0.825`, `false_answer_rate=0.2174`, `false_abstention_rate=0.1176`.
- **Grounded Generation (Task 4.2E, held-out `n=36`):** `answerable_response_rate=0.8333`, `correct_abstention_rate=0.8889`, `required_fact_coverage=0.8056`, `grounded_response_rate=1.0`, `citation_validity_rate=1.0`, `citation_f1=0.9091`.
- **Honest Limitation:** Grounding validation is lexical/numeric containment (`>= 0.85`), not semantic NLI, and generation is extractive/template-based.

---

## 8. Required Example Verification

From `reports/dashboard/task_4_4i_final_live_dashboard_verification_report.md` (live HTTP `POST /api/v1/tickets/process`):
- **Example 1 (Duplicate charge + 3-day no response):** `operational_priority="High"`, `routing_team="Finance"`, `escalation_required=True`, `escalation_level="Human Review"`, `escalation_reason_type="BUSINESS_ESCALATION"`, `recommended_action` includes verifying duplicate transaction, RAG `ANSWERED` with `KB-BILL-001` (`0.8447`). *(Note: raw ML Intent is `Technical 0.7428` and Sentiment is `Neutral 0.5861` margin; business rules deliver the required `Finance`/`High`/escalation outcome.)*
- **Example 2 (POS outage):** `operational_priority="Critical"`, `routing_team="Technical Support"`, `escalation_required=True`, `escalation_level="Immediate Human Escalation"`, `escalation_reason_type="BUSINESS_ESCALATION"`, RAG `ANSWERED` with `KB-TECH-001` (`0.8671`).

---

## 9. API Audit

- All 7 endpoints (`GET /health`, `POST /api/v1/classify`, `/decision`, `/resolve`, `/tickets/process`, `GET /api/v1/analytics/summary`, `/tickets`) verified `200 OK` live.
- Strict `extra="forbid"` rejects client-supplied ML predictions (`422`), unavailable subsystems return `503`, unexpected errors return sanitized `500`.
- Classification/decision consistency across `/classify`, `/decision`, and `/tickets/process` verified.

---

## 10. Dashboard Audit

- All 5 tabs (`Overview`, `Classification Analytics`, `Routing & Escalation`, `RAG Analytics`, `Ticket Processing`) verified via `AppTest` against live `http://127.0.0.1:8000` (`HTTP 200` on `localhost:8501`).
- Canonical zero-count categories (`Billing, Technical, Account, Service, General`, `Positive, Neutral, Negative`, `Low, Medium, High, Critical`, `Finance, Technical Support, Account Support, Service Operations, Customer Support`) are preserved in API responses and defensively reindexed in dashboard charts/tables.
- Zero direct imports of `DecisionEngine`, `RAGPipeline`, `TFIDFRetriever`, `SentenceTransformer`, `faiss`, `joblib`, or `sqlite3` in `src/dashboard/`.
- *Note:* `data/runtime/ticket_history.db` currently holds `108` synthetic/demo evaluation rows from verification runs (not real customer traffic).

---

## 11. Privacy & Audit Logging

- `TicketHistoryStore` (`data/runtime/ticket_history.db`) persists 15 PII-free columns only; no raw `subject`, `description`, `query`, names, emails, secrets, or tracebacks.
- `AuditLogger` logs structured JSON `AuditEvent`s to `api.audit` + in-memory `deque(maxlen=500)`.
- `insert_outcome()` enforces idempotency by `correlation_id`; `tests/conftest.py` isolates all pytest runs to `tmp_path`.

---

## 12. Reproducibility Audit

- Python `3.13.5`, FastAPI `0.165.2`, Streamlit `1.45.1`, scikit-learn `1.6.1` (model training), `random_state=42`, offline `HF_HOME=D:\huggingface_cache` + `HF_HUB_OFFLINE=1`.
- **Full pytest suite (re-run during Task 4.5A):** `.\.venv\Scripts\python.exe -m pytest -q` -> **`226 passed in 46.96s`** (0 failed, 0 skipped).
- **`git diff --check`:** Exited `0`. **`git status --short`:** Only `?? reports/dashboard/task_4_4i_final_live_dashboard_verification_report.md` (prior untracked report).

---

## 13. LLM Baseline Audit

- **Status:** **`BLOCKED`** (Mandatory Submission Gap — `0/600` held-out test cases evaluated).
- **Evidence:** Task 4.5B implemented the reproducible zero-leakage evaluator (`scripts/evaluate_llm_baseline.py`) and 4 mocked unit tests (`tests/test_llm_baseline.py`), and verified `data/ml/test.csv` (`n=600`, SHA-256 `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`). However, no pre-installed local generative LLM runtime (`ollama`, `llama.cpp`, `vllm`) or weights exist, and an attempted download of `Qwen/Qwen2.5-0.5B-Instruct` was incomplete (~16.06 MB after 5+ min at ~53 KB/s). Therefore, a valid LLM baseline comparison remains unavailable.

---

## 14. Cross-Report Consistency Findings

1. **`docs/api.md` is stale:** Section 2 lists only 5 endpoints (omitting `GET /api/v1/analytics/summary` and `GET /api/v1/analytics/tickets`), and Section 5 still states audit storage is in-memory only without mentioning persistent SQLite `ticket_history.db`.
2. **`README.md` is stale:** Project structure and quick-start omit `src/api/`, `src/dashboard/`, FastAPI/uvicorn startup, and Streamlit startup.
3. **`requirements.txt` is incomplete:** Omits `streamlit>=1.45.0` required to run `src/dashboard/app.py`.
4. **Raw data path reference:** `reports/data_quality_report.md` references `raw/customer_support_tickets.csv`, whereas `data/raw/` is empty.

---

## 15. Known Limitations

1. Missing held-out LLM baseline comparison (mandatory).
2. Frozen Intent model (`Technical` `61.75%` majority) classifies non-template `General` queries (e.g., support hours) as `Technical`.
3. Sentiment `Positive` recall is `0.3077` (`79/4,000` training/eval records).
4. Priority ML model (`macro_f1=0.2686`) is `supporting_only=True`.
5. RAG generation is extractive/template-based with lexical/numeric grounding and TF-IDF OOV sensitivity.
6. Live runtime DB (`108` rows) contains synthetic evaluation/demo records.

---

## 16. Mandatory Gaps Before Submission

1. **Missing LLM Baseline Comparison (`Task 3.6`):** Must evaluate an LLM baseline on the held-out test set (`data/ml/test.csv` or documented stratified subset) and compare accuracy, macro F1, per-class metrics, latency, and failure modes against the frozen ML classifiers.

---

## 17. Optional Improvements

1. Sync `docs/api.md` (add `/analytics/summary`, `/analytics/tickets`, SQLite history store), `README.md` (API + dashboard startup), and `requirements.txt` (add `streamlit>=1.45.0`).
2. Perform an interactive browser click-through of `http://localhost:8501` alongside the `AppTest` verification.
3. Expand human-labeled training data for `General` and `Positive` sentiment in a future ML iteration.

---

## 18. Recommended Next Task

**Task 4.5B — Held-Out LLM Baseline Evaluation & Comparison Report:** Run a reproducible LLM baseline evaluation (e.g., local Ollama/open-weight model or documented hosted LLM API) on the held-out `test` split (`n = 600` or documented stratified sample with explicit error/rate accounting), compare directly against the frozen Intent (`LogisticRegression`) and Sentiment (`LinearSVC`) models, and follow with a quick documentation sync (`docs/api.md`, `README.md`, `requirements.txt`).
