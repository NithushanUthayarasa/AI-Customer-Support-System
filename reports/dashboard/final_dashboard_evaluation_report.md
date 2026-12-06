# Final Dashboard Verification, Integration Testing, and Evaluation Report (Task 4.4E)

**Project:** Neirah AI Customer Support System  
**Date:** 2026-12-06  
**Scope:** End-to-end verification of the Streamlit dashboard, dashboard API client, offline evaluation data loaders, FastAPI backend, Decision Engine, RAG pipeline, and PII-free SQLite ticket history store.

---

## 1. Architecture Overview

The dashboard stack enforces strict separation between frontend presentation and backend inference/persistence:

```text
Streamlit Dashboard (src/dashboard/app.py + src/dashboard/views/)
        │
        ▼ HTTP (DASHBOARD_API_BASE_URL, default http://127.0.0.1:8000)
Dashboard API Client (src/dashboard/api_client.py)
        │
        ▼
FastAPI Backend (src/api/main.py)
        ├── ML Classification & Decision Engine (src/decision/)
        ├── RAG Resolution Pipeline (src/rag/, TF-IDF default, 18 KB docs)
        └── PII-Free SQLite History Store (src/api/services/history_store.py -> data/runtime/ticket_history.db)
        │
        ▼
Analytics APIs (GET /api/v1/analytics/summary, GET /api/v1/analytics/tickets)
```

Offline evaluation metrics are loaded directly from frozen JSON/report artifacts via `src/dashboard/data_loaders.py` (`load_classification_metrics()`, `load_rag_retrieval_metrics()`, `load_rag_generation_metrics()`) without re-running model training or RAG evaluation, and without Markdown report parsing.

---

## 2. Dashboard Functionality (5 Tabs)

Implemented in `src/dashboard/app.py` and `src/dashboard/views/`:

1. **Tab 1 — Overview (`views/overview.py`):** Displays total processed tickets, escalation count, human-review count, average processing latency, RAG `ANSWERED` / `ABSTAINED` / `ESCALATED` counts, and live distribution charts (intent, sentiment, operational priority).
2. **Tab 2 — Classification Analytics (`views/classification.py`):** Clearly separates live inference distributions (intent, sentiment, priority) from offline held-out evaluation metrics (`LogisticRegression` intent: accuracy `0.9967`, macro F1 `0.9955`; `LinearSVC` sentiment: accuracy `0.9717`, macro F1 `0.8097`; `LogisticRegression` priority marked `supporting_only: true`: accuracy `0.2717`, macro F1 `0.2686` across `600` test rows).
3. **Tab 3 — Routing & Escalation (`views/routing.py`):** Displays tickets grouped by `routing_team`, operational priority distribution, escalation status, human-review status, and recent critical/escalated ticket visibility.
4. **Tab 4 — RAG Analytics (`views/rag_analytics.py`):** Displays live `ANSWERED`, `ABSTAINED`, and `ESCALATED` counts, citation document usage, and offline retrieval (`TF-IDF` production default: `recall@1=0.8545`, `recall@3=0.9636`, `mrr=0.906`, `mean_ms=0.6666`; `MiniLM` semantic comparison: `recall@1=0.9273`, `recall@3=1.0`, `mrr=0.9576`, `mean_ms=8.0008`) and held-out generation metrics (`task_4_2e_generation_metrics.json`: `test_count=36`, `answerable_response_rate=0.8333`, `correct_abstention_rate=0.8889`, `required_fact_coverage=0.8056`, `grounded_response_rate=1.0`, `citation_validity_rate=1.0`, `citation_f1=0.9091`).
5. **Tab 5 — Ticket Processing (`views/ticket_submit.py`):** Interactive form submitting `subject`, `description`, and optional `ticket_id` to `POST /api/v1/tickets/process`, rendering classification, decision/routing, RAG resolution, citations, and latency, and refreshing analytics.

---

## 3. End-to-End API & Integration Verification

Verified against `create_app(history_db_path=tmp_path)` via FastAPI `TestClient` and `DashboardAPIClient` (`HF_HOME=D:\huggingface_cache`, `HF_HUB_OFFLINE=1`):

| Endpoint | Verified Behavior | Result |
|---|---|---|
| `GET /health` | Returns readiness, `rag_backend="tfidf"`, `kb_document_count=18`, `version="1.0.0"` | `200 OK` |
| `POST /api/v1/classify` | Returns intent, sentiment, and supporting-only priority | `200 OK` |
| `POST /api/v1/decision` | Returns operational priority, routing team, escalation, and decision reasons | `200 OK` |
| `POST /api/v1/resolve` | Returns grounded RAG response, citations, or safe abstention/escalation | `200 OK` |
| `POST /api/v1/tickets/process` | Executes full pipeline and persists PII-free outcome to SQLite | `200 OK` |
| `GET /api/v1/analytics/summary` | Returns aggregated live counts and average latency matching processed tickets | `200 OK` |
| `GET /api/v1/analytics/tickets` | Returns recent PII-free ticket outcomes in descending order | `200 OK` |
| Invalid request (`subject=""`, `description=""`) | Request validation failure | `422 Unprocessable Entity` |
| Unavailable `history_store` | Sanitized `service_unavailable` JSON error without tracebacks or secrets | `503 Service Unavailable` |

Startup CLI checks in `.venv`:
- `uvicorn 0.55.0` (`.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`)
- `Streamlit, version 1.45.1` (`.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py`)

---

## 4. Assessment Examples (Observed Outputs)

Both required assessment tickets were processed end-to-end through `DashboardAPIClient.process_ticket()` -> `POST /api/v1/tickets/process` -> SQLite `ticket_outcomes`:

### Example 1 (`EVAL-001`)
- **Input:** `"I was charged twice for my subscription, and nobody has responded for three days."`
- **Classification:** Intent=`Technical` (`0.7597`), Sentiment=`Neutral` (`0.4845` margin), Priority=`Critical` (`0.2842`, `supporting_only=true`)
- **Decision:** `operational_priority="High"`, `routing_team="Finance"`, `escalation_required=true`, `escalation_level="Human Review"`, `needs_review=false`
- **Decision Sources:** `intent_model`, `sentiment_model`, `business_rule:financial_risk`, `business_rule:prolonged_unresolved`, `priority_model_supporting_signal`
- **RAG Resolution:** `status="ANSWERED"`, `used_document_ids=["KB-BILL-001"]`, `grounding_confidence=0.8757`
- **Latency:** `5.2739 ms`

### Example 2 (`EVAL-002`)
- **Input:** `"Our POS system stopped working. We cannot process any customer payments."`
- **Classification:** Intent=`Technical` (`0.7818`), Sentiment=`Negative` (`2.2341` margin), Priority=`Critical` (`0.3097`, `supporting_only=true`)
- **Decision:** `operational_priority="Critical"`, `routing_team="Technical Support"`, `escalation_required=true`, `escalation_level="Immediate Human Escalation"`, `needs_review=false`
- **Decision Sources:** `intent_model`, `sentiment_model`, `business_rule:critical_outage`, `priority_model_supporting_signal`
- **RAG Resolution:** `status="ANSWERED"`, `used_document_ids=["KB-TECH-001"]`, `grounding_confidence=0.8513`
- **Latency:** `4.1958 ms`

### Live Analytics Consistency
After processing both tickets, `GET /api/v1/analytics/summary` reported:
- `total_tickets=2`, `escalation_count=2`, `human_review_count=0`
- `routing_team_counts={"Finance": 1, "Technical Support": 1}`
- `operational_priority_counts={"Critical": 1, "High": 1}`
- `rag_status_counts={"ANSWERED": 2}`, `citation_document_counts={"KB-BILL-001": 1, "KB-TECH-001": 1}`
- `average_processing_latency_ms=4.7348`

---

## 5. RAG Verification (Answerable, Unsupported, Ambiguous)

Direct `POST /api/v1/resolve` checks confirmed all three RAG decision regimes:

1. **Answerable:** `"How do I reset my password?"` -> `status="ANSWERED"`, `evidence_decision="ANSWER"`, `used_document_ids=["KB-ACCT-001"]`, `grounding_confidence=0.9833`
2. **Unsupported:** `"What is your policy on interstellar Mars shipping via quantum teleportation?"` -> `status="ABSTAINED"`, `evidence_decision="ABSTAIN"`, `used_document_ids=[]`, `abstention_reason="unsupported_concepts_oov"`
3. **Ambiguous / Conflicting:** `"I want a refund for my cancelled enterprise hardware warranty and also need help with billing."` -> `status="ESCALATED"`, `evidence_decision="ESCALATE"`, `used_document_ids=[]`, `abstention_reason="ambiguous_or_conflicting_evidence"`

---

## 6. Privacy & PII-Free Persistence Verification

Direct SQLite inspection of `ticket_outcomes` confirmed only the 15 structured PII-free columns are stored:
`id`, `correlation_id`, `ticket_id`, `timestamp_utc`, `intent_label`, `sentiment_label`, `priority_label`, `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`, `rag_status`, `citation_document_ids`, `processing_latency_ms`.

No raw `subject`, `description`, RAG `query`, customer name/email, secrets, or tracebacks are persisted in SQLite or returned in error payloads.

---

## 7. Automated Test Suite Results

Full test suite run in `.venv` (`HF_HOME=D:\huggingface_cache`, `HF_HUB_OFFLINE=1`):
- Command: `.\.venv\Scripts\python.exe -m pytest -q`
- Result: **`220 passed in 45.92s`** (0 failures, 0 skipped)

---

## 8. Honest Limitations

1. **No Live Browser Click-Through:** Streamlit UI rendering and interactions were verified via headless AppTest/unit tests (`tests/test_dashboard_ui.py`), `streamlit --version`, and `DashboardAPIClient` integration against `TestClient`, not via an interactive browser session.
2. **Default TF-IDF RAG Backend:** Production/API runtime uses the `tfidf` retriever (`kb_document_count=18`) for sub-millisecond latency; semantic `MiniLM` retrieval metrics (`mean_ms=8.0008`) are surfaced from offline comparison artifacts.
3. **Supporting-Only Priority Model:** The ML priority classifier (`macro_f1=0.2686`) is surfaced strictly as a supporting signal; final `operational_priority` is governed by deterministic business rules in `src/decision/`.
