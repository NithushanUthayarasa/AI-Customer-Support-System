# Task 4.4A — Customer Support Intelligence Dashboard Architecture Audit

## 1. Existing Backend Capabilities

A read-only audit of `src/api/`, `src/decision/`, and `src/rag/` confirms the FastAPI backend (`src/api/main.py`) currently exposes five synchronous endpoints with zero external API keys:

| Endpoint | Backing Service | Key Output Fields |
|---|---|---|
| `GET /health` | `ModelRegistry.health_status()` | `status` (`ok`/`degraded`), `app_ready`, `ml_ready`, `rag_ready`, `rag_backend` (`tfidf`), `kb_document_count` (`18`), `version` (`1.0.0`) |
| `POST /api/v1/classify` | `DecisionService.classify()` | `intent` (`label`, `confidence`), `sentiment` (`label`, `score`, `score_type="decision_function_margin"`), `priority` (`label`, `confidence`, `supporting_only=True`) |
| `POST /api/v1/decision` | `DecisionService.decide()` | `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`, `secondary_intents`, `recommended_action`, `decision_reason`, `decision_source`, `ml_supporting_summary` |
| `POST /api/v1/resolve` | `RAGService.resolve()` | `query`, `normalized_query`, `retrieved_documents`, `evidence_decision`, `status` (`ANSWERED`/`ABSTAINED`/`ESCALATED`), `response`, `citations`, `used_document_ids`, `grounding_confidence`, `supported_claims`, `unsupported_claims`, `abstention_reason`, `latency_ms` |
| `POST /api/v1/tickets/process` | `TicketService.process_ticket()` | `ticket_id`, `correlation_id`, `classification`, `decision`, `resolution`, `processing_latency_ms` + emits PII-free `AuditEvent` |

**Backend Gap Identified for Dashboard Analytics:** Currently there is **no `GET` endpoint** to query processed ticket history or live aggregate counts (`AuditLogger` only stores up to `500` recent `AuditEvent`s in a process-local in-memory `deque`).

---

## 2. Available Data and Metrics

The dashboard must **strictly separate** static offline evaluation metrics from live runtime statistics:

### A. Offline Evaluation Metrics (Static Artifacts on Disk)
- **ML Models (`models/{intent,sentiment,priority}/*_model_metadata.json`, `600`-row held-out test split):**
  - **Intent (`LogisticRegression`):** Test Accuracy `0.9967`, Macro Precision `0.9944`, Macro Recall `0.9968`, Macro F1 `0.9955`
  - **Sentiment (`LinearSVC`):** Test Accuracy `0.9717`, Macro Precision `0.9823`, Macro Recall `0.7594`, Macro F1 `0.8097`
  - **Priority (`LogisticRegression`, supporting-only):** Test Accuracy `0.2717`, Macro Precision `0.2697`, Macro Recall `0.2707`, Macro F1 `0.2686`
- **RAG Retrieval & Comparison (`reports/rag/task_4_2h_comparison_results.json`, `55` answerable + `5` unsupported):**
  - **TF-IDF (Production Default):** `Recall@1 = 0.8545`, `Recall@3 = 0.9636`, `Recall@5 = 0.9636`, `MRR = 0.9060`, Warm Mean Latency `0.6666 ms`
  - **Semantic (`all-MiniLM-L6-v2` + FAISS, Experimental):** `Recall@1 = 0.9273`, `Recall@3 = 1.0000`, `Recall@5 = 1.0000`, `MRR = 0.9576`, Warm Mean Latency `8.0008 ms` (statistical superiority not established; 95% bootstrap CIs include `0`)
- **RAG Evidence & Generation (`reports/rag/final_rag_system_evaluation_report.md`):**
  - Held-out Evidence (`n=40`): Accuracy `0.8250`, False Answer Rate `0.2174`, False Abstention Rate `0.1176`
  - Held-out Generation (`n=36`): Grounded Response Rate `1.0000`, Citation Validity `1.0000`, Required-Fact Coverage `0.8056`
- **Knowledge Base Inventory (`data/knowledge_base/knowledge_base.jsonl`):** `18` articles across `Billing` (`4`), `Technical` (`4`), `Account` (`3`), `Service` (`4`), `General` (`3`).

### B. Live Runtime Telemetry (From `POST /api/v1/tickets/process` & `AuditEvent`)
- Total processed tickets, live intent/sentiment/ML-priority distributions, operational priority & routing team counts, escalation & human-review counts, live RAG `ANSWERED` / `ABSTAINED` / `ESCALATED` counts, cited KB `document_id` frequencies, and processing latency.

---

## 3. Dashboard Feature Requirements

1. **Overview Tab:** Total live tickets processed, intent/sentiment/operational-priority distributions, escalated ticket count, human-review count, and live FastAPI `/health` status banner.
2. **Classification Analytics Tab:** Live inference distributions (Intent, Sentiment, Priority) clearly separated from the offline held-out test metrics table (Accuracy, Macro Precision, Macro Recall, Macro F1).
3. **Routing & Escalation Tab:** Live tickets grouped by `routing_team`, `operational_priority` breakdown, `escalation_required` / `escalation_level` counts, `needs_review` queue visibility, and Critical-ticket highlight table.
4. **RAG Analytics Tab:** Live `ANSWERED` / `ABSTAINED` / `ESCALATED` counts and cited KB document frequency vs. offline `18`-doc KB coverage, Task 4.2B/4.2H TF-IDF vs. Semantic comparison table, and clear labeling distinguishing offline benchmarks from live traffic.
5. **Ticket Processing Tab:** Interactive form (`subject`, `description`, optional `ticket_id`) calling `POST /api/v1/tickets/process`, displaying ML predictions (with Sentiment margin & Priority supporting-only notes), Decision Engine routing/priority/escalation/reasons, RAG `status`, grounded `response`, verifiable `citations`, and clear `ABSTAINED` / `ESCALATED` notices.

---

## 4. Recommended Technology & Justification

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **Streamlit (`1.45.1`, already in `.venv`)** | Already installed; pure Python; fast multi-tab analytics + forms; native `pandas` integration; zero Node/npm build step | Less custom UI control than SPA frameworks | **Recommended** |
| **React (Vite/Next.js)** | Rich custom UI | Requires Node.js toolchain, separate build/deploy, TypeScript duplication | Overkill for internal prototype |
| **Gradio** | Simple demo UI | Not installed (`False`); weaker multi-page analytics tables/charts than Streamlit | Not recommended |

**Decision:** Use **Streamlit** (`streamlit==1.45.1`) communicating with FastAPI via `httpx` (`0.28.1`, already installed). Zero ML or RAG logic is duplicated in the dashboard.

---

## 5. Proposed Directory Structure

```text
src/dashboard/
├── __init__.py
├── app.py                  # Streamlit entry point, sidebar health status, 5-tab navigation
├── api_client.py           # Typed httpx client calling FastAPI (/health, /tickets/process, /analytics/*)
├── data_loaders.py         # Read-only loader for offline JSON/MD benchmark artifacts (models/*_metadata.json, task_4_2h_comparison_results.json)
└── views/
    ├── __init__.py
    ├── overview.py         # Section A: Overview KPIs & distributions
    ├── classification.py   # Section B: Live vs. offline classification analytics
    ├── routing.py          # Section C: Team routing, priority, escalation & critical queue
    ├── rag_analytics.py    # Section D: Live RAG stats vs. offline TF-IDF/Semantic benchmarks
    └── ticket_submit.py    # Section E: Interactive POST /api/v1/tickets/process form
```

---

## 6. API Integration Design

- **Existing Endpoints Used Directly:**
  - `GET /health` -> Sidebar readiness indicator (`ok` vs `degraded` vs unreachable).
  - `POST /api/v1/tickets/process` -> Live ticket submission in Tab E.
- **Minimal Read-Only Backend Additions Needed in Task 4.4B:**
  - `GET /api/v1/analytics/summary` -> Aggregated counts over stored PII-free ticket events (total, intent/sentiment/priority/team/escalation/RAG status/citation counts).
  - `GET /api/v1/analytics/tickets?limit=100` -> Recent PII-free ticket history rows for tables & Critical-ticket visibility.

---

## 7. Data Storage Recommendation

- **Current State:** No persistent ticket storage exists. `AuditLogger` uses a process-local `deque(maxlen=500)` + standard Python logger (`api.audit`), which **does not** provide permanent ticket history across restarts.
- **Recommendation (Lightweight Local SQLite):**
  - Add a small `TicketHistoryStore` (`src/api/services/history_store.py`) backed by Python's built-in `sqlite3` at `data/runtime/ticket_history.db` (ignored via `.gitignore`).
  - Store **only PII-free structured columns** matching `AuditEvent` (`correlation_id`, `ticket_id`, `timestamp_utc`, `intent_label`, `sentiment_label`, `priority_label`, `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`, `rag_status`, `citation_document_ids` JSON, `processing_latency_ms`).
  - **Never** persist raw `subject`, `description`, customer names, or emails in SQLite unless explicit retention/encryption policies are added later.

---

## 8. Security Considerations

1. **Input Validation:** Dashboard validates non-empty `description` client-side while relying on FastAPI Pydantic (`422`) as the authoritative boundary.
2. **Backend Unavailability & Errors:** `api_client.py` handles `httpx.ConnectError`, timeouts, `422`, `503`, and `500` gracefully, showing user-friendly status banners without exposing internal stack traces or filesystem paths.
3. **PII Protection:** Persistent SQLite history and dashboard analytics tables display only `correlation_id`, `ticket_id`, labels, routing, citations, and latency — never raw customer text or emails.
4. **Metric Integrity:** Offline benchmark panels are explicitly badged **`Offline Evaluation (Static)`** and live panels **`Live API Telemetry`**.

---

## 9. Implementation Plan (Tasks 4.4B–4.4E)

- **Task 4.4B — Persistent PII-Free History Store & Analytics API Endpoints:** Add SQLite `TicketHistoryStore` (`data/runtime/` gitignored), wire into `TicketService`, and expose `GET /api/v1/analytics/summary` and `GET /api/v1/analytics/tickets` with unit tests.
- **Task 4.4C — Dashboard API Client & Offline Benchmark Loaders:** Implement `src/dashboard/api_client.py` and `src/dashboard/data_loaders.py` with unit tests (mocked `httpx` transport, offline metadata loading).
- **Task 4.4D — Streamlit Dashboard UI (`src/dashboard/app.py` & `views/*`):** Build all 5 tabs (Overview, Classification Analytics, Routing & Escalation, RAG Analytics, Ticket Processing).
- **Task 4.4E — End-to-End Dashboard Verification & Documentation:** Add `docs/dashboard.md`, smoke/integration tests, and final dashboard report.
