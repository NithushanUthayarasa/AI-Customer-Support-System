# Task 4.4C — Dashboard API Client + Offline Evaluation Data Loaders Report

## 1. Files Created & Modified

- **Created:**
  - `src/dashboard/__init__.py`
  - `src/dashboard/api_client.py` (`DashboardAPIClient`, `DashboardAPIError`, `resolve_api_base_url`)
  - `src/dashboard/data_loaders.py` (`load_summary`, `load_recent_tickets`, `load_classification_metrics`, `load_rag_retrieval_metrics`, `load_rag_generation_metrics`, `load_dashboard_data`, `OfflineMetricsError`)
  - `tests/test_dashboard_data.py` (8 unit tests)
- **Modified:** None (existing backend, ML, and RAG files untouched).
- **Deferred:** Streamlit UI (`app.py` / `views/*`) is intentionally deferred to **Task 4.4D**.

---

## 2. Dashboard Architecture

```text
Future Streamlit UI (Task 4.4D)
  ├── Live Telemetry ──> src/dashboard/data_loaders.py ──> DashboardAPIClient (httpx) ──> FastAPI /api/v1/analytics/*
  └── Offline Metrics ─> src/dashboard/data_loaders.py ──> Read-only JSON/MD artifacts (models/*, reports/rag/*)
```

No ML models, Decision Engine rules, RAG logic, or direct SQLite connections exist inside `src/dashboard/`.

---

## 3. API Client Behavior & Configuration

- **Configuration:** `resolve_api_base_url()` reads `DASHBOARD_API_BASE_URL` (default `http://127.0.0.1:8000`) with zero API keys or secrets.
- **Endpoints:**
  - `get_health()` -> `GET /health`
  - `get_summary()` -> `GET /api/v1/analytics/summary`
  - `get_tickets(limit=50, order="desc")` -> `GET /api/v1/analytics/tickets` (client-side validation: `limit` in `1..500`, `order` in `{"desc", "asc"}`)
  - `process_ticket(subject, description, ticket_id=None)` -> `POST /api/v1/tickets/process`

---

## 4. Error Handling

`DashboardAPIClient` maps failures to sanitized `DashboardAPIError(error_code, message, status_code)` instances without exposing stack traces, DB paths, filesystem paths, or raw customer data:
- `connection_timeout` (`httpx.TimeoutException`)
- `connection_error` (`httpx.RequestError` / `ConnectError`)
- `validation_error` (HTTP `422` or invalid client params)
- `service_unavailable` (HTTP `503`)
- `unexpected_http_error` (other non-200 HTTP codes)
- `malformed_response` (invalid JSON or missing required keys)

---

## 5. Data-Loader Interfaces & Data Contract

`load_dashboard_data(limit=50, client=None)` returns a stable 5-key dictionary:
- `summary` (`source="live_api"`)
- `recent_tickets` (list of PII-free dicts restricted to `ALLOWED_TICKET_FIELDS`)
- `classification_metrics` (`source="offline_evaluation"`)
- `rag_retrieval_metrics` (`source="offline_evaluation"`)
- `rag_generation_metrics` (`source="offline_evaluation"`)

---

## 6. Offline Metric Sources Loaded (Read-Only)

- **Classification (`models/{intent,sentiment,priority}/*_model_metadata.json`):**
  - Intent (`LogisticRegression`): Accuracy `0.9967`, Macro F1 `0.9955`
  - Sentiment (`LinearSVC`): Accuracy `0.9717`, Macro F1 `0.8097`
  - Priority (`LogisticRegression`, `supporting_only=True`): Accuracy `0.2717`, Macro F1 `0.2686`
- **RAG Retrieval (`reports/rag/task_4_2h_comparison_results.json`):**
  - TF-IDF (production default): `Recall@1 = 0.8545`, `Recall@3 = 0.9636`, `Recall@5 = 0.9636`, `MRR = 0.9060`, mean warm latency `0.6666 ms`
  - Semantic (`all-MiniLM-L6-v2`, experimental): `Recall@1 = 0.9273`, `Recall@3 = 1.0000`, `Recall@5 = 1.0000`, `MRR = 0.9576`, mean warm latency `8.0008 ms`
- **RAG Evidence & Generation (`reports/rag/task_4_2e_generation_metrics.json`, held-out `test` splits):**
  - Contains the already-verified held-out `test` metrics from `reports/rag/final_rag_system_evaluation_report.md` (not a newly computed evaluation):
  - Evidence (`n=40`): Accuracy `0.8250`, False Answer Rate `0.2174`, False Abstention Rate `0.1176`
  - Generation (`n=36`): Answerable Response Rate `0.8333`, Correct Abstention Rate `0.8889`, Required-Fact Coverage `0.8056`, Grounded Response Rate `1.0000`, Citation Validity Rate `1.0000`, Citation F1 `0.9091`

---

## 7. Privacy Guarantees & Architecture Notes

- `load_recent_tickets()` strictly projects onto `ALLOWED_TICKET_FIELDS`, dropping any unexpected fields (`subject`, `description`, `customer_name`, `customer_email`, `raw_query`).
- **Offline Metric Loading:** RAG generation metrics are loaded from the machine-readable `reports/rag/task_4_2e_generation_metrics.json` artifact. The Markdown report (`reports/rag/final_rag_system_evaluation_report.md`) remains the human-readable evaluation report.
