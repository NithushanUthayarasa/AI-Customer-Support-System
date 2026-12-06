# Task 4.4D — Streamlit Dashboard UI Report

## 1. Architecture

`src/dashboard/app.py` implements a pure-frontend Streamlit dashboard (`streamlit==1.45.1`) communicating with FastAPI exclusively over HTTP via `src/dashboard/api_client.py` (`DASHBOARD_API_BASE_URL`, default `http://127.0.0.1:8000`) and reading verified offline evaluation artifacts via `src/dashboard/data_loaders.py`:

```text
Streamlit UI (src/dashboard/app.py + src/dashboard/views/*)
  ├─ Live Telemetry & Ticket Submission ──> DashboardAPIClient (httpx) ──> FastAPI (/health, /api/v1/analytics/*, /api/v1/tickets/process)
  └─ Offline Benchmarks ──────────────────> data_loaders.py ───────────> models/*_model_metadata.json, task_4_2h_comparison_results.json, task_4_2e_generation_metrics.json
```

Zero ML models, Decision Engine rules, RAG retrievers, FAISS/SentenceTransformer imports, or direct SQLite connections exist in `src/dashboard/`.

---

## 2. How to Run Locally

1. **Start FastAPI Backend:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start Streamlit Dashboard:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
   ```
   *(Optional: set `$env:DASHBOARD_API_BASE_URL="http://127.0.0.1:8000"` if running on a custom host/port.)*

---

## 3. Dashboard Tabs & Live vs. Offline Metrics

- **Top Status Strip:** `[API Status]`, `[Total Tickets]`, `[Escalations]`, `[Avg Latency]`.
- **Tab 1 — Overview (`views/overview.py`):** Live processed ticket KPIs, `ANSWERED` / `ABSTAINED` / `ESCALATED` counts, live Intent/Sentiment/Priority/Routing distributions, and PII-free Recent Tickets table with `10 / 25 / 50 / 100` limit selector.
- **Tab 2 — Classification Analytics (`views/classification.py`):** Offline held-out test metrics (`Intent`, `Sentiment`, `Priority`) with explicit notice that **Priority is a supporting-only model and is not autonomous**, alongside live inference counts.
- **Tab 3 — Routing & Escalation (`views/routing.py`):** Live routing-team counts, operational-priority counts, escalation count/rate, human-review count, escalation-level distribution, Critical-priority queue table, and display-only Intent-to-Team reference.
- **Tab 4 — RAG Analytics (`views/rag_analytics.py`):** Offline TF-IDF (production/default) vs. Semantic (experimental) comparison (`task_4_2h_comparison_results.json`), held-out Evidence & Grounded Generation metrics (`task_4_2e_generation_metrics.json`), and live RAG status & cited KB document counts.
- **Tab 5 — Ticket Processing (`views/ticket_submit.py`):** Interactive form (`Subject`, required `Description`, optional `Ticket ID`) calling `POST /api/v1/tickets/process`, displaying Classification (including Sentiment `decision_function_margin` and Priority `supporting_only`), Routing/Escalation, and visually distinct `ANSWERED` / `ABSTAINED` / `ESCALATED` RAG cards with citations.

---

## 4. Privacy & Failure Handling

- **Privacy:** `sanitize_recent_tickets_for_display()` and `format_ticket_result()` strictly project PII-free fields; raw `subject`, `description`, `customer_name`, `customer_email`, and `raw_query` are never displayed in analytics tables or persisted by the dashboard.
- **Graceful Degradation:** Clearly distinguishes **API unavailable** (`connection_error`/`connection_timeout`), **Analytics unavailable** (`503`), and **Offline evaluation artifact unavailable** (`OfflineMetricsError`) without Python tracebacks or crashing offline tabs.

---

## 5. Verification & Known Limitations

- **Verification:** Verified via automated `pytest` suites (`tests/test_dashboard_ui.py` + `tests/test_dashboard_data.py` + API, Decision Engine, RAG, and full `pytest -q`). Live browser click-through was **not** performed in this automated run.
- **Limitations:** No authentication/SSO layer, no live auto-polling/WebSockets (uses manual Refresh button), and relies on the FastAPI backend for all live metrics.
