# Customer Support Intelligence & RAG Resolution API Documentation

## 1. Starting the FastAPI & Dashboard Applications

From the repository root using the project virtual environment (`.venv`) and offline Hugging Face cache:

```powershell
$env:HF_HOME="D:\huggingface_cache"
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Start the Streamlit dashboard in a second terminal (communicates with FastAPI over HTTP via `DASHBOARD_API_BASE_URL`, default `http://127.0.0.1:8000`):

```powershell
$env:DASHBOARD_API_BASE_URL="http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

- **FastAPI Base URL:** `http://127.0.0.1:8000`
- **Streamlit Dashboard URL:** `http://localhost:8501`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs` (`GET /openapi.json`)
- **External API Keys:** None required. All ML models and the default TF-IDF RAG pipeline run locally.

---

## 2. Available Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Application, ML, and RAG readiness check |
| `POST` | `/api/v1/classify` | ML Intent, Sentiment, and Priority predictions |
| `POST` | `/api/v1/decision` | Deterministic Decision Engine routing & escalation |
| `POST` | `/api/v1/resolve` | Grounded RAG resolution with verifiable citations |
| `POST` | `/api/v1/tickets/process` | Unified classification + decision + RAG + audit & SQLite history |
| `GET` | `/api/v1/analytics/summary` | Aggregate PII-free runtime analytics (with canonical zero-count keys) |
| `GET` | `/api/v1/analytics/tickets` | Recent PII-free processed ticket outcomes (`limit`, `order`) |

---

## 3. Validation Rules & HTTP Status Codes

- **Strict Extra-Field Rejection (`extra="forbid"`):** Unknown fields (such as client-supplied `ml_predictions` or `retrieval_backend`) return `422`.
- **Field Constraints:**
  - `subject`: `str`, optional (default `""`), max `300` chars.
  - `description`: `str`, required, `1–5000` chars, must not be empty or whitespace-only.
  - `query` (`/api/v1/resolve`): `str`, required, `1–2000` chars, must not be empty or whitespace-only.
  - `ticket_id` (`/api/v1/tickets/process`): `str | None`, optional, max `100` chars.
- **HTTP Status Codes:**
  - `200 OK`: Successful execution (including valid `ABSTAINED` and `ESCALATED` RAG outcomes).
  - `422 Unprocessable Entity`: Invalid or missing fields, whitespace-only text, or disallowed extra fields.
  - `503 Service Unavailable`: Required ML or RAG subsystem failed startup initialization (`{"error": "service_unavailable", ...}`).
  - `500 Internal Server Error`: Sanitized unexpected error (`{"error": "internal_server_error", "detail": "An unexpected error occurred."}` — no paths or tracebacks).

---

## 4. Endpoint Details & Examples

### `GET /health`
Returns `200 OK` when `app_ready`, `ml_ready`, and `rag_ready` are all `true`, or `503 Service Unavailable` (`status: "degraded"`) if any subsystem failed initialization.

```json
{
  "status": "ok",
  "app_ready": true,
  "ml_ready": true,
  "rag_ready": true,
  "rag_backend": "tfidf",
  "kb_document_count": 18,
  "version": "1.0.0"
}
```

### `POST /api/v1/classify`
**Request:**
```json
{
  "subject": "Password reset help",
  "description": "I forgot my password and cannot sign in to my account."
}
```
**Response (`ClassifyResponse`):**
```json
{
  "intent": {"label": "Account", "confidence": 0.9984},
  "sentiment": {"label": "Negative", "score": 0.0223, "score_type": "decision_function_margin"},
  "priority": {"label": "Low", "confidence": 0.2866, "supporting_only": true}
}
```
- **Score Interpretation:** `intent.confidence` and `priority.confidence` are `LogisticRegression` max class probabilities. `sentiment.score` is a `LinearSVC` `decision_function` margin (not a calibrated probability). `priority.supporting_only` is always `true`.

### `POST /api/v1/decision`
**Request:** Same `subject` / `description` schema (`DecisionRequest`).
**Response (`DecisionResponse`):** Returns all `DecisionOutput` fields (`operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`, `escalation_reason_type`, `secondary_intents`, `recommended_action`, `decision_reason`, `decision_source`, `ml_supporting_summary`).
- **Operational Routing & Escalation:** Deterministic business rules (e.g., `critical_outage` -> `Critical` / `Immediate Human Escalation` / `Technical Support`; `financial_risk` -> `High` / `Human Review` / `Finance`) take precedence over ML predictions.
- **Escalation & Review Semantics:**
  - `escalation_required`: Business-rule escalation indicator (`True` for critical outage, financial risk, or prolonged unresolved issues).
  - `needs_review`: ML confidence review indicator (`True` when ML intent confidence `< 0.55` and no deterministic domain rule matched).
  - `escalation_reason_type`: Explicit interpretation of the escalation/review state (`BUSINESS_ESCALATION` when `escalation_required=True`, `ML_CONFIDENCE_REVIEW` when `escalation_required=False` and `needs_review=True`, or `NONE` when both are `False`). Note that `ML_CONFIDENCE_REVIEW != BUSINESS_ESCALATION` unless both conditions are independently true (in which case `escalation_reason_type` prioritizes `BUSINESS_ESCALATION` while preserving both booleans).

### `POST /api/v1/resolve`
**Request:**
```json
{"query": "How long does a password reset link remain valid?"}
```
**Response (`ResolveResponse`):** Returns all 13 `RAGPipelineResult` fields (`query`, `normalized_query`, `retrieved_documents`, `evidence_decision`, `status`, `response`, `citations`, `used_document_ids`, `grounding_confidence`, `supported_claims`, `unsupported_claims`, `abstention_reason`, `latency_ms`).
- **RAG Outcomes:**
  - `ANSWERED`: Grounded response with verifiable KB `citations` (`document_id`, `document_title`, `source`).
  - `ABSTAINED`: Insufficient or out-of-vocabulary evidence; `citations` and `used_document_ids` are `[]`.
  - `ESCALATED`: Ambiguous or conflicting evidence across competing documents; `citations` and `used_document_ids` are `[]`.

### `POST /api/v1/tickets/process`
**Request:** `subject`, `description`, optional `ticket_id`, and optional `X-Correlation-ID` / `X-Request-ID` header.
**Response (`TicketProcessResponse`):** Combines `ticket_id`, `correlation_id`, `classification`, `decision`, `resolution`, and `processing_latency_ms`.

### `GET /api/v1/analytics/summary`
**Response (`AnalyticsSummaryResponse`):** Returns `total_tickets`, canonical zero-count-preserved distributions (`intent_counts`, `sentiment_counts`, `priority_counts`, `operational_priority_counts`, `routing_team_counts`, `escalation_reason_counts`), `escalation_count`, `human_review_count`, `business_escalation_count`, `ml_confidence_review_count`, `rag_status_counts`, `citation_document_counts`, and `average_processing_latency_ms`.

### `GET /api/v1/analytics/tickets`
**Query Parameters:** `limit` (`1–200`, default `50`), `order` (`asc` or `desc`, default `desc`).
**Response (`AnalyticsTicketsResponse`):** Returns `count` and `tickets` (`TicketHistoryRecord` list containing strictly 15 PII-free fields: `correlation_id`, `ticket_id`, `timestamp_utc`, `intent_label`, `sentiment_label`, `priority_label`, `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`, `escalation_reason_type`, `rag_status`, `citation_document_ids`, `processing_latency_ms`).

---

## 5. Audit Logging, SQLite History & Known Limitations

- **Audit Logging (`POST /api/v1/tickets/process`):** Emits PII-free structured JSON `AuditEvent` records to Python logger `api.audit` and a process-local `deque(maxlen=500)`. Raw `subject`, `description`, `query`, names, emails, secrets, and tracebacks are never logged.
- **Persistent SQLite History (`data/runtime/ticket_history.db`):** `TicketHistoryStore` persists strictly PII-free structured outcomes (`ticket_outcomes` table) with `correlation_id` idempotency and powers the read-only analytics endpoints consumed by the Streamlit dashboard (`src/dashboard/api_client.py`). Raw customer text and PII are never stored.
- **Known Limitations:**
  1. Runtime SQLite storage is a local prototype (`data/runtime/ticket_history.db`, gitignored) and currently includes synthetic/demo evaluation traffic rather than real production traffic.
  2. RAG uses the deterministic TF-IDF baseline over an 18-document internal KB (`SemanticRetriever` is experimental and not loaded by default).
  3. Grounded generation is extractive/template-based without an external LLM.
