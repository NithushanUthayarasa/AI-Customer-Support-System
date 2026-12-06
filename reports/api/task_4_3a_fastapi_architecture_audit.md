# Task 4.3A — FastAPI Architecture Audit

## 1. Existing Project Architecture Findings

A read-only audit of `D:\Neirah AI-Customer-Support-System` confirms the following implemented modules, model artifacts, and runtime dependencies:

- **ML & Preprocessing (`src/ml/`, `config/data_config.py`, `models/`):**
  - `src/ml/text_preprocessing.py`: `preprocess_text(text)` and `build_model_text(subject, description)` (`Subject [SEP] Description`).
  - Frozen joblib artifacts in `models/`:
    - **Intent (`models/intent/`):** `LogisticRegression` + word `(1, 2)`-gram `TfidfVectorizer` (`5` classes: `Billing`, `Technical`, `Account`, `Service`, `General`; test Macro F1 `0.9955`).
    - **Sentiment (`models/sentiment/`):** `LinearSVC` + `char_wb` `(3, 5)`-gram `TfidfVectorizer` (`3` classes: `Positive`, `Neutral`, `Negative`; test Macro F1 `0.8097`).
    - **Priority (`models/priority/`):** `LogisticRegression` + word `(1, 2)`-gram `TfidfVectorizer` (`4` classes: `Low`, `Medium`, `High`, `Critical`; test Macro F1 `0.2686` — supporting signal only).
- **Decision Engine (`src/decision/`):**
  - `DecisionEngine` (`src/decision/decision_engine.py`), `DecisionOutput` and thresholds (`src/decision/decision_schemas.py`), and regex/keyword business rules (`src/decision/decision_rules.py`).
  - Combines frozen ML signals with deterministic precedence rules (`critical_outage`, `financial_risk`, `prolonged_unresolved`, `service_cancellation`, `general_info`) to compute operational priority, routing team, escalation status, and audit explanations.
- **RAG Subsystem (`src/rag/`):**
  - Frozen KB (`data/knowledge_base/knowledge_base.jsonl`, `18` docs across `5` domains) via `src/rag/knowledge_base.py` & `src/rag/schemas.py`.
  - Default TF-IDF retriever (`TFIDFRetriever`, `src/rag/retriever.py`).
  - Experimental semantic retriever (`SemanticRetriever`, `src/rag/semantic_retriever.py` — **must not** be loaded by default).
  - Evidence sufficiency & abstention gate (`EvidenceAssessor`, `src/rag/evidence.py`).
  - Grounded response & citation validator (`GroundedGenerator`, `src/rag/generator.py`).
  - End-to-end orchestrator (`RAGPipeline`, `src/rag/pipeline.py`).
- **Environment & Dependencies (`requirements.txt`, `.venv`):**
  - Python `3.13.5` in `.venv` (`--system-site-packages`).
  - `pydantic` and `httpx` are already installed; **`fastapi` and `uvicorn` are NOT yet installed** (`False` / `False`) and will need to be added in Task 4.3B.
  - Existing test suite: `162` passing tests across `tests/`.

---

## 2. Existing Callable Interfaces & Dependencies

| Component | Module / Symbol | Actual Signature / Behavior |
|---|---|---|
| Text Builder | `src/ml/text_preprocessing.py::build_model_text` | `(subject: Any, description: Any) -> str` |
| ML Signal Predictor | `src/decision/decision_engine.py::DecisionEngine.predict_ml_signals` | `(subject: str, description: str) -> dict` returning `intent {label, confidence}`, `sentiment {label, score}`, `priority {label, confidence}` |
| Decision Rules | `src/decision/decision_engine.py::DecisionEngine.decide` | `(payload: dict) -> dict` (`DecisionOutput.to_dict()`) |
| Combined ML + Rules | `src/decision/decision_engine.py::DecisionEngine.predict_and_decide` | `(subject: str, description: str) -> dict` |
| RAG Pipeline | `src/rag/pipeline.py::RAGPipeline.resolve` | `(query: Any) -> RAGPipelineResult` (defaults to `retrieval_backend="tfidf"`) |
| KB Validator | `src/rag/knowledge_base.py::validate_knowledge_base` | `(docs: list[KBDocument]) -> dict` |

> **Important Interface Observations:**
> 1. `DecisionEngine._load_frozen_models()` is currently private and lazy. Rather than having the API call private `_load_frozen_models()` directly, Task 4.3B should either add a backwards-compatible public `load_models()` / `is_ready` interface on `DecisionEngine` or warm it via a public startup call (`engine.predict_ml_signals("warmup", "startup check")`) inside `ModelRegistry`.
> 2. `Sentiment` outputs a `LinearSVC` `decision_function` margin (`score`), **not** a calibrated probability (`confidence`).
> 3. `RAGPipelineResult` (`src/rag/pipeline.py`) is a frozen `@dataclass` with 13 exact fields: `query: str`, `normalized_query: str`, `retrieved_documents: list[dict[str, Any]]`, `evidence_decision: str`, `status: str`, `response: str`, `citations: list[dict[str, str]]`, `used_document_ids: list[str]`, `grounding_confidence: float`, `supported_claims: list[dict[str, str]]`, `unsupported_claims: list[str]`, `abstention_reason: str | None`, and `latency_ms: float`.

---

## 3. Proposed FastAPI Directory Structure

```text
src/api/
├── __init__.py
├── main.py                # FastAPI app factory, lifespan startup/shutdown, exception handlers
├── config.py              # Settings (app metadata, default RAG backend="tfidf", model path checks)
├── dependencies.py        # FastAPI Depends() providers reading initialized app.state singletons
├── schemas/
│   ├── __init__.py
│   ├── common.py          # ErrorResponse, HealthResponse
│   ├── classification.py  # ClassifyRequest, ClassifyResponse, IntentPrediction, SentimentPrediction, PriorityPrediction
│   ├── decision.py        # DecisionRequest, DecisionResponse
│   ├── rag.py             # ResolveRequest, ResolveResponse, CitationSchema
│   └── ticket.py          # TicketProcessRequest, TicketProcessResponse
├── routes/
│   ├── __init__.py
│   ├── health.py          # GET /health
│   ├── classify.py        # POST /api/v1/classify
│   ├── decision.py        # POST /api/v1/decision
│   ├── resolve.py         # POST /api/v1/resolve
│   └── tickets.py         # POST /api/v1/tickets/process
└── services/
    ├── __init__.py
    ├── audit_logger.py    # PII-free structured audit event logger (correlation ID, decisions, citations, latency)
    ├── model_registry.py  # Startup loader & health/readiness state for DecisionEngine + RAGPipeline
    └── ticket_service.py  # Orchestration keeping business logic out of route handlers
```

---

## 4. Endpoint Specifications

All request/response schemas below are **proposed new Pydantic schemas** (`src/api/schemas/`) wrapping the actual existing module outputs.

### 4.1 `GET /health`
- **Calls:** `ModelRegistry.health_status()` distinguishing:
  - **Application readiness:** FastAPI app and lifespan initialized (`app_ready: bool`).
  - **ML model readiness:** All 6 frozen `.joblib` models/vectorizers loaded (`ml_ready: bool`).
  - **RAG pipeline readiness:** `RAGPipeline` initialized with default `"tfidf"` backend and `18` KB docs (`rag_ready: bool`).
  - **Overall health status:** `"ok"` (`200`) only when `app_ready`, `ml_ready`, and `rag_ready` are all `True`; `"degraded"` (`503 Service Unavailable`) on partial or complete initialization failure.
- **Response (`HealthResponse`):** `status` (`"ok"` | `"degraded"`), `app_ready` (`bool`), `ml_ready` (`bool`), `rag_ready` (`bool`), `rag_backend` (`"tfidf"`), `kb_document_count` (`int`), `version` (`str`).
- **Errors:** `503 Service Unavailable` if any subsystem fails startup initialization.

### 4.2 `POST /api/v1/classify`
- **Calls:** `DecisionEngine.predict_ml_signals(subject, description)`.
- **Request (`ClassifyRequest`):** `subject` (`str`, optional default `""`, max_length `300`), `description` (`str`, required, `min_length=1`, whitespace-stripped non-empty validator, `extra="forbid"`).
- **Response (`ClassifyResponse`):**
  - `intent`: `{label: str, confidence: float}` (LogisticRegression max probability)
  - `sentiment`: `{label: str, score: float, score_type: "decision_function_margin"}` (explicitly marked non-probability)
  - `priority`: `{label: str, confidence: float, supporting_only: true}`
- **Validation / Errors:** `422 Unprocessable Entity` on empty/whitespace description or unknown fields; `503` if `ml_ready=False`; `500` generic safe error on unexpected failure.

### 4.3 `POST /api/v1/decision`
- **Calls:** `DecisionEngine.predict_and_decide(subject, description)` using trusted frozen ML models.
- **Security Note:** Public `DecisionRequest` accepts **only** `subject` (`str`, default `""`) and `description` (`str`, required non-empty) with `extra="forbid"`. Arbitrary client-supplied `ml_predictions` are **not accepted** on the public endpoint so clients cannot spoof model outputs to bypass escalation or routing rules. (`DecisionEngine.decide(payload)` remains an internal-only Python interface.)
- **Response (`DecisionResponse`):** Maps directly to `DecisionOutput.to_dict()`: `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`, `secondary_intents`, `recommended_action`, `decision_reason`, `decision_source`, `ml_supporting_summary`.
- **Errors:** `422` invalid input / disallowed extra fields; `503` if `ml_ready=False`; `500` safe internal error.

### 4.4 `POST /api/v1/resolve`
- **Calls:** `RAGPipeline.resolve(query)` (default `retrieval_backend="tfidf"`).
- **Request (`ResolveRequest`):** `query` (`str`, required non-empty after strip, `max_length=2000`, `extra="forbid"`).
- **Response (`ResolveResponse`):** Derived explicitly from `RAGPipelineResult` fields (`src/rag/pipeline.py`):
  - `query: str`
  - `normalized_query: str`
  - `status: str` (`"ANSWERED" | "ABSTAINED" | "ESCALATED"`)
  - `evidence_decision: str` (`"ANSWER" | "ABSTAIN" | "ESCALATE"`)
  - `response: str`
  - `citations: list[dict[str, str]]` (`document_id`, `document_title`, `source`)
  - `used_document_ids: list[str]`
  - `grounding_confidence: float`
  - `abstention_reason: str | None`
  - `latency_ms: float`
  - *(Internal diagnostic fields `retrieved_documents`, `supported_claims`, and `unsupported_claims` from `RAGPipelineResult` are retained internally/logged as counts or IDs without exposing raw internal claim objects publicly unless needed.)*
- **Errors:** `422` empty/whitespace query; `503` if `rag_ready=False`; `500` safe internal error.

### 4.5 `POST /api/v1/tickets/process`
- **Calls:** `TicketService.process_ticket(subject, description)`:
  1. Runs `DecisionEngine.predict_and_decide(subject, description)`.
  2. Constructs RAG query from `subject` + `description` (normalized) and runs `RAGPipeline.resolve(...)`.
  3. Preserves both Decision Engine escalation (`escalation_required`) and RAG abstention/escalation (`ABSTAINED` / `ESCALATED` with `citations=[]`).
- **Request (`TicketProcessRequest`):** `subject` (`str`, default `""`), `description` (`str`, required non-empty), optional `ticket_id` (`str | None`, opaque pass-through correlation ID, never logged as PII).
- **Response (`TicketProcessResponse`):** `ticket_id` (`str | None`), `classification` (`ClassifyResponse`), `decision` (`DecisionResponse`), `resolution` (`ResolveResponse`).
- **Errors:** `422`, `503`, `500`.

---

## 5. Request and Response Examples

### `POST /api/v1/tickets/process` Request
```json
{
  "subject": "Charged twice for monthly subscription",
  "description": "My card was billed twice today for the same subscription renewal."
}
```

### `POST /api/v1/tickets/process` Response (Illustrative Schema)
```json
{
  "ticket_id": null,
  "classification": {
    "intent": {"label": "Billing", "confidence": 0.99},
    "sentiment": {"label": "Negative", "score": 0.85, "score_type": "decision_function_margin"},
    "priority": {"label": "High", "confidence": 0.42, "supporting_only": true}
  },
  "decision": {
    "operational_priority": "High",
    "routing_team": "Finance",
    "escalation_required": true,
    "escalation_level": "Human Review",
    "needs_review": false,
    "secondary_intents": [],
    "recommended_action": ["Verify the duplicate or disputed transaction", "Escalate to Finance"],
    "decision_reason": ["..."],
    "decision_source": ["intent_model", "sentiment_model", "business_rule:financial_risk", "priority_model_supporting_only"],
    "ml_supporting_summary": {}
  },
  "resolution": {
    "query": "Charged twice for monthly subscription My card was billed twice today for the same subscription renewal.",
    "normalized_query": "charged twice for monthly subscription my card was billed twice today for the same subscription renewal.",
    "status": "ANSWERED",
    "evidence_decision": "ANSWER",
    "response": "... (Sources: [KB-BILL-001: Duplicate or Double Subscription Charges])",
    "citations": [
      {
        "document_id": "KB-BILL-001",
        "document_title": "Duplicate or Double Subscription Charges",
        "source": "internal_support_kb"
      }
    ],
    "used_document_ids": ["KB-BILL-001"],
    "grounding_confidence": 0.82,
    "abstention_reason": null,
    "latency_ms": 1.6
  }
}
```

---

## 6. Component Integration Diagram

```text
HTTP Client
   ↓
FastAPI Routes (src/api/routes/*) — Pydantic v2 Request Validation
   ↓ (Depends)
TicketService (src/api/services/ticket_service.py)
   ├─→ DecisionEngine (app.state singleton, preloaded at lifespan)
   │      ├─→ Frozen Intent / Sentiment / Priority joblib models + TF-IDF vectorizers
   │      └─→ Deterministic Business Rules -> DecisionOutput
   └─→ RAGPipeline (app.state singleton, retrieval_backend="tfidf" default)
          ├─→ TFIDFRetriever (18 KB docs)
          ├─→ EvidenceAssessor (ANSWER / ABSTAIN / ESCALATE)
          └─→ GroundedGenerator + Citation Validator
   ↓
Typed Pydantic Response (or sanitized 422 / 503 / 500 JSON ErrorResponse)
```

---

## 7. Model Lifecycle & Dependency-Injection Strategy

- **Lifespan Startup (`@asynccontextmanager async def lifespan(app: FastAPI)`):**
  1. Instantiate `DecisionEngine()` and warm it via a public initialization method (`load_models()` if added cleanly, or `predict_ml_signals("warmup", "startup check")` — avoiding direct reliance on private `_load_frozen_models()`). Track `ml_ready`.
  2. Instantiate `RAGPipeline(retrieval_backend="tfidf")` once (never loading `SemanticRetriever` unless explicitly configured via `API_RAG_BACKEND=semantic`). Track `rag_ready`.
  3. Store initialized state on `app.state.registry` (`ModelRegistry`).
  4. **Partial Failure Handling:** Initialize ML and RAG subsystems independently in `try/except` blocks so one subsystem failure sets `ml_ready=False` or `rag_ready=False` cleanly without crashing the process:
     - `/health` returns `503` (`status="degraded"`) whenever either `ml_ready` or `rag_ready` is `False`.
     - `/api/v1/classify` and `/api/v1/decision` require `ml_ready=True` (returning `503` if `False`).
     - `/api/v1/resolve` requires `rag_ready=True` (returning `503` if `False`).
     - `/api/v1/tickets/process` requires both `ml_ready` and `rag_ready` (`503` if either is `False`).
- **Dependency Injection (`src/api/dependencies.py`):**
  - `get_decision_engine(request: Request) -> DecisionEngine` (raises `ServiceNotReadyError` -> `503` if `not ml_ready`)
  - `get_rag_pipeline(request: Request) -> RAGPipeline` (raises `ServiceNotReadyError` -> `503` if `not rag_ready`)
  - `get_ticket_service(...) -> TicketService`
  - `get_audit_logger(request: Request) -> AuditLogger`
  - Tests can use `app.dependency_overrides[...]` to inject mocks without touching frozen `.joblib` files or KB data.

---

## 8. Error-Handling & Audit-Logging Strategy

### Error Handling
- Global FastAPI exception handlers in `src/api/main.py`:
  - `RequestValidationError` -> `422` with structured field error messages (no raw stack traces).
  - `ServiceNotReadyError` (unloaded/failed models or RAG) -> `503 Service Unavailable` (`{"error": "service_unavailable", "detail": "Required subsystem is not ready."}`).
  - Unhandled `Exception` -> logged internally with server logger, returning sanitized `500 Internal Server Error` (`{"error": "internal_server_error", "detail": "An unexpected error occurred."}`) — **zero internal file paths, secrets, or Python tracebacks leaked**.

### Audit Logging (`src/api/services/audit_logger.py`)
- Emits structured, PII-free JSON audit events (`AuditEvent`) for every classification, decision, resolution, and ticket-processing request:
  - `correlation_id` (UUIDv4 or caller-supplied `X-Request-ID`), `timestamp_utc`, `endpoint`, `duration_ms`
  - `intent_label`, `sentiment_label`, `priority_label`
  - `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`
  - `rag_status`, `evidence_decision`, `citation_ids` (`used_document_ids`), `abstention_reason`
- **Privacy Guardrail:** Never logs raw `subject`, `description`, `query`, customer names, emails, secrets, or exception tracebacks.

---

## 9. Testing Strategy (`tests/test_api_*.py`)

Add new API tests using FastAPI `TestClient` (`httpx` is already installed) without modifying any existing `162` tests:
1. **Health & Partial Startup Failures:** Test `GET /health` returns `200` when both `ml_ready` and `rag_ready` are `True`, and `503` (`status="degraded"`) when `ml_ready=False` or `rag_ready=False`.
2. **Model Initialization Failures:** Mock `ModelRegistry` with `ml_ready=False` and assert `/api/v1/classify`, `/api/v1/decision`, and `/api/v1/tickets/process` return `503` with sanitized JSON.
3. **RAG Initialization Failures:** Mock `ModelRegistry` with `rag_ready=False` and assert `/api/v1/resolve` and `/api/v1/tickets/process` return `503` with sanitized JSON (while `/api/v1/classify` can still operate when `ml_ready=True`).
4. **Invalid Client-Supplied Values (`422`):** Test empty/whitespace `description` or `query`, over-length strings, and disallowed extra fields (e.g., client attempting to pass `ml_predictions` to `/api/v1/decision`) return `422`.
5. **Core Functional Integration:** Test `/api/v1/classify`, `/api/v1/decision` (POS outage -> `Critical` + `Immediate Human Escalation`), `/api/v1/resolve` (`ANSWERED` with citations, `ABSTAINED` with `citations=[]`, `ESCALATED` with `citations=[]`), and `/api/v1/tickets/process` using real `DecisionEngine` + `RAGPipeline` fixtures.
6. **Audit Event Generation:** Capture emitted `AuditEvent` records via `caplog` or an injected test sink and verify all required fields (`correlation_id`, `operational_priority`, `routing_team`, `rag_status`, `citation_ids`, `duration_ms`, `timestamp_utc`) are present while raw ticket text/PII is absent.
7. **Sanitized Errors (`500`):** Inject a raising mock service via `app.dependency_overrides` and assert `500` responses contain no Windows/POSIX file paths or Python tracebacks.

---

## 10. Implementation Sequence (Tasks 4.3B–4.3F)

- **Task 4.3B:** Install `fastapi` and `uvicorn` in `.venv` (`D:`), update `requirements.txt`, implement `src/api/config.py`, `src/api/schemas/*`, and `src/api/services/model_registry.py` + `GET /health`.
- **Task 4.3C:** Implement `POST /api/v1/classify` and `POST /api/v1/decision` + unit/integration tests.
- **Task 4.3D:** Implement `POST /api/v1/resolve` preserving RAG citations and abstention + unit/integration tests.
- **Task 4.3E:** Implement `POST /api/v1/tickets/process` (`TicketService`) + end-to-end API tests.
- **Task 4.3F:** API error-handling hardening, OpenAPI schema verification, and final API test/documentation report.

---

## 11. Risks, Limitations, and Recommendations

1. **Missing Web Dependencies:** `fastapi` and `uvicorn` are not yet installed in `.venv`; install into `.venv` on `D:` (keeping `C:` free space safe).
2. **Sentiment Margin vs. Probability:** API docs and schemas must explicitly label `sentiment.score` as a `LinearSVC` decision margin rather than probability.
3. **Priority Model Low Accuracy (`27.17%` test):** API must preserve `DecisionEngine`'s rule precedence and mark ML priority as `supporting_only: true`.
4. **Thread Safety / Concurrency:** `DecisionEngine` and `RAGPipeline` (`TFIDFRetriever`) perform read-only `transform()`/`linear_kernel()` after startup, which is safe across synchronous FastAPI worker threads; keep CPU-bound calls in standard `def` route handlers so FastAPI runs them in its threadpool without blocking the asyncio event loop.
5. **No External API Keys:** Keep local deterministic TF-IDF as the default RAG backend; never auto-load `SemanticRetriever` (`~6.76 s` startup) unless explicitly configured.
