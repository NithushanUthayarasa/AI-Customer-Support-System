# Task 4.3E — End-to-End Ticket Processing API Report

## 1. Objective & Architecture

Implement `POST /api/v1/tickets/process` (`src/api/routes/tickets.py`) to integrate frozen ML classification, the deterministic Decision Engine, the TF-IDF RAG resolution pipeline, and PII-free structured audit logging into a single FastAPI workflow without modifying any frozen ML, Decision Engine, or RAG internals.

```text
POST /api/v1/tickets/process (TicketProcessRequest)
  ↓
Pydantic Request Validation (subject, non-blank description, optional ticket_id; extra="forbid")
  ↓
TicketService.process_ticket(...)
  ├─ 1. DecisionService.decide(subject, description)
  │      └─ Single pass: DecisionEngine.predict_and_decide(...) -> ML signals + DecisionOutput
  ├─ 2. RAG Query Construction (subject + description)
  ├─ 3. RAGService.resolve(rag_query)
  │      └─ Pre-initialized TF-IDF RAGPipeline.resolve(...) -> GenerationResult + Citations
  └─ 4. AuditLogger.record(AuditEvent) -> PII-free structured JSON event
  ↓
TicketProcessResponse (200 OK | 422 Validation | 503 Unavailable | 500 Sanitized)
```

---

## 2. Files Created & Modified

- **Created:**
  - `src/api/schemas/ticket.py` (`TicketProcessRequest`, `TicketProcessResponse`)
  - `src/api/services/audit_logger.py` (`AuditEvent`, `AuditLogger`)
  - `src/api/services/ticket_service.py` (`TicketService`)
  - `src/api/routes/tickets.py` (`POST /api/v1/tickets/process`)
  - `tests/test_api_tickets.py` (11 end-to-end, safety, and audit-logging tests)
- **Modified:**
  - `src/api/dependencies.py` (`get_audit_logger`, `get_ticket_service`)
  - `src/api/main.py` (initializes `AuditLogger` in `lifespan`, mounts `tickets_router`)
  - `src/api/routes/__init__.py`, `src/api/schemas/__init__.py`, `src/api/services/__init__.py`

---

## 3. Schemas & Workflow

- **Request (`TicketProcessRequest`, `extra="forbid"`):** `subject` (`str`, default `""`, max `300`), `description` (`str`, required non-blank, max `5000`), `ticket_id` (`str | None`, optional).
- **Response (`TicketProcessResponse`, `extra="forbid"`):** `ticket_id`, `correlation_id`, `classification` (`ClassifyResponse`), `decision` (`DecisionResponse`), `resolution` (`ResolveResponse`), `processing_latency_ms`.
- **No Per-Request Reloading:** `TicketService` reuses the `DecisionEngine` and `RAGPipeline` (`retrieval_backend="tfidf"`) initialized once during FastAPI `lifespan` startup.

---

## 4. Audit Logging Design & Storage Limitations

`AuditLogger` (`src/api/services/audit_logger.py`) emits structured `AuditEvent` JSON records containing:
- `correlation_id`, `timestamp_utc`, `event_type`, `endpoint`, `processing_outcome`
- `intent_label`, `sentiment_label`, `priority_label`
- `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`
- `rag_status`, `citation_document_ids`, `processing_latency_ms`

**Privacy & Error Safety:**
- Raw `subject`, `description`, `query`, customer names, emails, secrets, and exception tracebacks are **never** logged.
- `AuditLogger.record(...)` wraps emission in `try/except` so logging failures never crash ticket processing.

**Storage Limitations:**
- `AuditLogger` writes JSON lines to Python's `api.audit` logger and retains up to `500` recent events in a process-local in-memory `deque`. This is **not** persistent, distributed, or tamper-proof storage; production deployments must attach a persistent log collector or SIEM sink.

---

## 5. Error Handling

- `422 Unprocessable Entity`: Empty, whitespace-only, missing `description`, or disallowed extra fields.
- `503 Service Unavailable`: Raised by `get_decision_engine` / `get_rag_pipeline` when either ML or RAG failed startup initialization.
- `500 Internal Server Error`: Global handler returns sanitized `ErrorResponse` (`{"error": "internal_server_error", "detail": "An unexpected error occurred."}`) with zero paths or tracebacks.
- `200 OK`: Returned for valid processed tickets, including `ABSTAINED` and `ESCALATED` RAG outcomes.

---

## 6. Test Coverage & Verification

`tests/test_api_tickets.py` covers:
- End-to-end ticket processing, duplicate-charge billing routing, and critical POS outage escalation
- RAG abstention (`ABSTAINED`) and escalation (`ESCALATED`) returning `200` with `citations=[]`
- ML unavailable (`503`), RAG unavailable (`503`), invalid/whitespace/extra inputs (`422`), and sanitized `500` errors
- Audit event creation, PII/raw-text exclusion, safe logger failure handling, and zero per-request `joblib.load` calls

---

## 7. Known Limitations

1. Audit logs are process-local in-memory + standard Python logger (`api.audit`) without persistent or tamper-evident storage.
2. Synchronous single-ticket execution (`POST /api/v1/tickets/process`); batch processing is not implemented.
3. `DecisionEngine` and `RAGPipeline` remain bound to the frozen ML models, 18-document KB, and TF-IDF default backend.
