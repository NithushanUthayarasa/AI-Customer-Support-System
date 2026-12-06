# Task 4.4B — Persistent PII-Free Ticket History Store & Analytics API Report

## 1. Objective

Implement a local, persistent, PII-free SQLite ticket outcome store (`TicketHistoryStore` in `src/api/services/history_store.py`) and read-only FastAPI analytics endpoints (`GET /api/v1/analytics/summary` and `GET /api/v1/analytics/tickets`) for the Streamlit dashboard without altering frozen ML, Decision Engine, or RAG behavior.

> **Prototype Storage Notice:** This SQLite store (`data/runtime/ticket_history.db`, gitignored via `data/runtime/`) is **local prototype storage** for single-node development and dashboard analytics — it is **not** enterprise-grade distributed or tamper-proof persistence.

---

## 2. SQLite Design & Schema

`TicketHistoryStore` uses Python's built-in `sqlite3` with a reusable thread-safe connection (`check_same_thread=False`, `threading.Lock`, WAL journal mode) and parameterized SQL queries only.

**Table: `ticket_outcomes`**

| Column | Type | Notes |
|---|---|---|
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Insertion order index (`idx_ticket_outcomes_id_desc`) |
| `correlation_id` | `TEXT NOT NULL` | Request correlation ID |
| `ticket_id` | `TEXT` | Optional caller reference ID |
| `timestamp_utc` | `TEXT NOT NULL` | UTC ISO-8601 timestamp |
| `intent_label` | `TEXT NOT NULL` | Predicted intent |
| `sentiment_label` | `TEXT NOT NULL` | Predicted sentiment |
| `priority_label` | `TEXT NOT NULL` | Supporting-only ML priority |
| `operational_priority` | `TEXT NOT NULL` | Decision Engine priority |
| `routing_team` | `TEXT NOT NULL` | Assigned support team |
| `escalation_required` | `INTEGER NOT NULL` | Boolean (`0`/`1`) |
| `escalation_level` | `TEXT NOT NULL` | Escalation level |
| `needs_review` | `INTEGER NOT NULL` | Boolean (`0`/`1`) |
| `rag_status` | `TEXT NOT NULL` | `ANSWERED` / `ABSTAINED` / `ESCALATED` |
| `citation_document_ids` | `TEXT NOT NULL` | JSON array of KB document IDs |
| `processing_latency_ms` | `REAL NOT NULL` | End-to-end processing time |

---

## 3. Privacy Guarantees

- **Excluded Fields:** `subject`, `description`, raw RAG `query`, `customer_name`, `customer_email`, secrets, and stack traces are **never** accepted by or stored in `ticket_outcomes`.
- Verified directly in `tests/test_api_analytics.py` by inspecting SQLite `PRAGMA table_info` and querying raw SQLite rows after submitting tickets containing synthetic PII.

---

## 4. API Endpoints & Service Integration

- **`GET /api/v1/analytics/summary` (`AnalyticsSummaryResponse`):** Returns `total_tickets`, `intent_counts`, `sentiment_counts`, `priority_counts`, `operational_priority_counts`, `routing_team_counts`, `escalation_count`, `human_review_count`, `rag_status_counts`, `citation_document_counts`, and `average_processing_latency_ms`.
- **`GET /api/v1/analytics/tickets` (`AnalyticsTicketsResponse`):** Accepts `limit` (`1..500`, default `50`) and `order` (`desc`/`asc`, default `desc`), returning `count` and `tickets`. Invalid query params return `422`.
- **`TicketService` Integration:** After `AuditLogger.record(audit_event)`, `TicketService.process_ticket` persists the PII-free outcome via `TicketHistoryStore.insert_outcome(...)`.

---

## 5. Storage Failure Behavior

- If SQLite initialization fails during startup (e.g., corrupted DB file), `app.state.history_store` is set to `None` so `/api/v1/analytics/*` returns `503 Service Unavailable` (without exposing DB paths) while `/health` and `/api/v1/tickets/process` remain operational.
- If `insert_outcome(...)` fails during ticket processing, the error is logged safely and `POST /api/v1/tickets/process` still returns `200 OK`.

---

## 6. Dashboard Integration & Known Limitations

- The upcoming Streamlit dashboard (Tasks 4.4C–4.4D) will consume `GET /api/v1/analytics/summary` and `GET /api/v1/analytics/tickets` over HTTP via FastAPI rather than accessing SQLite directly.
- **Limitations:** Single-file local SQLite (`data/runtime/ticket_history.db`); no multi-instance replication, authentication, or retention pruning yet.
