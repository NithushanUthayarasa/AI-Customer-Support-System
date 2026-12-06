# Task 4.4H — Escalation & ML Review Semantics Improvement Report

**Project:** Neirah AI Customer Support System  
**Date:** 2026-12-06  
**Scope:** Backward-compatible external contract and dashboard/analytics clarification separating business-rule escalation (`escalation_required`) from ML confidence review (`needs_review`).

---

## A. Problem

Previously, two distinct operational conditions shared the same `escalation_level="Human Review"` label:
1. **Business-rule escalation** (`escalation_required=True`, `needs_review=False`) — e.g., duplicate/disputed charges or prolonged unresolved complaints.
2. **Low-confidence ML triage** (`escalation_required=False`, `needs_review=True`) — when ML intent confidence `< 0.55` and no deterministic business rule matched.

Without an explicit discriminator, operators and dashboard views could not easily tell whether `"Human Review"` originated from a business escalation rule or an uncertain ML prediction.

---

## B. Contract

All existing fields are preserved unchanged, and `escalation_reason_type` is added as an explicit derived discriminator:

- **`escalation_required` (`bool`):** Business-rule escalation indicator (`True` for critical outage, financial risk, or prolonged unresolved complaints).
- **`needs_review` (`bool`):** ML confidence review indicator (`True` when ML intent confidence `< 0.55` and no deterministic domain rule matched).
- **`escalation_level` (`str`):** Existing operational level preserved (`"Immediate Human Escalation"`, `"Human Review"`, `"Standard Queue"`).
- **`escalation_reason_type` (`Literal["BUSINESS_ESCALATION", "ML_CONFIDENCE_REVIEW", "NONE"]`):**
  - `escalation_required=True` -> `"BUSINESS_ESCALATION"` (prioritized if both `escalation_required` and `needs_review` are `True`, while preserving both booleans)
  - `escalation_required=False` and `needs_review=True` -> `"ML_CONFIDENCE_REVIEW"`
  - `escalation_required=False` and `needs_review=False` -> `"NONE"`

---

## C. Implementation

1. **Decision Layer (`src/decision/decision_schemas.py`, `src/decision/decision_engine.py`):**
   - Added `ESCALATION_REASON_BUSINESS`, `ESCALATION_REASON_ML_REVIEW`, `ESCALATION_REASON_NONE`, `CANONICAL_ESCALATION_REASON_TYPES`, and `derive_escalation_reason_type()`.
   - Added `escalation_reason_type` to `DecisionOutput` and populated it in `DecisionEngine.decide()`.
2. **API Schemas, Audit & Orchestration (`src/api/schemas/decision.py`, `src/api/schemas/analytics.py`, `src/api/services/audit_logger.py`, `src/api/services/ticket_service.py`):**
   - Added `escalation_reason_type` to `DecisionResponse`, `TicketHistoryRecord`, and `AuditEvent`.
   - Added `business_escalation_count`, `ml_confidence_review_count`, and `escalation_reason_counts` to `AnalyticsSummaryResponse` while keeping `escalation_count` and `human_review_count` for backward compatibility.
3. **SQLite History Store (`src/api/services/history_store.py`):**
   - Added `escalation_reason_type TEXT NOT NULL DEFAULT 'NONE'` to `ticket_outcomes` with safe `ALTER TABLE` backward-compatible migration in `initialize()` (never deleting or rewriting existing historical rows).
   - `get_recent_tickets()` and `get_summary()` derive `escalation_reason_type` cleanly for legacy rows and return canonical `escalation_reason_counts`.
4. **Dashboard (`src/dashboard/data_loaders.py`, `src/dashboard/views/routing.py`, `src/dashboard/views/ticket_submit.py`):**
   - Added `escalation_reason_type` to `ALLOWED_TICKET_FIELDS`, exported `CANONICAL_ESCALATION_REASON_TYPES` and `ESCALATION_REASON_DISPLAY_LABELS`, and updated `load_summary()`.
   - Updated `routing.py` (`build_escalation_breakdown_df()` + `render_routing_tab()`) and `ticket_submit.py` (`format_ticket_result()` + display).
5. **Documentation (`docs/api.md`):**
   - Documented `escalation_required`, `needs_review`, and `escalation_reason_type` (explicitly noting `ML_CONFIDENCE_REVIEW != BUSINESS_ESCALATION`).

---

## D. Dashboard

In **Routing & Escalation (`src/dashboard/views/routing.py`)**:
- Top metrics separate **Business Escalations** (`escalation_required=True`), **ML Confidence Reviews (Only)** (`escalation_required=False, needs_review=True`), and **Total Needs-Review Flags** (`needs_review=True`), with an explicit caption noting they are independent signals and not additive when both are `True`.
- **Escalation & Review Semantics Breakdown** table displays human-readable labels (`Business Escalation`, `ML Confidence Review`, `No Escalation`) with canonical zero-count preservation, separate from **Operational Escalation Level** (`Immediate Human Escalation`, `Human Review`, `Standard Queue`).
- **Ticket Processing (`src/dashboard/views/ticket_submit.py`)** surfaces `Escalation Reason Type` alongside `Escalation Required`, `Escalation Level`, and `Human Review (needs_review)`.

---

## E. API Compatibility

- Additive-only changes: `escalation_required`, `escalation_level`, `needs_review`, `escalation_count`, and `human_review_count` remain present with unchanged types and semantics.
- Both `POST /api/v1/decision` and `POST /api/v1/tickets/process` return identical `escalation_required`, `escalation_level`, `needs_review`, and `escalation_reason_type` for the same input.
- Existing `422` validation, `503` unavailable dependency, and sanitized `500` error handling remain intact.

---

## F. Test Cases

- `tests/test_decision_engine.py` (`test_13_escalation_reason_type_semantics_contract`):
  - Billing duplicate charge + prolonged no response -> `escalation_required=True`, `escalation_reason_type="BUSINESS_ESCALATION"`, `routing_team="Finance"`, `operational_priority="High"`.
  - Critical POS outage -> `escalation_required=True`, `escalation_reason_type="BUSINESS_ESCALATION"`, `routing_team="Technical Support"`, `operational_priority="Critical"`.
  - Controlled low-confidence ML case -> `escalation_required=False`, `needs_review=True`, `escalation_level="Human Review"`, `escalation_reason_type="ML_CONFIDENCE_REVIEW"`.
  - Normal general inquiry -> `escalation_required=False`, `needs_review=False`, `escalation_reason_type="NONE"`.
  - Both booleans `True` -> `derive_escalation_reason_type(True, True) == "BUSINESS_ESCALATION"`.
- `tests/test_api_analytics.py` (`test_09_escalation_reason_type_api_consistency_and_legacy_db_migration`):
  - Legacy SQLite DB without `escalation_reason_type` column migrates safely and preserves existing rows.
  - `/api/v1/decision` and `/api/v1/tickets/process` agree on all escalation fields.
  - `/api/v1/analytics/summary` returns `business_escalation_count`, `ml_confidence_review_count`, and `escalation_reason_counts`.
- `tests/test_api_decision.py`: Updated `EXPECTED_DECISION_KEYS` for `escalation_reason_type`.
- `tests/test_dashboard_ui.py` (`test_06_dashboard_separates_business_escalation_and_ml_review`):
  - Verifies `build_escalation_breakdown_df()` separates `Business Escalation`, `ML Confidence Review`, and `No Escalation`, including zero-count cases, and `format_ticket_result()` surfaces `escalation_reason_type`.

---

## G. Test Results

- **Targeted suites** (`test_decision_engine.py`, `test_api_analytics.py`, `test_api_decision.py`, `test_api_tickets.py`, `test_api_integration.py`, `test_dashboard_data.py`, `test_dashboard_ui.py`): **`58 passed in 6.31s`** (0 failed, 0 skipped).
- **Full pytest suite** (`.\.venv\Scripts\python.exe -m pytest -q`, `HF_HOME=D:\huggingface_cache`, `HF_HUB_OFFLINE=1`): **`226 passed in 55.43s`** (0 failed, 0 skipped).

---

## H. Regression Verification

- **ML artifacts unchanged:** Yes (no `.joblib` files or training data touched).
- **RAG unchanged:** Yes (all RAG retrieval, evidence gating, generation, and citation tests pass unchanged).
- **Priority logic unchanged:** Yes (operational priority rules untouched).
- **Routing unchanged:** Yes (`INTENT_TO_TEAM` mappings untouched from Task 4.4G).
- **Existing escalation rules unchanged:** Yes (`escalation_required`, `escalation_level`, and `needs_review` rules untouched; only additive semantic discriminator `escalation_reason_type` added).
