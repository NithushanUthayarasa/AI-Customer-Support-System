# Task 4.4G — Runtime Analytics, Routing & Dashboard Fix Report

**Project:** Neirah AI Customer Support System  
**Date:** 2026-12-06  
**Scope:** Implementation and verification of confirmed backend, analytics, dashboard, and routing contract fixes identified in Task 4.4F.

---

## A. Changes Implemented

1. **Backend History Store (`src/api/services/history_store.py`):**
   - Added canonical ordered category tuples (`CANONICAL_INTENTS`, `CANONICAL_SENTIMENTS`, `CANONICAL_PRIORITIES`, `CANONICAL_OPERATIONAL_PRIORITIES`, `CANONICAL_ROUTING_TEAMS`) and `_with_canonical_counts()`.
   - Added `idx_ticket_outcomes_correlation_id` index and idempotent duplicate `correlation_id` protection in `insert_outcome()`.
   - Updated `get_summary()` to return all canonical category keys with `0` when absent.
2. **Decision Routing Contract (`src/decision/decision_schemas.py`, `src/decision/decision_engine.py`):**
   - Updated `INTENT_TO_TEAM["General"]` and the fallback default in `DecisionEngine.decide()` from `"General Support"` to `"Customer Support"`.
3. **Dashboard Data & Views (`src/dashboard/data_loaders.py`, `src/dashboard/views/overview.py`, `src/dashboard/views/classification.py`, `src/dashboard/views/routing.py`):**
   - Exported canonical ordered category constants and `reindex_category_counts()` in `data_loaders.py`.
   - Updated `_dict_to_chart_df()` in `overview.py`, `build_classification_count_tables()` in `classification.py`, and `build_routing_chart_dfs()` + `ROUTING_MAPPING_REFERENCE` in `routing.py` to defensively preserve zero-count canonical categories and reflect `General -> Customer Support`.
4. **Tests (`tests/conftest.py`, `tests/test_api_analytics.py`, `tests/test_decision_engine.py`, `tests/test_dashboard_ui.py`):**
   - Added `tests/conftest.py` autouse fixture isolating `DEFAULT_HISTORY_DB_PATH` to `tmp_path`.
   - Updated `General Support` assertions to `Customer Support` in `test_decision_engine.py`.
   - Added regression tests for idempotency, test isolation, canonical zero-count API responses, `General -> Customer Support` routing, and dashboard zero-count rendering.

---

## B. History Store

- **Duplicate Prevention:** `insert_outcome()` checks `SELECT 1 FROM ticket_outcomes WHERE correlation_id = ? LIMIT 1` inside `self._lock` before inserting. Reprocessing the same `correlation_id` is an idempotent no-op returning `True`.
- **Correlation ID Behavior:** Distinct `correlation_id` values insert separate rows. If `correlation_id` is absent or empty, `insert_outcome()` generates a fallback `uuid4()` string.
- **Test Isolation:** `tests/conftest.py` patches `DEFAULT_HISTORY_DB_PATH` in both `src.api.services.history_store` and `src.api.main` to `tmp_path / "isolated_ticket_history.db"` for every pytest test, preventing tests from writing to `data/runtime/ticket_history.db`.
- **Schema Migration:** No destructive schema migration was required. Added `CREATE INDEX IF NOT EXISTS idx_ticket_outcomes_correlation_id ON ticket_outcomes (correlation_id);` safely without altering or deleting any existing rows in `data/runtime/ticket_history.db`.

---

## C. Analytics Contract

`GET /api/v1/analytics/summary` now guarantees all canonical keys (with `0` when absent):
- **`intent_counts`:** `Billing`, `Technical`, `Account`, `Service`, `General`
- **`sentiment_counts`:** `Positive`, `Neutral`, `Negative`
- **`priority_counts` (ML supporting-only):** `Low`, `Medium`, `High`, `Critical`
- **`operational_priority_counts`:** `Low`, `Medium`, `High`, `Critical`
- **`routing_team_counts`:** `Finance`, `Technical Support`, `Account Support`, `Service Operations`, `Customer Support`

Verified on a clean temporary database (`GET /api/v1/analytics/summary`): all 5 dictionaries returned their complete canonical key sets initialized to `0`.

---

## D. Dashboard

`src/dashboard/data_loaders.py` defines `reindex_category_counts(counts, canonical)`, which is called by:
- `src/dashboard/views/overview.py` (`_dict_to_chart_df`) for Intent, Sentiment, ML Priority, and Routing Team bar charts.
- `src/dashboard/views/classification.py` (`build_classification_count_tables`) for Intent, Sentiment, and ML Priority tables.
- `src/dashboard/views/routing.py` (`build_routing_chart_dfs`) for Routing Team and Operational Priority bar charts.

Zero-count categories (`General`, `Positive`, `Low`, `Customer Support`) remain visible in canonical order without fabricating ticket rows.

---

## E. Routing

- Active contract: `INTENT_TO_TEAM["General"] == "Customer Support"` (`src/decision/decision_schemas.py`, `src/decision/decision_engine.py`, `src/dashboard/views/routing.py`).
- **Verification:**
  - Product-info General query (`"Which product is best for my small business requirements?"`) routed to `routing_team="Customer Support"`, `operational_priority="Low"`, `escalation_required=False` via both `DecisionEngine.predict_and_decide()` and `POST /api/v1/tickets/process`.
  - Support-hours query (`"What are your customer support hours?"`) still predicted `Technical` (`0.9117`) -> `"Technical Support"` because the frozen ML Intent model classifies non-template General queries as `Technical` and `GENERAL_INFO_PATTERNS` only covers product-recommendation/info phrases (known model/rule scope limitation preserved without modifying ML models or classification rules).

---

## F. Regression Tests

- `tests/conftest.py`: `_isolate_default_history_db` (autouse test DB isolation).
- `tests/test_api_analytics.py`:
  - Updated `test_01_history_store_init_empty_insert_and_aggregation` for canonical zero-count keys.
  - Added `test_07_history_store_idempotent_correlation_id_and_test_isolation`.
  - Added `test_08_analytics_summary_canonical_zero_counts_and_general_routing`.
- `tests/test_decision_engine.py`: Updated `test_3_normal_product_inquiry`, `test_10_hardened_general_info_and_technical_guard`, and `test_12_paraphrased_assessment_scenarios` to assert `"Customer Support"`.
- `tests/test_dashboard_ui.py`: Added `test_05_dashboard_charts_and_tables_preserve_zero_count_canonical_categories`.

---

## G. Test Results

- **Targeted suites** (`test_api_analytics.py`, `test_decision_engine.py`, `test_dashboard_ui.py`, `test_api_tickets.py`, `test_api_integration.py`): **`40 passed in 9.09s`** (0 failed, 0 skipped).
- **Full pytest suite** (`.\.venv\Scripts\python.exe -m pytest -q`, `HF_HOME=D:\huggingface_cache`, `HF_HUB_OFFLINE=1`): **`223 passed in 45.48s`** (0 failed, 0 skipped).

---

## H. Regression Verification

- **ML artifacts changed:** No (`.joblib` models and preprocessing untouched).
- **RAG behavior changed:** No (TF-IDF/semantic retrievers, evidence gating, grounded generation, citations, and abstention untouched; all RAG tests pass).
- **DecisionEngine priority behavior changed:** No (operational priority rules untouched).
- **Escalation behavior changed:** No (`escalation_required`, `escalation_level`, and `needs_review` logic untouched).
