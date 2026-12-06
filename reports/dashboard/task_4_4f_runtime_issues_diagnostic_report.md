# Task 4.4F — Runtime Issues Diagnostic Report (Read-Only Audit)

**Project:** Neirah AI Customer Support System  
**Date:** 2026-12-06  
**Scope:** Read-only root-cause diagnostic audit across `data/runtime/ticket_history.db`, FastAPI analytics/ticket services, Decision Engine, ML inference, RAG pipeline, and Streamlit dashboard. No production code, model artifacts, rules, or database rows were modified.

---

## A. Executive Summary

1. **Analytics & Category Completeness:** In `data/runtime/ticket_history.db` (`95` total rows, `0` NULL/empty labels), every `GROUP BY` column (`intent_label`, `sentiment_label`, `priority_label`, `operational_priority`, `routing_team`, `rag_status`) sums to `95` (`total_tickets=95`). There is **no SQLite aggregation bug** causing mismatched totals. However:
   - **Confirmed Bug (Test Pollution / Duplicate Inserts):** `ticket_outcomes` contains `12` duplicate `correlation_id` rows (`audit-corr-123` × 7, `req-e2e-001` × 7) and `TKT-1001` × 7 because tests or repeated runs wrote to `DEFAULT_HISTORY_DB_PATH` and `ticket_outcomes` has no `UNIQUE` constraint on `correlation_id`.
   - **Confirmed Bug (Zero-Count Category Omission):** `TicketHistoryStore.get_summary()` uses SQL `GROUP BY` (omitting categories with `0` rows), and `src/dashboard/views/overview.py` (`_dict_to_chart_df`) and `classification.py` render only keys present in the API response without reindexing to canonical category lists. Because `General` (`0` rows) and `Positive` (`0` rows) are absent from `ticket_history.db`, charts and tables drop them completely.
   - **Needs Further Investigation (User-Observed `60` vs `91` Intent Mismatch):** Cannot be reproduced in the current database (`95/95` across all columns) or in `history_store.py` / `overview.py` / `classification.py` (no per-field filtering or post-API slicing exists). Most likely a UI/visual misread (e.g., `Technical 60` misread as `29`, where `11+13+7+60=91`), or an earlier browser screenshot during active submissions.
2. **Routing Discrepancy (Confirmed Bug / Requirement Mismatch):** `INTENT_TO_TEAM` in `src/decision/decision_schemas.py` and `ROUTING_MAPPING_REFERENCE` in `src/dashboard/views/routing.py` map `"General": "General Support"`, whereas the assessment requirement expects `General -> Customer Support`.
3. **Escalation Semantics (Intentional Two-Axis Design + Confirmed UI/Label Ambiguity):** `escalation_required` (business-rule escalation) and `needs_review` (low ML intent confidence `< 0.55` without deterministic rule match) intentionally represent separate concepts, **but** `DecisionEngine.decide()` (`src/decision/decision_engine.py:240-241`) reuses `escalation_level = "Human Review"` for both `(escalation_required=True, needs_review=False)` (`34` rows) and `(escalation_required=False, needs_review=True)` (`14` rows), creating semantic confusion.
4. **Classification Quality (Model & Dataset Limitation, NOT an Inference Bug):** Direct `DecisionEngine`, `/api/v1/classify`, `/api/v1/decision`, and `/api/v1/tickets/process` produce **100% identical** preprocessing (`build_model_text`), artifact hashes, and predictions. Misclassification of natural-language `General` queries and `"I was charged twice..."` as `Technical` is a **model/dataset limitation** (`Technical` = `61.75%` of weak-supervision training data; `General` = `5.60%` narrow template phrases; `Positive` = `79/4000` records, `0.3077` test recall).
5. **RAG Runtime Behavior (Expected Abstention + Known TF-IDF Vocabulary Limitation):** Grounded answering, OOV abstention (`unsupported_concepts_oov`), and multi-document conflict escalation (`ambiguous_or_conflicting_evidence`) behave as designed. Sensitivity to phrasing (e.g., `"POS outage - payments blocked..."` abstaining vs `"POS system failure..."` answering `KB-TECH-001`) is a known **TF-IDF vocabulary / 18-doc KB coverage limitation**, not an API bug.

---

## B. Analytics Findings

| Issue | Observed Behavior | Expected Behavior | Root Cause | Affected Component | Severity |
|---|---|---|---|---|---|
| Zero-count categories omitted | `General` and `Positive` do not appear in Overview charts or Classification tables | All canonical categories shown (with `0` when absent) | `GROUP BY` in `history_store.py` returns only non-zero groups; `overview.py` & `classification.py` do not reindex against canonical category lists | `src/api/services/history_store.py`, `src/dashboard/views/overview.py`, `src/dashboard/views/classification.py` | Medium |
| Duplicate `correlation_id` / test pollution | `95` rows include `audit-corr-123` (×7), `req-e2e-001` (×7), `TKT-1001` (×7) | Unique `correlation_id` per processed ticket; tests isolated from `data/runtime/` | `ticket_outcomes` has no `UNIQUE(correlation_id)` constraint; earlier runs/tests hit `DEFAULT_HISTORY_DB_PATH` | `src/api/services/history_store.py` | Medium |
| Intent sum `60` vs Sentiment/Priority `91` | Reported by user (`11+13+7+29=60` vs `91`) | All category distributions sum to `total_tickets` | **Not reproducible** in `ticket_history.db` (`95/95` in all columns, `0` NULLs/empties) or code (no filters/limits on `summary`). Likely visual misread (`Technical 60` vs `29`) or mid-run snapshot | N/A (Needs Further Investigation if seen again) | Low |

---

## C. Category Completeness Findings

Canonical required categories vs. current `data/runtime/ticket_history.db` (`n = 95`):

- **Intent (`Billing`, `Technical`, `Account`, `Service`, `General`):**
  - Model `classes_`: `['Account', 'Billing', 'General', 'Service', 'Technical']` (all 5 exist).
  - SQLite counts: `Account: 12`, `Billing: 14`, `Service: 7`, `Technical: 62`, **`General: 0`**.
  - **Why `General` is missing:** Genuinely `0` rows in SQLite (no runtime ticket hit `General`), **amplified by** SQL `GROUP BY` + frontend omission of zero-count keys.
- **Sentiment (`Positive`, `Neutral`, `Negative`):**
  - Model `classes_`: `['Negative', 'Neutral', 'Positive']` (all 3 exist).
  - SQLite counts: `Negative: 16`, `Neutral: 79`, **`Positive: 0`**.
  - **Why `Positive` is missing:** Genuinely `0` rows in SQLite (runtime tickets were problem/outage/billing complaints + `LinearSVC` has `0.3077` `Positive` recall), **amplified by** SQL `GROUP BY` + frontend omission of zero-count keys.
- **Operational Priority (`Low`, `Medium`, `High`, `Critical`):**
  - SQLite `operational_priority`: `Critical: 10`, `High: 34`, `Medium: 51`, **`Low: 0`**.
  - **Why `Low` is missing:** `DecisionEngine` assigns `operational_priority = "Low"` **only** when `effective_intent == "General"` and no outage/financial/prolonged rules fire (`src/decision/decision_engine.py:220-221`). With `General: 0`, `Low` is genuinely `0`.
  - Meanwhile, ML supporting `priority_label` has `Critical: 29`, `High: 32`, `Low: 12`, `Medium: 22` (`sum = 95`).

---

## D. Routing Findings

- **Current Implementation (`src/decision/decision_schemas.py:13-19` & `src/dashboard/views/routing.py:11-17`):**
  - `Billing -> Finance`
  - `Technical -> Technical Support`
  - `Account -> Account Support`
  - `Service -> Service Operations`
  - `General -> General Support`
- **Confirmed Requirement/Implementation Discrepancy:** The assessment specification requires `General -> Customer Support`, whereas `INTENT_TO_TEAM` and `ROUTING_MAPPING_REFERENCE` currently use `General Support`.
- **Why `Customer Support` is absent in runtime telemetry:** (1) `INTENT_TO_TEAM["General"]` is `"General Support"`, not `"Customer Support"`, and (2) `General` has `0` runtime rows in `ticket_history.db`.

---

## E. Escalation Contract Findings

Truth table derived from `src/decision/decision_engine.py:178-243` and observed SQLite counts (`n = 95`):

| `escalation_required` | `escalation_level` | `needs_review` | DB Count | Contract Meaning |
|---|---|---|---:|---|
| `True` | `"Immediate Human Escalation"` | `False` | 10 | Critical outage rule matched (`critical_hits`). Immediate escalation; `needs_review` bypassed (`deterministic_domain_matched=True`). |
| `True` | `"Human Review"` | `False` | 34 | Financial risk or prolonged unresolved rule matched (`financial_hits` / `prolonged_hits`). Business-rule escalation (`escalation_required=True`); `needs_review=False` because `deterministic_domain_matched=True` or `intent_conf >= 0.55`. |
| `False` | `"Human Review"` | `True` | 14 | No business rule matched (`escalation_required=False`), but ML `intent_conf < 0.55` (`needs_review=True`). Line 241 upgrades `escalation_level` to `"Human Review"` for triage. |
| `False` | `"Standard Queue"` | `False` | 37 | No business rule matched and `intent_conf >= 0.55` (or deterministic `service_cancellation`/`general_info` rule matched). |

**Contract Assessment:** `escalation_required` (business-rule escalation) and `needs_review` (low-confidence ML triage) are intentionally separate concepts, **not** a bug in the boolean flags. However, reusing the exact string `escalation_level = "Human Review"` for both `(True, False)` and `(False, True)` creates a **confirmed semantic ambiguity** in logs and dashboard tables.

---

## F. Classification Findings

End-to-end comparison across Direct `DecisionEngine`, `/api/v1/classify`, `/api/v1/decision`, and `/api/v1/tickets/process` confirmed **zero implementation or integration bugs**:
- All 4 paths use `build_model_text(subject, description)` (`preprocess(subject) + " [SEP] " + preprocess(description)`), `Ticket Type` does not enter inference, and all paths load the exact same frozen `joblib` artifacts (`intent_model.joblib` SHA256 prefix `dbb84e5c03f0139c`, `sentiment_model.joblib` `2bef03daa8ec4b23`, `priority_model.joblib` `f6b1f3408b32391c`).
- **Confirmed Model & Dataset Limitations (`reports/ml/final_model_selection.json`):**
  - **Intent (`LogisticRegression`, Word TF-IDF `(1,2)`):** Trained on weak-supervision labels where `Technical` is `61.75%` of the dataset and `General` is `5.60%` (narrow product-info templates). Natural-language `General` queries (`"What are your customer support hours..."` -> `Technical 0.9152`; `"difference between starter and business plans"` -> `Technical 0.7928`) and `"I was charged twice..."` (`Technical 0.7428`, safely overridden to `Billing -> Finance` by `financial_risk` rule) fall back to the `Technical` majority class. Meanwhile, `"Can you recommend a product..."` predicts `General 0.9927`.
  - **Sentiment (`LinearSVC`, Char TF-IDF `(3,5)`):** Only `79/4000` `Positive` training/eval records (`positive_recall = 0.3077`), though explicit praise (`"Thank you so much! Everything is working great..."`) correctly predicts `Positive` (`margin=2.9459`).
  - **Priority (`LogisticRegression`):** `macro_f1 = 0.2686` (near-random, intentionally `supporting_only=True`).

---

## G. RAG Findings

Direct `RAGPipeline` diagnostic across 5 representative cases:

| Case | Top Retrieved Doc (Score) | Evidence Decision | RAG Status | Citations | Grounding Conf | Classification |
|---|---|---|---|---|---|---|
| Known answerable (`Password reset...`) | `KB-ACCT-001` (`0.2324`) | `ANSWER` | `ANSWERED` | `['KB-ACCT-001']` | `0.9833` | **Correct Answer** |
| Unsupported (`Mars shipping...`) | `KB-SERV-003` (`0.0851`) | `ABSTAIN` | `ABSTAINED` (`unsupported_concepts_oov`) | `[]` | `0.0` | **Correct Abstention** |
| Ambiguous/conflicting (`cancelled enterprise hardware warranty... billing`) | `KB-BILL-003` (`0.1054`), `KB-BILL-001` (`0.0922`) | `ESCALATE` | `ESCALATED` (`ambiguous_or_conflicting_evidence`) | `[]` | `0.0` | **Correct Escalation** |
| Billing (`I was charged twice...`) | `KB-BILL-001` (`0.1930`) | `ANSWER` | `ANSWERED` | `['KB-BILL-001']` | `0.8447` | **Correct Answer** |
| POS outage (`POS system failure Our POS system stopped working...`) | `KB-TECH-001` (`0.2488`) | `ANSWER` | `ANSWERED` | `['KB-TECH-001']` | `0.8671` | **Correct Answer** |

**Known System/KB Limitation:** When phrased with out-of-KB words such as `"POS outage - payments blocked..."`, TF-IDF OOV gating (`unsupported_concepts_oov`) returns `ABSTAINED` despite `KB-TECH-001` (`0.2811`) ranking #1. Similarly, `"difference between your starter and business plans"` escalates (`ambiguous_or_conflicting_evidence`) between `KB-GEN-001` and `KB-GEN-002`. These reflect TF-IDF lexical matching and strict OOV gating over an 18-document KB, not software bugs.

---

## H. Evaluation vs. Runtime

Runtime behavior is **consistent** with the frozen evaluation artifacts in `reports/ml/final_model_selection.json` and `reports/rag/`:
- **Intent:** High held-out accuracy (`0.9967`, `macro_f1=0.9955`) reflects weak-supervision policy reproduction on in-distribution templates; OOD/natural phrasing degradation toward `Technical` (`61.75%`) is explicitly documented in `limitations`.
- **Sentiment:** `positive_recall=0.3077` (`79` total `Positive` examples) explains rare `Positive` predictions on mixed/neutral intake.
- **Priority:** `macro_f1=0.2686` is consistent with its `supporting_only` role.
- **RAG:** TF-IDF production retriever (`recall@1=0.8545`, `mrr=0.9060`, `mean_ms=0.6666`) and held-out generation (`grounded_response_rate=1.0`, `citation_validity_rate=1.0`, `correct_abstention_rate=0.8889`) match observed runtime grounding and conservative abstention.

---

## I. Automated Test Suite Results

Full suite executed in `.venv` (`HF_HOME=D:\huggingface_cache`, `HF_HUB_OFFLINE=1`):
- Command: `.\.venv\Scripts\python.exe -m pytest -q`
- **Total:** `220` | **Passed:** `220` | **Failed:** `0` | **Skipped:** `0` (`83.01s`)

---

## J. Recommended Fix Plan (Prioritized — Not Implemented Here)

1. **Confirmed Backend Bugs:**
   - Add `UNIQUE(correlation_id)` (or `INSERT OR IGNORE` / idempotency guard) to `ticket_outcomes` in `src/api/services/history_store.py`, and ensure all tests use isolated `tmp_path` DBs.
   - Return all canonical zero-count keys in `TicketHistoryStore.get_summary()` (or document canonical key completion in the analytics schema).
2. **Dashboard Bugs:**
   - Reindex `intent_counts`, `sentiment_counts`, `priority_counts`, `operational_priority_counts`, and `routing_team_counts` against canonical ordered lists in `overview.py`, `classification.py`, and `routing.py` so zero-count categories (`General`, `Positive`, `Low`, `Customer Support`) remain visible.
3. **Decision / Escalation Contract Fixes:**
   - Update `INTENT_TO_TEAM["General"]` in `src/decision/decision_schemas.py` and `ROUTING_MAPPING_REFERENCE` in `src/dashboard/views/routing.py` from `"General Support"` to `"Customer Support"`.
   - Differentiate `escalation_level` for low-confidence ML triage (e.g., `"ML Confidence Review"` vs `"Human Review"` for business-rule escalation) or document the two-axis contract explicitly in the UI.
4. **Classification Improvements (Future ML Iteration):**
   - Expand human-validated training data for `General` (hours, contact, pricing/plans, general inquiries), `Billing` paraphrases (`charged twice`), and `Positive` sentiment to reduce `Technical` majority-class bias (`61.75%`).
5. **RAG Improvements (Future Iteration):**
   - Expand KB synonyms/vocabulary (e.g., `outage`, `blocked`, `plan comparison`) or evaluate the existing `MiniLM + FAISS` semantic retriever (`recall@1=0.9273`, `recall@3=1.0`) for production promotion while preserving strict grounding/abstention.
6. **Additional Tests:**
   - Add regression tests verifying canonical zero-count keys in dashboard charts, `General -> Customer Support` routing, and `correlation_id` uniqueness in `TicketHistoryStore`.
