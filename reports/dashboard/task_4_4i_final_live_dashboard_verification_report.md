# Task 4.4I — Final Live Dashboard & System Verification Report

**Project:** Neirah AI Customer Support System  
**Date:** 2026-12-06  
**Scope:** Final end-to-end live verification across FastAPI (`http://127.0.0.1:8000`), Streamlit (`http://localhost:8501`), Decision Engine, ML classifiers, RAG pipeline, and SQLite runtime analytics.

---

## A. Environment

- **Python:** `3.13.5` (`.venv`)
- **FastAPI:** `0.165.2` (`uvicorn src.api.main:app --host 127.0.0.1 --port 8000`)
- **Streamlit:** `1.45.1` (`streamlit run src/dashboard/app.py --server.headless true`)
- **RAG Backend:** `tfidf` (production default)
- **KB Document Count:** `18`
- **Model Readiness:** `app_ready=True`, `ml_ready=True`, `rag_ready=True`

---

## B. API Verification

All 7 endpoints were verified via live HTTP requests against `http://127.0.0.1:8000` (plus `422` validation on empty input):

| Endpoint | Status | Result |
|---|---:|---|
| `/health` | 200 | `status="ok"`, `app_ready=True`, `ml_ready=True`, `rag_ready=True`, `rag_backend="tfidf"`, `kb_document_count=18` |
| `/api/v1/classify` | 200 | Returned `intent`, `sentiment` (`decision_function_margin`), `priority` (`supporting_only=True`) in `8.78 ms` HTTP |
| `/api/v1/decision` | 200 | Returned `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`, `escalation_reason_type` in `15.60 ms` HTTP |
| `/api/v1/resolve` | 200 | Verified `ANSWERED`, `ABSTAINED`, and `ESCALATED` regimes (`12.72–18.66 ms` HTTP) |
| `/api/v1/tickets/process` | 200 | Executed full ML + Decision + RAG + SQLite history pipeline (`10.03–17.64 ms` HTTP; `422` on blank input) |
| `/api/v1/analytics/summary` | 200 | Returned canonical zero-count-preserved summaries + `business_escalation_count`, `ml_confidence_review_count`, `escalation_reason_counts` |
| `/api/v1/analytics/tickets` | 200 | Returned PII-free `TicketHistoryRecord` items including `escalation_reason_type` |

---

## C. Assessment Scenario Results

1. **Billing Duplicate-Charge Scenario** (`"I was charged twice"` / `"I was charged twice for my subscription and nobody has responded for three days."`):
   - **Raw ML:** Intent=`Technical` (`0.7428`), Sentiment=`Neutral` (`0.5861` margin), Priority=`Medium` (`0.3105`, `supporting_only=True`)
   - **Final Decision:** `operational_priority="High"`, `routing_team="Finance"`, `escalation_required=True`, `escalation_level="Human Review"`, `needs_review=False`, `escalation_reason_type="BUSINESS_ESCALATION"`
   - **RAG:** `status="ANSWERED"`, `citations=["KB-BILL-001"]`, `grounding_confidence=0.8447`
2. **Critical POS Outage Scenario** (`"POS system failure"` / `"Our POS system stopped working. We cannot process any customer payments."`):
   - **Raw ML:** Intent=`Technical` (`0.7660`), Sentiment=`Negative` (`2.7493` margin), Priority=`Critical` (`0.3082`, `supporting_only=True`)
   - **Final Decision:** `operational_priority="Critical"`, `routing_team="Technical Support"`, `escalation_required=True`, `escalation_level="Immediate Human Escalation"`, `needs_review=False`, `escalation_reason_type="BUSINESS_ESCALATION"`
   - **RAG:** `status="ANSWERED"`, `citations=["KB-TECH-001"]`, `grounding_confidence=0.8671`
3. **General Routing Scenario** (`"Product recommendation"` / `"Which product is best for my small business requirements?"`):
   - **Raw ML:** Intent=`General` (`0.9935`), Sentiment=`Neutral` (`0.6849` margin), Priority=`High` (`0.3683`, `supporting_only=True`)
   - **Final Decision:** `operational_priority="Low"`, `routing_team="Customer Support"`, `escalation_required=False`, `escalation_level="Standard Queue"`, `needs_review=False`, `escalation_reason_type="NONE"`
   - **RAG:** `status="ANSWERED"`, `citations=["KB-GEN-002"]`, `grounding_confidence=0.9900`
4. **Customer-Support-Hours Limitation** (`"Support hours"` / `"What are your customer support hours?"`):
   - **Raw ML:** Intent=`Technical` (`0.9117`), Sentiment=`Neutral` (`0.5893` margin), Priority=`High` (`0.3073`, `supporting_only=True`)
   - **Final Decision:** `operational_priority="Medium"`, `routing_team="Technical Support"`, `escalation_required=False`, `escalation_level="Standard Queue"`, `needs_review=False`, `escalation_reason_type="NONE"`
   - **RAG:** `status="ANSWERED"`, `citations=["KB-GEN-003"]`, `grounding_confidence=0.9667`
   - **Note:** Known frozen ML/rule scope limitation — non-template General inquiries fall back to `Technical`.

---

## D. RAG Verification

- **ANSWERED** (`"How long does a password reset link remain valid?"`): `status="ANSWERED"`, `evidence_decision="ANSWER"`, `used_document_ids=["KB-ACCT-001"]`, `citations=["KB-ACCT-001"]`, `grounding_confidence=0.9255`, `unsupported_claims=[]`.
- **ABSTAINED** (`"Can you arrange commercial shipping from Earth to Mars?"`): `status="ABSTAINED"`, `evidence_decision="ABSTAIN"`, `used_document_ids=[]`, `citations=[]`, `abstention_reason="unsupported_concepts_oov"`.
- **ESCALATED** (`"I cancelled my enterprise hardware warranty and also need help with the related billing."`): `status="ESCALATED"`, `evidence_decision="ESCALATE"`, `used_document_ids=[]`, `citations=[]`, `abstention_reason="ambiguous_or_conflicting_evidence"`.

---

## E. Dashboard Verification

- Live Streamlit server reachable on `http://localhost:8501` (`HTTP 200`).
- Streamlit `AppTest` verified against live `http://127.0.0.1:8000` with zero exceptions across all 5 tabs:
  - **Tab 1 — Overview:** API status, Total Tickets, Escalations, Avg Latency, RAG counts, canonical Intent/Sentiment/Priority/Routing distributions, recent PII-free tickets.
  - **Tab 2 — Classification Analytics:** Offline held-out benchmarks + supporting-only Priority warning + live counts.
  - **Tab 3 — Routing & Escalation:** Separate `Business Escalations`, `ML Confidence Reviews (Only)`, `Total Needs-Review Flags`, `Escalation & Review Semantics Breakdown` (`BUSINESS_ESCALATION`, `ML_CONFIDENCE_REVIEW`, `NONE`), routing distribution, and operational escalation levels.
  - **Tab 4 — RAG Analytics:** Production TF-IDF vs. experimental MiniLM comparison + held-out generation metrics + live RAG usage.
  - **Tab 5 — Ticket Processing:** Live ticket submission (`UI-EVAL-01`) verified `Routing Team`, `Escalation Required`, `Escalation Reason Type`, and `KB-ACCT-001` citation.
- Dashboard isolation confirmed: zero direct imports of `DecisionEngine`, `RAGPipeline`, `TFIDFRetriever`, `SentenceTransformer`, `faiss`, `joblib`, or `sqlite3` in `src/dashboard/`.

---

## F. Analytics Contract

Live `GET /api/v1/analytics/summary` (`total_tickets=108`) returned all canonical keys including zero-count categories (`Positive: 0`):
- **Intent:** `Billing (15)`, `Technical (71)`, `Account (13)`, `Service (8)`, `General (1)`
- **Sentiment:** `Positive (0)`, `Neutral (90)`, `Negative (18)`
- **Operational Priority:** `Low (1)`, `Medium (57)`, `High (38)`, `Critical (12)`
- **Routing:** `Finance (40)`, `Technical Support (46)`, `Account Support (13)`, `Service Operations (8)`, `Customer Support (1)`
- **Escalation:** `business_escalation_count=50`, `ml_confidence_review_count=15`, `human_review_count=15`, `escalation_reason_counts={"BUSINESS_ESCALATION": 50, "ML_CONFIDENCE_REVIEW": 15, "NONE": 43}`

---

## G. Privacy

Inspected `GET /api/v1/analytics/tickets` (`15` PII-free fields only) and Tab 5 output: **zero prohibited PII, raw subject/description/query text, secrets, API keys, or stack traces observed.**

---

## H. Performance

Representative live HTTP round-trip latencies (including serialization):
- `/api/v1/classify`: `8.78 ms`
- `/api/v1/decision`: `15.60 ms`
- `/api/v1/resolve`: `12.72 – 18.66 ms` (internal pipeline `4.82 – 9.78 ms`)
- `/api/v1/tickets/process`: `10.03 – 17.64 ms` (internal pipeline `5.41 – 7.80 ms`; live average `6.0871 ms`)

Consistent with prior evaluation benchmarks; no regressions observed.

---

## I. Test Results

- **Full pytest suite** (`.\.venv\Scripts\python.exe -m pytest -q`, `HF_HOME=D:\huggingface_cache`, `HF_HUB_OFFLINE=1`): **`226 passed in 57.00s`** (0 failed, 0 skipped).
- **`git diff --check`:** Exited `0` (clean).
- **`git status --short`:** Only `?? reports/dashboard/task_4_4i_final_live_dashboard_verification_report.md` (no code files modified).

---

## J. Final Assessment Readiness

**Verdict: PASS WITH DOCUMENTED LIMITATIONS**

All assessment requirements for FastAPI, Decision Engine, operational routing (`General -> Customer Support`, `Billing -> Finance`, `Technical -> Technical Support`), explicit escalation semantics (`BUSINESS_ESCALATION`, `ML_CONFIDENCE_REVIEW`, `NONE`), grounded/abstaining/escalating RAG, PII-free SQLite analytics, and the 5-tab Streamlit dashboard are verified working end-to-end. Documented limitations remain intentionally unchanged: (1) frozen ML Intent model classifies non-template General queries such as support hours as `Technical`, (2) `Positive` sentiment recall is low (`0.3077`), (3) Priority ML is `supporting_only`, (4) RAG uses deterministic TF-IDF + extractive generation, and (5) Streamlit UI was verified via HTTP `200` + `AppTest` against the live backend rather than an interactive browser click-through.
