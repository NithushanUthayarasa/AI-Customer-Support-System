# Final Technical Assessment Report — Neirah AI Customer Support System

**Project:** AI-Powered Customer Support Intelligence & Ticket Resolution System
**Assessment:** Neirah Tech Solution — AI/ML Engineering Internship Technical Assessment
**Repository:** `https://github.com/NithushanUthayarasa/AI-Customer-Support-System`
**Branch / Verified Commit:** `main` (`2cf9256`)
**Date:** 2026-12-07
**Overall Compliance Status:** **PARTIAL** — Core ML, Decision Engine, RAG, FastAPI, Streamlit Dashboard, 232 automated tests, and the 600-ticket LLM baseline are complete; **Architecture Diagram (`MISSING`)**, **Demonstration Video (`MISSING`)**, and documented model/routing/provenance limitations remain.

---

## 1. Executive Summary

This report documents the design, implementation, and empirical verification of the **AI-Powered Customer Support Intelligence & Ticket Resolution System** built for the Neirah Tech Solution AI/ML Engineering Internship Technical Assessment. The platform integrates classical NLP classification, deterministic business-rule routing, an evidence-gated Retrieval-Augmented Generation (RAG) pipeline, a FastAPI REST backend with PII-free SQLite persistence, and a 5-tab Streamlit operations dashboard.

The architecture separates statistical prediction from operational authority. A frozen `LogisticRegression` model (`EXP_05`, Word TF-IDF 1–2) predicts **Intent** (`99.67%` test accuracy, `99.55%` Macro F1), and a balanced `LinearSVC` (`EXP_40`, Character TF-IDF 3–5) predicts **Sentiment** (`97.17%` test accuracy, `80.97%` Macro F1). Because the **Priority** classifier (`EXP_08`) achieves only `27.17%` accuracy (`26.86%` Macro F1) due to weak textual signal in the original labels, it is restricted to `supporting_only=True` while `DecisionEngine` assigns `operational_priority`, `routing_team`, and `escalation_required` deterministically.

Downstream, `RAGPipeline` retrieves from 18 curated internal knowledge-base articles (`data/knowledge_base/knowledge_base.jsonl`) using a production TF-IDF retriever (`Recall@1 = 0.8545`, `Recall@3 = 0.9636`, `MRR = 0.9060`, `0.6666 ms` warm mean latency), gates responses via `EvidenceAssessor` (`ANSWER`, `ABSTAIN`, `ESCALATE`), and assembles customer-facing responses using the deterministic `ExtractiveClaimBackend` in `GroundedGenerator` (`100%` Grounded Response Rate and Citation Validity on `n = 36` held-out queries). Offline, a zero-shot `Qwen/Qwen2.5-0.5B-Instruct` classification baseline was completed on all `600/600` frozen held-out tickets (`0` failures; Intent Macro F1 `15.81%`, Sentiment Macro F1 `24.45%`, mean latency `3177.634 ms`). All `232` automated pytest tests pass (`0` failed, `0` skipped). Remaining submission gaps are a dedicated **Architecture Diagram (`MISSING`)**, a **Demonstration Video (`MISSING`)**, external dataset provenance metadata (`PARTIAL`), and documented model/routing limitations.

---

## 2. Assessment Requirements & Compliance Matrix

| # | Assessment Requirement | Implementation | Evidence | Status | Notes / Limitations |
|---|---|---|---|---|---|
| 1 | Dataset size & provenance (>= 500 tickets) | `8,469` raw -> `4,000` sampled -> `2,799 / 601 / 600` splits | `raw/customer_support_tickets.csv`, `reports/data_quality_report.md` | **PARTIAL** | External creator, source URL, and license metadata absent |
| 2 | Intent classification (5 categories) | `EXP_05` (`LogisticRegression`, Word TF-IDF 1–2) | `models/intent/`, `reports/ml/final_model_selection.json` (`99.67%` Acc, `99.55%` F1) | **PARTIAL** | `17` audit records pending validation; raw ML `Technical` fallback on CASE 01 & noisy CASE 09 |
| 3 | Sentiment analysis (`Positive`, `Neutral`, `Negative`) | `EXP_40` (`LinearSVC`, Char TF-IDF 3–5, `balanced`) | `models/sentiment/`, `final_model_selection.json` (`97.17%` Acc, `80.97%` F1) | **PASS** | Low `Positive` test support (`13`) and recall (`0.3077`) |
| 4 | Priority prediction (4 levels) | `EXP_08` (`LogisticRegression`, `supporting_only=True`) + `DecisionEngine` | `models/priority/`, `final_model_selection.json` (`27.17%` Acc, `26.86%` F1) | **PARTIAL** | Weak lexical signal; ML Priority is supporting-only |
| 5 | Class-imbalance investigation | Controlled `class_weight` ablation across all 3 tasks | `reports/final/class_imbalance_investigation.md` | **PASS** | `None` retained for Intent; `balanced` retained for Sentiment |
| 6 | Separate train/val/test & leakage prevention | Grouped Union-Find split (`0.85` cosine), train-only TF-IDF | `src/ml/grouped_split.py`, `data/ml/test.csv` (`cf88f8e2...`) | **PASS** | `0` cross-split overlap; 12 leakage/PII columns excluded |
| 7 | >= 2 classification models compared | `40` experiments/task (`LogisticRegression` vs `LinearSVC`) | `reports/ml/final_model_selection.json` | **PASS** | Weak-supervision labels |
| 8 | Intelligent routing & operational priority | `INTENT_TO_TEAM` + deterministic priority/escalation rules | `src/decision/decision_engine.py`, `decision_schemas.py` | **PARTIAL** | Single primary route only; noisy CASE 09 misroutes without explicit subject |
| 9 | Confidence scoring & escalation | `predict_proba` / `decision_function`, `escalation_reason_type` | `src/decision/decision_schemas.py` (`0.55` / `0.75` / `0.40`) | **PARTIAL** | Thresholds configurable via `DecisionEngine(...)` constructor only, not env/API/UI |
| 10 | Ambiguous, noisy & multi-intent inputs | `ESCALATED` (`CASE 07`), `ABSTAINED` (`CASE 09`), `secondary_intents` (`CASE 08`) | `tests/test_final_assessment_scenarios.py` | **PARTIAL** | Simultaneous multi-team dispatch not implemented |
| 11 | RAG retrieval (18 KB docs, Recall@K/MRR) | `TFIDFRetriever` (default) vs `SemanticRetriever` (experimental) | `data/knowledge_base/knowledge_base.jsonl`, `task_4_2h_comparison_results.json` | **PASS** | TF-IDF `R@1=0.8545`, `R@3=0.9636`, `MRR=0.9060` |
| 12 | Evidence gating, grounding & citations | `EvidenceAssessor` + `ExtractiveClaimBackend` (`GroundedGenerator`) | `src/rag/evidence.py`, `generator.py`, `task_4_2e_generation_metrics.json` | **PASS** | `100%` grounded & citation validity (`n=36`); extractive-only, `21.74%` FAR (`n=40`) |
| 13 | FastAPI backend (7 endpoints, validation) | `src/api/main.py` (`extra="forbid"`, `422`, `503`, sanitized `500`) | `docs/api.md`, `tests/test_api_*.py` | **PASS** | All 7 endpoints verified `200 OK` live |
| 14 | Streamlit dashboard (5 tabs, API-only) | `src/dashboard/app.py` via `DashboardAPIClient` | `src/dashboard/`, `tests/test_dashboard_ui.py` | **PASS** | `0` direct ML/RAG/SQLite imports; verified via `AppTest` + HTTP |
| 15 | Audit logging & PII-free SQLite history | `AuditLogger` (`deque(maxlen=500)`) + `TicketHistoryStore` (15 cols) | `src/api/services/audit_logger.py`, `history_store.py` | **PASS** | Local prototype storage; not tamper-evident or distributed |
| 16 | Mandatory LLM baseline (`n = 600` frozen test) | `Qwen/Qwen2.5-0.5B-Instruct` zero-shot offline evaluation | `scripts/evaluate_llm_baseline.py`, `task_4_5b_llm_metrics.json` | **PASS** | `600/600` valid (`0` failures); Priority excluded as supporting-only |
| 17 | Automated testing & edge cases | `232` pytest tests across unit, API, RAG, decision, dashboard, LLM | `tests/`, `tests/test_final_assessment_scenarios.py` | **PASS** | No interactive browser click-through or concurrency load test |
| 18 | Architecture diagram | Inline ASCII overview in §3 only; no diagram file | Repo scan (`*.png/*.svg/*.drawio/*.mmd`, `mermaid`) | **MISSING** | Dedicated architecture diagram file not present |
| 19 | Demonstration video | No recorded video or video URL in repo/docs | `README.md`, `reports/final/` | **MISSING** | Demonstration video not provided |

---

## 3. System Architecture & Technology Stack

The system enforces strict boundary separation between presentation, API orchestration, statistical inference, deterministic business policy, and grounded knowledge retrieval:

```text
Customer Ticket Input
        │
        ▼
Streamlit Dashboard (src/dashboard/app.py — 5 tabs, API-only via DashboardAPIClient)
        │  HTTP (DASHBOARD_API_BASE_URL=http://127.0.0.1:8000)
        ▼
FastAPI Backend (src/api/main.py — 7 endpoints, Pydantic extra="forbid")
   ├── Validation & Preprocessing (src/api/schemas/, src/ml/text_preprocessing.py)
   ├── ModelRegistry (src/api/services/model_registry.py)
   ├── Supervised ML Classifiers:
   │     ├── Intent: LogisticRegression + Word TF-IDF (1-2)
   │     ├── Sentiment: LinearSVC + Char TF-IDF (3-5)
   │     └── Priority: LogisticRegression + Word TF-IDF (1-2, supporting_only=True)
   ├── DecisionEngine (src/decision/decision_engine.py)
   │     └── Routing Team + Operational Priority + Business Escalation / ML Review
   ├── RAGPipeline (src/rag/pipeline.py)
   │     ├── TFIDFRetriever (18 KB docs, production default)
   │     ├── EvidenceAssessor (ANSWER / ABSTAIN / ESCALATE)
   │     └── GroundedGenerator + ExtractiveClaimBackend (extractive response + citations)
   ├── AuditLogger (src/api/services/audit_logger.py — PII-free JSON, deque maxlen=500)
   └── TicketHistoryStore (src/api/services/history_store.py — 15-col PII-free SQLite)

Offline Evaluation Only (Not Part of Runtime API / RAG Path):
   └── scripts/evaluate_llm_baseline.py -> Qwen/Qwen2.5-0.5B-Instruct (600-ticket classification baseline)
```

*Note: This ASCII diagram illustrates the verified architecture; no standalone diagram image file exists in the repository (`MISSING`).* `Qwen/Qwen2.5-0.5B-Instruct` is strictly an offline classification benchmark and is **never** used to generate runtime RAG responses.

---

## 4. Dataset Collection, Provenance & Label Engineering

### 4.1 Dataset Size, Provenance & Splits
- **Raw Dataset:** `raw/customer_support_tickets.csv` (`8,469` rows, `17` columns, SHA-256: `b06a9cde84da65db388bd964d75f88ee1eed96607cf75d0c35f09c3f11bf8bea`). External creator/provider, source URL, and license metadata are not retained in the repository (`PARTIAL` provenance).
- **Stratified Sample:** `4,000` tickets (`data/sampled/customer_support_4000_raw.csv`, `random_state=42`, SHA-256: `ee5f3cf0951af71dfff9c3af42705a54488dd69e5fc77f55e553e9f6a5faa03d`).
- **Grouped Leakage-Free Splits (`data/ml/`):** Normalized `Ticket Subject + Ticket Description` pairs were clustered prior to splitting via exact matching (`25` exact-duplicate groups) and TF-IDF cosine similarity `>= 0.85` Union-Find (`89` multi-record groups). Whole `split_group_id` clusters were allocated into:
  - **Train:** `2,799` rows (`69.98%`)
  - **Validation:** `601` rows (`15.03%`)
  - **Frozen Test:** `600` rows (`15.00%`, SHA-256: `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`)
  - **Cross-Split Leakage:** `0` overlapping groups across splits.
- **Excluded Columns & Feature Isolation:** TF-IDF vectorizers were fitted strictly on `train`. Twelve PII, post-outcome, and target-leakage columns (`Customer Email`, `Customer Name`, `Customer Satisfaction Rating`, `First Response Time`, `Intent`, `Resolution`, `Sentiment`, `Ticket ID`, `Ticket Priority`, `Ticket Status`, `Ticket Type`, `Time to Resolution`) were excluded, leaving only `Ticket Subject + [SEP] + Ticket Description`.

### 4.2 Final Class Distributions (`n = 4,000`) and Label Engineering
- **Intent:** `Technical: 2,470 (61.75%)`, `Billing: 493 (12.33%)`, `Service: 444 (11.10%)`, `Account: 369 (9.23%)`, `General: 224 (5.60%)`.
- **Sentiment:** `Neutral: 2,303 (57.58%)`, `Negative: 1,618 (40.45%)`, `Positive: 79 (1.98%)`.
- **Priority (original dataset labels):** `Medium: 1,035 (25.88%)`, `High: 1,001 (25.03%)`, `Low: 986 (24.65%)`, `Critical: 978 (24.45%)`.
- **Technical Subject-Category Audit (`reports/intent_label_audit_report.md`):** Ten of the sixteen `Ticket Subject` categories represent technical hardware/software topics, accounting for **`2,477`** records (`61.92%`). After label-rule correction (`-62` from an initial `2,532`), the final `Technical` Intent label count is **`2,470`** (`61.75%`). Subject-category membership (`2,477`) and final Intent labels (`2,470`) are distinct quantities. **`17` records (`0.43%`, `intent_review_required=True`) remain flagged for human validation.**

---

## 5. Class-Imbalance Investigation & Handling Strategy

A controlled investigation (`reports/final/class_imbalance_investigation.md`) evaluated `class_weight="balanced"` across all three tasks on identical splits (`random_state=42`):

| Task | Majority : Minority Ratio | Unbalanced Test Macro F1 | Balanced Test Macro F1 | Official Strategy |
|---|---:|---:|---:|---|
| **Intent** | `11.03 : 1` (`Technical` vs `General`) | **`99.55%`** (`EXP_05`) | `98.97%` (`EXP_10`) / `99.38%` (`EXP_20`) | **`class_weight=None`** (`EXP_05` outperformed balanced variants) |
| **Sentiment** | `29.15 : 1` (`Neutral` vs `Positive`) | `74.08%` (`EXP_35`) | **`80.97%`** (`EXP_40`) | **`class_weight="balanced"`** (doubled `Positive` recall `0.1538 -> 0.3077`) |
| **Priority** | `1.06 : 1` (`Medium` vs `Critical`) | `26.97%` (`EXP_03`) | `26.86%` (`EXP_08`) | **`class_weight="balanced"`, `supporting_only=True`** (near-balanced labels; weak text signal) |

---

## 6. Machine Learning Model Development & Selection

For each task, `40` experiments compared `LogisticRegression` and `LinearSVC`, Word `(1,2)` vs. Character `(3,5)` TF-IDF, regularization `C`, and `class_weight` (`None` vs. `balanced`) on the `601`-row validation split (`reports/ml/final_model_selection.json`):

| Task | Selected Exp | Model & Vectorizer | Hyperparameters | Role | Artifact SHA-256 |
|---|---|---|---|---|---|
| **Intent** | `EXP_05` | `LogisticRegression`, Word TF-IDF `(1,2)` | `C=4.0`, `class_weight=None`, `max_iter=2000` | Primary | `dbb84e5c03f0139cae330c1d8f46d0b4763f555e8dc2dbeb7c1ac9b840bde40e` |
| **Sentiment** | `EXP_40` | `LinearSVC`, Char TF-IDF `(3,5)` | `C=4.0`, `class_weight="balanced"`, `max_iter=5000` | Primary | `2bef03daa8ec4b23a6199e8e246f7eceebe26bb0c64b12664bb23e69917096` |
| **Priority** | `EXP_08` | `LogisticRegression`, Word TF-IDF `(1,2)` | `C=1.0`, `class_weight="balanced"`, `max_iter=2000` | Supporting-Only | `f6b1f3408b32391c59c9c688604eef95dacdeef2163d621930378fb95e2561fa` |

---

## 7. Classification Evaluation & Performance Analysis

Evaluated once on the frozen held-out test set (`data/ml/test.csv`, `n = 600`):

| Task (Exp) | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| **Intent (`EXP_05`)** | `99.67%` | `99.44%` | `99.68%` | `99.55%` | `99.67%` |
| **Sentiment (`EXP_40`)** | `97.17%` | `98.23%` | `75.94%` | `80.97%` | `96.79%` |
| **Priority (`EXP_08`, supporting-only)** | `27.17%` | `26.97%` | `27.07%` | `26.86%` | `26.98%` |

- **Intent Analysis:** Strong in-distribution policy reproduction (`Account 1.0000`, `General 1.0000`, `Technical 0.9986`, `Service 0.9926`, `Billing 0.9865` F1), though out-of-distribution/noisy queries can fall back to the `Technical` majority class (`61.75%`).
- **Sentiment Analysis:** `Neutral` (`0.9771` F1) and `Negative` (`0.9814` F1) perform strongly, but `Positive` has only `79/4,000` total examples (`13` test support), yielding `0.3077` recall (`4/13` recalled, `0.4706` F1).
- **Priority Analysis:** Near 4-class random chance (`27.17%` accuracy; max mutual information `0.0290` bits; `12/15` exact-duplicate and `37/45` near-duplicate validation groups carry conflicting priority labels). Consequently, Priority ML is strictly `supporting_only=True` while `DecisionEngine` governs `operational_priority`.

---

## 8. Intelligent Decision Engine, Routing & Escalation

`DecisionEngine` (`src/decision/decision_engine.py`, `src/decision/decision_schemas.py`) combines frozen ML signals with deterministic domain rules:
- **Routing (`INTENT_TO_TEAM`):** `Billing -> Finance`, `Technical -> Technical Support`, `Account -> Account Support`, `Service -> Service Operations`, `General -> Customer Support`.
- **Operational Priority:** Deterministic rules assign `Critical` (severe payment/POS outages), `High` (financial risk or prolonged unresolved complaints), `Low` (informational `General` inquiries), and `Medium` (standard tickets).
- **Confidence & Escalation Semantics:** `INTENT_CONFIDENCE_THRESHOLD = 0.55`, `SENTIMENT_CONFIDENCE_THRESHOLD = 0.75` (`LinearSVC` margin), and `PRIORITY_CONFIDENCE_THRESHOLD = 0.40`. `escalation_required` indicates business-rule escalation; `needs_review` indicates low ML intent confidence (`< 0.55`) without a deterministic rule override. `escalation_reason_type` disambiguates `BUSINESS_ESCALATION`, `ML_CONFIDENCE_REVIEW`, and `NONE`. Thresholds are configurable via `DecisionEngine(...)` constructor arguments, **not** via environment variables, API, or dashboard at runtime.
- **Official Scenario Behavior (`tests/test_final_assessment_scenarios.py`):**
  - *Duplicate subscription charge + delayed response (`CASE 01`):* Raw ML predicts `Technical (0.7415)` / `Neutral (0.2755)`, overridden by financial/prolonged rules to `Finance`, `High`, `BUSINESS_ESCALATION`, and RAG `ANSWERED` (`KB-BILL-001`) — `PARTIAL` due to raw ML error.
  - *POS failure preventing payments (`CASE 02`):* `Technical`, `Negative`, `Critical`, `Technical Support`, `Immediate Human Escalation`, `KB-TECH-001` — `PASS`.
  - *Password reset (`CASE 03`):* `Account`, `Account Support`, `KB-ACCT-001` — `PASS`.
  - *Noisy password reset (`CASE 09`):* With generic subject `"help"`, raw ML predicts `Technical (0.7096 > 0.55)` and misroutes to `Technical Support` with `needs_review=False`, while RAG safely `ABSTAINED` (`unsupported_concepts_oov`) — `PARTIAL`.
  - *Multi-intent login + duplicate charge (`CASE 08`):* `financial_risk` routes primarily to `Finance` (`High`, `BUSINESS_ESCALATION`) and surfaces `secondary_intents=["Account"]`; simultaneous multi-team dispatch is not implemented — `PARTIAL`.

---

## 9. Retrieval-Augmented Generation & Knowledge Base

`RAGPipeline` (`src/rag/pipeline.py`) operates over `18` curated internal KB articles (`data/knowledge_base/knowledge_base.jsonl`) across 5 domains (`Billing: 4`, `Technical: 4`, `Service: 4`, `Account: 3`, `General: 3`). Three distinct evaluation datasets benchmark each stage (`retrieval_eval.jsonl`: `60` queries; `evidence_eval.jsonl`: `85` queries with `40` held-out test; `generation_eval.jsonl`: `78` queries with `36` held-out test).

On `retrieval_eval.jsonl` (`60` queries, `55` answerable, `reports/rag/task_4_2h_comparison_results.json`):
- **TF-IDF (Production Default):** `Recall@1 = 0.8545`, `Recall@3 = 0.9636`, `Recall@5 = 0.9636`, `MRR = 0.9060`, warm mean `0.6666 ms` (`p95 = 0.9253 ms`, index build `6.58 ms`).
- **Semantic (`all-MiniLM-L6-v2` + `IndexFlatIP`, Experimental):** `Recall@1 = 0.9273`, `Recall@3 = 1.0000`, `Recall@5 = 1.0000`, `MRR = 0.9576`, warm mean `8.0008 ms` (`p95 = 10.2145 ms`, cold model load + index build `6762.10 ms`).

TF-IDF remains the production default because it achieves `0.9636` Recall@3 with sub-millisecond warm latency (`12x` faster warm, `~1,000x` faster startup), zero cold-start model loading, and offline determinism.

---

## 10. Evidence Validation, Abstention & Grounded Response Generation

- **Evidence Gating (`EvidenceAssessor`, `src/rag/evidence.py`, held-out `n = 40`):** `Accuracy = 82.5%`, `Macro F1 = 82.4%` (`Answerable`: precision `0.75`, recall `0.8824`, F1 `0.8108`; `Abstention`: precision `0.90`, recall `0.7826`, F1 `0.8372`), `False Answer Rate = 21.74%` (`5/23`), `False Abstention Rate = 11.76%` (`2/17`).
- **Grounded Response Generation (`GroundedGenerator` + `ExtractiveClaimBackend`, `src/rag/generator.py`):** Runtime response assembly is **deterministic extractive generation** (not LLM synthesis, and never Qwen). Candidate KB sentences must pass normalized substring or `>= 0.85` content-token containment and `100%` numeric-token preservation; `ABSTAINED` and `ESCALATED` outputs emit `citations=[]`.
- **Held-Out Generation Metrics (`n = 36`, `reports/rag/task_4_2e_generation_metrics.json` & `final_rag_system_evaluation_report.md`):**
  - `Answerable Response Rate = 83.33%`, `Correct Abstention Rate = 88.89%`, `Incorrect Answer Rate = 11.11%`, `Incorrect Abstention Rate = 16.67%`
  - `Required Fact Coverage = 80.56%`, `Response Completeness = 77.78%`
  - `Grounded Response Rate = 100.00%`, `Supported Claim Rate = 100.00%` (`0.00%` unsupported)
  - `Citation Validity Rate = 100.00%`, `Citation Precision = 1.0000`, `Citation Recall = 0.8333`, `Citation F1 = 0.9091`
  - `Strict Abstain Match Rate = 0.9286`, `Human Escalation Recall = 0.2500`

---

## 11. FastAPI Backend & REST API Implementation

The FastAPI service (`src/api/main.py`, documented in `docs/api.md`) exposes 7 endpoints:
- `GET /health`
- `POST /api/v1/classify`
- `POST /api/v1/decision`
- `POST /api/v1/resolve`
- `POST /api/v1/tickets/process`
- `GET /api/v1/analytics/summary`
- `GET /api/v1/analytics/tickets`

All request schemas use Pydantic `extra="forbid"` (returning `422` on extra or blank fields), subsystem initialization failures return sanitized `503` (`service_unavailable`), unhandled exceptions return sanitized `500` without tracebacks, and `/api/v1/tickets/process` supports `X-Correlation-ID` / `X-Request-ID` idempotency. The Streamlit frontend communicates exclusively through this HTTP API.

---

## 12. Streamlit Operations Dashboard

The 5-tab Streamlit UI (`src/dashboard/app.py`, `src/dashboard/views/`) renders:
1. **Overview:** Live KPI strip and recent PII-free ticket outcomes.
2. **Classification Analytics:** Frozen test metrics and live canonical Intent, Sentiment, and Priority distributions (preserving zero-count categories such as `Positive: 0`).
3. **Routing & Escalation:** Routing team counts and separated `Business Escalations` vs. `ML Confidence Reviews (Only)`.
4. **RAG Analytics:** Held-out RAG retrieval/generation metrics and live `ANSWERED` / `ABSTAINED` / `ESCALATED` counts.
5. **Ticket Processing:** Interactive form calling `POST /api/v1/tickets/process` with structured Classification, Routing, and RAG Citation display.

Observed live dashboard state (`127.0.0.1:8000` + `localhost:8501`): `Total Tickets = 136`, `Escalations = 56` (`41.2%` Business Escalations), `Human Review Required = 20`, `Avg Latency = 7.01 ms`, `RAG ANSWERED = 80`, `RAG ABSTAINED = 45`, `RAG ESCALATED = 11` (reflecting synthetic/demo evaluation rows in local `data/runtime/ticket_history.db`). `src/dashboard/` has `0` direct imports of `DecisionEngine`, `RAGPipeline`, `joblib`, or `sqlite3`.

---

## 13. Audit Logging, Data Privacy & Ticket History

- **`AuditLogger` (`src/api/services/audit_logger.py`):** Emits PII-free JSON `AuditEvent` records to `api.audit` and a bounded in-memory `deque(maxlen=500)`.
- **`TicketHistoryStore` (`src/api/services/history_store.py`):** Persists `15` PII-free columns (`correlation_id`, `ticket_id`, timestamps, labels, routing, escalation flags/reason type, RAG status, citation IDs, latency) in `data/runtime/ticket_history.db` with `correlation_id` idempotency.
- **Privacy & Prototype Limitations:** No raw `subject`, `description`, `query`, names, emails, or API keys/secrets are stored or required. Both `AuditLogger` (in-memory) and `TicketHistoryStore` (local SQLite) are prototype-grade and are **not** tamper-evident or distributed enterprise log sinks.

---

## 14. Edge-Case Handling & Failure-Scenario Verification

All `11` end-to-end scenarios in `tests/test_final_assessment_scenarios.py` execute against `create_app`:
- **Out-of-domain RAG (`CASE 06`):** `ABSTAINED` (`unsupported_concepts_oov`, `citations=[]`).
- **Ambiguous query (`CASE 07`):** `ESCALATED` (`ambiguous_or_conflicting_evidence`, `citations=[]`).
- **Multi-complaint (`CASE 08`):** `Finance`, `High`, `BUSINESS_ESCALATION`, `secondary_intents=["Account"]`.
- **Noisy spelling (`CASE 09`):** Safely handled without crash; misclassified/misrouted as `Technical` (`0.7096`) when no `Account` cue is in the subject, with RAG safely abstaining (`ABSTAINED`).
- **Validation & Failure Resilience (`CASE 10`–`CASE 11`):** Blank descriptions and extra `ml_predictions` fields return `422`; simulated RAG startup failure returns sanitized `503` without path or traceback leakage.

---

## 15. LLM Baseline Comparison & Benchmarking

Evaluated offline using `scripts/evaluate_llm_baseline.py --model-id "D:\qwen2.5-0.5b-instruct-local" --local-files-only` on the exact same frozen `data/ml/test.csv` (`n = 600`, SHA-256 `cf88f8e2...`) with `Ticket Subject` + `Ticket Description` only, deterministic `temperature=0.0` (`do_sample=False`), and Priority intentionally excluded (`supporting_only=True`):

| Metric | Supervised ML | `Qwen/Qwen2.5-0.5B-Instruct` (Zero-Shot) |
|---|---:|---:|
| **Intent Accuracy** | `99.67%` | `40.17%` |
| **Intent Macro F1** | `99.55%` | `15.81%` |
| **Sentiment Accuracy** | `97.17%` | `57.00%` |
| **Sentiment Macro F1** | `80.97%` | `24.45%` |
| **Valid Predictions / Failures** | `N/A` | `600/600` (`0` failures, `100%` valid) |
| **Latency (Mean / Median / P95)** | `0.1884 ms` (Intent mean) | `3177.634 ms` / `3234.025 ms` / `3514.851 ms` |

Total evaluation time was `1906.8459 seconds` (`~1906.85 s`). Qwen collapsed toward `Technical` / `General` for Intent and `Neutral` for Sentiment. **Interpretation:** This is a zero-shot `0.5B` small-model baseline on a domain-specific taxonomy; it does **not** imply that all LLMs or larger/few-shot/fine-tuned LLMs perform poorly.

---

## 16. Automated Testing, Reliability & Latency Evaluation

- **Full Pytest Suite:** `.\.venv\Scripts\python.exe -m pytest -q` -> **`232 passed in 43.72s`** (`0` failed, `0` skipped) covering ML split/training/audits, Decision Engine, RAG retrieval/evidence/generation/pipeline, FastAPI endpoints, dashboard data/UI, LLM baseline harness, and `tests/test_final_assessment_scenarios.py`.
- **Component Warm Latencies (CPU-only):** Intent `EXP_05` mean `0.1884 ms` (`p95 = 0.2475 ms`); RAG TF-IDF mean `0.6666 ms` (`p95 = 0.9253 ms`); RAG Semantic mean `8.0008 ms` (`p95 = 10.2145 ms`, cold load `6762.10 ms`); LLM baseline mean `3177.634 ms`. High-concurrency API load testing was not performed.
- **Git Verification:** Branch `main` at `2cf9256` (pushed to `origin`); `git diff --check` clean.

---

## 17. Limitations, Engineering Trade-offs & Future Improvements

1. **Weak Priority Classifier (`26.86%` Macro F1):** Restricted to `supporting_only=True`; operational priority relies on deterministic business rules.
2. **`Positive` Sentiment Scarcity (`79/4,000`):** Yields `0.3077` test recall despite balanced weighting.
3. **OOD / Noisy Intent Generalization:** Natural-language `General` or misspelled queries (`CASE 01` raw ML, `CASE 09`) can fall back to `Technical` (`61.75%`).
4. **Pending Intent Validation:** `17` records (`0.43%`) from the intent audit remain flagged for human validation.
5. **Single Primary Route:** Multi-intent tickets (`CASE 08`) route to one primary team plus advisory `secondary_intents`; simultaneous multi-team dispatch is not implemented.
6. **Constructor-Only Thresholds:** `0.55` / `0.75` / `0.40` thresholds are configurable via `DecisionEngine(...)` in Python, not via env vars, API, or dashboard.
7. **Extractive RAG & Prototype Persistence:** `GroundedGenerator` uses lexical/numeric extractive assembly (no NLI/LLM synthesis); `AuditLogger` is in-memory (`maxlen=500`) and `TicketHistoryStore` is local SQLite holding synthetic/demo traffic.

---

## 18. Reproducibility, Deployment & Submission Evidence

- **Setup & Run:**
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  $env:HF_HOME="D:\huggingface_cache"; $env:HF_HUB_OFFLINE="1"
  .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
  # Second terminal:
  $env:DASHBOARD_API_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
  ```
- **Present Submission Artifacts:** GitHub repository (`main` at `2cf9256`), `README.md`, `docs/api.md`, `requirements.txt`, `src/`, `scripts/evaluate_llm_baseline.py`, `tests/` (`232` tests), `data/knowledge_base/`, `data/ml/test.csv`, `reports/` (ML, RAG, Decision, API, Dashboard, LLM, Final Compliance).
- **Intentionally Gitignored (`.gitignore`):** `.venv/`, `.env`, `models/` (`.joblib` artifacts), `raw/`, `data/processed/`, `data/splits/`, `data/runtime/` (`ticket_history.db`).
- **Missing Submission Artifacts:**
  - **Architecture Diagram:** **MISSING** (ASCII overview in §3 only; no dedicated diagram image/SVG/Mermaid file).
  - **Demonstration Video:** **MISSING** (no recorded video file or URL provided).

---

## 19. Conclusion, Final Metrics & Supporting Appendices

The Neirah AI Customer Support System delivers a verified, leakage-safe, API-isolated ML + Decision Engine + grounded RAG platform with `232` passing tests and a completed 600-ticket `Qwen2.5-0.5B-Instruct` baseline (`0` failures). Adding a dedicated **Architecture Diagram** and **Demonstration Video** will resolve the remaining missing submission deliverables.

### Appendix A — Key Metrics & Official Model Configurations
- **Intent (`EXP_05`):** `LogisticRegression`, Word TF-IDF `(1,2)`, `C=4.0`, `class_weight=None`, `max_iter=2000` -> Acc `99.67%`, Macro F1 `99.55%`, mean latency `0.1884 ms`.
- **Sentiment (`EXP_40`):** `LinearSVC`, Char TF-IDF `(3,5)`, `C=4.0`, `class_weight="balanced"`, `max_iter=5000` -> Acc `97.17%`, Macro F1 `80.97%`, Positive Recall `30.77%`.
- **Priority (`EXP_08`, supporting-only):** `LogisticRegression`, Word TF-IDF `(1,2)`, `C=1.0`, `class_weight="balanced"`, `max_iter=2000` -> Acc `27.17%`, Macro F1 `26.86%`.
- **RAG TF-IDF (default):** `R@1=0.8545`, `R@3=0.9636`, `MRR=0.9060`, warm mean `0.6666 ms`.
- **RAG Evidence (`n=40`) & Generation (`n=36`):** Evidence Acc `82.5%` (`FAR 21.74%`, `FRR 11.76%`); Grounded `100%`, Citation Validity `100%`, Citation F1 `0.9091`, Fact Cov `80.56%`, Completeness `77.78%`.
- **LLM Baseline (`Qwen2.5-0.5B-Instruct`, `n=600`):** Intent Acc `40.17%` / Macro F1 `15.81%`; Sentiment Acc `57.00%` / Macro F1 `24.45%`; `600/600` valid (`0` failures); Mean latency `3177.634 ms`.

### Appendix B — API Endpoints & Confusion Matrix Artifacts
- **Endpoints (`src/api/main.py`):** `GET /health`, `POST /api/v1/classify`, `POST /api/v1/decision`, `POST /api/v1/resolve`, `POST /api/v1/tickets/process`, `GET /api/v1/analytics/summary`, `GET /api/v1/analytics/tickets`.
- **Confusion Matrices:** `reports/intent/test_confusion_matrix.png`, `reports/sentiment/test_confusion_matrix.png`, `reports/priority/test_confusion_matrix.png`.
- **Supporting Reports:** `reports/ml/final_model_selection.json`, `reports/rag/final_rag_system_evaluation_report.md`, `reports/llm/task_4_5b_llm_baseline_report.md`, `reports/final/class_imbalance_investigation.md`, `reports/final/task_4_5a_assessment_compliance_audit.md`, `reports/final/task_4_5c_documentation_compliance_report.md`.
