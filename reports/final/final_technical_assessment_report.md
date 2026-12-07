# Final Technical Assessment Report — Neirah AI Customer Support System

**Assessment:** Neirah Tech Solution — AI/ML Engineering Internship Technical Assessment  
**Repository:** `https://github.com/NithushanUthayarasa/AI-Customer-Support-System`  
**Demo Video:** **GAP / NOT PROVIDED**  
**Branch / HEAD:** `main` (`190ada2`)  
**Date:** 2026-12-07  
**Overall Assessment Status:** **PARTIAL — Core ML, Decision Engine, RAG, API, Dashboard, and 600-ticket LLM baseline are complete; Demo Video (`GAP / NOT PROVIDED`) and documented model/routing limitations remain.**

---

## 1. Executive Summary

This project implements an end-to-end customer-support triage and resolution platform combining classical NLP classification, deterministic business-rule routing, a citation-grounded Retrieval-Augmented Generation (RAG) pipeline, a FastAPI backend with PII-free SQLite history, and a 5-tab Streamlit operations dashboard.

The architecture deliberately separates statistical prediction from operational authority. A frozen `LogisticRegression` model (`EXP_05`, Word TF-IDF 1–2) handles **Intent** (`0.9967` test accuracy, `0.9955` Macro F1), and a balanced `LinearSVC` (`EXP_40`, Char TF-IDF 3–5) handles **Sentiment** (`0.9717` test accuracy, `0.8097` Macro F1). By contrast, the **Priority** classifier (`EXP_08`) achieves only `0.2686` Macro F1 because ticket text carries little signal for the original priority labels; rather than letting a near-random classifier govern SLAs, the system restricts Priority ML to a supporting-only signal and delegates `operational_priority`, `routing_team`, and `escalation_required` to deterministic rules in `DecisionEngine`.

Downstream, `RAGPipeline` defaults to a deterministic TF-IDF retriever over 18 curated internal KB articles (`Recall@1 = 0.8545`, `Recall@3 = 0.9636`, `MRR = 0.9060`, `0.6666 ms` warm mean latency) paired with an evidence gate (`ANSWER`, `ABSTAIN`, `ESCALATE`) and deterministic extractive grounded response assembly (`1.0000` Grounded Response Rate and Citation Validity on `n = 36` held-out queries). At commit `190ada2`, `230` automated pytest tests pass (`232` passed including the `2` new pytest functions in untracked `tests/test_final_assessment_scenarios.py` covering `11` end-to-end scenarios).

**Key Limitations & Remaining Gaps:** The mandatory 600-ticket LLM baseline comparison is now **complete** (`Qwen/Qwen2.5-0.5B-Instruct` zero-shot via `D:\qwen2.5-0.5b-instruct-local`: `600/600` valid predictions, `0` failures, Intent Macro F1 `0.1581` vs. supervised `0.9955`, Sentiment Macro F1 `0.2445` vs. supervised `0.8097`, mean latency `3177.634 ms`). Remaining gaps/limitations: no demo video URL is provided (`GAP / NOT PROVIDED`), `Technical` majority-class fallback (`61.75%`) affects out-of-distribution/noisy queries (CASE 01 raw ML, CASE 09), `Positive` sentiment recall is low (`0.3077`), and RAG assembly is extractive-only.

---

## 2. Assessment Requirements Traceability

Complete 21-item requirement summary (statuses match detailed evidence in §§4–21):

| # | Assessment Requirement | Status | Evidence | Gap / Engineering Note |
|---|---|---|---|---|
| 1 | Dataset size & provenance (>= 500 tickets) | **PARTIAL** | `8,469` raw -> `4,000` sampled (`customer_support_tickets.csv`, SHA-256 `b06a9cde...`) | External creator/URL/license metadata absent; raw CSV in `raw/` |
| 2 | Intent classification (5 categories) | **PARTIAL** | `EXP_05` Test Acc `0.9967`, Macro F1 `0.9955` | `17` audit records pending human validation; CASE 01 & CASE 09 raw ML errors |
| 3 | Sentiment classification (`Positive`, `Neutral`, `Negative`) | **PASS** | `EXP_40` Test Acc `0.9717`, Macro F1 `0.8097` | `Positive` test recall `0.3077` (`13` test support) |
| 4 | Priority classification (`Low`, `Medium`, `High`, `Critical`) | **PARTIAL** | `EXP_08` Test Acc `0.2717`, Macro F1 `0.2686` | Weak lexical signal; restricted to `supporting_only=True` |
| 5 | Class-imbalance handling & investigation | **PASS** | Controlled study (`reports/final/class_imbalance_investigation.md`) | `None` for Intent (`BASELINE_BETTER`), `balanced` for Sentiment (`BALANCED_BETTER`) |
| 6 | Data splitting & leakage prevention | **PASS** | `2,799 / 601 / 600` grouped split (`0` cross-split overlap), train-only TF-IDF | `12` leakage columns excluded |
| 7 | Multiple classification models evaluated | **PASS** | 40 experiments per task comparing `LogisticRegression` & `LinearSVC` | Weak-supervision labels |
| 8 | Decision Engine / intelligent routing | **PARTIAL** | Deterministic rules + `INTENT_TO_TEAM` (`General -> Customer Support`) | Core routing works, but CASE 09 misroutes & single primary route only |
| 9 | Confidence & escalation semantics | **PASS** | `escalation_required`, `needs_review`, `escalation_reason_type` (`0.55` / `0.75`) | Thresholds constructor-injectable only (not env/API configurable) |
| 10 | Multiple complaints / multi-intent handling | **PARTIAL** | `detect_secondary_intents()` surfaces `secondary_intents` (`CASE 08`) | One primary route selected; simultaneous multi-team dispatch not implemented |
| 11 | RAG retrieval (TF-IDF vs semantic) | **PASS** | `18` KB docs; TF-IDF `R@1=0.8545`, `MRR=0.9060`, `0.6666 ms` | Semantic MiniLM (`R@1=0.9273`, `8.0008 ms`) kept experimental |
| 12 | RAG evaluation across distinct datasets | **PASS** | `retrieval_eval.jsonl` (`60`), `evidence_eval.jsonl` (`40`), `generation_eval.jsonl` (`36`) | Three separate evaluation sets |
| 13 | Evidence sufficiency / abstention | **PASS** | `ANSWER` / `ABSTAIN` / `ESCALATE`; held-out `n=40` Acc `0.825` | `11.76%` false abstention rate |
| 14 | Grounded response assembly | **PASS** | `ExtractiveClaimBackend` (`n=36` Grounded `1.0000`, Fact Cov `0.8056`) | Deterministic extractive sentence assembly (no LLM synthesis) |
| 15 | Citation validity | **PASS** | Held-out `n=36` Citation Validity `1.0000`, Citation F1 `0.9091` | Lexical/numeric containment `>= 0.85` |
| 16 | FastAPI backend (7 endpoints) | **PASS** | `/health`, `/classify`, `/decision`, `/resolve`, `/tickets/process`, `/analytics/*` | `extra="forbid"` (`422`), `503` on missing deps, sanitized `500` |
| 17 | Streamlit dashboard (5 tabs) | **PASS** | API-only (`DashboardAPIClient`), canonical zero-count preservation | Verified via `HTTP 200` + `AppTest` (no interactive browser click-through) |
| 18 | Audit logging & PII-free SQLite history | **PASS** | 15 PII-free SQLite columns, `correlation_id` idempotency, bounded `AuditLogger` | Local SQLite prototype; runtime DB holds synthetic/demo traffic |
| 19 | Automated testing | **PASS** | `230 passed` at `190ada2` (`232 passed` incl. `test_final_assessment_scenarios.py`) | `CASE 01` & `CASE 09` scenario behaviors are `PARTIAL` |
| 20 | LLM baseline comparison (`n = 600`) | **PASS** | `Qwen2.5-0.5B-Instruct` evaluated on all 600 frozen held-out tickets; `600/600` valid predictions, `0` failures (Intent Macro F1 `0.1581`, Sentiment Macro F1 `0.2445`) | Zero-shot 0.5B baseline only; Priority excluded as supporting-only |
| 21 | Documentation & demo presentation evidence | **PARTIAL** | `README.md`, `docs/api.md`, `reports/final/` complete | **Demo video: `GAP / NOT PROVIDED`** |

### 2.1 Assessment Weight Mapping

| Evaluation Area | Status | Notes |
|---|---|---|
| Data Engineering & Leakage Prevention | **PASS** | Grouped Union-Find split (`0` exact/near-duplicate leakage) |
| Supervised NLP & Class-Imbalance Study | **PASS** | 40 experiments per task + controlled `class_weight` evaluation |
| Decision Engine, Routing & Escalation | **PARTIAL** | Core routing works, but CASE 01 raw ML required override, CASE 09 misroutes, single primary route only |
| Multiple Complaints / Multi-Intent | **PARTIAL** | `secondary_intents` advisory (`CASE 08`); simultaneous multi-team dispatch not implemented |
| Grounded RAG & Retrieval Trade-off Analysis | **PASS** | TF-IDF production default justified against MiniLM latency/build cost |
| API, Privacy, Audit & Dashboard | **PASS** | 7 endpoints, 5-tab UI, strict Pydantic & PII-free persistence |
| Mandatory Held-Out LLM Baseline | **PASS** | `Qwen2.5-0.5B-Instruct` evaluated on `600/600` frozen test tickets (`0` failures) |
| Demo Presentation Evidence | **GAP / NOT PROVIDED** | No demo video URL provided |

---

## 3. System Architecture

```text
Streamlit Dashboard (src/dashboard/app.py — 5 tabs, API-only)
        │  HTTP (DASHBOARD_API_BASE_URL=http://127.0.0.1:8000)
        ▼
FastAPI Service (src/api/main.py — 7 endpoints, Pydantic extra="forbid")
   ├── ModelRegistry (src/api/services/model_registry.py)
   ├── ML Classifiers: Intent (LR) + Sentiment (LinearSVC) + Priority (LR, supporting-only)
   ├── DecisionEngine (src/decision/decision_engine.py): Routing + Operational Priority + Escalation
   ├── RAGPipeline (src/rag/pipeline.py): TF-IDF (18 KB docs) -> Evidence Gate -> GroundedGenerator
   ├── AuditLogger (src/api/services/audit_logger.py): PII-free JSON logs + deque(maxlen=500)
   └── TicketHistoryStore (src/api/services/history_store.py): PII-free SQLite (data/runtime/ticket_history.db)
```

Keeping ML, Decision Engine, RAG, and SQLite strictly behind FastAPI ensures the Streamlit frontend cannot drift from API behavior or leak raw customer text.

---

## 4. Dataset and Label Engineering

### 4.1 Source and Provenance

- **Raw Dataset:** `customer_support_tickets.csv` (`8,469` rows, `17` columns, SHA-256: `b06a9cde84da65db388bd964d75f88ee1eed96607cf75d0c35f09c3f11bf8bea`).
- **Provenance & License Limitation:** The repository documents the local dataset artifact, dimensions, and SHA-256 provenance hash, but does not retain verified external creator/provider, source URL, license, or usage-restriction metadata for the original dataset. Therefore, external source/license provenance is reported as incomplete (`PARTIAL`) rather than claimed as fully documented.
- **Stratified Sample:** `4,000` rows (`random_state=42`, SHA-256: `ee5f3cf0951af71dfff9c3af42705a54488dd69e5fc77f55e553e9f6a5faa03d`).
- **Processed Labeled Artifacts:**
  - `data/processed/customer_support_intent_labeled_v2.csv` (SHA-256: `6c63d29bd9595582a5f1de1d9a82f27705ff35553a26aaff55cf42f9ddf53ef6`)
  - `data/processed/customer_support_sentiment_labeled_v2.csv` (SHA-256: `3b1a006e18ff151e6bdfd21b77e973eadb7e209a5307a18d7773f96331356394`)

### 4.2 Split and Leakage Prevention

To prevent template-duplicate leakage between splits, normalized `Ticket Subject + Ticket Description` pairs were grouped before splitting using exact matching (`25` exact-duplicate groups) and TF-IDF cosine similarity `>= 0.85` Union-Find (`89` multi-record groups). Whole `split_group_id` clusters were then allocated into `train = 2,799` (`69.98%`), `validation = 601` (`15.03%`), and `test = 600` (`15.00%`) with `random_state=42` and `0` cross-split overlap. The frozen `data/ml/test.csv` hash remains `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`.

TF-IDF vectorizers (`fit_tfidf_on_train_only`) were fitted strictly on `train`. Leakage-prone and PII columns (`Customer Email`, `Customer Name`, `Customer Satisfaction Rating`, `First Response Time`, `Intent`, `Resolution`, `Sentiment`, `Ticket ID`, `Ticket Priority`, `Ticket Status`, `Ticket Type`, `Time to Resolution`) are excluded from model inputs, leaving only `Ticket Subject + [SEP] + Ticket Description`.

### 4.3 Final Label Distributions

Measured on the `4,000` sampled tickets:
- **Intent:** `Technical: 2,470 (61.75%)`, `Billing: 493 (12.33%)`, `Service: 444 (11.10%)`, `Account: 369 (9.23%)`, `General: 224 (5.60%)` (`sum = 4,000`).
- **Sentiment:** `Neutral: 2,303 (57.58%)`, `Negative: 1,618 (40.45%)`, `Positive: 79 (1.98%)` (`sum = 4,000`).
- **Priority (original dataset labels):** `Medium: 1,035 (25.88%)`, `High: 1,001 (25.03%)`, `Low: 986 (24.65%)`, `Critical: 978 (24.45%)` (`sum = 4,000`).

### 4.4 Intent Label Audit

A structural audit (`reports/intent_label_audit_report.md`) resolved why `Technical` dominates the dataset. Ten of the sixteen `Ticket Subject` categories are genuinely technical hardware/software topics, accounting for **`2,477`** records (`61.92%`). After label-rule correction (`-62` from initial `2,532`), the final `Technical` Intent label count is **`2,470`** (`61.75%`). These are distinct quantities—subject-category membership (`2,477`) versus post-audit Intent labels (`2,470`).

**Human Validation Limitation:** The intent-label audit identified **`17` records (`0.43%`, `intent_review_required=True`, `Low` audit confidence) requiring human validation**. These records remain pending human validation and must not be represented as 100% human-validated labels; the audit served strictly as a label-quality investigation.

### 4.5 Controlled Class-Imbalance Investigation

A controlled experiment (`reports/final/class_imbalance_investigation.md`) tested `class_weight="balanced"` across all three tasks using identical splits, preprocessing, and `random_state=42`, selecting configurations on validation Macro F1 and evaluating once on `data/ml/test.csv`:

| Task | Majority / Minority Ratio | Unbalanced Test Macro F1 | Balanced Test Macro F1 | Minority Class Impact | Final Decision |
|---|---|---:|---:|---|---|
| **Intent** | `11.03 : 1` (`Technical` 61.75% vs `General` 5.60%) | `0.9955` (`EXP_05`) | `0.9897` (`EXP_10` fixed) / `0.9938` (`EXP_20` best) | `Account`, `Service`, `General` already `1.0000` recall; balancing lowers `Account` F1 (`1.0000 -> 0.9821`) | **`class_weight=None`** (`BASELINE_BETTER`) |
| **Sentiment** | `29.15 : 1` (`Neutral` 57.58% vs `Positive` 1.98%) | `0.7408` (`EXP_35`) | `0.8097` (`EXP_40`) | `Positive` recall doubles (`0.1538 -> 0.3077`); `Positive` F1 rises (`0.2667 -> 0.4706`) with no `Neutral`/`Negative` loss | **`class_weight="balanced"`** (`BALANCED_BETTER`) |
| **Priority** | `1.06 : 1` (`Medium` 25.88% vs `Critical` 24.45%) | `0.2697` (`EXP_03`) | `0.2686` (`EXP_08`) | Difference `0.0011`; all classes ~0.22–0.32 F1 | **Retain balanced as supporting-only** (`NO_MEANINGFUL_DIFFERENCE`) |

**Engineering Takeaways:**
- For **Intent**, the dataset itself is genuinely Technical-heavy, and balancing was tested (`EXP_10`, `EXP_20`), but the unbalanced `LogisticRegression` (`EXP_05`) achieved higher Macro F1 (`0.9955`) and cleaner precision. Class imbalance is not "solved" for out-of-distribution phrasing—natural queries outside training templates still lean toward `Technical`—but `class_weight="balanced"` is not the right fix.
- For **Sentiment**, `Positive` (`79/4,000`) is severely underrepresented, and `class_weight="balanced"` materially improved `Positive` recall and Macro F1 (`+0.0689`).
- For **Priority**, source labels are almost perfectly balanced (`1.06:1`), so the ~27% accuracy reflects weak textual signal rather than class imbalance; deterministic business rules handle operational priority instead.

---

## 5. Machine Learning Implementation

### 5.1 Model Selection Evidence

For each task (`Intent`, `Sentiment`, `Priority`), `40` experiments compared two linear model families (`LogisticRegression` and `LinearSVC`), two TF-IDF representations (`word` `(1,2)` and `char_wb` `(3,5)`), regularization `C`, and `class_weight` (`None` vs `balanced`) on the `601`-row validation split.

### 5.2 Official Model Configurations

| Task | Exp | Model & Vectorizer | Hyperparameters | Role | Model SHA-256 |
|---|---|---|---|---|---|
| **Intent** | `EXP_05` | `LogisticRegression`, Word TF-IDF `(1,2)` | `C=4.0`, `class_weight=None`, `max_iter=2000` | Primary | `dbb84e5c03f0139cae330c1d8f46d0b4763f555e8dc2dbeb7c1ac9b840bde40e` |
| **Sentiment** | `EXP_40` | `LinearSVC`, Char TF-IDF `(3,5)` | `C=4.0`, `class_weight="balanced"`, `max_iter=5000` | Primary | `2bef03daa8ec4b23a6199e8e246f7eceebe26bb0c64b12664bb23e69917096` |
| **Priority** | `EXP_08` | `LogisticRegression`, Word TF-IDF `(1,2)` | `C=1.0`, `class_weight="balanced"`, `max_iter=2000` | Supporting-Only | `f6b1f3408b32391c59c9c688604eef95dacdeef2163d621930378fb95e2561fa` |

---

## 6. Classification Evaluation

### 6.1 Per-Class Metrics (Held-Out Test `n = 600`)

**Intent (`EXP_05` — Overall: Accuracy `0.9967`, Macro Precision `0.9944`, Macro Recall `0.9968`, Macro F1 `0.9955`, Weighted F1 `0.9967`):**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Billing` | `0.9865` | `0.9865` | `0.9865` | 74 |
| `Technical` | `1.0000` | `0.9973` | `0.9986` | 370 |
| `Account` | `1.0000` | `1.0000` | `1.0000` | 55 |
| `Service` | `0.9853` | `1.0000` | `0.9926` | 67 |
| `General` | `1.0000` | `1.0000` | `1.0000` | 34 |

**Sentiment (`EXP_40` — Overall: Accuracy `0.9717`, Macro Precision `0.9823`, Macro Recall `0.7594`, Macro F1 `0.8097`, Weighted F1 `0.9679`):**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Positive` | `1.0000` | `0.3077` | `0.4706` | 13 |
| `Neutral` | `0.9634` | `0.9913` | `0.9771` | 345 |
| `Negative` | `0.9834` | `0.9793` | `0.9814` | 242 |

**Priority (`EXP_08`, Supporting-Only — Overall: Accuracy `0.2717`, Macro Precision `0.2697`, Macro Recall `0.2707`, Macro F1 `0.2686`, Weighted F1 `0.2698`):**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Low` | `0.2842` | `0.3600` | `0.3176` | 150 |
| `Medium` | `0.2819` | `0.2515` | `0.2658` | 167 |
| `High` | `0.2248` | `0.2164` | `0.2205` | 134 |
| `Critical` | `0.2879` | `0.2550` | `0.2705` | 149 |

### 6.2 Confusion Matrices

Plot artifacts are stored at `reports/intent/test_confusion_matrix.png`, `reports/sentiment/test_confusion_matrix.png`, and `reports/priority/test_confusion_matrix.png`:
- **Intent (`Billing, Technical, Account, Service, General`):** `[[73, 0, 0, 1, 0], [1, 369, 0, 0, 0], [0, 0, 55, 0, 0], [0, 0, 0, 67, 0], [0, 0, 0, 0, 34]]`
- **Sentiment (`Positive, Neutral, Negative`):** `[[4, 8, 1], [0, 342, 3], [0, 5, 237]]`
- **Priority (`Low, Medium, High, Critical`):** `[[54, 35, 30, 31], [56, 42, 34, 35], [40, 37, 29, 28], [40, 35, 36, 38]]`

### 6.3 Interpretation

Intent (`0.9955` Macro F1) and Sentiment (`0.9717` accuracy) reproduce the weak-supervision labeling rules reliably on in-distribution text, but `Positive` sentiment only has `13` test examples (`4/13` recalled) and natural-language `General` queries outside training templates can fall back to `Technical`. The Priority classifier is not reliable enough to drive operational decisions from text alone, which is why it is retained strictly as supporting evidence while `DecisionEngine` governs operational priority.

---

## 7. Decision Engine, Routing, and Escalation

### 7.1 Routing

`INTENT_TO_TEAM` in `src/decision/decision_schemas.py` maps:
- `Billing -> Finance`
- `Technical -> Technical Support`
- `Account -> Account Support`
- `Service -> Service Operations`
- `General -> Customer Support`

### 7.2 Operational Priority

`DecisionEngine.decide()` assigns `operational_priority` deterministically: `Critical` for severe payment/POS outages (`CRITICAL_OUTAGE_PATTERNS`), `High` for financial risk (`FINANCIAL_RISK_PATTERNS`) or prolonged unresolved complaints (`PROLONGED_UNRESOLVED_PATTERNS`), `Low` for informational `General` inquiries, and `Medium` for standard support tickets.

### 7.3 Escalation and Review

`INTENT_CONFIDENCE_THRESHOLD = 0.55` and `SENTIMENT_CONFIDENCE_THRESHOLD = 0.75` (non-probability `LinearSVC` margin) are defined as module constants in `src/decision/decision_schemas.py`. These thresholds are **configurable through `DecisionEngine(...)` construction, but not externally configurable through environment variables, API, or dashboard at runtime.** Two independent flags govern triage:
- `escalation_required=True` signals business-rule escalation (outage, financial risk, prolonged unresolved).
- `needs_review=True` signals low ML intent confidence (`< 0.55` when no deterministic domain rule matched).
- `escalation_reason_type` disambiguates them explicitly as `BUSINESS_ESCALATION` (prioritized if both are True), `ML_CONFIDENCE_REVIEW` (`escalation_required=False` and `needs_review=True`), or `NONE`.

### 7.4 Required Assessment Scenarios

All 11 assessment scenarios are implemented and executed across 2 pytest test functions (`test_final_assessment_cases_01_to_10` and `test_final_assessment_case_11_rag_service_unavailable`) in `tests/test_final_assessment_scenarios.py` against `create_app`:

| Case | Input | Expected | Actual | Status | Evidence |
|---|---|---|---|---|---|
| **CASE 01** | `"I was charged twice for my monthly subscription, and nobody has responded to my complaint for three days."` | `Billing` / `Finance`, `High`, Escalation required, `KB-BILL-001` | Raw ML predicted `Technical (0.7415)` / `Neutral (0.2755)` (raw intent incorrect); financial/prolonged rules overrode to `Finance` / `High` / `escalation_required=True` / `BUSINESS_ESCALATION`; RAG `ANSWERED` (`KB-BILL-001`, `0.8407`) | **PARTIAL** | `test_final_assessment_cases_01_to_10` |
| **CASE 02** | `"Our POS system is completely down and we cannot process any customer payments."` | `Technical`, `Negative`, `Critical`, `Technical Support`, Immediate Escalation | Raw ML `Technical (0.8271)` / `Negative (0.9529)`; Decision `Technical Support` / `Critical` / `Immediate Human Escalation` / `BUSINESS_ESCALATION`; RAG `ANSWERED` (`KB-TECH-001`, `0.8883`) | **PASS** | `test_final_assessment_cases_01_to_10` |
| **CASE 03** | `"I forgot my password and cannot log into my account."` | `Account` / `Account Support` / `KB-ACCT-001` | Raw ML `Account (0.8843)` / `Negative (3.3930)`; Decision `Account Support` / `Medium` / `needs_review=False` / `NONE`; RAG `ANSWERED` (`KB-ACCT-001`, `0.9179`) | **PASS** | `test_final_assessment_cases_01_to_10` |
| **CASE 04** | `"The application crashes with an error code every time I open settings."` | `Technical Support`, `Medium`, no false escalation | `Technical (0.9244)`, `Technical Support`, `Medium`, `NONE`; RAG `ABSTAINED` (`insufficient_concept_coverage`) | **PASS** | `test_final_assessment_cases_01_to_10` |
| **CASE 05** | `"I can't sign in to my account."` | Account or confidence review | `Account (0.3458)`, `Account Support`, `Medium`, `needs_review=True`, `ML_CONFIDENCE_REVIEW`; RAG `ANSWERED` (`KB-ACCT-001`, `0.8785`) | **PASS** | `test_final_assessment_cases_01_to_10` |
| **CASE 06** | `"Can you arrange commercial shipping from Earth to Mars?"` | `ABSTAINED`, `[]` citations | `ABSTAINED` (`unsupported_concepts_oov`), `citations=[]`, `used_document_ids=[]` | **PASS** | `test_final_assessment_cases_01_to_10` |
| **CASE 07** | `"I cancelled my enterprise hardware warranty and also need help with the related billing."` | Ambiguous/review or escalation | `ESCALATED` (`ambiguous_or_conflicting_evidence`), `citations=[]` | **PASS** | `test_final_assessment_cases_01_to_10` |
| **CASE 08** | `"I cannot sign in to my account and I was charged twice for my subscription."` | Billing precedence + secondary intent | `Finance`, `High`, `BUSINESS_ESCALATION`, `secondary_intents=["Account"]`, RAG `ESCALATED` | **PASS** | `test_final_assessment_cases_01_to_10` |
| **CASE 09** | `"my passwrd reset linkk isnt workngg help pls"` | Password-reset / Account intent or review | ML Intent `Technical (0.7096)` (> `0.55` threshold), `needs_review=False`, `NONE`, routed to `Technical Support`; RAG `ABSTAINED` (`unsupported_concepts_oov`) | **PARTIAL** | `test_final_assessment_cases_01_to_10` |
| **CASE 10** | Blank description & extra `ml_predictions` field | `422` validation rejection | Both returned `422` | **PASS** | `test_final_assessment_cases_01_to_10` |
| **CASE 11** | Simulated RAG startup failure | Sanitized `503` without traceback | `503` (`service_unavailable`), no path or traceback leakage | **PASS** | `test_final_assessment_case_11_rag_service_unavailable` |

Note on password-reset phrasing: while `"I forgot my password and cannot log into my account."` (CASE 03) classifies cleanly as `Account (0.8843)`, phrasings lacking `"account"` such as `"How long does a password reset link remain valid?"` previously scored `Technical (0.5261)` and triggered `ML_CONFIDENCE_REVIEW` while RAG still answered from `KB-ACCT-001`. In **CASE 09** (`PARTIAL`), the ML classifier misclassified the noisy password-reset ticket as `Technical` (`0.7096` > `0.55`), so no ML confidence review was triggered and the ticket misrouted to `Technical Support`; RAG safely abstained (`unsupported_concepts_oov`) rather than hallucinating, demonstrating safe RAG fallback but not a correct classification/routing result.

### 7.5 Multiple Complaints and Precedence

In CASE 08, `financial_risk` overrides the raw ML `Account` prediction (`0.4985`) to primary route `Finance` (`High`, `BUSINESS_ESCALATION`) and surfaces `"Account"` in `secondary_intents`. The system supports one primary routing team per ticket rather than multi-team dispatch.

---

## 8. RAG Resolution

### 8.1 Knowledge Base

The internal KB (`data/knowledge_base/knowledge_base.jsonl`) contains `18` structured articles across 5 domains: `Billing: 4`, `Technical: 4`, `Service: 4`, `Account: 3`, `General: 3`.

### 8.2 Retrieval Evaluation

The RAG evaluation uses three distinct evaluation datasets/stages rather than one shared test set: retrieval comparison uses `60` queries from `data/knowledge_base/retrieval_eval.jsonl` (`55` answerable, `5` unsupported); evidence sufficiency/abstention uses a held-out `n = 40` subset from `data/knowledge_base/evidence_eval.jsonl` (`85` total); deterministic extractive grounded response/citation evaluation uses a held-out `n = 36` subset from `data/knowledge_base/generation_eval.jsonl` (`78` total).

Retrieval results on `retrieval_eval.jsonl` (`60` queries; `reports/rag/task_4_2h_comparison_results.json`):
- **TF-IDF (Production Default):** `Recall@1 = 0.8545`, `Recall@3 = 0.9636`, `Recall@5 = 0.9636`, `MRR = 0.9060`, warm mean `0.6666 ms` (`median = 0.6380 ms`, `p95 = 0.9253 ms`, `build = 6.58 ms`).
- **Semantic (`all-MiniLM-L6-v2` + `IndexFlatIP`, Experimental):** `Recall@1 = 0.9273`, `Recall@3 = 1.0000`, `Recall@5 = 1.0000`, `MRR = 0.9576`, warm mean `8.0008 ms` (`median = 7.8437 ms`, `p95 = 10.2145 ms`, cold model load/index build `6762.10 ms`).

TF-IDF remains the production default because it delivers `0.9636` Recall@3 with sub-millisecond warm latency, zero cold-start model-loading cost, offline determinism, and simple deployment—while bootstrap comparison between TF-IDF and MiniLM was not statistically conclusive.

### 8.3 Answer / Abstention / Escalation & 8.4 Deterministic Extractive Grounded Response Assembly

- **Evidence Gating (`evidence_eval.jsonl`, `n = 40` held-out):** `Accuracy = 0.825`, `False Answer Rate = 0.2174`, `False Abstention Rate = 0.1176`.
- **Deterministic Extractive Grounded Response Assembly (`generation_eval.jsonl`, `n = 36` held-out):** `Answerable Response Rate = 0.8333`, `Correct Abstention Rate = 0.8889`, `Incorrect Answer Rate = 0.1111`, `Incorrect Abstention Rate = 0.1667`, `Required Fact Coverage = 0.8056`, `Response Completeness = 0.7778`, `Grounded Response Rate = 1.0000`, `Supported Claim Rate = 1.0000`, `Citation Validity Rate = 1.0000`, `Citation F1 = 0.9091`, `Strict Abstain Match Rate = 0.9286`.

`GroundedGenerator` (`src/rag/generator.py`) uses `ExtractiveClaimBackend` to select and assemble supported KB sentences, validate lexical containment (`>= 0.85`) and 100% numeric-token preservation, and attach citations to supported claims—there is no generative LLM synthesis in this component. These metrics show that when extractive assembly emits an answer, every claim is grounded and cited within the KB, though `16.67%` of answerable held-out queries were conservatively abstained.

---

## 9. Real Response Examples

### Customer-Facing Extractive Response Example (`CASE 03`, `RAGPipeline.resolve`)

- **Customer Input:** `"I forgot my password and cannot log into my account."`
- **Retrieved Evidence / KB Citation:** `[KB-ACCT-001: Password Recovery and Self-Service Reset]` (`source: "internal_support_kb"`)
- **Final Customer-Facing Response (deterministic extractive grounded response assembly via `ExtractiveClaimBackend`):**
  > `"If you cannot remember your password, select 'Forgot Password' on the sign-in screen and enter your registered account email. Escalate to Account Support if you no longer have access to the registered email address or if multiple reset attempts fail to deliver. (Sources: [KB-ACCT-001: Password Recovery and Self-Service Reset])"`
- **Why Grounded:** `GroundedGenerator` (`src/rag/generator.py`) assembled two supported sentences verbatim from `KB-ACCT-001` passing lexical containment (`>= 0.85`) and `100%` numeric preservation (`grounding_confidence = 0.8992` direct / `0.9179` with `"Password reset"` subject in API), with no generative LLM synthesis.

### Additional Regime Outcomes (`tests/test_final_assessment_scenarios.py`)
1. **Supported Answer (`CASE 03`):** `status="ANSWERED"`, `used_document_ids=["KB-ACCT-001"]`, `grounding_confidence=0.9179`.
2. **Unsupported Abstention (`CASE 06`):** `status="ABSTAINED"`, `abstention_reason="unsupported_concepts_oov"`, `citations=[]`.
3. **Ambiguous Escalation (`CASE 07`):** `status="ESCALATED"`, `abstention_reason="ambiguous_or_conflicting_evidence"`, `citations=[]`.

---

## 10. REST API, Dashboard, Audit, and History

### 10.1 API & 10.2 Configuration

Seven endpoints are exposed (`GET /health`, `POST /api/v1/classify`, `/decision`, `/resolve`, `/tickets/process`, `GET /api/v1/analytics/summary`, `/tickets`) with strict `extra="forbid"` schemas (`422` on invalid/extra fields), `503` when dependencies are unready, and sanitized `500` responses. Default dashboard base URL is `DASHBOARD_API_BASE_URL=http://127.0.0.1:8000`; offline HF env uses `HF_HOME=D:\huggingface_cache` and `HF_HUB_OFFLINE=1`. Decision thresholds (`0.55` / `0.75`) are configurable through `DecisionEngine(...)` construction, but not externally configurable through environment variables, API, or dashboard at runtime.

### 10.3 Audit and History

`AuditLogger` emits PII-free JSON `AuditEvent`s to `api.audit` and a bounded `deque(maxlen=500)` (not persistent, distributed, or tamper-evident). `TicketHistoryStore` (`data/runtime/ticket_history.db`) persists 15 PII-free columns with `correlation_id` idempotency and `tmp_path` test isolation (`tests/conftest.py`).

### 10.4 Dashboard

The 5-tab Streamlit UI (`Overview`, `Classification Analytics`, `Routing & Escalation`, `RAG Analytics`, `Ticket Processing`) fetches live data strictly through `DashboardAPIClient` with zero direct `DecisionEngine`, `RAGPipeline`, `joblib`, or `sqlite3` imports. Zero-count canonical categories (`General`, `Positive`, `Low`, `Customer Support`) are preserved, and `Business Escalations` are displayed separately from `ML Confidence Reviews`.

---

## 11. Edge-Case and Failure Verification

`CASE 06`–`CASE 11` and `tests/test_api_analytics.py` confirm graceful handling of out-of-domain queries (`ABSTAINED`), multi-doc conflicts (`ESCALATED`), noisy spelling, malformed/extra-field payloads (`422`), corrupt SQLite (`503`), and closed-DB persistence failures (`200` on `/tickets/process`).

---

## 12. LLM Baseline Comparison — Mandatory

**LLM Baseline: PASS** (`600/600` held-out examples evaluated; `0` failures; `0%` failure rate).

- **Model & Local Path:** `Qwen/Qwen2.5-0.5B-Instruct` (`D:\qwen2.5-0.5b-instruct-local`, `model.safetensors` `988,097,824` bytes, SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`).
- **Protocol:** Zero-shot evaluation on frozen `data/ml/test.csv` (`n = 600`, SHA-256 `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`), `Ticket Subject` + `Ticket Description` only, `transformers-cpu` (`dtype=torch.float32`, `do_sample=False`, `temperature=0.0`, `max_new_tokens=32`, `local_files_only=True`). Intent (`5` classes) and Sentiment (`3` classes) were evaluated; Priority was intentionally excluded from the primary LLM baseline (`supporting_only=True`). Source artifacts: `reports/llm/task_4_5b_llm_baseline_report.md` and `reports/llm/task_4_5b_llm_metrics.json`.
- **LLM Results (`600/600` valid predictions, `0` failures):**
  - **Intent:** Accuracy = `0.4017`, Macro Precision = `0.1598`, Macro Recall = `0.2585`, Macro F1 = `0.1581`.
  - **Sentiment:** Accuracy = `0.5700`, Macro Precision = `0.2577`, Macro Recall = `0.3308`, Macro F1 = `0.2445`.
  - **Latency (includes JSON parsing, excludes model load):** Mean = `3177.634 ms`, Median = `3234.025 ms`, P95 = `3514.851 ms`, Total evaluation time = `1906.8459 seconds`.

| Metric | Supervised ML | Qwen2.5-0.5B-Instruct |
|---|---:|---:|
| Intent Macro F1 | `0.9955` | `0.1581` |
| Sentiment Macro F1 | `0.8097` | `0.2445` |
| LLM valid prediction rate | `N/A` | `100%` |
| LLM failure rate | `N/A` | `0%` |
| Mean inference latency | `0.1884 ms` | `3177.634 ms` |

*Note: Latency figures come from their respective evaluation pipelines (`Intent LogisticRegression` metadata vs. `evaluate_llm_baseline.py` CPU loop including JSON parsing) and are not perfectly identical end-to-end benchmarks.*

**Engineering Interpretation:**  
Qwen strongly collapsed toward `Technical` and `General` for Intent (`Billing`, `Account`, and `Service` recall = `0`) and toward `Neutral` for Sentiment (`Positive` recall = `0`, `Negative` recall = `0.0041`). Class imbalance contributes to minority-class behavior but is not the sole cause: the project's separate imbalance investigation (`reports/final/class_imbalance_investigation.md`) showed that Intent balancing did not improve the official supervised model (`class_weight=None` retained), whereas Sentiment balancing improved `Positive` recall (`0.1538 -> 0.3077`) and was retained; the frozen test set was not rebalanced.

> The completed experiment is a zero-shot `Qwen2.5-0.5B-Instruct` baseline versus the project's task-specific supervised classifiers. The small zero-shot model performed substantially worse on this domain-specific taxonomy. Class imbalance likely contributed to minority-class recall problems, but the result should not be generalized to larger, few-shot, fine-tuned, or domain-adapted LLMs.

---

## 13. Testing, Verification, and Latency

- **Full Pytest Suite (at commit `190ada2`):** `.\.venv\Scripts\python.exe -m pytest -q --ignore=tests/test_final_assessment_scenarios.py` -> **`230 passed in 44.36s`** (`0` failed, `0` skipped).
- **Full Pytest Suite (current working tree incl. untracked `tests/test_final_assessment_scenarios.py`):** `.\.venv\Scripts\python.exe -m pytest -q` -> **`232 passed in 56.64s`** (`0` failed, `0` skipped).
- **RAG Suite:** `61 passed in 12.67s`.
- **Final Assessment Scenarios:** `2 passed in 0.62s` (`2` pytest test functions executing all `11` assessment scenarios in `tests/test_final_assessment_scenarios.py`).
- **Warm Component Latency (`Python 3.13.5`, Windows CPU-only, `scikit-learn 1.6.1`):**
  - Intent `EXP_05`: `mean = 0.1884 ms`, `median = 0.1814 ms`, `p95 = 0.2475 ms`.
  - RAG TF-IDF: `mean = 0.6666 ms`, `median = 0.6380 ms`, `p95 = 0.9253 ms` (`600` timed queries).
  - RAG Semantic: `mean = 8.0008 ms`, `median = 7.8437 ms`, `p95 = 10.2145 ms`.
  - End-to-end API load testing (p95/median under concurrency) was not performed.

---

## 14. Limitations and Trade-offs

1. **LLM Baseline Scope (`Qwen2.5-0.5B-Instruct`):** Only one `0.5B` zero-shot LLM was evaluated on CPU (`no few-shot prompting`, `no fine-tuning`, `no larger LLM comparison`, `Priority excluded from primary LLM baseline`); this is not a universal LLM-vs-ML conclusion.
2. **Intent OOD Generalization:** Non-template `General` or paraphrased queries can fall back to `Technical` (`61.75%` majority).
3. **`Positive` Sentiment Recall:** `0.3077` (`79/4,000` `Positive` records).
4. **Weak Priority Lexical Signal:** `0.2686` Macro F1; retained as supporting-only while rules govern operational priority.
5. **Deterministic Extractive RAG & TF-IDF OOV Sensitivity:** No NLI/LLM synthesis (`SemanticRetriever` remains experimental).
6. **Single Primary Route:** Multi-complaint tickets route to one primary team plus `secondary_intents`.
7. **Prototype Local Persistence:** `data/runtime/ticket_history.db` holds synthetic/demo traffic; `AuditLogger` is bounded in-memory (`deque(maxlen=500)`).
8. **No End-to-End Load Benchmark:** Component latencies are verified; high-concurrency API p95 was not benchmarked.

---

## 15. Reproducibility and All 8 Submission Requirements

### 15.1 Setup and Run

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:HF_HOME="D:\huggingface_cache"
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
# Second terminal:
$env:DASHBOARD_API_BASE_URL="http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

### 15.2 Repository Evidence Index

`README.md`, `requirements.txt`, `docs/api.md`, `src/ml/`, `src/models/`, `src/decision/`, `src/rag/`, `src/api/`, `src/dashboard/`, `scripts/evaluate_llm_baseline.py`, `tests/`, `models/`, `data/`, `reports/`.

---

## 16. Demonstration Plan

1. Launch FastAPI (`uvicorn`) and Streamlit (`streamlit run src/dashboard/app.py`).
2. Confirm `/health` (`200 OK`) and `/docs`.
3. Submit **CASE 01** (duplicate charge -> `Finance`, `High`, `BUSINESS_ESCALATION`, `KB-BILL-001`) and **CASE 02** (POS outage -> `Technical Support`, `Critical`, `Immediate Human Escalation`, `KB-TECH-001`) in Tab 5.
4. Review canonical distributions and separated escalation metrics in Tabs 1–4.

---

## 17. Final Metrics Snapshot

- **Intent (`EXP_05`):** Acc `0.9967`, Macro F1 `0.9955`
- **Sentiment (`EXP_40`):** Acc `0.9717`, Macro F1 `0.8097`, Positive Recall `0.3077`
- **Priority (`EXP_08`, supporting-only):** Acc `0.2717`, Macro F1 `0.2686`
- **RAG TF-IDF (default):** `R@1=0.8545`, `R@3=0.9636`, `MRR=0.9060`, warm mean `0.6666 ms`
- **RAG Generation (`n=36`):** Grounded `1.0000`, Citation Validity `1.0000`, Citation F1 `0.9091`
- **LLM Baseline (`Qwen2.5-0.5B-Instruct`, zero-shot, `n = 600`):** Intent Acc `0.4017`, Intent Macro F1 `0.1581`; Sentiment Acc `0.5700`, Sentiment Macro F1 `0.2445`; `600/600` valid (`0` failures); Mean latency `3177.634 ms` (`PASS`)

---

## 18. Final Submission Checklist

- [x] Leakage-safe grouped dataset split (`2,799 / 601 / 600`)
- [x] Trained Intent & Sentiment classifiers (+ supporting-only Priority)
- [x] Deterministic Decision Engine + `General -> Customer Support` + `escalation_reason_type`
- [x] Grounded RAG pipeline + TF-IDF vs Semantic benchmark
- [x] FastAPI 7 endpoints + OpenAPI + sanitized error handling
- [x] 5-tab Streamlit dashboard + PII-free SQLite history
- [x] Automated test suite passing (`230 passed` at `190ada2`; `232 passed` incl. `tests/test_final_assessment_scenarios.py`)
- [x] Mandatory LLM baseline comparison on held-out test set (`600/600` evaluated with `Qwen2.5-0.5B-Instruct`)
- [ ] **Demo video URL (`GAP / NOT PROVIDED`)**

---

## 19. Appendix A — Evidence Index

`reports/data_quality_report.md`, `reports/eda_ml_problem_definition.md`, `reports/intent_label_audit_report.md`, `reports/task_3_1_ml_split_report.md`, `reports/ml/final_model_selection.json`, `reports/rag/final_rag_system_evaluation_report.md`, `reports/rag/task_4_2h_comparison_results.json`, `reports/rag/task_4_2e_generation_metrics.json`, `reports/api/final_api_evaluation_report.md`, `reports/dashboard/task_4_4i_final_live_dashboard_verification_report.md`, `reports/llm/task_4_5b_llm_baseline_report.md`, `reports/final/class_imbalance_investigation.md`, `reports/final/task_4_5a_assessment_compliance_audit.md`, `reports/final/task_4_5c_documentation_compliance_report.md`.

## 20. Appendix B — Interview Defense Points

1. **Why TF-IDF over MiniLM in production RAG?** Zero cold-start (`6.58 ms` vs `6,762 ms` load/build), `0.6666 ms` warm latency, offline determinism, and `0.9636` Recall@3.
2. **Why `class_weight=None` for Intent vs `balanced` for Sentiment?** Controlled experiments proved balancing hurt Intent Macro F1 (`0.9955 -> 0.9897`) while doubling Sentiment `Positive` recall (`0.1538 -> 0.3077`).
3. **Why is Priority `supporting_only`?** Near-random lexical signal (`0.2686` Macro F1) makes deterministic SLA rules necessary for `Critical` and `High` tickets.

## 21. Appendix C — Final Truth Check

- Unresolved submission items: **Demo video (`GAP / NOT PROVIDED`)**
- Unresolved `[FILL]` / `TODO` / `TBD` draft markers: **0**
- Removed behavioral artifacts cited as final evidence: **No**
- Frozen `data/ml/test.csv` SHA-256 verified: **`cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`**
- Mandatory LLM baseline evaluated on `600/600` frozen test examples (`0` failures): **Yes** (`reports/llm/task_4_5b_llm_metrics.json`)
- Pytest verified at `190ada2` (`230 passed in 44.36s`) and current working tree (`232 passed in 56.64s`): **Yes**
