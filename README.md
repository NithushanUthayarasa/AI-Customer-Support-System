# AI-Powered Customer Support Intelligence & Ticket Resolution System

A functional prototype for automated customer-support ticket triage, deterministic operational routing, citation-grounded Retrieval-Augmented Generation (RAG), FastAPI service delivery, and Streamlit operations analytics.

---

## Overview

The **AI-Powered Customer Support Intelligence & Ticket Resolution System** processes incoming customer-support tickets end-to-end by combining supervised machine-learning classifiers, deterministic business rules, an evidence-gated RAG pipeline, PII-free audit logging, and a decoupled operations dashboard.

Rather than relying on a single LLM for classification or response generation, the system separates responsibilities across specialized components:

- **Supervised ML Classification:** Classifies ticket Intent, Sentiment, and supporting-only Priority using trained linear models and TF-IDF features.
- **Deterministic Decision Engine:** Applies explicit business rules, confidence thresholds, and root-cause precedence to determine operational priority, department routing, and human escalation.
- **Evidence-Gated RAG Pipeline:** Retrieves relevant internal knowledge-base articles, verifies evidence sufficiency, and produces grounded extractive responses with verifiable citations—or abstains/escalates when evidence is insufficient.
- **FastAPI Backend:** Exposes strict, validated REST endpoints with correlation-ID idempotency, PII-free audit logging, and local SQLite outcome persistence.
- **Streamlit Dashboard:** Provides a 5-tab analytics and ticket-processing UI communicating exclusively with FastAPI over HTTP.

---

## Key Features

- **Multi-Task Ticket Classification:** Intent (`Billing`, `Technical`, `Account`, `Service`, `General`), Sentiment (`Positive`, `Neutral`, `Negative`), and supporting-only Priority (`Low`, `Medium`, `High`, `Critical`).
- **Leakage-Safe Data Pipeline:** Grouped splitting with exact-duplicate and TF-IDF cosine similarity (`>= 0.85`) clustering via Union-Find, plus strict exclusion of PII, target, temporal, and post-resolution columns.
- **Deterministic Routing & Escalation:** Separates business-rule escalation (`BUSINESS_ESCALATION`) from low-confidence ML triage (`ML_CONFIDENCE_REVIEW`).
- **Grounded RAG with Safe Abstention:** TF-IDF production retrieval over 18 curated knowledge-base articles, evidence sufficiency gating, verifiable citations, and deterministic extractive response assembly.
- **Strict REST API:** 7 FastAPI endpoints with Pydantic `extra="forbid"` validation (`422`), readiness checks (`503`), sanitized internal errors (`500`), and `X-Correlation-ID` / `X-Request-ID` support.
- **Decoupled 5-Tab Dashboard:** Overview, Classification Analytics, Routing & Escalation, RAG Analytics, and interactive Ticket Processing.
- **PII-Free Audit & History:** Bounded in-memory JSON audit events (`deque(maxlen=500)`) and 15-column PII-free SQLite ticket history.
- **Offline LLM Benchmark:** Reproducible zero-shot `Qwen/Qwen2.5-0.5B-Instruct` classification baseline evaluated on the same 600-ticket held-out test set.

---

## System Architecture & Workflow

```text
Ticket Input (Subject + Description)
        │
        ▼
FastAPI Backend (src/api/main.py — Pydantic extra="forbid" validation)
        │
        ├──► Text Classification (Intent LR + Sentiment LinearSVC + Priority LR [supporting-only])
        │           │
        │           ▼
        ├──► Decision Engine (src/decision/decision_engine.py)
        │     ├── Routing Team (Finance / Technical Support / Account Support / Service Ops / Customer Support)
        │     ├── Operational Priority (Critical / High / Medium / Low)
        │     └── Escalation / Review (BUSINESS_ESCALATION / ML_CONFIDENCE_REVIEW / NONE)
        │           │
        │           ▼
        ├──► RAG Pipeline (src/rag/pipeline.py)
        │     ├── TF-IDF Retrieval (18 KB articles)
        │     ├── Evidence Check (ANSWER / ABSTAIN / ESCALATE)
        │     └── Grounded Extractive Response + Citations (or Safe Abstention)
        │           │
        │           ▼
        └──► AuditLogger (in-memory deque) & TicketHistoryStore (PII-free SQLite)
                    │
                    ▼
        FastAPI JSON Response ──► Streamlit Dashboard (src/dashboard/app.py via DashboardAPIClient)
```

---

## Technology Stack

- **Language & Runtime:** Python 3.13
- **Machine Learning & NLP:** `scikit-learn` (`LogisticRegression`, `LinearSVC`, `TfidfVectorizer`), `pandas`, `numpy`, `joblib`
- **RAG & Experimental Semantic Retrieval:** `TFIDFRetriever` (production default), `sentence-transformers` (`all-MiniLM-L6-v2`) + `faiss-cpu` (`IndexFlatIP`, experimental)
- **Backend API:** `FastAPI`, `Uvicorn`, `Pydantic`
- **Dashboard:** `Streamlit`, `httpx`
- **Persistence:** `sqlite3` (local prototype outcome history)
- **Offline LLM Baseline:** `transformers`, `torch` (CPU) for `Qwen/Qwen2.5-0.5B-Instruct` evaluation
- **Testing:** `pytest`

---

## Machine Learning

The classification system uses supervised machine-learning models rather than LLM-only classification. All three classifiers consume normalized text constructed exclusively from:

```text
Ticket Subject + " [SEP] " + Ticket Description
```

Customer names, emails, IDs, labels, operational metadata, and post-resolution fields are never passed to the models.

### Intent Classification (`EXP_05`)

- **Model:** `LogisticRegression` (`C=4.0`, `class_weight=None`, `max_iter=2000`)
- **Features:** Word TF-IDF (`ngram_range=(1, 2)`)
- **Classes:** `Billing`, `Technical`, `Account`, `Service`, `General`
- **Held-Out Test (`n = 600`):** Accuracy = **`99.67%`**, Macro F1 = **`99.55%`**

### Sentiment Classification (`EXP_40`)

- **Model:** `LinearSVC` (`C=4.0`, `class_weight="balanced"`, `max_iter=5000`)
- **Features:** Character TF-IDF (`analyzer="char_wb"`, `ngram_range=(3, 5)`)
- **Classes:** `Positive`, `Neutral`, `Negative`
- **Held-Out Test (`n = 600`):** Accuracy = **`97.17%`**, Macro F1 = **`80.97%`**, Positive Recall = **`30.77%`**
- **Note:** The `Positive` class has very few examples (`79 / 4,000` total; `13` in test), so overall accuracy should not be interpreted as uniform performance across all sentiment classes.

### Priority Analysis (`EXP_08` — Supporting-Only)

- **Model:** `LogisticRegression` (`C=1.0`, `class_weight="balanced"`, `max_iter=2000`)
- **Features:** Word TF-IDF (`ngram_range=(1, 2)`)
- **Classes:** `Low`, `Medium`, `High`, `Critical`
- **Held-Out Test (`n = 600`):** Accuracy = **`27.17%`**, Macro F1 = **`26.86%`**
- **Role:** **Supporting-only.** Because ticket text carries weak predictive signal for the original priority labels, this classifier does not control operational priority; final operational priority is determined deterministically by the Decision Engine.

---

## Decision Engine

The `DecisionEngine` (`src/decision/decision_engine.py`) decouples statistical ML predictions from operational business rules.

### Routing Table

| Effective Intent | Routing Team |
|---|---|
| `Billing` | `Finance` |
| `Technical` | `Technical Support` |
| `Account` | `Account Support` |
| `Service` | `Service Operations` |
| `General` | `Customer Support` |

### Operational Priority Rules

- **Critical:** Severe payment failures or POS outages that block business operations.
- **High:** Financial risk (duplicate charges, unauthorized charges, disputes) or prolonged unresolved complaints.
- **Medium:** Standard customer-support issues.
- **Low:** General informational inquiries.

### Confidence & Escalation

Configured thresholds in `src/decision/decision_schemas.py` (injectable via the `DecisionEngine(...)` constructor):

- **Intent confidence threshold:** `0.55`
- **Sentiment margin threshold:** `0.75` (`LinearSVC` decision margin)
- **Priority confidence threshold:** `0.40` (supporting signal only)

The engine distinguishes two independent review mechanisms:

- **Business Escalation (`escalation_required=True`):** Triggered by deterministic domain rules (critical outages, financial risk, prolonged unresolved complaints).
- **ML Confidence Review (`needs_review=True`):** Triggered when Intent confidence is below `0.55` and no deterministic domain rule overrides it.
- **`escalation_reason_type`:** `BUSINESS_ESCALATION`, `ML_CONFIDENCE_REVIEW`, or `NONE`.

---

## RAG Pipeline

The RAG pipeline (`src/rag/pipeline.py`) resolves tickets against a curated local knowledge base (`data/knowledge_base/knowledge_base.jsonl`) containing **18 articles** across 5 domains:

- `Billing`: 4 articles
- `Technical`: 4 articles
- `Service`: 4 articles
- `Account`: 3 articles
- `General`: 3 articles

### Workflow

1. Receive the customer query/ticket text.
2. Retrieve candidate knowledge-base articles.
3. Evaluate evidence sufficiency (`EvidenceAssessor`: `ANSWER`, `ABSTAIN`, or `ESCALATE`).
4. Assemble a grounded extractive customer-facing response (`GroundedGenerator` + `ExtractiveClaimBackend`) with verifiable citations, or abstain/escalate when reliable evidence is unavailable.

### Retriever Comparison (`60` queries: `55` answerable, `5` unsupported)

- **TF-IDF (Production Default):**
  - `Recall@1`: `0.8545` | `Recall@3`: `0.9636` | `Recall@5`: `0.9636` | `MRR`: `0.9060`
  - Warm mean latency: `0.6666 ms` | Warm P95: `0.9253 ms` | Index build: `6.58 ms`
- **Semantic (`all-MiniLM-L6-v2` + FAISS `IndexFlatIP`, Experimental):**
  - `Recall@1`: `0.9273` | `Recall@3`: `1.0000` | `Recall@5`: `1.0000` | `MRR`: `0.9576`
  - Warm mean latency: `8.0008 ms` | Warm P95: `10.2145 ms`

TF-IDF is retained as the production default because it delivers `0.9636` Recall@3 with sub-millisecond warm latency, zero cold-start model loading, and offline determinism.

### Evidence & Grounding Evaluation

- **Evidence Gating (`n = 40` held-out):** Accuracy = `82.50%`, False Answer Rate = `21.74%`, False Abstention Rate = `11.76%`.
- **Grounded Generation (`n = 36` held-out):** Grounded Response Rate = `100%`, Citation Validity = `100%`, Citation F1 = `0.9091`.

*Note: The knowledge base is intentionally small and manually curated for this prototype, and evidence gating / retrieval are not error-free.*

---

## Backend API & Audit / History

### FastAPI Service (`src/api/main.py`)

Exposes 7 REST endpoints (full schemas and examples in [docs/api.md](docs/api.md)):

```text
GET  /health
POST /api/v1/classify
POST /api/v1/decision
POST /api/v1/resolve
POST /api/v1/tickets/process
GET  /api/v1/analytics/summary
GET  /api/v1/analytics/tickets
```

- **Strict Validation:** Pydantic schemas enforce `extra="forbid"`, returning **HTTP `422`** on unknown fields or blank/whitespace-only inputs.
- **Error Handling:** Returns **HTTP `503`** when required ML/RAG subsystems are unavailable and sanitized **HTTP `500`** responses without exposing internal file paths or stack traces.
- **Idempotency:** `POST /api/v1/tickets/process` supports `X-Correlation-ID` and `X-Request-ID` headers.

### Audit Logging & PII-Free Ticket History

- **`AuditLogger` (`src/api/services/audit_logger.py`):** Emits PII-free JSON `AuditEvent` records to `api.audit` and retains recent events in an in-memory `deque(maxlen=500)`.
- **`TicketHistoryStore` (`src/api/services/history_store.py`):** Persists PII-free operational metadata (correlation ID, ticket ID, timestamps, predicted labels, routing team, escalation flags/reason type, RAG status, citation document IDs, and latency) to `data/runtime/ticket_history.db`.
- **Privacy Controls:** Raw ticket subjects, descriptions, customer names, email addresses, and API keys are never stored in audit logs or SQLite history.
- **Prototype Scope:** Both in-memory audit logging and local SQLite persistence are prototype-grade and not tamper-evident or distributed enterprise storage.

---

## Streamlit Dashboard

The 5-tab Streamlit UI (`src/dashboard/app.py`) communicates strictly through `DashboardAPIClient` over HTTP and never imports ML models, RAG internals, or SQLite directly:

1. **Overview:** Live API health, aggregate KPIs, and recent PII-free ticket outcomes.
2. **Classification Analytics:** Held-out classification evaluation metrics alongside live Intent, Sentiment, and Priority distributions.
3. **Routing & Escalation:** Live routing-team counts and separated `Business Escalations` vs. `ML Confidence Reviews (Only)`.
4. **RAG Analytics:** Held-out retrieval/generation metrics and live `ANSWERED` / `ABSTAINED` / `ESCALATED` breakdowns.
5. **Ticket Processing:** Interactive form calling `POST /api/v1/tickets/process` to display classification, routing, priority, escalation, grounded response, and citations.

---

## Data & Leakage Prevention

- **Raw Dataset:** `raw/customer_support_tickets.csv` (`8,469` records, `17` columns)
- **Sampled Dataset:** `data/sampled/customer_support_4000_raw.csv` (`4,000` records, `random_state=42`)
- **Grouped Splits:**
  - Training: **`2,799`** (`69.98%`)
  - Validation: **`601`** (`15.03%`)
  - Frozen Test: **`600`** (`15.00%`)
- **Duplicate & Near-Duplicate Prevention:**
  1. Normalizes `Ticket Subject` and `Ticket Description`.
  2. Identifies `25` exact-duplicate groups.
  3. Computes TF-IDF cosine similarity at a threshold of `0.85`.
  4. Clusters related records into `89` multi-record similarity groups using Union-Find.
  5. Assigns whole groups to `train`, `validation`, or `test` with `0` cross-split overlap.
  6. Fits TF-IDF vectorizers strictly on training data.
- **Excluded Fields:** `Customer Name`, `Customer Email`, `Ticket ID`, `Ticket Type`, `Ticket Priority`, `Ticket Status`, `Ticket Channel`, `Product Purchased`, `Date of Purchase`, `Customer Age`, `Customer Gender`, `Customer Satisfaction Rating`, `First Response Time`, `Time to Resolution`, `Resolution`, and target labels (`Intent`, `Sentiment`) are excluded from model inputs to prevent PII exposure, target leakage, temporal leakage, identifier leakage, post-resolution leakage, and metadata dependence.

---

## Installation & Configuration

### 1. Install Dependencies

From the repository root using the project virtual environment (`.venv`):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configuration

- **Dashboard API Target:** `DASHBOARD_API_BASE_URL` (defaults to `http://127.0.0.1:8000`).
- **Offline Hugging Face Cache (optional, for offline semantic/LLM tests):**
  ```powershell
  $env:HF_HOME="D:\huggingface_cache"
  $env:HF_HUB_OFFLINE="1"
  ```
- **Decision Engine Thresholds:** Default values (`0.55` Intent, `0.75` Sentiment margin, `0.40` Priority) are configured in `src/decision/decision_schemas.py` and overridable via the `DecisionEngine(...)` Python constructor.
- **External API Keys:** None required; all production ML and TF-IDF RAG components run locally.

---

## Running the Application

1. **Start the FastAPI backend first** (Terminal 1):

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

2. **Start the Streamlit dashboard** (Terminal 2):

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

3. **Open the interfaces:**
   - Streamlit Dashboard: `http://localhost:8501`
   - FastAPI Backend: `http://127.0.0.1:8000` (interactive OpenAPI docs at `http://127.0.0.1:8000/docs`)
4. **Process a ticket:** Open the **Ticket Processing** tab, enter a ticket subject/description, submit, and inspect the predicted classification, routing team, operational priority, escalation status, grounded RAG response, and citations.

---

## Edge Cases

- **Out-of-Domain Queries:** `RAGPipeline` returns `ABSTAINED` with empty citations (`[]`) when KB evidence is insufficient.
- **Ambiguous Complaints:** `EvidenceAssessor` escalates conflicting/ambiguous evidence (`ESCALATED`), and `DecisionEngine` flags low-confidence Intent predictions (`needs_review=True`).
- **Multiple Complaints:** `detect_secondary_intents()` surfaces `secondary_intents` while assigning one primary routing team.
- **Invalid Requests:** Blank descriptions or disallowed extra fields return HTTP `422`.
- **Subsystem Startup Failure:** Unavailable ML or RAG dependencies return a sanitized HTTP `503` without path or traceback leakage.

---

## Evaluation Results & Performance

### Supervised Classification vs. Offline Zero-Shot LLM Baseline (`n = 600` Frozen Test)

An offline zero-shot baseline was evaluated using `Qwen/Qwen2.5-0.5B-Instruct` on local CPU (`torch.float32`, `temperature=0.0`, sampling disabled, `600/600` valid predictions, `0` failures; Priority excluded as supporting-only):

| Task | Supervised ML Model | Supervised Accuracy | Supervised Macro F1 | Qwen2.5-0.5B-Instruct Accuracy | Qwen2.5-0.5B-Instruct Macro F1 |
|---|---|---:|---:|---:|---:|
| **Intent** | `LogisticRegression` (`EXP_05`) | `99.67%` | `99.55%` | `40.17%` | `15.81%` |
| **Sentiment** | `LinearSVC` (`EXP_40`) | `97.17%` | `80.97%` | `57.00%` | `24.45%` |
| **Priority** | `LogisticRegression` (`EXP_08`, supporting-only) | `27.17%` | `26.86%` | — | — |

*Note: The Qwen evaluation is a zero-shot baseline for a specific `0.5B` model on CPU and should not be generalized to larger, few-shot, fine-tuned, or domain-adapted LLMs.*

### Component-Level Warm Latency (Local CPU)

| Component | Mean Latency | P95 Latency |
|---|---:|---:|
| **Intent Classifier (`EXP_05`)** | `0.1884 ms` | `0.2475 ms` |
| **TF-IDF RAG Retrieval** | `0.6666 ms` | `0.9253 ms` |
| **Semantic RAG Retrieval (Experimental)** | `8.0008 ms` | `10.2145 ms` |
| **Qwen2.5-0.5B-Instruct Baseline (Zero-Shot)** | `3177.634 ms` | `3514.851 ms` |

*These are local component-level measurements, not production-scale API concurrency benchmarks.*

---

## Testing

Run the full automated test suite:

```powershell
$env:HF_HOME="D:\huggingface_cache"
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m pytest -q
```

Verified result: **`232 passed`, `0 failed`, `0 skipped`** in `43.72s`, covering dataset splitting, leakage prevention, model training/evaluation, intent label auditing, Decision Engine rules, RAG retrieval/evidence/generation, FastAPI endpoints, Streamlit dashboard behavior, LLM baseline harness, and end-to-end scenario tests. No production-scale load or concurrency testing was performed.

---

## Limitations & Future Improvements

1. **Weak Priority Classifier:** `27.17%` accuracy / `26.86%` Macro F1; restricted to `supporting_only=True` while `DecisionEngine` handles operational priority.
2. **Limited `Positive` Sentiment Data:** Only `79 / 4,000` `Positive` examples (`30.77%` test recall).
3. **Noisy / OOD Intent Inputs:** Non-template or misspelled queries can fall back to the `Technical` majority class (`61.75%`).
4. **Pending Intent Validation:** `17` records (`0.43%`) from the intent-label audit remain flagged for manual human validation.
5. **Single Primary Routing Team:** Multi-intent tickets surface advisory `secondary_intents` but route to one primary team rather than simultaneous multi-team dispatch.
6. **Constructor-Level Thresholds:** Confidence thresholds (`0.55` / `0.75` / `0.40`) are configured via `DecisionEngine(...)` in Python rather than environment variables, API, or dashboard controls.
7. **Prototype Audit & History Storage:** `AuditLogger` is in-memory (`deque(maxlen=500)`) and `TicketHistoryStore` is local SQLite (not tamper-evident or distributed).
8. **Limited Knowledge Base:** Only `18` manually curated articles are present.
9. **Imperfect Evidence Assessment:** Held-out evidence gating exhibits a `21.74%` false-answer rate and `11.76%` false-abstention rate.
10. **No Concurrency / Load Benchmark:** High-concurrency API load testing has not been performed.

---

## Project Structure

```text
├── config/
│   └── data_config.py                      # Paths, splits, and label constants
├── data/
│   ├── knowledge_base/knowledge_base.jsonl # 18 curated KB articles + eval sets
│   ├── ml/                                 # Train (2,799), val (601), frozen test (600)
│   ├── processed/                          # Labeled & audited intermediate datasets (gitignored)
│   ├── runtime/                            # Local SQLite ticket_history.db (gitignored)
│   ├── sampled/customer_support_4000_raw.csv
│   └── splits/                             # Intermediate split artifacts (gitignored)
├── docs/
│   └── api.md                              # REST API documentation
├── models/
│   ├── intent/                             # Frozen Intent model & vectorizer (gitignored)
│   ├── sentiment/                          # Frozen Sentiment model & vectorizer (gitignored)
│   └── priority/                           # Frozen Priority model & vectorizer (gitignored)
├── raw/
│   └── customer_support_tickets.csv        # Raw dataset (8,469 rows, gitignored)
├── reports/
│   ├── data_quality_report.md
│   ├── ml/final_model_selection.json
│   ├── rag/final_rag_system_evaluation_report.md
│   ├── llm/task_4_5b_llm_baseline_report.md
│   └── final/class_imbalance_investigation.md
├── scripts/
│   └── evaluate_llm_baseline.py            # Offline Qwen baseline evaluator
├── src/
│   ├── api/                                # FastAPI app, schemas, routes, audit & history
│   ├── dashboard/                          # Streamlit UI, API client, view modules
│   ├── data/                               # Dataset loading & sampling utilities
│   ├── decision/                           # Deterministic DecisionEngine & rules
│   ├── labeling/                           # Weak-supervision labeling & audit pipelines
│   ├── ml/                                 # Preprocessing, grouped splits, training & eval
│   └── rag/                                # KB, retrievers, evidence gate, generator
├── tests/                                  # 232 automated pytest tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Reproducibility

- **Deterministic Seeds:** `random_state=42` across dataset sampling, grouped splitting, and linear model training.
- **Frozen Evaluation Splits:** Held-out evaluation uses `data/ml/test.csv` (`600` rows, SHA-256 `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`).
- **Offline LLM Baseline Command:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_llm_baseline.py --model-id "D:\qwen2.5-0.5b-instruct-local" --local-files-only
  ```
