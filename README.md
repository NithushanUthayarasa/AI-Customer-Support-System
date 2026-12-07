# AI-Powered Customer Support Intelligence & Ticket Resolution System

An end-to-end customer support triage, operational routing, citation-verified RAG resolution, FastAPI service, and Streamlit intelligence dashboard system.

## Architecture & Components

1. **ML Classification (`src/ml/`, `src/models/`, `models/`):**
   - Trained classifiers on a leakage-safe grouped split (`4,000` sampled tickets: `2,799` train / `601` validation / `600` test, `random_state=42`):
     - **Intent (`LogisticRegression` + Word TF-IDF 1–2):** `Billing`, `Technical`, `Account`, `Service`, `General`
     - **Sentiment (`LinearSVC` + Char TF-IDF 3–5):** `Positive`, `Neutral`, `Negative`
     - **Priority (`LogisticRegression` + Word TF-IDF 1–2):** `Low`, `Medium`, `High`, `Critical` (**supporting-only**, non-authoritative)
2. **Decision Engine (`src/decision/`):**
   - Applies deterministic business rules on top of ML signals (`critical_outage`, `financial_risk`, `prolonged_unresolved`, `service_cancellation`, `general_info`) to assign `operational_priority` (`Low`, `Medium`, `High`, `Critical`), `routing_team` (`Billing -> Finance`, `Technical -> Technical Support`, `Account -> Account Support`, `Service -> Service Operations`, `General -> Customer Support`), `escalation_required`, `escalation_level`, `needs_review`, and `escalation_reason_type` (`BUSINESS_ESCALATION`, `ML_CONFIDENCE_REVIEW`, `NONE`).
3. **Grounded RAG Pipeline (`src/rag/`, `data/knowledge_base/`):**
   - **Knowledge Base:** 18 structured internal support articles across 5 domains.
   - **Production/Default Retriever:** Deterministic TF-IDF + cosine similarity (`Recall@1 = 0.8545`, `MRR = 0.9060`).
   - **Experimental Retriever:** `all-MiniLM-L6-v2` + FAISS `IndexFlatIP` (`Recall@1 = 0.9273`, `MRR = 0.9576`, not loaded by default).
   - **Evidence Gate & Grounded Generator:** Enforces `ANSWERED`, `ABSTAINED`, and `ESCALATED` outcomes with lexical/numeric claim grounding and verifiable citations.
4. **FastAPI Backend & PII-Free SQLite History (`src/api/`):**
   - Exposes 7 endpoints (`/health`, `/api/v1/classify`, `/api/v1/decision`, `/api/v1/resolve`, `/api/v1/tickets/process`, `/api/v1/analytics/summary`, `/api/v1/analytics/tickets`) — see [docs/api.md](docs/api.md).
   - Persists strictly PII-free ticket outcomes in `data/runtime/ticket_history.db` (idempotent by `correlation_id`; never stores raw `subject`, `description`, `query`, names, or emails).
5. **Streamlit Dashboard (`src/dashboard/`):**
   - 5-tab frontend (`Overview`, `Classification Analytics`, `Routing & Escalation`, `RAG Analytics`, `Ticket Processing`) communicating with FastAPI over HTTP (`DASHBOARD_API_BASE_URL`, default `http://127.0.0.1:8000`) and loading static offline evaluation artifacts without duplicating ML/RAG/SQLite logic.

## Project Structure

```text
├── config/                # Paths and configuration
├── data/                  # Processed datasets, ML splits, KB, and gitignored runtime SQLite DB
├── docs/                  # API documentation (docs/api.md)
├── models/                # Frozen ML .joblib artifacts and metadata JSONs
├── reports/               # ML, Decision, RAG, API, Dashboard, LLM, and Final Compliance reports
├── scripts/               # Evaluation utilities (including scripts/evaluate_llm_baseline.py)
├── src/
│   ├── api/               # FastAPI app, schemas, routes, audit logger, SQLite history store
│   ├── dashboard/         # Streamlit UI, API client, and offline evaluation loaders
│   ├── decision/          # Deterministic routing, priority, and escalation Decision Engine
│   ├── ml/                # Preprocessing and TF-IDF utilities
│   ├── models/            # Training and evaluation modules
│   └── rag/               # KB, TF-IDF/semantic retrievers, evidence gate, grounded generator
└── tests/                 # Automated pytest suite (230 tests)
```

## Setup & Startup

Install dependencies into `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start FastAPI (from project root, using offline Hugging Face cache if configured):

```powershell
$env:HF_HOME="D:\huggingface_cache"
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Start the Streamlit dashboard in a second terminal:

```powershell
$env:DASHBOARD_API_BASE_URL="http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

## Testing

```powershell
$env:HF_HOME="D:\huggingface_cache"
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m pytest -q
```

Latest verified result: **230 passed** (`0` failed, `0` skipped).

## Frozen Evaluation Metrics

- **ML Held-Out Test (`n = 600`):**
  - **Intent (`LogisticRegression`):** Accuracy = `0.9967`, Macro F1 = `0.9955`
  - **Sentiment (`LinearSVC`):** Accuracy = `0.9717`, Macro F1 = `0.8097`, Positive Recall = `0.3077`
  - **Priority (`LogisticRegression`, supporting-only):** Macro F1 = `0.2686`
- **RAG Retrieval (`60` queries: `55` answerable, `5` unsupported):**
  - **TF-IDF (Production Default):** `R@1 = 0.8545`, `R@3 = 0.9636`, `R@5 = 0.9636`, `MRR = 0.9060`
  - **Semantic MiniLM + FAISS (Experimental):** `R@1 = 0.9273`, `R@3 = 1.0000`, `R@5 = 1.0000`, `MRR = 0.9576`
- **RAG Evidence & Generation (Held-Out):**
  - **Evidence (`n = 40`):** Accuracy = `0.825`, False Answer Rate = `0.2174`, False Abstention Rate = `0.1176`
  - **Generation (`n = 36`):** Grounded Response Rate = `1.0`, Citation Validity = `1.0`, Citation F1 = `0.9091`
- **LLM Baseline (`Qwen2.5-0.5B-Instruct`, zero-shot baseline, frozen 600-ticket test set):**
  - **Validity & Latency:** `600/600` valid predictions, `0` failures (`0%` failure rate), mean latency = `3177.634 ms` (median `3234.025 ms`, P95 `3514.851 ms`). Priority was intentionally excluded from the primary LLM baseline (`supporting_only=True`).
  - **Supervised ML vs. LLM Comparison:**

| Task | Supervised ML Macro F1 | Qwen2.5-0.5B-Instruct Macro F1 |
|---|---:|---:|
| Intent | 0.9955 | 0.1581 |
| Sentiment | 0.8097 | 0.2445 |

  - *Interpretation:* The baseline is a zero-shot small-model comparison. Its result should not be generalized to larger, few-shot, fine-tuned, or domain-adapted LLMs.

## Known Limitations

1. **Zero-Shot LLM Baseline Scope:** `Qwen2.5-0.5B-Instruct` was evaluated on `600/600` frozen held-out tickets (`0` failures), but represents a single `0.5B` zero-shot CPU baseline only (Priority excluded from the primary LLM baseline).
2. **Frozen Intent Generalization:** Non-template `General` queries (e.g., support hours) can fall back to `Technical` due to `Technical` majority class (`61.75%`) and weak-supervision training.
3. **Low `Positive` Sentiment Recall:** `0.3077` (`79/4,000` `Positive` examples).
4. **Supporting-Only Priority Model:** `macro_f1 = 0.2686`; operational priority is governed by Decision Engine rules.
5. **Deterministic TF-IDF & Extractive RAG:** TF-IDF is the production default (`SemanticRetriever` is experimental); grounded generation is extractive/template-based without NLI or an external LLM.
6. **Multi-Intent Representation:** Primary `effective_intent` is single-label (`secondary_intents` are surfaced as advisory flags).
7. **Synthetic Runtime DB Traffic:** `data/runtime/ticket_history.db` currently contains synthetic/demo evaluation traffic rather than real production customer traffic.
8. **Assessment Status & Remaining Gaps:** Overall assessment status is **PARTIAL** — remaining submission gaps include the Demo Video (`GAP / NOT PROVIDED`) and the documented model/routing limitations above (see [reports/final/final_technical_assessment_report.md](reports/final/final_technical_assessment_report.md)).
