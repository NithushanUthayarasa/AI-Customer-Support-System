# AI-Powered Customer Support Intelligence & Ticket Resolution System

Neirah Tech Solution — AI/ML Engineering Internship Project.

## Task 1.1 — Dataset Preparation & Data Quality

### Raw Data Location
- Original raw dataset (read-only, preserved unchanged): `raw/customer_support_tickets.csv` (8,469 rows, 17 columns).

### Run Data Preparation Pipeline
From the project root (`D:\Neirah AI-Customer-Support-System`):

```bash
python src/data/run_data_preparation.py
```

This executes dataset discovery, schema/data-type validation, missing-value and duplicate analysis, text/categorical/numerical quality checks, PII and leakage assessment, deterministic proportional 4,000-ticket sampling (`random_state=42`, largest-remainder method), and validation.

### Generated Outputs
- **4,000-Ticket Raw Sample:** `data/sampled/customer_support_4000_raw.csv`
- **Data Quality Report:** `reports/data_quality_report.md`

### Run Automated Tests
```bash
pytest tests/test_data_preparation.py -v
```

## Task 1.2 — Exploratory Data Analysis & ML Problem Definition

### Input Dataset
- Validated 4,000-ticket sample: `data/sampled/customer_support_4000_raw.csv` (4,000 rows, 17 columns).

### What Was Analyzed
- Structural overview, missingness patterns, numerical distributions (`Customer Age`, `Customer Satisfaction Rating`), categorical distributions, text quality (`Ticket Subject`, `Ticket Description`, and combined text), exact and TF-IDF near-duplicate detection, variable relationships, anomalies, PII, and ML feature leakage.

### Major Findings
- `Ticket Subject` and `Ticket Description` are 100% populated; combining them provides the strongest intake-time signal.
- `Resolution`, `Time to Resolution`, and `Customer Satisfaction Rating` are missing in 67.25% of sampled rows (all non-closed tickets).
- TF-IDF cosine similarity (>= 0.85) identified 89 near-duplicate groups (416 records, 10.40%), requiring group-aware train/validation/test splitting.

### ML Tasks Identified & Leakage Decisions
- **Task A (Intent Classification):** `Ticket Subject + Ticket Description` -> `Billing`, `Technical`, `Account`, `Service`, `General` (`Ticket Type` excluded as an input feature).
- **Task B (Sentiment Classification):** `Ticket Subject + Ticket Description` -> `Positive`, `Neutral`, `Negative` (`Customer Satisfaction Rating` excluded as an input feature).
- **Task C (Priority Classification):** `Ticket Subject + Ticket Description` -> `Low`, `Medium`, `High`, `Critical` (post-outcome fields `Resolution`, `Ticket Status`, `First Response Time`, `Time to Resolution`, and `Customer Satisfaction Rating` excluded).
- **PII Excluded:** `Ticket ID`, `Customer Name`, `Customer Email`.
- **Modeling Strategy:** Group-aware stratified 70% / 15% / 15% split -> TF-IDF -> Logistic Regression vs. Linear SVM -> evaluated by Macro F1, Accuracy, Precision, Recall, Confusion Matrix, and Inference Latency.

### Run EDA Pipeline & Tests
```bash
python src/data/run_eda.py
pytest -q
```

### Report Location
- `reports/eda_ml_problem_definition.md`

## ML Pipeline Workflow

Data Foundation → Label Engineering → Intent Weak Labeling → Intent Label Audit & Correction → Sentiment Label Engineering → Label Validation → Leakage-Safe Split → Model Training → Evaluation

### Task 2.1.1 — Intent Label Audit & Correction
- **Run Audit & Correction:** `python src/labeling/run_intent_audit.py`
- **Corrected Dataset (v2):** `data/processed/customer_support_intent_labeled_v2.csv` (preserves Task 2.1 `customer_support_intent_labeled.csv` unchanged)
- **Audit Review Sample (PII-Free):** `data/processed/intent_label_audit_review.csv`
- **Audit Report:** `reports/intent_label_audit_report.md`
