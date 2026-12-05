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
