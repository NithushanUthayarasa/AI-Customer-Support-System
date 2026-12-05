# Task 3.1 — Leakage-Safe Grouped Train/Validation/Test Split Report

## 1. Objective

Construct a deterministic, leakage-safe 70% / 15% / 15% grouped train/validation/test split over the 4,000 finalized Intent V2 and Sentiment V2 tickets.

## 2. Input Datasets

- **Intent Final (V2):** `data/processed/customer_support_intent_labeled_v2.csv` (4,000 rows)
- **Sentiment Final (V2):** `data/processed/customer_support_sentiment_labeled_v2.csv` (4,000 rows)
- **Outputs:** `data/ml/train.csv`, `data/ml/validation.csv`, `data/ml/test.csv`, `data/ml/split_metadata.json`

## 3. Grouping Methodology

1. Normalized `Ticket Subject` and `Ticket Description` (NFKC Unicode, lowercase, whitespace normalization, preserving negations `not`, `cannot`, `can't`, `unable`, `never`).
2. Built `combined_text = normalized_subject + " " + normalized_description`.
3. Assigned exact-duplicate groups (`EXACT_XXXX`) and TF-IDF cosine similarity (`>= 0.85`) connected components (`GRP_XXXX`) via deterministic Union-Find.

## 4. Exact Duplicate Handling

- **Exact Duplicate Groups:** 25
- **Cross-Split Exact Overlap:** 0

## 5. Near-Duplicate Handling

- **Similarity Threshold:** TF-IDF cosine >= 0.85
- **Multi-Record Groups (Exact + Near-Duplicate):** 89
- **Cross-Split Group Overlap:** 0

## 6. Group Statistics

- **Total Records:** 4,000
- **Total Groups:** 3,673
- **Singleton Groups:** 3,584
- **Multi-Record Groups:** 89
- **Largest Group Size:** 21
- **Mean Group Size:** 1.089
- **Median Group Size:** 1.0

## 7. Split Methodology

- Allocated whole `split_group_id` groups (never splitting a group) using deterministic (`random_state=42`) greedy multi-target stratification minimizing normalized squared deviation across target split sizes (70/15/15) and both `Intent` and `Sentiment` distributions.
- Fitted word (`ngram_range=(1,2)`, `sublinear_tf=True`) and character (`char_wb`, `ngram_range=(3,5)`) TF-IDF vectorizers **strictly on TRAIN only** (`word_shape=[2799, 7820]`, `char_shape=[2799, 14596]`).

## 8. Train/Validation/Test Counts

| Split | Target % | Actual Count | Actual % |
|---|---:|---:|---:|
| Train | 70.00% | 2,799 | 69.97% |
| Validation | 15.00% | 601 | 15.02% |
| Test | 15.00% | 600 | 15.00% |
| Total | 100.00% | 4,000 | 100.00% |

## 9. Intent Distributions

| Intent | Overall | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Billing | 493 (12.32%) | 345 (12.33%) | 74 (12.31%) | 74 (12.33%) |
| Technical | 2,470 (61.75%) | 1,729 (61.77%) | 371 (61.73%) | 370 (61.67%) |
| Account | 369 (9.22%) | 259 (9.25%) | 55 (9.15%) | 55 (9.17%) |
| Service | 444 (11.10%) | 310 (11.08%) | 67 (11.15%) | 67 (11.17%) |
| General | 224 (5.60%) | 156 (5.57%) | 34 (5.66%) | 34 (5.67%) |

## 10. Sentiment Distributions

| Sentiment | Overall | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Positive | 79 (1.98%) | 53 (1.89%) | 13 (2.16%) | 13 (2.17%) |
| Neutral | 2,303 (57.57%) | 1,613 (57.63%) | 345 (57.40%) | 345 (57.50%) |
| Negative | 1,618 (40.45%) | 1,133 (40.48%) | 243 (40.43%) | 242 (40.33%) |

## 11. Distribution Deviation

- **Intent Jensen-Shannon Divergence vs Overall:** Train=0.0, Validation=3e-06, Test=3e-06
- **Sentiment Jensen-Shannon Divergence vs Overall:** Train=6e-06, Validation=3.2e-05, Test=3.3e-05

> The finalized label distribution was intentionally preserved rather than artificially balanced. Balancing during label engineering could introduce synthetic or incorrect labels and would distort the natural evaluation distribution. Class imbalance will instead be addressed during model development using stratification, class-weighted algorithms where appropriate, and macro-F1/per-class metrics. Any resampling, if experimentally justified, will be restricted to the training partition only.

## 12. Leakage Checks

- **Ticket ID Overlap:** 0 (PASS)
- **Exact Text Group Overlap:** 0 (PASS)
- **Near-Duplicate Group Overlap:** 0 (PASS)
- **Post-Outcome / Forbidden Columns in ML CSVs:** None (PASS)

## 13. PII Checks

- `Customer Name` and `Customer Email` are completely excluded from `data/ml/*.csv`.
- `Ticket ID` is retained only for traceability and excluded from model feature matrices.

## 14. Reproducibility

- **Deterministic Rerun (`random_state=42`):** PASS

## 15. Test Results

- Verified via `tests/test_ml_split.py` and full `pytest -q` suite.

## 16. Limitations

- `Positive` sentiment has only 79 records (1.98%), so minor percentage-point deviations across splits are expected under strict group isolation.

## 17. Final Decision

**Task 3.1 Status:** `PASS` — Ready for **Task 3.2 — Intent Classification Model Training & Evaluation**.
