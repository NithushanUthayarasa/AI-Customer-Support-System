# Task 2.3 — Final Label Validation & Quality Control Report

## 1. Objective

Execute a final ML data-quality validation gate over the finalized Intent V2 and Sentiment V2 datasets before freezing labels and performing leakage-safe splitting in Task 3.1.

## 2. Input Datasets

- **Intent Final (V2):** `data/processed/customer_support_intent_labeled_v2.csv` (4,000 rows)
- **Sentiment Final (V2):** `data/processed/customer_support_sentiment_labeled_v2.csv` (4,000 rows)
- **Source Reference:** `data/sampled/customer_support_4000_raw.csv` (4,000 rows)
- **V1 Transition References:** `customer_support_intent_labeled.csv`, `customer_support_sentiment_labeled.csv`

## 3. Dataset Integrity

- **Status:** PASS
- **Intent Rows / Sentiment Rows:** 4,000 / 4,000
- **Unique Ticket IDs (4,000):** Intent=True, Sentiment=True, Sets Equal=True
- **Missing `Ticket Subject` / `Ticket Description`:** 0 / 0

## 4. Label Vocabulary

- **Intent Vocabulary (`Billing`, `Technical`, `Account`, `Service`, `General`):** PASS (nulls=0, invalid=[])
- **Sentiment Vocabulary (`Positive`, `Neutral`, `Negative`):** PASS (nulls=0, invalid=[])

## 5. Intent Distribution

| Intent | Count | Percentage |
|---|---:|---:|
| Billing | 493 | 12.32% |
| Technical | 2,470 | 61.75% |
| Account | 369 | 9.22% |
| Service | 444 | 11.10% |
| General | 224 | 5.60% |

- **Imbalance Ratio (max/min):** 11.03

## 6. Sentiment Distribution

| Sentiment | Count | Percentage |
|---|---:|---:|
| Positive | 79 | 1.98% |
| Neutral | 2,303 | 57.57% |
| Negative | 1,618 | 40.45% |

- **Imbalance Ratio (max/min):** 29.15

## 7. Exact Duplicate Analysis

- **Status:** PASS
- **Duplicate `Ticket Subject` + `Ticket Description` Groups:** 25 (53 records)
- **Inconsistent Intent Groups:** 0
- **Inconsistent Sentiment Groups:** 0

## 8. Near-Duplicate Analysis

- **Status:** WARNING
- **TF-IDF Cosine Threshold:** >= 0.85
- **High-Similarity Pairs:** 763
- **Near-Duplicate Groups:** 89 (416 records)
- **Intent-Inconsistent Groups:** 57
- **Sentiment-Inconsistent Groups:** 11
- **Split Policy:** All near-duplicate groups must be kept together in the same split during Task 3.1.

## 9. Intent/Sentiment Alignment

- **Status:** PASS
- **Matched Rows by `Ticket ID`:** 4,000
- **Subject Identical / Description Identical:** True / True

## 10. Source Text Integrity

- **Status:** PASS
- **Matched Rows vs `customer_support_4000_raw.csv`:** 4,000
- **Subject Unchanged / Description Unchanged:** True / True

## 11. Leakage Audit

- **Status:** PASS
- **Excluded Post-Outcome / Non-Intake Fields:** Ticket Type, Ticket Priority, Resolution, Ticket Status, First Response Time, Time to Resolution, Customer Satisfaction Rating
- **Future ML Input:** `Ticket Subject + Ticket Description`
- **CSAT Policy:** Used solely as an external diagnostic during sentiment audit; never used as a feature or target source.
- **`Ticket Type` Policy:** Used only as a weak tie-breaker during intent engineering; excluded from future classifier inputs.

## 12. PII Audit

- **Status:** PASS
- **PII Fields:** Customer Name, Customer Email, Ticket ID
- **PII retained for traceability:** yes
- **PII used as model feature:** no

## 13. V1 → V2 Transition Validation

- **Intent V1 → V2:** 182 changed, 3,818 retained
- **Sentiment V1 → V2:** 354 changed, 3,646 retained

## 14. Confidence/Review Validation

- **Status:** PASS
- **Intent Confidence:** {'High': 3961, 'Medium': 22, 'Low': 17}
- **Intent Audit Decisions:** {'retained': 3805, 'corrected': 182, 'flagged_for_review': 13}
- **Intent Review Required:** 17
- **Sentiment Confidence:** {'Low': 2579, 'Medium': 934, 'High': 487}
- **Sentiment Audit Decisions:** {'retained': 3634, 'corrected': 354, 'flagged_for_review': 12}
- **Sentiment Audit Flagged:** 12
- **Sentiment Review Required:** 15
- **Low-Confidence Sentiment with `review_required=False`:** 2,565 (confirms Low confidence is not conflated with human review)

## 15. Reproducibility

- **Deterministic Rerun Check:** PASS

## 16. Warnings

- **WARNING:** Intent class imbalance ratio is 11.03 (Technical=61.75%, General=5.60%). Use stratified splits, class weights, and Macro F1.
- **WARNING:** Sentiment class imbalance ratio is 29.15 (Positive=1.98%). Use stratified splits, class weights, and Macro F1.
- **WARNING:** Near-duplicate groups (>= 0.85) show 57 intent-inconsistent and 11 sentiment-inconsistent groups. Keep near-duplicate groups together during train/val/test splitting.
- **WARNING:** Human validation of weak-supervision labels remains pending.

## 17. Human Validation Limitation

> Final labels are deterministic weak-supervision labels that passed automated structural, consistency, leakage, and reproducibility checks. Human validation remains pending and should be performed on a representative sample before treating the labels as definitive ground truth.

## 18. Final ML-Readiness Decision

| Check | Result |
|---|---|
| 4,000 records | PASS |
| Unique Ticket IDs | PASS |
| Required text present | PASS |
| Valid Intent vocabulary | PASS |
| Valid Sentiment vocabulary | PASS |
| Intent/Sentiment alignment | PASS |
| Exact duplicate consistency | PASS |
| Near-duplicate audit | WARNING |
| Source text integrity | PASS |
| Leakage audit | PASS |
| PII feature exclusion | PASS |
| V1 → V2 reproducibility | PASS |
| Confidence/review metadata | PASS |
| Deterministic rerun | PASS |
| Human validation | PENDING |
| ML readiness | PASS WITH LIMITATIONS |

**Final Decision:** `PASS WITH LIMITATIONS` — Proceed to **Task 3.1 — Leakage-Safe Grouped Train/Validation/Test Split + ML Dataset Preparation**.
