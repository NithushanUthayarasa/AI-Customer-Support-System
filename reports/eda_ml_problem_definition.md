# Task 1.2 — Exploratory Data Analysis & ML Problem Definition

## 1. Executive Summary

Exploratory data analysis was performed on the validated **4,000-ticket** sample (`D:\Neirah AI-Customer-Support-System\data\sampled\customer_support_4000_raw.csv`, 17 columns). All text fields (`Ticket Subject`, `Ticket Description`) are 100% populated, while post-interaction fields (`Resolution`, `Time to Resolution`, `Customer Satisfaction Rating`) are missing in 67.30% of records (corresponding to non-closed tickets). TF-IDF cosine similarity (>= 0.85) identified **89 near-duplicate groups** affecting **416 records (10.40%)**, confirming that group-aware splitting is required to prevent train/test leakage. Based on these findings, three multiclass classification tasks—**Intent**, **Sentiment**, and **Priority**—are formally defined using intake-time text (`Ticket Subject + Ticket Description`) and leakage-free features.

## 2. Dataset Overview

- **Input Dataset:** `D:\Neirah AI-Customer-Support-System\data\sampled\customer_support_4000_raw.csv`
- **SHA-256:** `ee5f3cf0951af71dfff9c3af42705a54488dd69e5fc77f55e553e9f6a5faa03d`
- **Rows:** 4,000
- **Columns:** 17
- **Constant Columns:** None
- **High-Cardinality Columns (>50 unique):** Ticket ID, Customer Name, Customer Email, Customer Age, Date of Purchase, Ticket Description, Resolution, First Response Time, Time to Resolution

| Column | Dtype | Unique Values | Missing Count | Missing % |
|---|---|---:|---:|---:|
| Ticket ID | `int64` | 4,000 | 0 | 0.00% |
| Customer Name | `object` | 3,890 | 0 | 0.00% |
| Customer Email | `object` | 3,967 | 0 | 0.00% |
| Customer Age | `int64` | 53 | 0 | 0.00% |
| Customer Gender | `object` | 3 | 0 | 0.00% |
| Product Purchased | `object` | 42 | 0 | 0.00% |
| Date of Purchase | `object` | 724 | 0 | 0.00% |
| Ticket Type | `object` | 5 | 0 | 0.00% |
| Ticket Subject | `object` | 16 | 0 | 0.00% |
| Ticket Description | `object` | 3,836 | 0 | 0.00% |
| Ticket Status | `object` | 3 | 0 | 0.00% |
| Resolution | `object` | 1,310 | 2,690 | 67.25% |
| Ticket Priority | `object` | 4 | 0 | 0.00% |
| Ticket Channel | `object` | 4 | 0 | 0.00% |
| First Response Time | `object` | 2,637 | 1,321 | 33.02% |
| Time to Resolution | `object` | 1,300 | 2,690 | 67.25% |
| Customer Satisfaction Rating | `float64` | 5 | 2,690 | 67.25% |

## 3. Data Quality Findings

- **Total Missing Cells:** 9,391
- **Columns with Missing Values:** 4 of 17
- **String-Encoded Missing Markers (`""`, `" "`, `"N/A"`, `"NA"`, `"null"`, `"None"`):** None detected
- **Key Pattern:** `Resolution`, `Time to Resolution`, and `Customer Satisfaction Rating` are missing for the exact same non-closed tickets (67.30% of rows).

## 4. Numerical Analysis

> **Note:** `Ticket ID` is an identifier and is excluded from numerical feature statistics.

| Feature | Count | Missing | Mean | Median | Std | Min | Q1 | Q3 | Max | IQR Outliers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Customer Age | 4,000 | 0 | 44.34 | 45.0 | 15.32 | 18.0 | 31.0 | 57.0 | 70.0 | 0 |
| Customer Satisfaction Rating | 1,310 | 2,690 | 2.99 | 3.0 | 1.42 | 1.0 | 2.0 | 4.0 | 5.0 | 0 |

- **`Customer Age` Checks:** negative=0, under 18=0, over 100=0.
- **`Customer Satisfaction Rating` Distribution (non-null):**

| Rating | Count | % of Rated |
|---:|---:|---:|
| 1 | 263 | 20.08% |
| 2 | 264 | 20.15% |
| 3 | 274 | 20.92% |
| 4 | 240 | 18.32% |
| 5 | 269 | 20.53% |

## 5. Categorical Analysis

### Ticket Type (Unique: 5, Missing: 0, Case/Whitespace Inconsistencies: 0)

| Category | Count | Percentage |
|---|---:|---:|
| Refund request | 827 | 20.67% |
| Technical issue | 825 | 20.62% |
| Cancellation request | 801 | 20.03% |
| Product inquiry | 775 | 19.38% |
| Billing inquiry | 772 | 19.30% |

### Ticket Priority (Unique: 4, Missing: 0, Case/Whitespace Inconsistencies: 0)

| Category | Count | Percentage |
|---|---:|---:|
| Medium | 1,035 | 25.87% |
| High | 1,001 | 25.02% |
| Low | 986 | 24.65% |
| Critical | 978 | 24.45% |

### Ticket Status (Unique: 3, Missing: 0, Case/Whitespace Inconsistencies: 0)

| Category | Count | Percentage |
|---|---:|---:|
| Pending Customer Response | 1,369 | 34.23% |
| Open | 1,321 | 33.02% |
| Closed | 1,310 | 32.75% |

### Ticket Channel (Unique: 4, Missing: 0, Case/Whitespace Inconsistencies: 0)

| Category | Count | Percentage |
|---|---:|---:|
| Social media | 1,011 | 25.27% |
| Phone | 1,009 | 25.22% |
| Email | 994 | 24.85% |
| Chat | 986 | 24.65% |

### Customer Gender (Unique: 3, Missing: 0, Case/Whitespace Inconsistencies: 0)

| Category | Count | Percentage |
|---|---:|---:|
| Male | 1,408 | 35.20% |
| Female | 1,354 | 33.85% |
| Other | 1,238 | 30.95% |

### Product Purchased (Unique: 42, Missing: 0, Case/Whitespace Inconsistencies: 0)

| Category | Count | Percentage |
|---|---:|---:|
| Amazon Echo | 116 | 2.90% |
| GoPro Hero | 115 | 2.88% |
| Nest Thermostat | 111 | 2.77% |
| Canon EOS | 110 | 2.75% |
| LG Smart TV | 110 | 2.75% |
| Roomba Robot Vacuum | 109 | 2.73% |
| Sony PlayStation | 108 | 2.70% |
| LG OLED | 107 | 2.67% |
| Nintendo Switch Pro Controller | 104 | 2.60% |
| Sony Xperia | 103 | 2.57% |
| Canon DSLR Camera | 102 | 2.55% |
| LG Washing Machine | 102 | 2.55% |
| *... (30 more categories)* | — | — |

## 6. Text Analysis

| Text Representation | Missing | Empty | Char Min | Char Max | Char Mean | Char Median | Word Min | Word Max | Word Mean | Word Median | Very Short | Very Long |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ticket Subject | 0 | 0 | 9 | 24 | 15.8 | 14.0 | 2 | 2 | 2.0 | 2.0 | 223 (<10) | 755 (>20) |
| Ticket Description | 0 | 0 | 151 | 397 | 290.34 | 298.0 | 21 | 63 | 46.5 | 49.0 | 0 (<50) | 5 (>380) |
| Ticket Subject + Ticket Description (in-memory) | 0 | 0 | 161 | 414 | 307.14 | 316.0 | 23 | 65 | 48.5 | 51.0 | 0 (<50) | 43 (>380) |

### Qualitative Text Observations

- **Unique `Ticket Subject` values:** 16 (short 2-word topic labels such as *Product compatibility*, *Refund request*).
- **Unique `Ticket Description` values:** 3,836.
- **Template Placeholder (`{product_purchased}`):** Present in 4,000 descriptions (100.00%).
- **Generic Opening Phrase (`I'm having an issue with the...`):** Present in 2,733 descriptions (68.33%).
- **Subject vs. Description vs. Combined:** `Ticket Subject` alone is a 2-word header and misses complaint details; `Ticket Description` carries the full customer context but often begins with a generic template; **combining `Ticket Subject + Ticket Description`** provides the strongest signal for Intent, Sentiment, and Priority.

## 7. Text Duplication / Near-Duplicate Analysis

- **Exact `Ticket Subject` duplicates:** 3,984 rows (expected since Subject uses 16 recurring topic headers).
- **Exact `Ticket Description` duplicates:** 164 rows.
- **Exact `Subject + Description` duplicates:** 28 rows across 25 groups (53 affected records).
- **Near-Duplicates (TF-IDF Cosine Similarity >= 0.85):** 763 pairs, 89 groups, 416 affected records (10.40%).
- **Recommended Handling Strategy:** Group exact and near-duplicate tickets together **before** train/validation/test splitting so highly similar texts never appear across different splits.

## 8. Target Variable Investigation

### Intent Target (`Billing`, `Technical`, `Account`, `Service`, `General`)

- Existing `Ticket Type` has 5 balanced categories: {'Refund request': 827, 'Technical issue': 825, 'Cancellation request': 801, 'Product inquiry': 775, 'Billing inquiry': 772}.
- `Ticket Type` is **not** identical to the 5 project intent classes, so Task 2 should use weak supervision + text-based validation:
  - `Billing inquiry` -> `Billing`
  - `Refund request` -> typically `Billing`
  - `Technical issue` -> `Technical`
  - `Product inquiry` -> typically `General`
  - `Cancellation request` -> `Account` or `Service` depending on ticket text

## 9. Sentiment Proxy Analysis

- `Customer Satisfaction Rating` is present for **1,310** tickets and missing for **2,690** (67.25%).
- Proxy distribution on rated tickets (`1-2 -> Negative`, `3 -> Neutral`, `4-5 -> Positive`): {'Negative (1-2)': 527, 'Neutral (3)': 274, 'Positive (4-5)': 509}.
- **Limitations:** Missing for all non-closed tickets; post-interaction rating may reflect agent resolution rather than initial ticket text sentiment.
- **Policy:** `Customer Satisfaction Rating` must **NEVER** be used as an input feature for the sentiment model.

## 10. Priority Analysis

- `Ticket Priority` is 100% populated across all 4,000 rows: {'Medium': 1035, 'High': 1001, 'Low': 986, 'Critical': 978}.
- **Imbalance Ratio:** 1.06.
- **Feature Policy:** Priority prediction must use only intake-time features (`Ticket Subject + Ticket Description` and safe intake metadata) and exclude `Resolution`, `Time to Resolution`, `Ticket Status`, and `Customer Satisfaction Rating`.

## 11. Feature Leakage Analysis

| Column | Classification | Rationale |
|---|---|---|
| Ticket Subject | A. Safe / Intake-Time | Available at ticket intake; primary short-text signal. |
| Ticket Description | A. Safe / Intake-Time | Available at ticket intake; primary detailed-text signal. |
| Ticket Channel | A. Safe / Intake-Time | Known at intake (Email, Phone, Chat, Social media); safe metadata. |
| Product Purchased | A. Safe / Intake-Time | Known at intake; useful context (especially where description has {product_purchased} placeholder). |
| Customer Age | A. Safe / Intake-Time | Known customer attribute; low predictive signal for text tasks, use only if justified. |
| Customer Gender | A. Safe / Intake-Time | Known customer attribute; avoid unless fairness-audited and justified. |
| Date of Purchase | A. Safe / Intake-Time | Known at intake; could derive product tenure if needed, not primary text feature. |
| Ticket Type | B. Potentially Risky | Original dataset category. May inform weak supervision for Intent, but MUST NOT be an input feature to the Intent classifier. |
| Resolution | C. Post-Outcome / Leakage-Prone | Post-resolution agent text; unavailable when a new ticket arrives. |
| Ticket Status | C. Post-Outcome / Leakage-Prone | Post-intake lifecycle state (Open/Pending/Closed); leaks resolution progress. |
| First Response Time | C. Post-Outcome / Leakage-Prone | Operational timestamp recorded after intake; unavailable at routing time. |
| Time to Resolution | C. Post-Outcome / Leakage-Prone | Post-resolution timestamp; unavailable at intake. |
| Customer Satisfaction Rating | C. Post-Outcome / Leakage-Prone | Post-resolution survey outcome; proxy for sentiment labeling ONLY, NEVER an input feature. |
| Ticket Priority | C. Post-Outcome / Leakage-Prone | Target variable for Priority Prediction; must not be used as an input feature for Priority. |
| Ticket ID | D. PII / Identifier | Arbitrary record identifier; no generalizable predictive signal. |
| Customer Name | D. PII / Identifier | Direct PII; must be excluded from ML features. |
| Customer Email | D. PII / Identifier | Direct PII; must be excluded from ML features. |

## 12. PII Analysis

- `Customer Name`, `Customer Email`, and `Ticket ID` are direct PII/identifiers and are **strictly excluded** from all ML model feature sets.

## 13. Class Imbalance Analysis

| Target Candidate | Majority Class | Minority Class | Imbalance Ratio | Stratification & Metric Note |
|---|---|---|---:|---|
| Intent (`Ticket Type` proxy) | Refund request | Billing inquiry | 1.07 | Balanced; stratify splits and track Macro F1 |
| Sentiment (CSAT proxy, rated only) | Negative (1-2) | Neutral (3) | 1.92 | Moderate imbalance; use Macro F1 + class weights if needed |
| Priority (`Ticket Priority`) | Medium | Critical | 1.06 | Balanced; stratify splits and track Macro F1 |

## 14. Relationship Analysis

### `Ticket Priority` × `Customer Satisfaction Rating`

| Ticket Priority | Rated Count | Mean CSAT | Median CSAT |
|---|---:|---:|---:|
| Critical | 341 | 3.04 | 3.0 |
| High | 345 | 2.94 | 3.0 |
| Low | 312 | 3.03 | 3.0 |
| Medium | 312 | 2.96 | 3.0 |

### `Ticket Status` × `Customer Satisfaction Rating`

| Ticket Status | Rated Count | Mean CSAT | Median CSAT |
|---|---:|---:|---:|
| Closed | 1,310 | 2.99 | 3.0 |
| Open | 0 | nan | nan |
| Pending Customer Response | 0 | nan | nan |

## 15. Anomaly Analysis

- **Invalid Ages (<0 or >120):** 0
- **Invalid CSAT Ratings (<1 or >5):** 0
- **Malformed Purchase Dates:** 0 (range: 2020-01-01 to 2021-12-30)
- **Negative Resolution Duration (`Time to Resolution < First Response Time`):** 641 of 1,310 (48.93%)
- **Unreplaced `{product_purchased}` Template Placeholders:** 4,000 descriptions

## 16. ML Problem Definition

### Task A — Intent Classification
- **Task Type:** Multiclass text classification
- **Input:** `Ticket Subject + Ticket Description`
- **Target Classes:** Billing, Technical, Account, Service, General
- **Candidate Models:** TF-IDF + Logistic Regression, TF-IDF + Linear SVM
- **Notes:** Ticket Type provides weak supervision (Billing inquiry / Refund request -> Billing, Technical issue -> Technical, Product inquiry -> General, Cancellation request -> Account/Service) to be refined with text-based annotation in Task 2.

### Task B — Sentiment Classification
- **Task Type:** Multiclass text classification
- **Input:** `Ticket Subject + Ticket Description`
- **Target Classes:** Positive, Neutral, Negative
- **Candidate Models:** TF-IDF + Logistic Regression, TF-IDF + Linear SVM
- **Notes:** Customer Satisfaction Rating is available for 1,310 of 4,000 tickets (67.25% missing). 1-2 -> Negative, 3 -> Neutral, 4-5 -> Positive serves only as weak proxy; text-based labeling/validation is required in Task 2.

### Task C — Priority Classification
- **Task Type:** Multiclass classification
- **Input:** `Ticket Subject + Ticket Description (plus safe intake metadata if justified)`
- **Target Classes:** Low, Medium, High, Critical
- **Candidate Models:** TF-IDF + Logistic Regression, TF-IDF + Linear SVM
- **Notes:** Ticket Priority is directly available for all 4,000 rows with balanced classes (imbalance ratio 1.06). All post-outcome fields (Resolution, Ticket Status, Time to Resolution, CSAT) are strictly excluded.

## 17. Recommended Features

- Primary text input: `Ticket Subject + Ticket Description`
- Optional intake-time metadata (only if validated in ablation): `Ticket Channel`, `Product Purchased`

## 18. Features Excluded and Why

- **PII/Identifiers (`Ticket ID`, `Customer Name`, `Customer Email`):** Privacy risk and zero generalization.
- **Post-Outcome Leakage (`Resolution`, `Ticket Status`, `First Response Time`, `Time to Resolution`, `Customer Satisfaction Rating`):** Unavailable at ticket arrival.
- **Target/Label Sources (`Ticket Type`, `Ticket Priority`):** Must not be fed as inputs to their corresponding prediction tasks.

## 19. Future Data Splitting Strategy

- **Split Ratio:** Train 70% / Validation 15% / Test 15%
- **Random Seed:** `42`
- **Leakage Guard:** Group near-duplicate tickets together before splitting and stratify by target.

## 20. Future Modeling Strategy

```text
Raw Ticket -> Text Cleaning -> Subject + Description -> Group-Aware Stratified Split -> TF-IDF -> Logistic Regression / Linear SVM -> Evaluation -> Best Model Selection
```

## 21. Evaluation Strategy

- **Metrics:** Accuracy, Precision, Recall, Macro F1, Confusion Matrix, Inference Latency
- **Primary Selection Metric:** Macro F1 (complemented by Accuracy, Confusion Matrix, and Inference Latency on held-out test data).

## 22. Risks and Limitations

- 67.30% of tickets lack `Customer Satisfaction Rating`, requiring text-based sentiment labeling in Task 2.
- `Ticket Description` contains template-like phrasing and `{product_purchased}` placeholders across most rows.
- Near-duplicate ticket templates (~10.40%) can inflate metrics if not grouped before splitting.

## 23. Conclusions

The 4,000-ticket dataset is verified, free of missing text inputs, and ready for Task 2 (label engineering, text preprocessing, and group-aware splitting) with clear leakage boundaries and well-defined Intent, Sentiment, and Priority ML tasks.
