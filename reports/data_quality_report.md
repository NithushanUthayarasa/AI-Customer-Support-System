# Task 1.1 — Dataset Preparation & Data Quality Report

## 1. Dataset Overview

- **Source Dataset:** `customer_support_tickets.csv`
- **Source Path:** `D:\Neirah AI-Customer-Support-System\raw\customer_support_tickets.csv`
- **Original Row Count:** 8,469
- **Original Column Count:** 17
- **SHA-256 (Before):** `b06a9cde84da65db388bd964d75f88ee1eed96607cf75d0c35f09c3f11bf8bea`
- **SHA-256 (After):** `b06a9cde84da65db388bd964d75f88ee1eed96607cf75d0c35f09c3f11bf8bea`

### Schema & Data-Type Validation

| Column | Found | Data Type | Expected Semantic Type | Assessment | Missing % |
|---|---|---|---|---|---:|
| Ticket ID | True | `int64` | identifier | OK | 0.00% |
| Customer Name | True | `object` | text | OK | 0.00% |
| Customer Email | True | `object` | identifier/PII | OK | 0.00% |
| Customer Age | True | `int64` | numerical | OK | 0.00% |
| Customer Gender | True | `object` | categorical | OK | 0.00% |
| Product Purchased | True | `object` | categorical/text | OK | 0.00% |
| Date of Purchase | True | `object` | date | Stored as object (date string; parseable on demand) | 0.00% |
| Ticket Type | True | `object` | categorical | OK | 0.00% |
| Ticket Subject | True | `object` | text | OK | 0.00% |
| Ticket Description | True | `object` | text | OK | 0.00% |
| Ticket Status | True | `object` | categorical | OK | 0.00% |
| Resolution | True | `object` | text | OK | 67.30% |
| Ticket Priority | True | `object` | categorical | OK | 0.00% |
| Ticket Channel | True | `object` | categorical | OK | 0.00% |
| First Response Time | True | `object` | numerical/time | Stored as object (timestamp string rather than numeric duration) | 33.29% |
| Time to Resolution | True | `object` | numerical/time | Stored as object (timestamp string rather than numeric duration) | 67.30% |
| Customer Satisfaction Rating | True | `float64` | numerical | OK | 67.30% |

## 2. Missing-Value Analysis

- **Total Rows:** 8,469
- **Total Missing Cells:** 19,919
- **Columns with Missing Values:** 4

| Column | Total Rows | Missing Count | Missing % |
|---|---:|---:|---:|
| Ticket ID | 8,469 | 0 | 0.00% |
| Customer Name | 8,469 | 0 | 0.00% |
| Customer Email | 8,469 | 0 | 0.00% |
| Customer Age | 8,469 | 0 | 0.00% |
| Customer Gender | 8,469 | 0 | 0.00% |
| Product Purchased | 8,469 | 0 | 0.00% |
| Date of Purchase | 8,469 | 0 | 0.00% |
| Ticket Type | 8,469 | 0 | 0.00% |
| Ticket Subject | 8,469 | 0 | 0.00% |
| Ticket Description | 8,469 | 0 | 0.00% |
| Ticket Status | 8,469 | 0 | 0.00% |
| Resolution | 8,469 | 5,700 | 67.30% |
| Ticket Priority | 8,469 | 0 | 0.00% |
| Ticket Channel | 8,469 | 0 | 0.00% |
| First Response Time | 8,469 | 2,819 | 33.29% |
| Time to Resolution | 8,469 | 5,700 | 67.30% |
| Customer Satisfaction Rating | 8,469 | 5,700 | 67.30% |

- **String-Encoded Missing Markers (`""`, `" "`, `"N/A"`, `"NA"`, `"null"`, `"None"`):** None detected in non-null text fields.

## 3. Duplicate Analysis

- **Exact Duplicate Rows:** 0 (0.00%)
- **Total Ticket IDs:** 8,469
- **Unique Ticket IDs:** 8,469
- **Duplicate Ticket ID Values:** 0
- **Records Affected by Duplicate Ticket IDs:** 0
- **Duplicated `Ticket Subject` + `Ticket Description` Combinations:** 107
- **Records Affected by Duplicate Text Combinations:** 251

### Top Repeated `Ticket Subject` + `Ticket Description` Groups

| Subject | Description Preview | Count |
|---|---|---:|
| Product compatibility | I'm having an issue with the {product_purchased}. Please assist. I've already contacted customer sup... | 6 |
| Hardware issue | I'm having an issue with the {product_purchased}. Please assist. I've performed a factory reset on m... | 4 |
| Cancellation request | I'm having an issue with the {product_purchased}. Please assist. The issue I'm facing is intermitten... | 4 |
| Network problem | I'm having an issue with the {product_purchased}. Please assist. I'm experiencing this issue on mult... | 4 |
| Refund request | I'm having an issue with the {product_purchased}. Please assist. I need assistance as soon as possib... | 4 |
| Hardware issue | I'm having an issue with the {product_purchased}. Please assist. This problem started occurring afte... | 4 |
| Cancellation request | I'm having an issue with the {product_purchased}. Please assist. This problem started occurring afte... | 3 |
| Cancellation request | I'm having an issue with the {product_purchased}. Please assist. I'm concerned about the security of... | 3 |
| Data loss | I'm having an issue with the {product_purchased}. Please assist. This problem started occurring afte... | 3 |
| Data loss | I'm having an issue with the {product_purchased}. Please assist. I'm worried that the issue might be... | 3 |

## 4. Text Quality

| Field | Missing | Empty (`""`) | Whitespace-Only | Char Min | Char Max | Char Mean | Char Median | Word Min | Word Max | Word Mean | Word Median | Extremely Short |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ticket Subject | 0 | 0 | 0 | 9 | 24 | 15.72 | 14.00 | 2 | 2 | 2.00 | 2.00 | 491 (<10 chars) |
| Ticket Description | 0 | 0 | 0 | 151 | 397 | 289.82 | 298.00 | 21 | 63 | 46.47 | 49.00 | 0 (<20 chars) |

## 5. Categorical Analysis

### Ticket Type (Unique: 5, Missing: 0)

| Value | Count | Percentage |
|---|---:|---:|
| Refund request | 1,752 | 20.69% |
| Technical issue | 1,747 | 20.63% |
| Cancellation request | 1,695 | 20.01% |
| Product inquiry | 1,641 | 19.38% |
| Billing inquiry | 1,634 | 19.29% |

### Ticket Priority (Unique: 4, Missing: 0)

| Value | Count | Percentage |
|---|---:|---:|
| Medium | 2,192 | 25.88% |
| Critical | 2,129 | 25.14% |
| High | 2,085 | 24.62% |
| Low | 2,063 | 24.36% |

### Ticket Status (Unique: 3, Missing: 0)

| Value | Count | Percentage |
|---|---:|---:|
| Pending Customer Response | 2,881 | 34.02% |
| Open | 2,819 | 33.29% |
| Closed | 2,769 | 32.70% |

### Ticket Channel (Unique: 4, Missing: 0)

| Value | Count | Percentage |
|---|---:|---:|
| Email | 2,143 | 25.30% |
| Phone | 2,132 | 25.17% |
| Social media | 2,121 | 25.04% |
| Chat | 2,073 | 24.48% |

### Customer Gender (Unique: 3, Missing: 0)

| Value | Count | Percentage |
|---|---:|---:|
| Male | 2,896 | 34.20% |
| Female | 2,887 | 34.09% |
| Other | 2,686 | 31.72% |

### Product Purchased (Unique: 42, Missing: 0)

| Value | Count | Percentage |
|---|---:|---:|
| Canon EOS | 240 | 2.83% |
| GoPro Hero | 228 | 2.69% |
| Nest Thermostat | 225 | 2.66% |
| Amazon Echo | 221 | 2.61% |
| Philips Hue Lights | 221 | 2.61% |
| LG Smart TV | 219 | 2.59% |
| Sony Xperia | 217 | 2.56% |
| Roomba Robot Vacuum | 216 | 2.55% |
| Apple AirPods | 213 | 2.52% |
| LG OLED | 213 | 2.52% |
| iPhone | 212 | 2.50% |
| Sony 4K HDR TV | 210 | 2.48% |
| LG Washing Machine | 208 | 2.46% |
| Garmin Forerunner | 208 | 2.46% |
| Canon DSLR Camera | 206 | 2.43% |
| *... (27 additional values)* | — | — |

## 6. Numerical Validation

| Field | Count | Missing | Mean | Median | Std | Min | P25 | P75 | Max | Validation Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Customer Age | 8,469 | 0 | 44.03 | 44.0 | 15.3 | 18.0 | 31.0 | 57.0 | 70.0 | No negative or >120 ages (min=18, under 18=0) |
| Customer Satisfaction Rating | 2,769 | 5,700 | 2.99 | 3.0 | 1.41 | 1.0 | 2.0 | 4.0 | 5.0 | All non-null ratings fall within [1.0, 5.0] |

### Timestamp / Time Fields

| Field | Raw Dtype | Non-Null | Missing | Parsed Valid | Unparseable | Min Timestamp | Max Timestamp |
|---|---|---:|---:|---:|---:|---|---|
| First Response Time | `object` | 5,650 | 2,819 | 5,650 | 0 | 2023-05-31 21:55:39 | 2023-06-02 00:54:21 |
| Time to Resolution | `object` | 2,769 | 5,700 | 2,769 | 0 | 2023-05-31 21:53:30 | 2023-06-02 00:55:33 |

### Cross-Field Time Consistency Check

- **Rows with both `First Response Time` and `Time to Resolution`:** 2,769
- **Records where `Time to Resolution` < `First Response Time` (negative duration):** 1,365 (49.30%)
- **Observed Duration Range (hours):** -23.23 to 23.47

## 7. PII Review

| Field | Present | Category | Feature Policy |
|---|---|---|---|
| Customer Name | True | Direct PII / Identifier | Preserve in raw/sampled CSV; NEVER use as ML model input feature. |
| Customer Email | True | Direct PII / Identifier | Preserve in raw/sampled CSV; NEVER use as ML model input feature. |
| Ticket ID | True | Direct PII / Identifier | Preserve in raw/sampled CSV; NEVER use as ML model input feature. |

## 8. Leakage Review

- **Primary Future ML Input Features:** `Ticket Subject + Ticket Description`

| Field | Present | Leakage Risk & Policy |
|---|---|---|
| Ticket Type | True | Original dataset label; may inform label engineering for Ticket_Category, must NOT be an input feature for intent classification. |
| Ticket Priority | True | Target/post-triage attribute; must NOT be an input feature for priority or intake-time models. |
| Resolution | True | Post-resolution text unavailable when a ticket is received; causes severe target/temporal leakage. |
| Ticket Status | True | Post-intake lifecycle state (e.g., Closed, Pending); unavailable at ticket arrival. |
| First Response Time | True | Operational timestamp recorded after ticket intake; unavailable at initial routing. |
| Time to Resolution | True | Post-resolution timestamp unavailable at intake. |
| Customer Satisfaction Rating | True | Post-resolution survey score; may serve as sentiment label proxy, must NOT be an input feature. |

## 9. Sampling Method

- **Method:** Proportional stratified random sampling without replacement by original `Ticket Type`.
- **Proportional Formula:** `n_i = (N_i / N) * 4000`
- **Integer Allocation:** Largest-remainder method (`floor(n_i)` + remaining slots assigned to largest decimal remainders).
- **Random Seed:** `random_state = 42`
- **Target Sample Size:** 4,000
- **Output Path:** `data/sampled/customer_support_4000_raw.csv`

## 10. Sampling Allocation

| Ticket Type | Original Count | Original % | Calculated Allocation | Final Sample | Sample % |
|---|---:|---:|---:|---:|---:|
| Refund request | 1,752 | 20.69% | 827.4885 | 827 | 20.67% |
| Technical issue | 1,747 | 20.63% | 825.1269 | 825 | 20.62% |
| Cancellation request | 1,695 | 20.01% | 800.5668 | 801 | 20.03% |
| Product inquiry | 1,641 | 19.38% | 775.0620 | 775 | 19.38% |
| Billing inquiry | 1,634 | 19.29% | 771.7558 | 772 | 19.30% |

## 11. Final Validation

- Exactly 4,000 rows: PASS (4,000)
- Unique selected rows: PASS (4,000)
- Sampled Ticket IDs unique: YES
- Proportional sampling: PASS
- Reproducibility test: PASS
- Original dataset preserved: PASS
- Original raw dataset modified: NO

### Sampled Dataset Duplicate Recheck

- Exact duplicate rows in sample: 0
- Duplicate Ticket IDs in sample: 0
- Duplicate `Ticket Subject` + `Ticket Description` in sample: 28

## 12. Task 1.1 Conclusion

The raw dataset (`customer_support_tickets.csv`, 8,469 rows, 17 columns) has been validated without modification, all data-quality, PII, and ML leakage findings are documented, and a reproducible, proportionally stratified 4,000-ticket raw sample has been saved to `data/sampled/customer_support_4000_raw.csv`. The dataset foundation is **ready for Task 1.2**.
