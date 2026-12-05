# Task 2.1 — Intent Label Engineering Report

## 1. Objective

Construct a reproducible, text-first supervised-learning intent target (`Ticket_Category`) across five classes (`Billing`, `Technical`, `Account`, `Service`, `General`) for the 4,000-ticket customer support dataset.

## 2. Input Dataset

- **Source:** `data/sampled/customer_support_4000_raw.csv` (4,000 rows, 17 columns)
- **Output:** `data/processed/customer_support_intent_labeled.csv` (4,000 rows, original columns preserved)
- **Manual Review Sample:** `data/processed/intent_manual_review_sample.csv` (100 records, PII-free)

## 3. Final Intent Definitions

- **Billing:** Money, charges, invoices, payments, refunds, duplicate/incorrect charges, billing disputes.
- **Technical:** Software/hardware failures, crashes, bugs, errors, POS/device/network/setup/compatibility issues.
- **Account:** Login, password reset, authentication, account locked, profile/access permissions.
- **Service:** Service activation, delivery, cancellation, plan changes, service availability.
- **General:** Product information, feature questions, recommendations, general inquiries.

## 4. Labeling Methodology

Deterministic, text-first multi-stage pipeline using normalized `Ticket Subject` and `Ticket Description` (preserving negations and failure terms such as `not`, `cannot`, `failed`, `charged`, `refund`, `login`, `error`, `down`). Post-outcome fields (`Ticket Priority`, `Resolution`, `Ticket Status`, `Time to Resolution`, `First Response Time`, `Customer Satisfaction Rating`) are strictly excluded.

## 5. Rule Hierarchy

1. **Stage 1 (High-Confidence Explicit Rules):** Weighted phrase matching with 1.5x boost for `Ticket Subject`.
2. **Stage 2 (Contextual Text Rules):** Precedence rules when multiple domain signals co-occur.
3. **Stage 3 (Supporting `Ticket Type`):** Used only as a tie-breaker when text signals are close and non-contradictory.
4. **Stage 4 (`Needs_Review`):** Assigned in `Ticket_Category_Raw` when text evidence is insufficient or ambiguously tied, flagged via `intent_review_required=True`.

## 6. Conflict Resolution Rules

- **Technical root cause blocking payment** (e.g., broken POS terminal): `Technical` overrides `Billing`.
- **Explicit duplicate/incorrect charge or refund request:** `Billing`.
- **Login/password/account access failure after payment:** `Account`.
- **Service cancellation/delivery:** `Service` unless primary complaint is billing or account access.
- **Product questions/recommendations:** `General` unless malfunction/crash is reported.

## 7. Multiple-Complaint Handling

Each ticket receives a single primary `Ticket_Category` determined by explicit root-cause precedence and highest weighted text score, with an audit `intent_reason_code`.

## 8. `Needs_Review` Analysis

- **`Needs_Review` Count in `Ticket_Category_Raw`:** 25 (0.62%)
- **Reason Breakdown:** {'ambiguous_tie_service_vs_technical': 6, 'ambiguous_tie_billing_vs_technical': 5, 'ambiguous_tie_technical_vs_account': 3, 'ambiguous_tie_billing_vs_account': 3, 'ambiguous_tie_technical_vs_billing': 2, 'ambiguous_tie_technical_vs_general': 2, 'ambiguous_tie_account_vs_technical': 2, 'ambiguous_tie_billing_vs_service': 1, 'ambiguous_tie_general_vs_technical': 1}
- **By Original `Ticket Type`:** {'Product inquiry': 9, 'Refund request': 6, 'Cancellation request': 5, 'Billing inquiry': 4, 'Technical issue': 1}

### `Ticket_Category_Raw` Distribution (Before Final Resolution)

| Raw Category | Count | Percentage |
|---|---:|---:|
| Technical | 2,525 | 63.12% |
| Billing | 520 | 13.00% |
| Service | 469 | 11.72% |
| General | 232 | 5.80% |
| Account | 229 | 5.73% |
| Needs_Review | 25 | 0.62% |

## 9. Label Confidence Analysis

| Confidence | Count | Percentage |
|---|---:|---:|
| High | 3,951 | 98.78% |
| Low | 25 | 0.62% |
| Medium | 24 | 0.60% |

## 10. Label Source Analysis

| Source | Count | Percentage |
|---|---:|---:|
| rule_subject_description | 3,951 | 98.78% |
| needs_review | 25 | 0.62% |
| rule_with_ticket_type_support | 24 | 0.60% |

## 11. `Ticket Type` × Intent Analysis

| Ticket Type | Billing | Technical | Account | Service | General |
|---|---:|---:|---:|---:|---:|
| Billing inquiry | 103 | 494 | 44 | 90 | 41 |
| Cancellation request | 95 | 510 | 44 | 95 | 57 |
| Product inquiry | 115 | 477 | 46 | 95 | 42 |
| Refund request | 114 | 515 | 52 | 101 | 45 |
| Technical issue | 102 | 536 | 45 | 94 | 48 |

## 12. Final Intent Distribution (`Ticket_Category`)

| Ticket_Category | Count | Percentage |
|---|---:|---:|
| Billing | 529 | 13.23% |
| Technical | 2,532 | 63.30% |
| Account | 231 | 5.78% |
| Service | 475 | 11.88% |
| General | 233 | 5.83% |

## 13. Manual Review Strategy

- Exported **100** representative tickets to `data/processed/intent_manual_review_sample.csv` (stratified across all 5 classes, `Low`-confidence/`Needs_Review` cases, and cases where text-first intent differs from naive `Ticket Type`).
- Customer PII (`Customer Name`, `Customer Email`) is excluded from the review file.

## 14. Quality Checks

- **Row Count Preserved (4,000):** PASS
- **Original Columns Unchanged (`Ticket ID`, `Subject`, `Description`, `Ticket Type`):** PASS
- **Null Final Labels:** 0
- **Invalid Final Labels:** None
- **Duplicate Text Label Inconsistencies:** 0
- **Reproducibility Check:** PASS

## 15. Known Limitations

- Many dataset descriptions use template-like phrasing (`I'm having an issue with the {product_purchased}...`) where `Ticket Subject` carries the primary intent signal.
- Records flagged with `intent_review_required=True` should be prioritized if human annotation capacity is available.

## 16. Recommendations

- Proceed to Task 2.2 (Sentiment Label Engineering) without modifying `Ticket_Category`.
- Use `intent_review_required` and `intent_label_confidence` for error analysis during model evaluation.

## 17. Conclusion

All 4,000 tickets have been deterministically labeled into the 5 valid `Ticket_Category` classes with full auditability (`intent_label_confidence`, `intent_label_source`, `intent_review_required`) and zero data leakage. Task 2.1 is **PASS**.
