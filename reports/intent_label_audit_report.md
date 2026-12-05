# Task 2.1.1 — Intent Label Audit & Correction Report

## 1. Objective

Audit the Task 2.1 weak-supervision intent labels (`Ticket_Category`), diagnose why `Technical` accounted for 63.30% of records, refine generic/ambiguous rules, and produce a corrected, auditable dataset (`customer_support_intent_labeled_v2.csv`) without fabricating human annotations.

## 2. Input Datasets

- **Initial Weak-Supervision Dataset (Preserved Unchanged):** `data/processed/customer_support_intent_labeled.csv` (4,000 rows)
- **Reference Raw Sample:** `data/sampled/customer_support_4000_raw.csv` (4,000 rows)
- **Task 2.1 Manual Review Sample:** `data/processed/intent_manual_review_sample.csv`
- **Corrected Output Dataset (v2):** `data/processed/customer_support_intent_labeled_v2.csv` (4,000 rows)
- **Audit Review CSV (PII-Free):** `data/processed/intent_label_audit_review.csv` (139 records)

## 3. Existing Task 2.1 Label Summary

- **Needs_Review (Raw Task 2.1):** 25 (0.62%)
- **Initial Confidence Distribution:** {'High': 3951, 'Low': 25, 'Medium': 24}
- **Initial Source Distribution:** {'rule_subject_description': 3951, 'needs_review': 25, 'rule_with_ticket_type_support': 24}

| Intent | Initial Count | Initial % |
|---|---:|---:|
| Billing | 529 | 13.23% |
| Technical | 2,532 | 63.30% |
| Account | 231 | 5.78% |
| Service | 475 | 11.88% |
| General | 233 | 5.83% |

## 4. Why an Audit Was Required

Task 2.1 assigned **Technical** to **2,532** of 4,000 tickets (63.30%), while `Ticket Type` is nearly balanced (~19-21% each). Targeted auditing was required to separate genuine dataset skew from rule over-triggering.

## 5. Audit Sampling Methodology

- Built a deterministic (`random_state=42`), PII-free audit sample of **139** unique `Ticket ID`s.
- Included **all** `Needs_Review` records (25), oversamples of `Billing inquiry -> Technical`, `Refund request -> Technical`, `Cancellation request -> Technical`, and `Product inquiry -> Technical`, non-technical subjects flipped to `Technical`, low/medium-confidence records, and representative strata from all 5 intent classes.

## 6. Suspicious `Technical`-Label Analysis

### Suspicious `Technical` Counts by Original `Ticket Type` (Task 2.1)

- **Billing inquiry -> Technical:** 494
- **Refund request -> Technical:** 515
- **Cancellation request -> Technical:** 510
- **Product inquiry -> Technical:** 477

- **Root Structural Finding:** In this dataset, 10 of 16 `Ticket Subject` values are genuinely technical topics (`Product compatibility`, `Product setup`, `Installation support`, `Software bug`, `Peripheral compatibility`, `Battery life`, `Hardware issue`, `Network problem`, `Display issue`, `Data loss`), accounting for **2,477 / 4,000 (61.92%)** of all tickets, and `Ticket Type` is distributed independently across subjects.
- **Non-Technical Subjects Labeled `Technical`:** 65 records (primarily where the description explicitly described a software bug, application crash, or network failure, plus edge ties where `not working` boosted Technical).

## 7. Generic Template-Language Analysis

- Generic words (`issue`, `problem`, `help`, `assistance`, `concern`) appear across almost all tickets due to template phrasing (`I'm having an issue with the {product_purchased}. Please assist.`).
- In Task 2.1, `not working` carried a standalone weight of 3, which caused ties on Account tickets such as *"password reset option is not working"*.

## 8. Rule Refinement Methodology

- Removed standalone Technical weight from generic words (`issue`, `problem`, `help`, `assistance`, `concern`) and reduced `not working` standalone weight from 3 to 1.
- Expanded explicit Account patterns (`forgotten my password`, `logging into my ... account`, `account is locked`) so authentication failures are not misclassified as Technical or Billing.
- Retained strict root-cause precedence (e.g., broken POS terminal blocking payment -> `Technical`; duplicate charge -> `Billing`).

## 9. Before/After Intent Distribution

| Intent | Initial (Task 2.1) | Initial % | Corrected (v2) | Corrected % | Net Change |
|---|---:|---:|---:|---:|---:|
| Billing | 529 | 13.23% | 493 | 12.32% | -36 |
| Technical | 2,532 | 63.30% | 2,470 | 61.75% | -62 |
| Account | 231 | 5.78% | 369 | 9.22% | +138 |
| Service | 475 | 11.88% | 444 | 11.10% | -31 |
| General | 233 | 5.83% | 224 | 5.60% | -9 |

## 10. Before/After `Ticket Type` × Intent

### Before (Task 2.1)

| Ticket Type | Billing | Technical | Account | Service | General |
|---|---:|---:|---:|---:|---:|
| Billing inquiry | 103 | 494 | 44 | 90 | 41 |
| Cancellation request | 95 | 510 | 44 | 95 | 57 |
| Product inquiry | 115 | 477 | 46 | 95 | 42 |
| Refund request | 114 | 515 | 52 | 101 | 45 |
| Technical issue | 102 | 536 | 45 | 94 | 48 |

### After (Task 2.1.1 v2)

| Ticket Type | Billing | Technical | Account | Service | General |
|---|---:|---:|---:|---:|---:|
| Billing inquiry | 98 | 480 | 70 | 83 | 41 |
| Cancellation request | 87 | 499 | 71 | 88 | 56 |
| Product inquiry | 107 | 467 | 68 | 91 | 42 |
| Refund request | 104 | 504 | 81 | 94 | 44 |
| Technical issue | 97 | 520 | 79 | 88 | 41 |

## 11. Number of Changed Labels

- **Total Audited:** 4,000
- **Labels Retained:** 3,818
- **Labels Changed:** 182 (4.55%)
- **Transitions:** {'Account -> Technical': 8, 'Billing -> Account': 21, 'Billing -> Technical': 15, 'General -> Account': 7, 'General -> Technical': 2, 'Service -> Account': 20, 'Service -> Technical': 11, 'Technical -> Account': 98}
- **Changes by Original `Ticket Type`:** {'Refund request': 42, 'Technical issue': 41, 'Billing inquiry': 37, 'Cancellation request': 33, 'Product inquiry': 29}
- **Changes by Initial Intent:** {'Technical': 98, 'Billing': 36, 'Service': 31, 'General': 9, 'Account': 8}

## 12. Remaining Ambiguous Cases

- **Records Requiring Human Review (`intent_review_required=True`):** 17 (0.43%)
- **Audit Decision Breakdown:** {'retained': 3805, 'corrected': 182, 'flagged_for_review': 13}
- **Audit Confidence Breakdown:** {'High': 3961, 'Medium': 22, 'Low': 17}

## 13. Human Review Status

**Human validation is pending.** (`intent_audit_status = "pending_human_review"`; `human_verified_intent` and `audit_decision` in `intent_label_audit_review.csv` are left blank until a human reviewer completes them.)

## 14. Leakage/PII Controls

- Excluded `Ticket Priority`, `Resolution`, `Ticket Status`, `First Response Time`, `Time to Resolution`, and `Customer Satisfaction Rating`.
- Excluded `Customer Name` and `Customer Email` from all labeling logic and from `intent_label_audit_review.csv`.

## 15. Quality Checks

- **Row Count Preserved (4,000):** PASS
- **Original Task 2.1 Output Unchanged:** PASS
- **Duplicate Text Label Inconsistencies:** 0
- **Reproducibility Check (`random_state=42`):** PASS

## 16. Limitations

- The high `Technical` share (~63%) reflects the underlying dataset's 10 technical `Ticket Subject` categories rather than artificial keyword inflation.
- Human validation of `intent_label_audit_review.csv` is still pending.

## 17. Decision to Proceed to Task 2.2

All systematic rule defects identified in Task 2.1 (e.g., `not working` distorting Account ties) have been corrected, original v1 weak labels are preserved, and uncertainty is transparently flagged. **Ready to proceed to Task 2.2 (Sentiment Label Engineering).**
