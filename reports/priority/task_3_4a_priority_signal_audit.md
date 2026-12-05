# Task 3.4A — Priority Predictability & Feature-Signal Audit

## 1. Objective

Investigate why the frozen Task 3.4 Priority baseline (`LogisticRegression`, Word TF-IDF `(1,2)`, `C=1.0`, `class_weight=balanced`) achieved Validation Macro F1 = `0.2846` and Test Macro F1 = `0.2686`.

## 2. Dataset Column Audit

| Column | Classification | Notes |
|---|---|---|
| Ticket Subject | Allowed Intake-Time Candidate | Customer-entered subject at ticket creation. |
| Ticket Description | Allowed Intake-Time Candidate | Customer-entered description at ticket creation. |
| Ticket Channel | Allowed Intake-Time Candidate | Intake channel (Email, Phone, Chat, Social media). |
| Product Purchased | Allowed Intake-Time Candidate | Product associated with customer account/order at intake. |
| Customer Age | Allowed Intake-Time Candidate | Customer demographic attribute (low expected urgency signal). |
| Customer Gender | Allowed Intake-Time Candidate | Customer demographic attribute (excluded for fairness unless justified). |
| Date of Purchase | Allowed Intake-Time Candidate | Historical purchase date prior to ticket creation. |
| Ticket Type | Allowed Intake-Time Candidate (Audit Only) | Coarse intake/routing category; must be audited before use. |
| Ticket Priority | Target (y) | Target variable; never used as input feature. |
| Ticket ID | PII / Identifier | Traceability ID; never used as predictive feature. |
| Customer Name | PII / Identifier | Direct PII; strictly excluded. |
| Customer Email | PII / Identifier | Direct PII; strictly excluded. |
| Ticket Status | Forbidden Leakage / Post-Outcome | Post-intake workflow state. |
| Resolution | Forbidden Leakage / Post-Outcome | Post-resolution agent text. |
| First Response Time | Forbidden Leakage / Post-Outcome | Post-intake operational timestamp. |
| Time to Resolution | Forbidden Leakage / Post-Outcome | Post-resolution operational timestamp. |
| Customer Satisfaction Rating | Forbidden Leakage / Post-Outcome | Post-resolution survey score. |

## 3. Legitimate Intake-Time Structured Signal (TRAIN Only, n=2,799)

| Feature | Unique Values | Mutual Info (bits) | Cond. Entropy (bits) | Norm. Cond. Entropy | Majority Baseline Acc |
|---|---:|---:|---:|---:|---:|
| Product Purchased | 42 | 0.029005 | 1.9707 | 0.9855 | 0.3080 |
| Ticket Subject | 16 | 0.012314 | 1.9874 | 0.9938 | 0.2883 |
| Ticket Channel | 4 | 0.004259 | 1.9955 | 0.9979 | 0.2769 |
| Ticket Type | 5 | 0.002769 | 1.9970 | 0.9986 | 0.2719 |
| Customer Gender | 3 | 0.001351 | 1.9984 | 0.9993 | 0.2619 |

### `Ticket Type` × `Ticket Priority` Row-Normalized Proportions (TRAIN)

| Ticket Type | Low | Medium | High | Critical |
|---|---:|---:|---:|---:|
| Billing inquiry | 0.2445 | 0.2464 | 0.2464 | 0.2628 |
| Cancellation request | 0.2567 | 0.2783 | 0.2316 | 0.2334 |
| Product inquiry | 0.2179 | 0.2626 | 0.2644 | 0.2551 |
| Refund request | 0.2686 | 0.2513 | 0.2409 | 0.2392 |
| Technical issue | 0.2414 | 0.2414 | 0.2845 | 0.2328 |

## 4. Text-Only Predictability & Label Consistency Audit

- **TRAIN (`n=2,799`):** 0 exact duplicate groups and 0 near-duplicate groups (all 89 multi-record groups from Task 3.1 are isolated in Validation [45] and Test [44]).
- **VALIDATION (`n=601`, test untouched) Exact Duplicate `Subject + Description` Groups:** 15 (31 records) — **12 inconsistent** (mean entropy = 0.9932).
- **VALIDATION (`n=601`) Near-Duplicate Groups (`split_group_id` > 1):** 45 (209 records) — **37 inconsistent** (mean entropy = 1.3554).

| Priority Class | Val Count | Val % | In Multi-Record Groups | In Inconsistent Groups | Inconsistency Rate |
|---|---:|---:|---:|---:|---:|
| Low | 147 | 24.46% | 60 | 52 | 0.8667 |
| Medium | 152 | 25.29% | 51 | 47 | 0.9216 |
| High | 157 | 26.12% | 50 | 44 | 0.8800 |
| Critical | 145 | 24.13% | 48 | 46 | 0.9583 |

## 5. Controlled Validation Experiments (Text + Structured & Stronger Text Reps)

| Exp ID | Description | Accuracy | Macro F1 | Low Rec | Med Rec | High Rec | Crit Rec |
|---|---|---:|---:|---:|---:|---:|---:|
| AUDIT_BASE | Text-Only Baseline (Word 1-2 + LogReg C=1.0 bal) | 0.2845 | 0.2846 | 0.2925 | 0.2829 | 0.2866 | 0.2759 |
| AUDIT_W13_LR | Word (1-3) + LogReg C=1.0 bal | 0.2762 | 0.2754 | 0.3197 | 0.2697 | 0.2803 | 0.2345 |
| AUDIT_COMB_LR | Word (1-2) + Char (3-5) + LogReg C=1.0 bal | 0.2612 | 0.2615 | 0.2449 | 0.2632 | 0.2548 | 0.2828 |
| AUDIT_COMB_SVM | Word (1-2) + Char (3-5) + LinearSVC C=0.5 bal | 0.2529 | 0.2525 | 0.2313 | 0.2434 | 0.2293 | 0.3103 |
| AUDIT_STRUCT | Text (Word 1-2) + Structured Intake + LogReg C=1.0 bal | 0.2463 | 0.2460 | 0.2789 | 0.2368 | 0.2420 | 0.2276 |

## 6. Answers to Mandatory Audit Questions

1. **Does Priority have useful signal in Subject + Description?** No meaningful signal — validation Macro F1 is ~0.27–0.28 across all text representations, near 4-class random chance (0.25).
2. **Are there legitimate intake-time structured features that improve prediction?** No — all structured intake features have near-zero mutual information (max MI = 0.029005 bits, normalized conditional entropy > 0.99), and adding `Ticket Type + Ticket Channel + Product Purchased` yielded Validation Macro F1 = 0.2460 vs baseline 0.2846.
3. **Are Priority labels consistent for similar tickets?** No — in Validation (where multi-record groups reside), 12/15 exact duplicate groups and 37/45 near-duplicate groups have conflicting Priority labels (mean entropy = 1.3554).
4. **Did stronger text representations improve validation Macro F1?** No meaningful improvement (best candidate `AUDIT_BASE` = 0.2846 vs baseline 0.2846, delta = +0.0000).
5. **What is the best defensible Priority model?** Retain the frozen Task 3.4 baseline (`EXP_08`, `LogisticRegression`, Word TF-IDF `(1,2)`, `C=1.0`, `class_weight=balanced`) rather than overfitting to noise.
6. **Should Priority be used as autonomous classifier, supporting signal, or human-reviewed signal?** **Supporting / human-reviewed signal only** — never autonomous; operational priority and escalation should be governed by the downstream **Decision Engine** combining Intent, Sentiment, and business rules.

## 7. Final Decision

- **Decision:** Decision D (Priority Label-Quality / Weak-Signal Limitation) & Decision C (Retain Frozen Text-Only Baseline + Defer Operational Priority to Decision Engine)
- **Task 3.4 Status:** **Keep Task 3.4 frozen** (do not replace artifacts).
- **Human Audit Sample:** `reports/priority/priority_audit_validation_sample.csv` (100 PII-free validation records).
