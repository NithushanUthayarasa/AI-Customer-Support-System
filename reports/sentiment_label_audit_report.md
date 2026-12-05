# Task 2.2.1 — Sentiment Label Audit & Correction Report

## 1. Objective

Audit the Task 2.2 V1 weak-supervision sentiment labels, identify systematic rule errors (especially courtesy-driven false Positives), refine the deterministic rules, and produce an auditable `customer_support_sentiment_labeled_v2.csv` dataset.

## 2. Inputs

- **V1 Dataset (Preserved Unchanged):** `data/processed/customer_support_sentiment_labeled.csv` (4,000 rows)
- **V1 Manual Review Sample:** `data/processed/sentiment_manual_review_sample.csv`
- **Corrected Output Dataset (V2):** `data/processed/customer_support_sentiment_labeled_v2.csv` (4,000 rows)
- **Audit Review CSV (PII-Free):** `data/processed/sentiment_label_audit_review.csv` (204 records)

## 3. V1 Label Distribution

| Sentiment | V1 Count | V1 % |
|---|---:|---:|
| Positive | 393 | 9.83% |
| Neutral | 2,029 | 50.72% |
| Negative | 1,578 | 39.45% |

## 4. Audit Sampling Methodology

- Built a deterministic (`random_state=42`), PII-free audit sample of **204** unique `Ticket ID`s.
- Oversampled Low/Medium confidence records, V1 Positive courtesy tickets, V1->V2 corrected records, text/CSAT disagreements, mixed sentiment tickets, repeated templates, and all 3 sentiment classes.

## 5. Major Error Patterns

- **Courtesy-Driven False Positives:** 338 of 393 V1 Positive tickets contained courtesy words (`thank you`, `thanks`, `appreciate`) inside support-request templates (e.g., *"I'm having an issue with the {product_purchased}. Please assist. Thank you."*), resulting in **314** false-Positive corrections.

## 6. Courtesy-Expression Analysis

- Standalone courtesy (`thank you`, `thanks`, `appreciate`) now carries **zero** independent Positive weight unless paired with genuine satisfaction/resolution (`resolved`, `fixed`, `working perfectly`, `satisfied`).

## 7. Generic Support-Language Analysis

- Generic support words (`issue`, `problem`, `help`, `assistance`, `request`, `inquiry`) carry **zero** standalone Negative weight, keeping neutral requests `Neutral`.

## 8. Failure-Signal Analysis

- Strong failure/inability signals (`stopped working`, `doesn't work`, `not working`, `cannot access`, `crashed`, `broken`, `data loss`, `charged twice`, `payment failed`) consistently resolve to `Negative`.

## 9. Mixed-Sentiment Analysis

- Tickets combining courtesy with unresolved failure (e.g., *"Thank you, but the issue is still not fixed"*) resolve to `Negative` (`mixed_negative_dominant` or `moderate_negative`).

## 10. CSAT Disagreement Analysis

> CSAT was used as an external post-outcome consistency diagnostic and was not treated as ground truth.

- **CSAT-Rated Tickets:** 1,310
- **V1 CSAT Agreement:** 387 (29.54%)
- **V2 CSAT Agreement:** 366 (27.94%)
- **V2 CSAT Disagreement:** 944 (72.06%)
- Disagreements occur because CSAT reflects post-resolution satisfaction (uniformly distributed 1–5 in this dataset) rather than initial intake-time ticket sentiment.

## 11. Rule Changes

- Separated `GENUINE_POSITIVE_PATTERNS` from `COURTESY_PATTERNS` in `src/labeling/sentiment_rules.py`.
- Ensured courtesy + unresolved failure resolves to `Negative`, and courtesy-only templates resolve to `Neutral`.

## 12. V1 → V2 Label Distribution

| Sentiment | V1 Count | V1 % | V2 Count | V2 % | Net Change |
|---|---:|---:|---:|---:|---:|
| Positive | 393 | 9.83% | 79 | 1.98% | -314 |
| Neutral | 2,029 | 50.72% | 2,303 | 57.57% | +274 |
| Negative | 1,578 | 39.45% | 1,618 | 40.45% | +40 |

- **Total Labels Changed:** 354 (8.85%)
- **Audit Decisions:** {'retained': 3634, 'corrected': 354, 'flagged_for_review': 12}

## 13. Label Transition Matrix (V1 → V2)

| V1 \ V2 | Positive | Neutral | Negative |
|---|---:|---:|---:|
| Positive | 79 | 314 | 0 |
| Neutral | 0 | 1989 | 40 |
| Negative | 0 | 0 | 1578 |

## 14. Confidence Comparison

| Confidence | V1 Count | V2 Count |
|---|---:|---:|
| High | 538 | 487 |
| Medium | 1,186 | 934 |
| Low | 2,276 | 2,579 |

- Confidence shifted from `Medium` to `Low` on courtesy-only templates because removing false Positive polarity revealed that those tickets lack genuine emotional polarity.
- **Low confidence indicates limited textual evidence and does not automatically imply that human review is required.**

## 15. Human Review Requirements

| Metric | Count | Percentage |
|---|---:|---:|
| Low-Confidence Records | 2,579 | 64.48% |
| Medium-Confidence Records | 934 | 23.35% |
| High-Confidence Records | 487 | 12.17% |
| Audit Records Flagged for Inspection (`flagged_for_review`) | 12 | 0.30% |
| Final Records Requiring Human Review (`sentiment_review_required=True`) | 15 | 0.38% |

- **Terminology Distinction:** `sentiment_audit_decision` (`retained`, `corrected`, `flagged_for_review`) records the automated audit action, whereas `sentiment_review_required=True` indicates unresolved conflict or insufficient evidence requiring human validation.
- **Human validation remains pending.** (`human_verified_sentiment` and `human_review_notes` in `sentiment_label_audit_review.csv` are blank.)

## 16. Leakage Controls

- Excluded `Customer Satisfaction Rating`, `Resolution`, `Ticket Status`, `First Response Time`, `Time to Resolution`, and PII (`Customer Name`, `Customer Email`).

## 17. Duplicate/Template Consistency

- **Duplicate `Ticket Subject` + `Ticket Description` Groups:** 25
- **Inconsistent Groups:** 0

## 18. Validation Results

- **4,000 Rows Preserved:** PASS
- **V1 Dataset Unchanged:** PASS
- **Intent Labels Unchanged:** PASS
- **Reproducibility (`random_state=42`):** PASS

## 19. Limitations

- Many dataset tickets use templated wording with little explicit emotion, yielding high `Neutral` / `Low`-confidence counts.
- Human validation remains pending.

## 20. Final Recommendation

**PASS — suitable to proceed to Task 2.3.** Courtesy false-Positives have been eliminated, generic support language remains neutral, duplicate/template consistency is 100%, reproducibility passes, and zero leakage is present.
