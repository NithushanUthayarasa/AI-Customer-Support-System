# Task 2.2 — Sentiment Annotation & Label Engineering Report

## 1. Objective

Create a deterministic, leakage-free sentiment-labeling pipeline assigning `Positive`, `Neutral`, or `Negative` to all 4,000 customer support tickets strictly from intake-time text (`Ticket Subject` + `Ticket Description`).

## 2. Dataset

- **Input:** `data/processed/customer_support_intent_labeled_v2.csv` (4,000 rows, preserved unchanged)
- **Output:** `data/processed/customer_support_sentiment_labeled.csv` (4,000 rows)
- **Manual Review Sample:** `data/processed/sentiment_manual_review_sample.csv` (134 records, PII-free)

## 3. Input Validation

- **Row Count = 4,000:** PASS
- **Unique Ticket IDs:** PASS
- **Previous Task 2.1.1 Intent Labels Unchanged:** PASS
- **Input Dataset Preserved Unchanged:** PASS

## 4. Sentiment Definition

- **Positive:** Explicit gratitude, satisfaction, or confirmation that an issue was resolved.
- **Neutral:** Informational questions, generic support requests, or templated inquiries without strong emotional polarity or failure.
- **Negative:** Explicit frustration/anger/dissatisfaction, malfunction, failure, inability to use/access, or billing error.

## 5. Labeling Methodology

Transparent rule-based weak-supervision system using normalized `Ticket Subject` (1.5x weight) and `Ticket Description`. CSAT was treated as a post-outcome validation signal and was not used as a model feature or direct ground-truth sentiment label.

## 6. Text Normalization

Applied NFKC Unicode normalization, lowercasing, and whitespace normalization while preserving negation words (`not`, `no`, `cannot`, `can't`) and sentiment expressions.

## 7. Positive Rules

Matched positive expressions including `thank you`, `thanks`, `appreciate`, `satisfied`, `happy`, `excellent`, `great`, `helpful`, `resolved`, `working now`, `fixed`, `successful`, `good experience` (excluding negated forms like `not fixed` or `not happy`).

## 8. Negative Rules

Matched categorized strong negative emotional/failure signals (`extremely frustrated`, `frustrated`, `disappointed`, `angry`, `terrible`, `broken`, `crashed`, `data loss`, `stopped working`, `charged twice`) and moderate signals (`not working`, `cannot`, `unable`, `error`, `delayed`, `missing`). Generic support words (`issue`, `problem`, `help`, `assistance`, `request`, `inquiry`) carry **zero** standalone negative weight.

## 9. Neutral Logic

Tickets with informational cues (`what features`, `how can i`, `product recommendation`) or generic support language lacking emotional polarity or active failure remain `Neutral` (`neutral_request` or `no_strong_polarity`).

## 10. Negation Handling

- Phrases such as `no problem`, `no issues`, `not disappointed`, `not unhappy`, `not angry` are masked before negative scoring so they do not trigger `Negative`.
- Negated positive phrases such as `not happy`, `not fixed`, `not resolved`, `not satisfied` are treated as `Negative`.
- **Limitation:** Rule-based negation handles fixed multi-word expressions rather than arbitrary long-distance syntactic negation.

## 11. Mixed Sentiment Handling

When positive courtesy and negative failure signals co-occur (especially with contrast cues like `but`, `however`, `still`), dominant unresolved dissatisfaction yields `Negative` (`mixed_negative_dominant`); otherwise strong positive dominance yields `Positive` (`mixed_positive_dominant`), or balanced ambiguity yields `Neutral` (`conflicting_signals`).

## 12. Confidence Methodology

| Confidence | Count | Percentage |
|---|---:|---:|
| High | 538 | 13.45% |
| Medium | 1,186 | 29.65% |
| Low | 2,276 | 56.90% |

## 13. Label Distribution

| Sentiment | Count | Percentage |
|---|---:|---:|
| Positive | 393 | 9.83% |
| Neutral | 2,029 | 50.72% |
| Negative | 1,578 | 39.45% |

### Reason Code Breakdown

- `no_strong_polarity`: 1,832 (45.80%)
- `moderate_negative`: 988 (24.70%)
- `strong_negative`: 453 (11.33%)
- `positive_feedback`: 389 (9.72%)
- `neutral_request`: 146 (3.65%)
- `mixed_negative_dominant`: 137 (3.43%)
- `conflicting_signals`: 51 (1.27%)
- `mixed_positive_dominant`: 4 (0.10%)

## 14. CSAT Validation Analysis

> **Note:** CSAT was treated as a post-outcome validation signal and was not used as a model feature or direct ground-truth sentiment label.

- **CSAT-Rated Tickets:** 1,310 of 4,000
- **Agreement (`sentiment_label == csat_validation_proxy`):** 387 (29.54%)
- **Disagreement:** 923 (70.46%)
- **Class-Specific Agreement:** {'Positive': 36.64, 'Neutral': 20.36, 'Negative': 39.73}

| Text Sentiment \ CSAT Proxy | Positive | Neutral | Negative |
|---|---:|---:|---:|
| Positive | 48 | 23 | 60 |
| Neutral | 268 | 136 | 264 |
| Negative | 193 | 115 | 203 |

### Sample Text-Sentiment vs. CSAT Disagreements

| Ticket ID | Text Sentiment | CSAT Rating | CSAT Proxy | Subject | Description Preview |
|---:|---|---:|---|---|---|
| 52 | Negative | 3.0 | Neutral | Software bug | I've recently set up my {product_purchased}, but it fails to connect to any available networks. What steps sho... |
| 59 | Negative | 5.0 | Positive | Product recommendation | I've forgotten my password for my {product_purchased} account, and the password reset option is not working. H... |
| 61 | Neutral | 1.0 | Negative | Product setup | I'm having an issue with the {product_purchased}. Please assist. It's time for me to update the product list  ... |
| 67 | Negative | 5.0 | Positive | Product compatibility | I've noticed a software bug in the {product_purchased} app. It's causing data loss and unexpected errors. How ... |
| 83 | Neutral | 1.0 | Negative | Software bug | I'm having an issue with the {product_purchased}. Please assist.  <p>  A full time customer service representa... |

## 15. Manual Review Methodology

- Generated `data/processed/sentiment_manual_review_sample.csv` with **134** unique `Ticket ID`s (`random_state=42`).
- Stratified across Low/Medium confidence, conflicting signals, text/CSAT disagreements, and all 3 sentiment classes, with `human_verified_sentiment` left blank.

## 16. Limitations

- Many descriptions use templated phrasing (`I'm having an issue with the {product_purchased}. Please assist. Thank you.`) where `Thank you.` is courtesy rather than satisfaction.
- Human validation is pending; rule-based labels are weak supervision.

## 17. Leakage Controls

- Excluded `Customer Satisfaction Rating`, `Resolution`, `Ticket Status`, `First Response Time`, and `Time to Resolution` from sentiment label generation.
- Excluded `Customer Name` and `Customer Email` from all labeling logic and review outputs.

## 18. Reproducibility

- **Deterministic Re-Run Check (`random_state=42`):** PASS

## 19. Validation Results

- **All Validation Checks:** PASS
- **Null Sentiment Labels:** 0
- **Invalid Sentiment Labels:** None

## 20. Decision to Proceed to Task 2.3

All 4,000 tickets have been labeled into `Positive`, `Neutral`, and `Negative` strictly from intake text, validated against CSAT as an external post-outcome proxy, and verified for reproducibility. **Ready to proceed to Task 2.3.**
