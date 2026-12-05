# Task 3.4 — Priority Classification Model Training & Evaluation Report

## 1. Objective

Train, validate, compare, and evaluate supervised classical ML classifiers (`LogisticRegression`, `LinearSVC`) for 4-class `Ticket Priority` prediction (`Low`, `Medium`, `High`, `Critical`) using strictly intake-time text.

## 2. Dataset

- **Train:** `data/ml/train.csv` (2,799 rows)
- **Validation:** `data/ml/validation.csv` (601 rows)
- **Test:** `data/ml/test.csv` (600 rows)
- **Total:** 4,000 rows

## 3. Priority Distribution

| Priority | Overall | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Low | 986 (24.65%) | 689 (24.62%) | 147 (24.46%) | 150 (25.00%) |
| Medium | 1,035 (25.87%) | 716 (25.58%) | 152 (25.29%) | 167 (27.83%) |
| High | 1,001 (25.02%) | 710 (25.37%) | 157 (26.12%) | 134 (22.33%) |
| Critical | 978 (24.45%) | 684 (24.44%) | 145 (24.13%) | 149 (24.83%) |

## 4. Label Provenance

- `Ticket Priority` consists of **original dataset-provided labels** from `raw/customer_support_tickets.csv` (preserved in `data/sampled/customer_support_4000_raw.csv`), joined by `Ticket ID` strictly as the target `y`.
- These labels were **not** engineered by our project's weak-supervision rules.

## 5. Feature Engineering

- **Input Text:** `Ticket Subject + " [SEP] " + Ticket Description` (NFKC Unicode, lowercase, whitespace normalization, negations preserved).
- **Word TF-IDF:** `analyzer="word"`, `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.95` (fitted on TRAIN only).
- **Character TF-IDF:** `analyzer="char_wb"`, `ngram_range=(3, 5)`, `sublinear_tf=True`, `min_df=3` (fitted on TRAIN only).

## 6. Candidate Models

- `LogisticRegression` (`max_iter=2000`, `random_state=42`)
- `LinearSVC` (`max_iter=5000`, `random_state=42`)

## 7. Experiment Grid

- **Total Experiments:** 40 (2 models × 2 vectorizers × 2 class weights [`None`, `balanced`] × 5 `C` values `[0.25, 0.5, 1.0, 2.0, 4.0]`).

## 8. Validation Comparison (Top 10 by Macro F1)

| Exp ID | Model | Vectorizer | Class Weight | C | Accuracy | Macro F1 | Critical Rec | High Rec |
|---|---|---|---|---:|---:|---:|---:|---:|
| EXP_08 | LogisticRegression | word | balanced | 1.0 | 0.2845 | 0.2846 | 0.2759 | 0.2866 |
| EXP_07 | LogisticRegression | word | balanced | 0.5 | 0.2779 | 0.2778 | 0.2552 | 0.2675 |
| EXP_06 | LogisticRegression | word | balanced | 0.25 | 0.2745 | 0.2742 | 0.2414 | 0.2611 |
| EXP_28 | LogisticRegression | char_wb | balanced | 1.0 | 0.2729 | 0.2739 | 0.2828 | 0.2484 |
| EXP_23 | LogisticRegression | char_wb | None | 1.0 | 0.2712 | 0.2718 | 0.2483 | 0.2611 |
| EXP_11 | LinearSVC | word | None | 0.25 | 0.2696 | 0.2695 | 0.2690 | 0.2803 |
| EXP_03 | LogisticRegression | word | None | 1.0 | 0.2679 | 0.2666 | 0.2207 | 0.2866 |
| EXP_09 | LogisticRegression | word | balanced | 2.0 | 0.2662 | 0.2663 | 0.2759 | 0.2675 |
| EXP_16 | LinearSVC | word | balanced | 0.25 | 0.2646 | 0.2647 | 0.2759 | 0.2611 |
| EXP_27 | LogisticRegression | char_wb | balanced | 0.5 | 0.2646 | 0.2644 | 0.2414 | 0.2420 |

- **Best LogisticRegression:** `EXP_08` (word, `C=1.0`, `class_weight=balanced`) -> Macro F1 = **0.2846**, Accuracy = **0.2845**
- **Best LinearSVC:** `EXP_11` (word, `C=0.25`, `class_weight=None`) -> Macro F1 = **0.2695**, Accuracy = **0.2696**

## 9. Selected Model

- **Experiment ID:** `EXP_08`
- **Model:** `LogisticRegression`
- **Vectorizer:** `word` (`ngram_range=(1, 2)`)
- **C:** `1.0`
- **Class Weight:** `balanced`

## 10. Validation Performance

- **Overall:** Accuracy=0.2845, Macro Precision=0.2859, Macro Recall=0.2845, Macro F1=0.2846, Weighted F1=0.2850, Errors=430/601

| Priority | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Low | 0.2544 | 0.2925 | 0.2722 | 147 |
| Medium | 0.2966 | 0.2829 | 0.2896 | 152 |
| High | 0.3147 | 0.2866 | 0.3000 | 157 |
| Critical | 0.2778 | 0.2759 | 0.2768 | 145 |

## 11. Priority-Class Analysis

- **Critical Recall:** Validation=0.2759, Test=0.2550
- **High Recall:** Validation=0.2866, Test=0.2164
- **Low / Medium Performance (Test F1):** Low=0.3176, Medium=0.2658
- The model learns statistical relationships between intake-time ticket text and the provided Priority labels; because `Ticket Priority` in this synthetic dataset is nearly uniform (~25% per class) across similar text templates, text-only predictability is inherently near random-chance (~25%).

## 12. Error Analysis

- **Total Validation Errors:** 430 / 601 (saved to `reports/priority/validation_errors.csv`).
- **Top Confusion Pairs:** [{'pair': 'Medium -> Low', 'count': 46}, {'pair': 'High -> Low', 'count': 43}, {'pair': 'Critical -> High', 'count': 40}, {'pair': 'High -> Medium', 'count': 40}, {'pair': 'Low -> Critical', 'count': 39}, {'pair': 'Critical -> Low', 'count': 37}]

## 13. Confidence Analysis

- **Score Type:** `max_class_probability` (`LogisticRegression predict_proba max_class_probability.`)
- **Analytical confidence buckets only — not production thresholds.**

| Bucket | Predictions | Score Range | Accuracy | Error Rate |
|---|---:|---|---:|---:|
| Low | 201 | 0.2546 – 0.3076 | 0.3134 | 0.6866 |
| Medium | 200 | 0.3077 – 0.3485 | 0.2600 | 0.7400 |
| High | 200 | 0.3487 – 0.5416 | 0.2800 | 0.7200 |

## 14. Final Test Performance

- **Overall:** Accuracy=0.2717, Macro Precision=0.2697, Macro Recall=0.2707, Macro F1=0.2686, Weighted F1=0.2698, Errors=437/600

| Priority | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Low | 0.2842 | 0.3600 | 0.3176 | 150 |
| Medium | 0.2819 | 0.2515 | 0.2658 | 167 |
| High | 0.2248 | 0.2164 | 0.2205 | 134 |
| Critical | 0.2879 | 0.2550 | 0.2705 | 149 |

## 15. Validation vs Test Comparison

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.2845 | 0.2717 |
| Macro Precision | 0.2859 | 0.2697 |
| Macro Recall | 0.2845 | 0.2707 |
| Macro F1 | 0.2846 | 0.2686 |
| Weighted F1 | 0.2850 | 0.2698 |

## 16. Latency

- **Mean Per-Ticket Inference Latency:** 0.5125 ms
- **Median Per-Ticket Inference Latency:** 0.4417 ms
- **P95 Per-Ticket Inference Latency:** 0.8921 ms

## 17. Leakage Verification

- TF-IDF fitted on TRAIN only; Validation used for model selection; Test untouched until final evaluation.
- Excluded: `Intent`, `Sentiment`, `Ticket Type`, `Ticket Status`, `Resolution`, `First Response Time`, `Time to Resolution`, `Customer Satisfaction Rating`, `Customer Name`, `Customer Email`.
- Ticket ID is retained only for traceability/audit purposes and is excluded from model features.

## 18. Limitations

- `Ticket Priority` in this synthetic dataset exhibits weak correlation with intake-time ticket text (`Ticket Subject + Ticket Description`), yielding near-baseline 4-class accuracy (~25–28%).
- This model is NOT production-ready for autonomous priority assignment without additional validated intake signals or human-annotated priority labels.

## 19. Reproducibility

- **Deterministic Rerun (`random_state=42`):** PASS

## 20. Final Conclusion

**Task 3.4 Status:** `PASS WITH LIMITATIONS` — Controlled 40-experiment benchmark completed cleanly with zero leakage and full reproducibility. Ready for **Task 3.5 — Cross-Task Model Comparison & Final Model Selection**.
