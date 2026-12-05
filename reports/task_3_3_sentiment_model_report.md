# Task 3.3 — Sentiment Classification Model Training & Evaluation Report

## 1. Objective

Train, validate, compare, and evaluate supervised classical ML classifiers (`LogisticRegression`, `LinearSVC`) for 3-class `Sentiment` prediction (`Positive`, `Neutral`, `Negative`) using strictly intake-time text.

## 2. Dataset

- **Train:** `data/ml/train.csv` (2,799 rows)
- **Validation:** `data/ml/validation.csv` (601 rows)
- **Test:** `data/ml/test.csv` (600 rows)

## 3. Final Sentiment Distribution

- **Overall (4,000):** `Positive` = 79 (1.98%), `Neutral` = 2,303 (57.58%), `Negative` = 1,618 (40.45%).

## 4. Feature Engineering

- **Input Text:** `Ticket Subject + " [SEP] " + Ticket Description` (normalized deterministically).
- **Word TF-IDF:** `analyzer="word"`, `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.95` (fitted on TRAIN only).
- **Character TF-IDF:** `analyzer="char_wb"`, `ngram_range=(3, 5)`, `sublinear_tf=True`, `min_df=3` (fitted on TRAIN only).

## 5. Candidate Models

- `LogisticRegression` (`max_iter=2000`, `random_state=42`)
- `LinearSVC` (`max_iter=5000`, `random_state=42`)

## 6. Experimental Configurations

- **Total Experiments:** 40 (2 vectorizers × 2 model families × 2 class weights [`None`, `balanced`] × 5 `C` values `[0.25, 0.5, 1.0, 2.0, 4.0]`).

## 7. Validation Model Comparison (Top 10 by Macro F1 & Positive Recall)

| Exp ID | Model | Vectorizer | Class Weight | C | Accuracy | Macro F1 | Pos Prec | Pos Rec | Pos F1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| EXP_40 | LinearSVC | char_wb | balanced | 4.0 | 0.9700 | 0.7774 | 1.0000 | 0.2308 | 0.3750 |
| EXP_35 | LinearSVC | char_wb | None | 4.0 | 0.9684 | 0.7762 | 1.0000 | 0.2308 | 0.3750 |
| EXP_38 | LinearSVC | char_wb | balanced | 1.0 | 0.9684 | 0.7762 | 1.0000 | 0.2308 | 0.3750 |
| EXP_39 | LinearSVC | char_wb | balanced | 2.0 | 0.9684 | 0.7762 | 1.0000 | 0.2308 | 0.3750 |
| EXP_37 | LinearSVC | char_wb | balanced | 0.5 | 0.9651 | 0.7739 | 1.0000 | 0.2308 | 0.3750 |
| EXP_29 | LogisticRegression | char_wb | balanced | 2.0 | 0.9551 | 0.7706 | 0.5000 | 0.3077 | 0.3810 |
| EXP_10 | LogisticRegression | word | balanced | 4.0 | 0.9551 | 0.7604 | 0.7500 | 0.2308 | 0.3529 |
| EXP_28 | LogisticRegression | char_wb | balanced | 1.0 | 0.9468 | 0.7596 | 0.4444 | 0.3077 | 0.3636 |
| EXP_09 | LogisticRegression | word | balanced | 2.0 | 0.9534 | 0.7592 | 0.7500 | 0.2308 | 0.3529 |
| EXP_30 | LogisticRegression | char_wb | balanced | 4.0 | 0.9601 | 0.7525 | 0.5000 | 0.2308 | 0.3158 |

- **Best LogisticRegression:** `EXP_29` (char_wb, `C=2.0`, `class_weight=balanced`) -> Macro F1 = **0.7706**, Positive F1 = **0.3810**
- **Best LinearSVC:** `EXP_40` (char_wb, `C=4.0`, `class_weight=balanced`) -> Macro F1 = **0.7774**, Positive F1 = **0.3750**

## 8. Selected Model

- **Experiment ID:** `EXP_40`
- **Model:** `LinearSVC`
- **Vectorizer:** `char_wb` (`ngram_range=(3, 5)`)
- **C:** `4.0`
- **Class Weight:** `balanced`

## 9. Validation Performance

- **Overall:** Accuracy=0.9700, Macro Precision=0.9814, Macro Recall=0.7338, Macro F1=0.7774, Weighted F1=0.9651

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Positive | 1.0000 | 0.2308 | 0.3750 | 13 |
| Neutral | 0.9607 | 0.9913 | 0.9757 | 345 |
| Negative | 0.9835 | 0.9794 | 0.9814 | 243 |

## 10. Positive-Class Analysis

- **Dataset Support Breakdown:** `79 / 4,000 (1.98%)` total — `53` in Train, `13` in Validation, and `13` in Test.
- **Validation Positive Class (Validation Metrics):** Support = `13`, Precision = `1.0000`, Recall = `0.2308`, F1 = `0.3750`.
- **Test Positive Class (Test Metrics):** Support = `13`, Precision = `1.0000`, Recall = `0.3077`, F1 = `0.4706`.
- **Interpretation:** Because Positive represents only 1.98% of the dataset (with only 13 examples in Validation and 13 in Test), Positive-class metrics carry relatively high statistical uncertainty. The selected model (`LinearSVC`, `char_wb (3, 5)`, `class_weight=balanced`, `C=4.0`) achieves high precision (`1.0000`) but low Positive recall (`0.2308` validation / `0.3077` test), meaning it is conservative when predicting Positive. This limitation is explicitly highlighted rather than hidden behind overall Accuracy (`0.9717`) or Weighted F1 (`0.9679`).

## 11. Confusion Matrix

- Validation: `reports/sentiment/validation_confusion_matrix.png`
- Test: `reports/sentiment/test_confusion_matrix.png`

## 12. Error Analysis

- **Total Validation Errors:** 18 of 601 (saved to `reports/sentiment/validation_errors.csv`).
- **Observed Confusion Pairs:** [{'pair': 'Positive -> Neutral', 'count': 9}, {'pair': 'Negative -> Neutral', 'count': 5}, {'pair': 'Neutral -> Negative', 'count': 3}, {'pair': 'Positive -> Negative', 'count': 1}]

## 13. Confidence Analysis

- **Score Type:** `decision_score` (`LinearSVC.decision_function()`). **LinearSVC decision scores are not probabilities.**
- **Analytical Buckets:** Distribution-based tertile buckets (`Low`: 200, `Medium`: 201, `High`: 200) for analysis only; not production confidence thresholds.

| Bucket | Predictions | Score Range | Accuracy | Error Rate |
|---|---:|---|---:|---:|
| Low | 200 | -0.2422 – 0.9286 | 0.9250 | 0.0750 |
| Medium | 201 | 0.9299 – 1.1908 | 0.9851 | 0.0149 |
| High | 200 | 1.1932 – 4.9865 | 1.0000 | 0.0000 |

## 14. CSAT Diagnostic Analysis

- **Post-outcome diagnostic only:** CSAT was not used as a feature, target source, hyperparameter-selection criterion, or model-training signal. It was used only as an external post-outcome diagnostic because it represents customer satisfaction after the support process.
- **Test CSAT-Rated Tickets:** 188 | **Agreement with CSAT Proxy:** 52 (27.66%) — this is an external diagnostic comparison, not model accuracy.

## 15. Final Test Performance

- **Overall:** Accuracy=0.9717, Macro Precision=0.9823, Macro Recall=0.7594, Macro F1=0.8097, Weighted F1=0.9679

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Positive | 1.0000 | 0.3077 | 0.4706 | 13 |
| Neutral | 0.9634 | 0.9913 | 0.9771 | 345 |
| Negative | 0.9834 | 0.9793 | 0.9814 | 242 |

## 16. Validation vs Test

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.9700 | 0.9717 |
| Macro Precision | 0.9814 | 0.9823 |
| Macro Recall | 0.7338 | 0.7594 |
| Macro F1 | 0.7774 | 0.8097 |
| Weighted F1 | 0.9651 | 0.9679 |

## 17. Latency

- **Mean Per-Ticket Inference Latency:** 0.1355 ms
- **Median Per-Ticket Inference Latency:** 0.1232 ms
- **P95 Per-Ticket Inference Latency:** 0.1566 ms

## 18. Leakage Verification

```text
TF-IDF fitted on training data only
Validation used for model selection
Test remained untouched until final evaluation
No CSAT used as a feature
No Intent used as a feature
No Priority used as a feature
No Ticket Type used as a feature
No Ticket ID used as a feature
No Customer Name or Customer Email used as features
No Resolution used as a feature
No Ticket Status used as a feature
No First Response Time used as a feature
No Time to Resolution used as a feature
```

## 19. Weak-Supervision / Label-Imprinting Limitation

> The evaluation measures how well the supervised classifier reproduces the engineered weak-supervision labeling policy on unseen leakage-safe examples. It should not be interpreted as independently validated human-ground-truth performance until human annotation is completed.

- Sentiment labels were engineered from intake-time text (`Ticket Subject + Ticket Description`), and the classifier also learns from intake-time text; therefore strong performance partly reflects learning the labeling policy itself.
- Under leakage-safe grouped splitting and train-only TF-IDF fitting, this is not train/test leakage, but it limits how strongly metrics can be interpreted as real-world human-label accuracy. Independent human validation remains necessary.

## 20. Class-Imbalance Limitation

- `Positive` has only 79 examples overall (53 train, 13 validation, 13 test), creating high variance in Positive precision/recall estimates.

## 21. Final Conclusion

**Task 3.3 Status:** `PASS WITH LIMITATIONS` (Reproducibility: `PASS`) — Official Sentiment model artifacts saved to `models/sentiment/`. Ready for **Task 3.4 — Priority Classification Model Training & Evaluation**.
