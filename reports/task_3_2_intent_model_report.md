# Task 3.2 — Intent Classification Model Training & Evaluation Report

## 1. Objective

Train, validate, compare, and evaluate supervised classical ML classifiers (`LogisticRegression`, `LinearSVC`) for 5-class `Intent` prediction (`Billing`, `Technical`, `Account`, `Service`, `General`) using strictly intake-time text.

## 2. Dataset

- **Train:** `data/ml/train.csv` (2,799 rows)
- **Validation:** `data/ml/validation.csv` (601 rows)
- **Test:** `data/ml/test.csv` (600 rows)

## 3. Feature Engineering

- **Input Text:** `Ticket Subject + " [SEP] " + Ticket Description` (NFKC Unicode, lowercase, whitespace normalization, negations preserved).
- **Word TF-IDF:** `analyzer="word"`, `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.95` (fitted on TRAIN only).
- **Character TF-IDF:** `analyzer="char_wb"`, `ngram_range=(3, 5)`, `sublinear_tf=True`, `min_df=3` (fitted on TRAIN only).

## 4. Candidate Models

- **Model A:** `LogisticRegression` (`max_iter=2000`, `random_state=42`)
- **Model B:** `LinearSVC` (`max_iter=5000`, `random_state=42`)

## 5. Experimental Configurations

- **Total Experiments:** 40 (2 vectorizers × 2 model families × 2 class weights [`None`, `balanced`] × 5 `C` values `[0.25, 0.5, 1.0, 2.0, 4.0]`).

## 6. Validation Results (Top 10 Configurations by Macro F1)

| Exp ID | Model | Vectorizer | Class Weight | C | Accuracy | Macro Prec | Macro Rec | Macro F1 | Weighted F1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| EXP_05 | LogisticRegression | word | None | 4.0 | 0.9950 | 0.9984 | 0.9913 | 0.9948 | 0.9950 |
| EXP_20 | LinearSVC | word | balanced | 4.0 | 0.9933 | 0.9932 | 0.9930 | 0.9931 | 0.9933 |
| EXP_15 | LinearSVC | word | None | 4.0 | 0.9933 | 0.9932 | 0.9930 | 0.9931 | 0.9933 |
| EXP_13 | LinearSVC | word | None | 1.0 | 0.9933 | 0.9932 | 0.9930 | 0.9931 | 0.9933 |
| EXP_14 | LinearSVC | word | None | 2.0 | 0.9933 | 0.9932 | 0.9930 | 0.9931 | 0.9933 |
| EXP_12 | LinearSVC | word | None | 0.5 | 0.9933 | 0.9932 | 0.9930 | 0.9931 | 0.9933 |
| EXP_11 | LinearSVC | word | None | 0.25 | 0.9933 | 0.9954 | 0.9908 | 0.9931 | 0.9933 |
| EXP_32 | LinearSVC | char_wb | None | 0.5 | 0.9917 | 0.9883 | 0.9949 | 0.9915 | 0.9917 |
| EXP_33 | LinearSVC | char_wb | None | 1.0 | 0.9917 | 0.9883 | 0.9949 | 0.9915 | 0.9917 |
| EXP_31 | LinearSVC | char_wb | None | 0.25 | 0.9917 | 0.9903 | 0.9927 | 0.9915 | 0.9917 |

### Best Per Model Family (Validation)

- **Best LogisticRegression:** `EXP_05` (word, `C=4.0`, `class_weight=None`) -> Macro F1 = **0.9948**, Accuracy = **0.9950**
- **Best LinearSVC:** `EXP_20` (word, `C=4.0`, `class_weight=balanced`) -> Macro F1 = **0.9931**, Accuracy = **0.9933**

## 7. Selected Model

- **Experiment ID:** `EXP_05`
- **Model:** `LogisticRegression`
- **Vectorizer:** `word` (`ngram_range=(1, 2)`)
- **C:** `4.0`
- **Class Weight:** `None`
- **Selection Criterion:** Highest Validation Macro F1 (with Macro Recall, Accuracy, and Latency tie-breakers).

## 8. Validation Performance

- **Overall:** Accuracy=0.9950, Macro Precision=0.9984, Macro Recall=0.9913, Macro F1=0.9948, Weighted F1=0.9950

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Billing | 1.0000 | 0.9865 | 0.9932 | 74 |
| Technical | 0.9920 | 1.0000 | 0.9960 | 371 |
| Account | 1.0000 | 1.0000 | 1.0000 | 55 |
| Service | 1.0000 | 0.9701 | 0.9848 | 67 |
| General | 1.0000 | 1.0000 | 1.0000 | 34 |

## 9. Validation Confusion Matrix

- Saved to `reports/intent/validation_confusion_matrix.png`.

## 10. Error Analysis

- **Total Validation Errors:** 3 of 601 (saved to `reports/intent/validation_errors.csv`).
- **Observed Confusion Pairs:** [{'pair': 'Service -> Technical', 'count': 2}, {'pair': 'Billing -> Technical', 'count': 1}]

## 11. Confidence Analysis

- **Score Type:** `max_class_probability`

| Bucket | Predictions | Score Range | Accuracy | Error Rate |
|---|---:|---|---:|---:|
| Low | 201 | 0.3264 – 0.8738 | 0.9851 | 0.0149 |
| Medium | 200 | 0.8760 – 0.9523 | 1.0000 | 0.0000 |
| High | 200 | 0.9524 – 0.9998 | 1.0000 | 0.0000 |

## 12. Final Test Performance

- **Overall:** Accuracy=0.9967, Macro Precision=0.9944, Macro Recall=0.9968, Macro F1=0.9955, Weighted F1=0.9967

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Billing | 0.9865 | 0.9865 | 0.9865 | 74 |
| Technical | 1.0000 | 0.9973 | 0.9986 | 370 |
| Account | 1.0000 | 1.0000 | 1.0000 | 55 |
| Service | 0.9853 | 1.0000 | 0.9926 | 67 |
| General | 1.0000 | 1.0000 | 1.0000 | 34 |

## 13. Test Confusion Matrix

- Saved to `reports/intent/test_confusion_matrix.png`.

## 14. Validation vs Test Comparison

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.9950 | 0.9967 |
| Macro Precision | 0.9984 | 0.9944 |
| Macro Recall | 0.9913 | 0.9968 |
| Macro F1 | 0.9948 | 0.9955 |
| Weighted F1 | 0.9950 | 0.9967 |

## 15. Latency

- **Mean Per-Ticket Inference Latency:** 0.1884 ms
- **Median Per-Ticket Inference Latency:** 0.1814 ms
- **P95 Per-Ticket Inference Latency:** 0.2475 ms

## 16. Leakage Verification

```text
TF-IDF fit on TRAIN only
Validation used for selection
Test used only for final evaluation
No PII features
No Ticket Type
No Ticket Priority
No Sentiment
No CSAT
No post-outcome fields
```

## 17. Limitations

- Labels are deterministic weak-supervision labels (human validation pending).
- Intent classes remain imbalanced (`Technical` 61.75%, `General` 5.60%).

## 18. Final Conclusion

**Task 3.2 Status:** `PASS` (Reproducibility: `PASS`) — Official Intent model artifacts saved to `models/intent/`. Ready for **Task 3.3 — Sentiment Classification Model Training & Evaluation**.
