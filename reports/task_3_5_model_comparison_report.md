# Task 3.5 — Cross-Task Model Comparison & Final Model Selection Report

## 1. Objective

Compare and freeze the final supervised classical ML models across all three core classification tasks (**Intent**, **Sentiment**, and **Priority**) from Tasks 3.2, 3.3, 3.4, and 3.4A, documenting selection rationale, confidence mechanisms, limitations, production readiness, and the final supervised ML architecture.

> **Selection Policy:** Model selection was performed using validation-set performance and predefined evaluation criteria. The test set remained held out and was used only for final unbiased performance reporting.

---

## 2. Cross-Task Model Comparison

| Task | Selected Model | Representation | Validation Macro F1 | Test Macro F1 | Test Accuracy | Production Role | Main Limitation |
|---|---|---|---:|---:|---:|---|---|
| **Intent (Task 3.2)** | `LogisticRegression` (`C=4.0`, `class_weight=None`) | Word TF-IDF `(1,2)` | `0.9948` | `0.9955` | `0.9967` | Primary classifier | Weak-supervision label limitation |
| **Sentiment (Task 3.3)** | `LinearSVC` (`C=4.0`, `class_weight=balanced`) | Character TF-IDF `char_wb (3,5)` | `0.7774` | `0.8097` | `0.9717` | Sentiment classifier | Very small Positive class / limited Positive recall |
| **Priority (Task 3.4)** | `LogisticRegression` (`C=1.0`, `class_weight=balanced`) | Word TF-IDF `(1,2)` | `0.2846` | `0.2686` | `0.2717` | Supporting signal only | Weak predictive signal + label inconsistency |

---

## 3. Two-Model Experimentation Strategy

Each task (3.2, 3.3, and 3.4) executed a controlled 40-experiment benchmark comparing:

- **Model Families:** `LogisticRegression` vs. `LinearSVC`
- **Text Representations:** Word TF-IDF `(1,2)` vs. Character TF-IDF `char_wb (3,5)` (fitted strictly on `TRAIN` only, `n=2,799`)
- **Class Weighting:** `None` vs. `balanced`
- **Regularization (`C`):** `0.25, 0.5, 1.0, 2.0, 4.0`

```text
Experimentation:  LogisticRegression + LinearSVC (40 controlled runs per task)
Final Deployment: One selected, frozen model per task
```

---

## 4. Per-Task Selection & Validation vs. Test Summary

### 4.1 Intent — Task 3.2 (`EXP_05`)
- **Selected:** `LogisticRegression` + Word TF-IDF `(1,2)`, `C=4.0`, `class_weight=None`.
- **Rationale:** Achieved the highest Validation Macro F1 (`0.9948`), outperforming the best `LinearSVC` (`EXP_15`, `0.9931`), while providing native class probabilities and `0.1884 ms` mean inference latency.
- **Validation:** Accuracy `0.9950`, Macro Precision `0.9984`, Macro Recall `0.9913`, Macro F1 `0.9948`, Weighted F1 `0.9950`.
- **Test (Held-Out):** Accuracy `0.9967`, Macro Precision `0.9944`, Macro Recall `0.9968`, Macro F1 `0.9955`, Weighted F1 `0.9967`.

### 4.2 Sentiment — Task 3.3 (`EXP_40`)
- **Selected:** `LinearSVC` + Character TF-IDF `char_wb (3,5)`, `C=4.0`, `class_weight=balanced`.
- **Rationale:** Achieved the highest Validation Macro F1 (`0.7774`) while maintaining `1.0000` Positive precision (`0.2308` validation Positive recall, `0.3077` test Positive recall), outperforming the best `LogisticRegression` (`EXP_29`, `0.7706`).
- **Validation:** Accuracy `0.9700`, Macro Precision `0.9814`, Macro Recall `0.7338`, Macro F1 `0.7774`, Weighted F1 `0.9651`.
- **Test (Held-Out):** Accuracy `0.9717`, Macro Precision `0.9823`, Macro Recall `0.7594`, Macro F1 `0.8097`, Weighted F1 `0.9679`.

### 4.3 Priority — Task 3.4 (`EXP_08`) & Audit — Task 3.4A
- **Selected:** `LogisticRegression` + Word TF-IDF `(1,2)`, `C=1.0`, `class_weight=balanced`.
- **Rationale:** Highest Validation Macro F1 (`0.2846`) among 40 controlled runs (best `LinearSVC` `EXP_11` achieved `0.2695`). Task 3.4A audited structured intake features (max MI = `0.0290` bits), stronger text representations (`0.2525`–`0.2754`), and duplicate-group label consistency (`12/15` exact and `37/45` near-duplicate validation groups had conflicting Priority labels), confirming that Priority is weakly predictable from intake data.
- **Validation:** Accuracy `0.2845`, Macro Precision `0.2859`, Macro Recall `0.2845`, Macro F1 `0.2846`, Weighted F1 `0.2850`.
- **Test (Held-Out):** Accuracy `0.2717`, Macro Precision `0.2697`, Macro Recall `0.2707`, Macro F1 `0.2686`, Weighted F1 `0.2698` (Critical Recall `0.2550`, High Recall `0.2164`).

---

## 5. Confidence Mechanism Comparison

| Mechanism | Model / Source | Output Type | Interpretation |
|---|---|---|---|
| **ML Probability** | `LogisticRegression.predict_proba()` (Intent, Priority) | `max_class_probability` in `[0, 1]` | Model-estimated class probability; useful for ranking/triage but not automatically calibrated for production thresholds without post-hoc calibration. |
| **SVM Decision Score** | `LinearSVC.decision_function()` (Sentiment) | Unbounded margin (`decision_score`) | **Not a probability.** Higher margins correlate with lower error rates (0.00% error in High tertile vs. 7.50% in Low tertile), suitable only as an analytical/relative confidence signal. |
| **LLM Self-Reported Confidence** | Future Task 3.6 LLM Baseline | Discrete or numeric self-rating | Heuristic self-report from prompting; not a calibrated statistical probability. |

---

## 6. Production Readiness Matrix

| Model | Performance | Production Role | Readiness | Reason |
|---|---|---|---|---|
| **Intent** | Very strong (`0.9955` Test Macro F1) | Primary classifier | **Ready with monitoring** | Strong validation/test performance; requires monitoring against human-annotated drift. |
| **Sentiment** | Strong overall (`0.9717` Acc), weak Positive recall (`0.3077`) | Sentiment classifier | **Ready with escalation/monitoring** | Positive class is very small (`79 / 4,000`); low-margin predictions should trigger monitoring/escalation. |
| **Priority** | Near chance (`0.2686` Test Macro F1) | Supporting signal only | **Not autonomous** | Weak predictive signal and inconsistent labels; operational priority must be decided by the Decision Engine. |

---

## 7. Error & Limitation Summary

- **Intent:** Weak-supervision labels (`Ticket_Category` from Tasks 2.1/2.1.1); high metrics reflect deterministic policy reproduction rather than independent human ground truth.
- **Sentiment:** Severe Positive-class scarcity (`79 / 4,000 = 1.98%`, `13` test examples); weak-supervision labels; CSAT was strictly a post-outcome diagnostic (`27.66%` agreement on `188` rated test tickets) and never used as a feature.
- **Priority:** Test Macro F1 `0.2686` vs. 4-class chance baseline `~0.25`; audited structured intake features add no signal; duplicate/near-duplicate tickets exhibit heavy label inconsistency (`80%` exact, `82.2%` near-duplicate).

---

## 8. Final Supervised ML Architecture

```text
Customer Ticket
      │
      ├── Intent Model
      │      └── LogisticRegression + Word TF-IDF (Primary Classifier)
      │
      ├── Sentiment Model
      │      └── LinearSVC + Character TF-IDF (Sentiment Classifier)
      │
      └── Priority Model
             └── LogisticRegression + Word TF-IDF
                    │
                    ▼
             Supporting Signal Only
                    │
                    ▼
             Decision Engine
                    │
          ┌─────────┼─────────┐
          ▼         ▼         ▼
       Routing   Escalation  Operational
                            Priority
```

The Priority ML model **does not independently determine** final operational priority; operational priority and escalation will be governed by the downstream **Decision Engine** combining Intent, Sentiment, business/operational rules, and human escalation logic.

---

## 9. Frozen Status

- **Task 3.2 (Intent):** COMPLETE / FROZEN (`models/intent/`)
- **Task 3.3 (Sentiment):** COMPLETE / FROZEN (`models/sentiment/`)
- **Task 3.4 (Priority):** COMPLETE / FROZEN (`models/priority/`)
- **Task 3.4A (Priority Signal Audit):** COMPLETE / FROZEN
- **Task 3.5 (Cross-Task Comparison):** COMPLETE / FINAL SELECTION FROZEN

Ready to proceed to **Task 3.6 — LLM Baseline Comparison**.
