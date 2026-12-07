# Task 4.5B — Held-Out LLM Baseline Evaluation & Comparison Report

**Project:** Neirah AI Customer Support System
**Date:** 2026-12-07
**Overall Status:** **PASS**

The mandatory 600-ticket LLM baseline was completed successfully on the frozen held-out test set (`data/ml/test.csv`, `n = 600`). All 600 held-out examples were evaluated using a zero-shot `Qwen/Qwen2.5-0.5B-Instruct` local baseline (`D:\qwen2.5-0.5b-instruct-local`), and zero inference, runtime, JSON, or label failures occurred (`600/600` valid predictions).

---

## 1. Reproducibility & Evaluation Protocol

### Environment & Model Identity
- **Model Identity:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Local Model Path:** `D:\qwen2.5-0.5b-instruct-local`
- **Weight File Size:** `988,097,824` bytes (`model.safetensors`)
- **Weight File SHA-256:** `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`
- **Python Version:** `3.13.5` (`.venv`)
- **`transformers` Version:** `5.26.0`
- **`torch` Version:** `2.15.0+cpu`
- **Hardware:** CPU-only (`20` logical CPUs, `CUDA=False`)
- **Inference Configuration:** `dtype=torch.float32`, `do_sample=False`, `temperature=0.0`, `max_new_tokens=32`, `local_files_only=True`
- **Frozen Test Set:** `data/ml/test.csv` (`n = 600`, SHA-256: `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`)
- **Exact Evaluator Command:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_llm_baseline.py --model-id "D:\qwen2.5-0.5b-instruct-local" --local-files-only
  ```

### Evaluation Protocol
- Exactly `600/600` held-out examples from the frozen `data/ml/test.csv` split were evaluated without manual removal or correction.
- Only `Ticket Subject` and `Ticket Description` were supplied to the LLM; no ground-truth labels, priority, routing, Decision Engine, or RAG context were exposed.
- **Intent** was evaluated across `Billing`, `Technical`, `Account`, `Service`, `General`; **Sentiment** was evaluated across `Positive`, `Neutral`, `Negative`. Priority remains supporting-only and was intentionally excluded from the primary LLM baseline.
- Strict JSON output (`{"intent": "<label>", "sentiment": "<label>"}`) was required; invalid JSON, missing fields, invalid labels, timeouts, and runtime errors are counted as incorrect in the `600`-row denominator.
- Per-example inference latency includes JSON parsing and excludes model load time.

### Exact Prompt Template (`scripts/evaluate_llm_baseline.py`)

```text
You are a customer-support ticket classifier.

Classify the following ticket.

Intent must be exactly one of:
Billing, Technical, Account, Service, General

Sentiment must be exactly one of:
Positive, Neutral, Negative

Return ONLY valid JSON in this exact format:

{{
  "intent": "<label>",
  "sentiment": "<label>"
}}

Ticket Subject:
{subject}

Ticket Description:
{description}
```

The prompt contains only `{subject}` and `{description}` and does not expose ground-truth labels.

---

## 2. Held-Out LLM Results (`n = 600`)

Source artifact: `reports/llm/task_4_5b_llm_metrics.json`

### Validity & Latency
- **Valid Predictions:** `600/600` (`raw_success_rate = 1.0`)
- **Failures:** `0` (`failure_rate = 0.0`; `invalid_json = 0`, `missing_field = 0`, `invalid_label = 0`, `timeout = 0`, `runtime_error = 0`)
- **Per-Example Inference Latency (includes JSON parsing, excludes model load):**
  - Mean: `3177.634 ms`
  - Median: `3234.025 ms`
  - P95: `3514.851 ms`
- **Total Evaluation Time:** `1906.8459 seconds`

### Intent (`Qwen2.5-0.5B-Instruct`)
- **Overall:** Accuracy = `0.4017`, Macro Precision = `0.1598`, Macro Recall = `0.2585`, Macro F1 = `0.1581`

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Billing` | `0.0000` | `0.0000` | `0.0000` | 74 |
| `Technical` | `0.7185` | `0.5865` | `0.6458` | 370 |
| `Account` | `0.0000` | `0.0000` | `0.0000` | 55 |
| `Service` | `0.0000` | `0.0000` | `0.0000` | 67 |
| `General` | `0.0805` | `0.7059` | `0.1446` | 34 |

**Intent Confusion Matrix** (class order: `Billing`, `Technical`, `Account`, `Service`, `General`):

```text
[[0,34,0,0,40],
 [0,217,0,0,153],
 [0,20,0,0,35],
 [0,21,0,0,46],
 [0,10,0,0,24]]
```

### Sentiment (`Qwen2.5-0.5B-Instruct`)
- **Overall:** Accuracy = `0.5700`, Macro Precision = `0.2577`, Macro Recall = `0.3308`, Macro F1 = `0.2445`

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Positive` | `0.0000` | `0.0000` | `0.0000` | 13 |
| `Neutral` | `0.5731` | `0.9884` | `0.7255` | 345 |
| `Negative` | `0.2000` | `0.0041` | `0.0081` | 242 |

**Sentiment Confusion Matrix** (class order: `Positive`, `Neutral`, `Negative`):

```text
[[0,13,0],
 [0,341,4],
 [0,241,1]]
```

---

## 3. Zero-Shot Qwen2.5-0.5B-Instruct Baseline vs. Task-Specific Supervised Classifiers

| Metric | Supervised ML | Qwen2.5-0.5B-Instruct |
|---|---:|---:|
| Intent Macro F1 | `0.9955` | `0.1581` |
| Sentiment Macro F1 | `0.8097` | `0.2445` |
| LLM valid prediction rate | `N/A` | `100%` |
| LLM failure rate | `N/A` | `0%` |
| Mean inference latency | `0.1884 ms` for official Intent classifier | `3177.634 ms` |

*Note: Latency measurements come from the respective evaluation pipelines (`Intent LogisticRegression` metadata vs. `evaluate_llm_baseline.py` CPU loop including JSON parsing) and should not be interpreted as perfectly identical end-to-end benchmarks.*

Frozen supervised ML test metrics remain unchanged (`Intent Accuracy = 0.9967`, `Sentiment Accuracy = 0.9717`, `Positive Recall = 0.3077`).

---

## 4. Engineering Interpretation

While `Qwen2.5-0.5B-Instruct` followed the JSON schema reliably (`600/600` valid outputs, `0%` failure rate), its zero-shot predictions collapsed toward a narrow subset of labels:
- **Intent:** Predictions split entirely between `Technical` (`302/600`) and `General` (`298/600`), leaving `Billing`, `Account`, and `Service` with `0.0000` recall.
- **Sentiment:** Predictions exhibited a strong `Neutral` bias (`595/600`), yielding `0.0000` recall on `Positive` (`0/13`) and near-zero recall on `Negative` (`0.0041`, `1/242`).

Class imbalance likely contributes to minority-class recall problems, but it is not the sole explanation. Separately in this project (`reports/final/class_imbalance_investigation.md`), class-imbalance experiments showed that Intent balancing did not improve the official supervised model (`class_weight=None` retained), whereas Sentiment balancing materially improved `Positive` recall (`0.1538 -> 0.3077`, `class_weight="balanced"` retained). The frozen `data/ml/test.csv` split was not rebalanced.

The observed LLM weakness should primarily be interpreted as a limitation of this small zero-shot general-purpose model on a domain-specific support taxonomy, with class imbalance contributing to minority-class behavior. It should not be generalized to larger, prompted, fine-tuned, or domain-adapted LLMs.

---

## 5. Limitations

- Only one small `0.5B` zero-shot LLM baseline was evaluated.
- No few-shot prompting, fine-tuning, or larger LLM comparison was performed.
- Priority was not included in the primary LLM baseline (`supporting_only=True`).
- Execution was CPU-only (`dtype=torch.float32`); measured latency is not a general statement about GPU LLM performance.
- This result is a zero-shot baseline comparison, not a universal LLM-vs-ML conclusion.

---

## 6. Assessment Compliance

**Overall Status: PASS** — The mandatory 600-ticket held-out LLM baseline comparison is complete with full metric, confusion-matrix, failure, latency, and reproducibility accounting.
