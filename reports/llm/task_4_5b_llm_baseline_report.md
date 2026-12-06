# Task 4.5B — Held-Out LLM Baseline Evaluation & Comparison Report

**Project:** Neirah AI Customer Support System  
**Date:** 2026-12-06  
**Overall Status:** **BLOCKED**

---

## 1. Environment & Runtime Inspection

- **Python:** `3.13.5` (`.venv`)
- **Installed ML/DL Packages:** `torch 2.15.0+cpu`, `transformers 5.26.0` (no dependency changes made to `.venv`)
- **Hardware:** CPU-only (`CUDA_AVAILABLE=False`, `20` logical CPUs), `196.6 GB` free on `D:`
- **Pre-installed Local LLM Runtimes:** `ollama` (not installed), `llama-cli` / `llama-server` (not installed), `vllm` / `llama_cpp` (not installed)
- **Local Cache (`D:\huggingface_cache`):** Contains `sentence-transformers/all-MiniLM-L6-v2` only (embedding model, not a generative LLM).
- **Download Attempt & Blocker:** Attempted downloading `Qwen/Qwen2.5-0.5B-Instruct` (~988 MB `model.safetensors`) via `transformers` into `D:\huggingface_cache`; unauthenticated HF Hub download progressed to only `16.06 MB` over `5+` minutes (~53 KB/s, >5 hours projected for weights alone, plus CPU inference across `600` tickets), so the download was cancelled cleanly without altering `.venv` or repository artifacts.
- **External Hosted APIs:** Not called, per Task 4.5B safety rules.

---

## 2. Reproducible Evaluation Harness Implemented

Even though live LLM weights could not be downloaded in this environment, the reproducible zero-leakage evaluation harness and mocked unit test suite were implemented:
- **Evaluator Script:** `scripts/evaluate_llm_baseline.py`
  - Verifies frozen `data/ml/test.csv` (`n=600`, SHA-256 `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`).
  - Uses a fixed zero-leakage prompt (`Ticket Subject` + `Ticket Description` only; `do_sample=False` / `temperature=0.0`).
  - Enforces strict JSON + label validation (`Billing`, `Technical`, `Account`, `Service`, `General`; `Positive`, `Neutral`, `Negative`) with explicit failure accounting (`valid_prediction`, `invalid_json`, `missing_field`, `invalid_label`, `timeout`, `runtime_error`).
  - Computes overall, per-class, confusion-matrix, failure-rate, and per-example inference latency metrics (excluding model-load time).
- **Unit Tests:** `tests/test_llm_baseline.py` (4 mocked unit tests, zero model downloads).

---

## 3. ML vs. LLM Comparison Table (Held-Out `data/ml/test.csv`, `n = 600`)

| Task | ML Model | ML Macro F1 | LLM Model | LLM Macro F1 | Failure Rate | Mean Latency |
|---|---|---:|---|---:|---:|---:|
| Intent | `LogisticRegression` | `0.9955` | `Qwen/Qwen2.5-0.5B-Instruct` (not downloaded) | `N/A (BLOCKED)` | `N/A` | `N/A` |
| Sentiment | `LinearSVC` | `0.8097` | `Qwen/Qwen2.5-0.5B-Instruct` (not downloaded) | `N/A (BLOCKED)` | `N/A` | `N/A` |

Frozen ML test metrics remain unchanged (`Intent Accuracy=0.9967`, `Sentiment Accuracy=0.9717`, `Positive Recall=0.3077`).

---

## 4. How to Complete Once Weights Are Cached

```powershell
$env:HF_HOME="D:\huggingface_cache"
.\.venv\Scripts\python.exe scripts/evaluate_llm_baseline.py --model-id Qwen/Qwen2.5-0.5B-Instruct --local-files-only
```

---

## 5. Assessment Compliance

**Status: BLOCKED** — Mandatory LLM baseline evaluation cannot be completed reproducibly in the current environment until local generative LLM weights or a local Ollama runtime are available.
