"""Reproducible held-out LLM baseline evaluation script (Task 4.5B).

Evaluates a local instruction-tuned LLM (Transformers or local Ollama) on the
frozen held-out test split (data/ml/test.csv, n=600) using ONLY Ticket Subject
and Ticket Description, and compares against frozen ML baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_CSV = PROJECT_ROOT / "data" / "ml" / "test.csv"
EXPECTED_TEST_SHA256 = "cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba"

ALLOWED_INTENTS: tuple[str, ...] = ("Billing", "Technical", "Account", "Service", "General")
ALLOWED_SENTIMENTS: tuple[str, ...] = ("Positive", "Neutral", "Negative")

PROMPT_TEMPLATE = """You are a customer-support ticket classifier.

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
{description}"""


def build_classification_prompt(subject: str, description: str) -> str:
    """Build deterministic zero-leakage classification prompt from subject and description only."""
    return PROMPT_TEMPLATE.format(
        subject=str(subject or "").strip(),
        description=str(description or "").strip(),
    )


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0).strip()
    return text


def parse_llm_classification_output(raw_text: str) -> dict[str, Any]:
    """Parse and strictly validate LLM JSON output without repairing labels from ground truth."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {"ok": False, "error_type": "invalid_json", "intent": None, "sentiment": None}

    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except Exception:
        return {"ok": False, "error_type": "invalid_json", "intent": None, "sentiment": None}

    if not isinstance(parsed, dict):
        return {"ok": False, "error_type": "invalid_json", "intent": None, "sentiment": None}

    if "intent" not in parsed or "sentiment" not in parsed:
        return {"ok": False, "error_type": "missing_field", "intent": None, "sentiment": None}

    intent_raw = str(parsed["intent"]).strip()
    sentiment_raw = str(parsed["sentiment"]).strip()

    intent_map = {lbl.lower(): lbl for lbl in ALLOWED_INTENTS}
    sentiment_map = {lbl.lower(): lbl for lbl in ALLOWED_SENTIMENTS}

    intent_norm = intent_map.get(intent_raw.lower())
    sentiment_norm = sentiment_map.get(sentiment_raw.lower())

    if intent_norm is None or sentiment_norm is None:
        return {"ok": False, "error_type": "invalid_label", "intent": None, "sentiment": None}

    return {
        "ok": True,
        "error_type": "valid_prediction",
        "intent": intent_norm,
        "sentiment": sentiment_norm,
    }


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str | None],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    """Compute overall, per-class, and confusion matrix metrics treating failures as incorrect."""
    invalid_sentinel = "__INVALID__"
    safe_preds = [p if p in labels else invalid_sentinel for p in y_pred]

    acc = float(accuracy_score(y_true, safe_preds))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, safe_preds, labels=list(labels), zero_division=0
    )
    cm = confusion_matrix(y_true, safe_preds, labels=list(labels)).tolist()

    per_class: dict[str, dict[str, Any]] = {}
    for idx, lbl in enumerate(labels):
        per_class[lbl] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(np.mean(prec)), 4),
        "macro_recall": round(float(np.mean(rec)), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_class": per_class,
        "labels": list(labels),
        "confusion_matrix": cm,
    }


def evaluate_predictions(
    df: pd.DataFrame,
    infer_fn: Callable[[str], str],
    model_name: str,
    runtime_name: str,
    test_sha256: str = EXPECTED_TEST_SHA256,
) -> dict[str, Any]:
    """Run deterministic LLM evaluation over df and return machine-readable metrics."""
    y_intent_true = [str(v) for v in df["Intent"].tolist()]
    y_sent_true = [str(v) for v in df["Sentiment"].tolist()]
    y_intent_pred: list[str | None] = []
    y_sent_pred: list[str | None] = []

    latencies_ms: list[float] = []
    failure_counts: dict[str, int] = {
        "valid_prediction": 0,
        "invalid_json": 0,
        "missing_field": 0,
        "invalid_label": 0,
        "timeout": 0,
        "runtime_error": 0,
    }

    t_eval_start = time.perf_counter()
    for _, row in df.iterrows():
        prompt = build_classification_prompt(row["Ticket Subject"], row["Ticket Description"])
        t0 = time.perf_counter()
        try:
            raw_out = infer_fn(prompt)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            parsed = parse_llm_classification_output(raw_out)
        except TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            parsed = {"ok": False, "error_type": "timeout", "intent": None, "sentiment": None}
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            parsed = {"ok": False, "error_type": "runtime_error", "intent": None, "sentiment": None}

        err_type = parsed["error_type"]
        failure_counts[err_type] = failure_counts.get(err_type, 0) + 1
        y_intent_pred.append(parsed["intent"])
        y_sent_pred.append(parsed["sentiment"])

    total_eval_s = round(time.perf_counter() - t_eval_start, 4)
    total_n = len(df)
    success_n = failure_counts["valid_prediction"]
    failed_n = total_n - success_n
    failure_rate = round(failed_n / total_n, 4) if total_n > 0 else 0.0

    lat_arr = np.array(latencies_ms, dtype=float) if latencies_ms else np.array([0.0])

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "runtime": runtime_name,
        "model_name": model_name,
        "temperature": 0.0,
        "dataset": {
            "path": "data/ml/test.csv",
            "sha256": test_sha256,
            "sample_count": total_n,
        },
        "failures": {
            "total_examples": total_n,
            "successful_predictions": success_n,
            "failed_predictions": failed_n,
            "failure_rate": failure_rate,
            "raw_success_rate": round(success_n / total_n, 4) if total_n > 0 else 0.0,
            "breakdown": failure_counts,
        },
        "latency_ms": {
            "includes_json_parsing": True,
            "mean_ms": round(float(np.mean(lat_arr)), 3),
            "median_ms": round(float(np.median(lat_arr)), 3),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
            "total_eval_seconds": total_eval_s,
        },
        "intent_metrics": compute_classification_metrics(y_intent_true, y_intent_pred, ALLOWED_INTENTS),
        "sentiment_metrics": compute_classification_metrics(y_sent_true, y_sent_pred, ALLOWED_SENTIMENTS),
    }


def verify_frozen_test_csv(path: Path = DEFAULT_TEST_CSV) -> tuple[pd.DataFrame, str]:
    """Verify frozen data/ml/test.csv integrity before evaluation."""
    if not path.exists():
        raise FileNotFoundError(f"Frozen test split not found: {path}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != EXPECTED_TEST_SHA256:
        raise ValueError(f"Test split SHA-256 mismatch: expected {EXPECTED_TEST_SHA256}, got {sha}")
    df = pd.read_csv(path)
    return df, sha


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local LLM baseline on frozen data/ml/test.csv")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct", help="Local HF model id")
    parser.add_argument("--local-files-only", action="store_true", help="Require pre-cached local HF weights")
    parser.add_argument(
        "--output-json",
        default=str(PROJECT_ROOT / "reports" / "llm" / "task_4_5b_llm_metrics.json"),
    )
    args = parser.parse_args()

    df, sha = verify_frozen_test_csv(DEFAULT_TEST_CSV)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.float32, local_files_only=args.local_files_only
    )

    def _infer(prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(txt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    results = evaluate_predictions(
        df=df,
        infer_fn=_infer,
        model_name=args.model_id,
        runtime_name="transformers-cpu",
        test_sha256=sha,
    )
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved LLM baseline results to {out_path}")


if __name__ == "__main__":
    main()
