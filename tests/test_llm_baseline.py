"""Unit tests for Task 4.5B LLM baseline evaluation harness (mocked LLM, no downloads)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_llm_baseline import (
    ALLOWED_INTENTS,
    ALLOWED_SENTIMENTS,
    build_classification_prompt,
    compute_classification_metrics,
    evaluate_predictions,
    parse_llm_classification_output,
    verify_frozen_test_csv,
)


def test_01_prompt_excludes_ground_truth_and_routing() -> None:
    """Prompt includes only Ticket Subject and Description and lists allowed labels."""
    prompt = build_classification_prompt("Double charge", "Charged twice on my card.")
    assert "Double charge" in prompt
    assert "Charged twice on my card." in prompt
    for lbl in ALLOWED_INTENTS + ALLOWED_SENTIMENTS:
        assert lbl in prompt
    assert "Finance" not in prompt
    assert "Customer Support" not in prompt


def test_02_parse_llm_output_valid_fenced_and_invalid_cases() -> None:
    """Strict JSON parsing accepts valid labels and rejects malformed/missing/invalid outputs."""
    valid = parse_llm_classification_output('{"intent": "Billing", "sentiment": "Negative"}')
    assert valid == {"ok": True, "error_type": "valid_prediction", "intent": "Billing", "sentiment": "Negative"}

    fenced = parse_llm_classification_output('```json\n{"intent": "account", "sentiment": "NEUTRAL"}\n```')
    assert fenced == {"ok": True, "error_type": "valid_prediction", "intent": "Account", "sentiment": "Neutral"}

    malformed = parse_llm_classification_output("Billing / Negative")
    assert malformed["ok"] is False and malformed["error_type"] == "invalid_json"

    missing = parse_llm_classification_output('{"intent": "Billing"}')
    assert missing["ok"] is False and missing["error_type"] == "missing_field"

    bad_label = parse_llm_classification_output('{"intent": "Refunds", "sentiment": "Negative"}')
    assert bad_label["ok"] is False and bad_label["error_type"] == "invalid_label"


def test_03_evaluate_predictions_failure_accounting_and_metrics() -> None:
    """Failure accounting counts all errors in denominator and computes deterministic metrics."""
    df = pd.DataFrame(
        [
            {"Ticket Subject": "S1", "Ticket Description": "D1", "Intent": "Billing", "Sentiment": "Negative"},
            {"Ticket Subject": "S2", "Ticket Description": "D2", "Intent": "Technical", "Sentiment": "Neutral"},
            {"Ticket Subject": "S3", "Ticket Description": "D3", "Intent": "Account", "Sentiment": "Positive"},
            {"Ticket Subject": "S4", "Ticket Description": "D4", "Intent": "Service", "Sentiment": "Neutral"},
        ]
    )

    responses = iter(
        [
            '{"intent": "Billing", "sentiment": "Negative"}',  # correct
            "not json at all",                                 # invalid_json
            '{"intent": "Unknown", "sentiment": "Positive"}',  # invalid_label
        ]
    )

    def _mock_infer(_prompt: str) -> str:
        try:
            return next(responses)
        except StopIteration:
            raise TimeoutError("simulated timeout")

    res = evaluate_predictions(df, _mock_infer, model_name="mock-llm", runtime_name="mock")
    assert res["failures"]["total_examples"] == 4
    assert res["failures"]["successful_predictions"] == 1
    assert res["failures"]["failed_predictions"] == 3
    assert res["failures"]["failure_rate"] == 0.75
    assert res["failures"]["breakdown"]["valid_prediction"] == 1
    assert res["failures"]["breakdown"]["invalid_json"] == 1
    assert res["failures"]["breakdown"]["invalid_label"] == 1
    assert res["failures"]["breakdown"]["timeout"] == 1
    assert res["intent_metrics"]["accuracy"] == 0.25
    assert res["sentiment_metrics"]["accuracy"] == 0.25
    # Deterministic JSON serializable schema
    dumped = json.dumps(res)
    assert '"intent_metrics"' in dumped and '"sentiment_metrics"' in dumped


def test_04_verify_frozen_test_csv_integrity() -> None:
    """Frozen data/ml/test.csv exists, has 600 rows, and matches its SHA-256."""
    df, sha = verify_frozen_test_csv()
    assert len(df) == 600
    assert sha.startswith("cf88f8e25d55d15f")
