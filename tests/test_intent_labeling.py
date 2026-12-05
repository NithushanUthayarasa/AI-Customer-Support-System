"""Automated tests for Task 2.1: Intent Label Engineering."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    INTENT_MANUAL_REVIEW_DATASET,
    INTENT_OUTPUT_DATASET,
    INTENT_REPORT_PATH,
    SAMPLE_SIZE,
    VALID_INTENTS,
)
from src.labeling.intent_labeler import assign_intent_label


def test_billing_example() -> None:
    """Test 1: Billing example."""
    res = assign_intent_label("Billing", "I was charged twice for my subscription.")
    assert res["final_category"] == "Billing"


def test_technical_example() -> None:
    """Test 2: Technical example."""
    res = assign_intent_label(
        "System issue",
        "Our POS system stopped working. We cannot process any customer payments.",
    )
    assert res["final_category"] == "Technical"


def test_account_example() -> None:
    """Test 3: Account example."""
    res = assign_intent_label(
        "Login help",
        "I forgot my password and cannot log into my account.",
    )
    assert res["final_category"] == "Account"


def test_service_example() -> None:
    """Test 4: Service example."""
    res = assign_intent_label("Service request", "I want to cancel my service.")
    assert res["final_category"] == "Service"


def test_general_example() -> None:
    """Test 5: General example."""
    res = assign_intent_label("Question", "What features does this product include?")
    assert res["final_category"] == "General"


def test_technical_vs_billing_conflict() -> None:
    """Test 6: Technical vs Billing conflict resolves to Technical."""
    res = assign_intent_label(
        "Payment terminal",
        "The POS terminal is broken and customers cannot make payments.",
    )
    assert res["final_category"] == "Technical"


def test_duplicate_charge_example() -> None:
    """Test 7: Duplicate charge resolves to Billing."""
    res = assign_intent_label(
        "Subscription",
        "I was charged twice for the same subscription.",
    )
    assert res["final_category"] == "Billing"


def test_processed_dataset_schema_validation() -> None:
    """Test 8: Schema validation on processed dataset."""
    assert INTENT_OUTPUT_DATASET.exists()
    assert INTENT_MANUAL_REVIEW_DATASET.exists()
    assert INTENT_REPORT_PATH.exists()

    df = pd.read_csv(INTENT_OUTPUT_DATASET)
    assert len(df) == SAMPLE_SIZE
    for col in [
        "Ticket_Category",
        "intent_label_confidence",
        "intent_label_source",
        "intent_review_required",
    ]:
        assert col in df.columns


def test_final_label_validation() -> None:
    """Test 9: Final labels belong strictly to the 5 valid intent classes."""
    df = pd.read_csv(INTENT_OUTPUT_DATASET)
    assert df["Ticket_Category"].isna().sum() == 0
    assert set(df["Ticket_Category"].unique()).issubset(set(VALID_INTENTS))
