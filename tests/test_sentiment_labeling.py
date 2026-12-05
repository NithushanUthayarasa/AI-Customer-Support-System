"""Automated tests for Task 2.2: Sentiment Annotation & Label Engineering."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    SAMPLE_SIZE,
    SENTIMENT_INPUT_DATASET,
    SENTIMENT_MANUAL_REVIEW_DATASET,
    SENTIMENT_OUTPUT_DATASET,
    SENTIMENT_REPORT_PATH,
    VALID_SENTIMENTS,
)
from src.data.load_data import compute_file_sha256
from src.labeling.sentiment_labeler import assign_sentiment_label, label_sentiment_dataset

EXPECTED_V2_SHA256 = "6c63d29bd9595582a5f1de1d9a82f27705ff35553a26aaff55cf42f9ddf53ef6"


def test_label_vocabulary() -> None:
    """All assigned sentiment labels belong strictly to Positive, Neutral, Negative."""
    df = pd.read_csv(SENTIMENT_OUTPUT_DATASET)
    assert df["sentiment_label"].isna().sum() == 0
    assert set(df["sentiment_label"].unique()).issubset(set(VALID_SENTIMENTS))


def test_deterministic_output() -> None:
    """Running sentiment labeling twice produces identical DataFrames."""
    df_in = pd.read_csv(SENTIMENT_INPUT_DATASET)
    run1 = label_sentiment_dataset(df_in)
    run2 = label_sentiment_dataset(df_in)
    assert run1.equals(run2)


def test_negation_handling() -> None:
    """Negations like 'not happy' -> Negative, while 'no problem' / 'not disappointed' are not Negative."""
    assert assign_sentiment_label("Feedback", "I am not happy with this.")["sentiment_label"] == "Negative"
    assert assign_sentiment_label("Status", "The device is not working.")["sentiment_label"] == "Negative"
    assert assign_sentiment_label("Question", "No problem, just checking business hours.")["sentiment_label"] != "Negative"
    assert assign_sentiment_label("Feedback", "I am not disappointed with the info.")["sentiment_label"] != "Negative"


def test_generic_issue_problem_help_not_automatically_negative() -> None:
    """Generic support words like issue/problem/help do not automatically force Negative."""
    res = assign_sentiment_label(
        "Product inquiry",
        "I have a quick question and need help and assistance with a general request.",
    )
    assert res["sentiment_label"] == "Neutral"


def test_strong_negative_phrases() -> None:
    """Strong negative expressions yield High-confidence Negative."""
    res = assign_sentiment_label(
        "Billing",
        "I am extremely frustrated! I was charged twice and this is completely broken.",
    )
    assert res["sentiment_label"] == "Negative"
    assert res["sentiment_confidence"] == "High"


def test_strong_positive_phrases() -> None:
    """Strong positive expressions yield Positive."""
    res = assign_sentiment_label(
        "Feedback",
        "Thank you so much! The issue is resolved and working now. Great experience!",
    )
    assert res["sentiment_label"] == "Positive"
    assert res["sentiment_confidence"] == "High"


def test_neutral_informational_text() -> None:
    """Informational questions without emotional polarity remain Neutral."""
    res = assign_sentiment_label(
        "Product recommendation",
        "What features does this product have and what are your business hours?",
    )
    assert res["sentiment_label"] == "Neutral"


def test_mixed_sentiment_handling() -> None:
    """Mixed sentiment with unresolved complaint resolves to Negative (mixed_negative_dominant)."""
    res = assign_sentiment_label(
        "Support follow-up",
        "Thank you, but the issue is still not fixed.",
    )
    assert res["sentiment_label"] == "Negative"
    assert res["sentiment_reason"] == "mixed_negative_dominant"


def test_missing_text_handling() -> None:
    """Missing/null Subject and Description safely return Neutral with Low confidence."""
    res = assign_sentiment_label(None, None)
    assert res["sentiment_label"] == "Neutral"
    assert res["sentiment_confidence"] == "Low"
    assert res["sentiment_reason"] == "insufficient_evidence"


def test_pii_exclusion_from_manual_review_sample() -> None:
    """Customer Name and Customer Email must not appear in manual review CSV."""
    review_df = pd.read_csv(SENTIMENT_MANUAL_REVIEW_DATASET)
    assert "Customer Name" not in review_df.columns
    assert "Customer Email" not in review_df.columns
    assert 100 <= len(review_df) <= 150


def test_csat_not_used_as_sentiment_decision_feature() -> None:
    """Sentiment label depends strictly on Subject and Description, regardless of CSAT."""
    r1 = assign_sentiment_label("Software bug", "The app crashed and caused data loss.")
    # Identical text must yield identical sentiment regardless of external CSAT
    df = pd.read_csv(SENTIMENT_OUTPUT_DATASET)
    # Verify there are rows where CSAT=5.0 but intake text sentiment is Negative
    conflicts = df[(df["Customer Satisfaction Rating"] == 5.0) & (df["sentiment_label"] == "Negative")]
    assert len(conflicts) > 0
    assert r1["sentiment_label"] == "Negative"


def test_4000_record_dataset_integrity_and_outputs() -> None:
    """Verify 4,000 rows, unique Ticket IDs, v2 input unchanged, and report exists."""
    assert compute_file_sha256(SENTIMENT_INPUT_DATASET) == EXPECTED_V2_SHA256
    assert SENTIMENT_OUTPUT_DATASET.exists()
    assert SENTIMENT_REPORT_PATH.exists()

    df = pd.read_csv(SENTIMENT_OUTPUT_DATASET)
    assert len(df) == SAMPLE_SIZE
    assert df["Ticket ID"].nunique() == SAMPLE_SIZE
    report_text = SENTIMENT_REPORT_PATH.read_text(encoding="utf-8")
    assert "CSAT was treated as a post-outcome validation signal" in report_text
