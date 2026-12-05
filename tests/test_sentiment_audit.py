"""Automated tests for Task 2.2.1: Sentiment Label Audit & Correction."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    SAMPLE_SIZE,
    SENTIMENT_AUDIT_INPUT_DATASET,
    SENTIMENT_AUDIT_OUTPUT_DATASET,
    SENTIMENT_AUDIT_REPORT_PATH,
    SENTIMENT_AUDIT_REVIEW_DATASET,
    VALID_SENTIMENTS,
)
from src.data.load_data import compute_file_sha256
from src.labeling.sentiment_audit import (
    analyze_duplicate_template_consistency,
    run_corrected_sentiment_labeling,
)
from src.labeling.sentiment_labeler import assign_sentiment_label

EXPECTED_SENTIMENT_V1_SHA256 = "9132e0039a866fbfdc8956d43d16b4d6a0d3d9f3c16046cb117a2810d156f66f"


def test_v1_remains_unchanged() -> None:
    """V1 sentiment dataset must remain completely untouched."""
    assert compute_file_sha256(SENTIMENT_AUDIT_INPUT_DATASET) == EXPECTED_SENTIMENT_V1_SHA256


def test_v2_has_4000_records_and_valid_labels() -> None:
    """V2 dataset has 4,000 rows, unique Ticket IDs, and only Positive/Neutral/Negative."""
    df_v2 = pd.read_csv(SENTIMENT_AUDIT_OUTPUT_DATASET)
    assert len(df_v2) == SAMPLE_SIZE
    assert df_v2["Ticket ID"].nunique() == SAMPLE_SIZE
    assert df_v2["sentiment_label_v2"].isna().sum() == 0
    assert set(df_v2["sentiment_label_v2"].unique()).issubset(set(VALID_SENTIMENTS))


def test_deterministic_v2_output() -> None:
    """Re-running V2 labeling produces identical output."""
    df_v1 = pd.read_csv(SENTIMENT_AUDIT_INPUT_DATASET)
    r1 = run_corrected_sentiment_labeling(df_v1)
    r2 = run_corrected_sentiment_labeling(df_v1)
    assert r1.equals(r2)


def test_courtesy_thank_you_does_not_force_positive() -> None:
    """Courtesy 'thank you' in a generic support request must not produce Positive."""
    res = assign_sentiment_label(
        "Installation support",
        "I'm having an issue with the product. Please assist. Thank you.",
    )
    assert res["sentiment_label"] == "Neutral"


def test_generic_support_words_do_not_force_negative() -> None:
    """Generic words (issue, problem, help, assistance, request, inquiry) alone stay Neutral."""
    res = assign_sentiment_label(
        "Product inquiry",
        "I have an issue and a problem with my request. Please help and provide assistance.",
    )
    assert res["sentiment_label"] == "Neutral"


def test_unresolved_failure_dominates_courtesy() -> None:
    """Unresolved failure with courtesy ('Thank you, but...') resolves to Negative."""
    res = assign_sentiment_label(
        "Software bug",
        "Thank you, but the issue is still not fixed and the app stopped working.",
    )
    assert res["sentiment_label"] == "Negative"


def test_neutral_informational_request_remains_neutral() -> None:
    """Informational questions remain Neutral."""
    res = assign_sentiment_label(
        "Product recommendation",
        "What features does this product have? Can you explain the subscription options?",
    )
    assert res["sentiment_label"] == "Neutral"


def test_strong_positive_resolution_remains_positive() -> None:
    """Genuine satisfaction + resolution remains Positive."""
    res = assign_sentiment_label(
        "Support feedback",
        "Thank you for resolving this. Everything is working perfectly now!",
    )
    assert res["sentiment_label"] == "Positive"


def test_negation_behavior() -> None:
    """Negations behave consistently without false Negative on 'no problem'."""
    assert assign_sentiment_label("Feedback", "I am not happy.")["sentiment_label"] == "Negative"
    assert assign_sentiment_label("Info", "No problem, just asking.")["sentiment_label"] != "Negative"


def test_pii_exclusion_from_audit_review_csv() -> None:
    """Customer Name and Customer Email must be excluded from audit review CSV."""
    review_df = pd.read_csv(SENTIMENT_AUDIT_REVIEW_DATASET)
    assert "Customer Name" not in review_df.columns
    assert "Customer Email" not in review_df.columns
    assert review_df["Ticket ID"].nunique() == len(review_df)


def test_csat_not_used_as_direct_label() -> None:
    """V2 sentiment labels depend strictly on text, not CSAT."""
    df_v2 = pd.read_csv(SENTIMENT_AUDIT_OUTPUT_DATASET)
    assert (df_v2["sentiment_label_v2"] != df_v2["csat_validation_proxy"]).any()
    assert SENTIMENT_AUDIT_REPORT_PATH.exists()
    report_txt = SENTIMENT_AUDIT_REPORT_PATH.read_text(encoding="utf-8")
    assert "CSAT was used as an external post-outcome consistency diagnostic and was not treated as ground truth." in report_txt


def test_duplicate_text_consistency() -> None:
    """Identical Subject + Description pairs have 100% consistent sentiment labels."""
    df_v2 = pd.read_csv(SENTIMENT_AUDIT_OUTPUT_DATASET)
    dup_stats = analyze_duplicate_template_consistency(df_v2)
    assert dup_stats["inconsistent_groups"] == 0


def test_low_confidence_not_automatically_review_required_and_human_fields_blank() -> None:
    """Low confidence on templated Neutral tickets does not force review_required=True."""
    df_v2 = pd.read_csv(SENTIMENT_AUDIT_OUTPUT_DATASET)
    assert (df_v2["sentiment_label_v2"] == "Positive").sum() == 79
    assert (df_v2["sentiment_label_v2"] == "Neutral").sum() == 2303
    assert (df_v2["sentiment_label_v2"] == "Negative").sum() == 1618

    low_neutral = df_v2[
        (df_v2["sentiment_label_v2"] == "Neutral")
        & (df_v2["sentiment_confidence"] == "Low")
        & (df_v2["sentiment_audit_reason"] == "no_strong_polarity")
    ]
    assert len(low_neutral) > 0
    assert (low_neutral["sentiment_review_required"] == False).all()  # noqa: E712

    review_df = pd.read_csv(SENTIMENT_AUDIT_REVIEW_DATASET)
    assert review_df["human_verified_sentiment"].isna().all()
    assert review_df["human_review_notes"].isna().all()
