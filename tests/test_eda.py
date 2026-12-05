"""Automated tests for Task 1.2: EDA & ML Problem Definition."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import EDA_REPORT_PATH, EXPECTED_SEMANTIC_TYPES, SAMPLE_SIZE
from src.data.eda import (
    analyze_missing_values,
    analyze_near_duplicates,
    analyze_target_candidates,
    analyze_text_features,
    load_dataset,
)
from src.data.ml_problem_definition import analyze_leakage


def test_sampled_dataset_loads_with_4000_rows() -> None:
    """Verify the 4,000-ticket sampled dataset loads with exact row count."""
    df, metadata = load_dataset()
    assert len(df) == SAMPLE_SIZE
    assert metadata["row_count"] == SAMPLE_SIZE


def test_required_columns_exist() -> None:
    """Verify all expected columns exist in the 4,000-row dataset."""
    df, _ = load_dataset()
    for col in EXPECTED_SEMANTIC_TYPES:
        assert col in df.columns


def test_missing_value_analysis() -> None:
    """Verify missing-value analysis detects the 4 columns with missing data."""
    df, _ = load_dataset()
    missing = analyze_missing_values(df)
    assert missing["total_rows"] == SAMPLE_SIZE
    assert missing["columns_with_missing"] == 4


def test_text_analysis_and_near_duplicates() -> None:
    """Verify text analysis and TF-IDF near-duplicate analysis return valid stats."""
    df, _ = load_dataset()
    text = analyze_text_features(df)
    assert "Ticket Subject" in text["field_stats"]
    assert "Ticket Description" in text["field_stats"]
    assert "Ticket Subject + Ticket Description (in-memory)" in text["field_stats"]
    assert text["field_stats"]["Ticket Description"]["missing_count"] == 0

    near_dups = analyze_near_duplicates(df)
    assert near_dups["near_duplicate_groups"] > 0
    assert near_dups["affected_records"] > 0


def test_target_candidate_analysis() -> None:
    """Verify Intent, Sentiment, and Priority target candidate summaries."""
    df, _ = load_dataset()
    targets = analyze_target_candidates(df)
    assert targets["intent_candidate"]["total_rows"] == SAMPLE_SIZE
    assert targets["sentiment_candidate"]["rated_rows"] > 0
    assert targets["priority_candidate"]["total_rows"] == SAMPLE_SIZE


def test_leakage_classification() -> None:
    """Verify leakage classification separates safe, risky, leakage-prone, and PII fields."""
    df, _ = load_dataset()
    leakage = analyze_leakage(df)
    pii_cols = {item["column"] for item in leakage["pii_identifiers"]}
    leak_cols = {item["column"] for item in leakage["leakage_prone_fields"]}
    safe_cols = {item["column"] for item in leakage["safe_features"]}

    assert {"Ticket ID", "Customer Name", "Customer Email"} == pii_cols
    assert "Resolution" in leak_cols
    assert "Customer Satisfaction Rating" in leak_cols
    assert "Ticket Subject" in safe_cols
    assert "Ticket Description" in safe_cols


def test_eda_report_exists() -> None:
    """Verify the generated EDA & ML problem definition report exists."""
    assert EDA_REPORT_PATH.exists()
    content = EDA_REPORT_PATH.read_text(encoding="utf-8")
    assert "## 16. ML Problem Definition" in content
