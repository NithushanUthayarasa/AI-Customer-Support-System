"""Automated validation tests for Task 1.1 Dataset Preparation & Data Quality."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    DATA_QUALITY_REPORT_PATH,
    EXPECTED_SEMANTIC_TYPES,
    ID_COLUMN,
    RANDOM_STATE,
    SAMPLE_SIZE,
    SAMPLED_OUTPUT_PATH,
    STRATIFY_COLUMN,
)
from src.data.load_data import compute_file_sha256, inspect_schema, load_dataset
from src.data.sample_data import (
    calculate_proportional_allocation,
    check_reproducibility,
    sample_by_ticket_type,
)

EXPECTED_RAW_SHA256 = "b06a9cde84da65db388bd964d75f88ee1eed96607cf75d0c35f09c3f11bf8bea"


def test_dataset_loads_successfully() -> None:
    """Verify the raw dataset loads with expected non-empty shape."""
    df, metadata = load_dataset()
    assert not df.empty
    assert metadata["row_count"] == len(df)
    assert metadata["column_count"] == len(df.columns)


def test_expected_important_columns_detected() -> None:
    """Verify all expected schema columns are present in the dataset."""
    df, _ = load_dataset()
    schema = inspect_schema(df)
    assert schema["missing_expected_columns"] == []
    for col in EXPECTED_SEMANTIC_TYPES:
        assert col in df.columns


def test_proportional_allocation_sums_to_4000() -> None:
    """Verify largest-remainder allocation sums to exactly 4,000."""
    df, _ = load_dataset()
    _, final_allocations = calculate_proportional_allocation(
        df, stratify_col=STRATIFY_COLUMN, sample_size=SAMPLE_SIZE
    )
    assert sum(final_allocations.values()) == SAMPLE_SIZE


def test_sample_contains_exactly_4000_unique_rows() -> None:
    """Verify sampled DataFrame has 4,000 unique rows with no repeated selections."""
    df, _ = load_dataset()
    _, final_allocations = calculate_proportional_allocation(
        df, stratify_col=STRATIFY_COLUMN, sample_size=SAMPLE_SIZE
    )
    sampled_df = sample_by_ticket_type(
        df, final_allocations, stratify_col=STRATIFY_COLUMN, random_state=RANDOM_STATE
    )
    assert len(sampled_df) == SAMPLE_SIZE
    assert sampled_df.index.nunique() == SAMPLE_SIZE
    assert sampled_df[ID_COLUMN].nunique() == SAMPLE_SIZE


def test_sampling_is_reproducible_with_random_state_42() -> None:
    """Verify sampling twice with random_state=42 yields identical Ticket IDs."""
    df, _ = load_dataset()
    _, final_allocations = calculate_proportional_allocation(
        df, stratify_col=STRATIFY_COLUMN, sample_size=SAMPLE_SIZE
    )
    assert check_reproducibility(
        df, final_allocations, stratify_col=STRATIFY_COLUMN, random_state=RANDOM_STATE
    )


def test_output_files_exist_and_match_4000_rows() -> None:
    """Verify the 4,000-row CSV and data quality report exist and are valid."""
    assert SAMPLED_OUTPUT_PATH.exists()
    assert DATA_QUALITY_REPORT_PATH.exists()
    saved_df = pd.read_csv(SAMPLED_OUTPUT_PATH)
    assert len(saved_df) == SAMPLE_SIZE
    assert saved_df[ID_COLUMN].nunique() == SAMPLE_SIZE


def test_original_raw_dataset_is_not_overwritten() -> None:
    """Verify the original raw CSV checksum is completely unchanged."""
    _, metadata = load_dataset()
    current_sha256 = compute_file_sha256(Path(metadata["source_path"]))
    assert current_sha256 == EXPECTED_RAW_SHA256
