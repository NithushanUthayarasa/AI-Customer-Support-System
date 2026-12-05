"""Automated tests for Task 3.4A: Priority Predictability & Feature-Signal Audit."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import PRIORITY_REPORTS_DIR, VALID_PRIORITIES


def test_priority_audit_outputs_exist() -> None:
    """Verify all Task 3.4A audit CSVs and Markdown report exist."""
    expected = [
        PRIORITY_REPORTS_DIR / "task_3_4a_priority_signal_audit.md",
        PRIORITY_REPORTS_DIR / "priority_feature_signal.csv",
        PRIORITY_REPORTS_DIR / "priority_label_consistency.csv",
        PRIORITY_REPORTS_DIR / "feature_experiment_results.csv",
        PRIORITY_REPORTS_DIR / "priority_audit_validation_sample.csv",
    ]
    for path in expected:
        assert path.exists(), f"Missing expected audit output: {path}"


def test_priority_audit_sample_is_pii_free_and_stratified() -> None:
    """Verify the ~100-row human audit sample is PII-free and covers all 4 Priority classes."""
    sample_df = pd.read_csv(PRIORITY_REPORTS_DIR / "priority_audit_validation_sample.csv")
    assert len(sample_df) == 100
    for pii_col in ["Ticket ID", "Customer Name", "Customer Email"]:
        assert pii_col not in sample_df.columns
    assert set(sample_df["Ticket Priority"].unique()) == set(VALID_PRIORITIES)


def test_priority_feature_signal_and_experiments_valid() -> None:
    """Verify MI metrics and baseline retention in audit experiments."""
    sig_df = pd.read_csv(PRIORITY_REPORTS_DIR / "priority_feature_signal.csv")
    assert (sig_df["mutual_info_bits"] < 0.05).all()

    exp_df = pd.read_csv(PRIORITY_REPORTS_DIR / "feature_experiment_results.csv")
    assert exp_df.iloc[0]["experiment_id"] == "AUDIT_BASE"
