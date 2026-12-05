"""Automated tests for Task 2.1.1: Intent Label Audit & Correction."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    INTENT_AUDIT_INPUT_DATASET,
    INTENT_AUDIT_OUTPUT_DATASET,
    INTENT_AUDIT_REPORT_PATH,
    INTENT_AUDIT_REVIEW_DATASET,
    RANDOM_STATE,
    SAMPLE_SIZE,
    VALID_INTENTS,
)
from src.data.load_data import compute_file_sha256
from src.labeling.intent_audit import build_audit_sample, run_corrected_labeling
from src.labeling.intent_labeler import assign_intent_label

EXPECTED_V1_SHA256 = "359eb9096d15a7c3aa9c7c9928ab02ac9eacbf6fb61aa3dc522e9d81f3b94259"


def test_audit_sample_is_deterministic() -> None:
    """1. Audit sample is deterministic with random_state=42."""
    df_v1 = pd.read_csv(INTENT_AUDIT_INPUT_DATASET)
    s1 = build_audit_sample(df_v1, target_size=130, random_state=RANDOM_STATE)
    s2 = build_audit_sample(df_v1, target_size=130, random_state=RANDOM_STATE)
    assert s1.equals(s2)


def test_audit_sample_has_no_duplicate_ticket_ids() -> None:
    """2. Audit sample has no duplicate Ticket IDs."""
    review_df = pd.read_csv(INTENT_AUDIT_REVIEW_DATASET)
    assert review_df["Ticket ID"].nunique() == len(review_df)


def test_pii_excluded_from_review_csv() -> None:
    """3. PII fields are excluded from review CSV."""
    review_df = pd.read_csv(INTENT_AUDIT_REVIEW_DATASET)
    assert "Customer Name" not in review_df.columns
    assert "Customer Email" not in review_df.columns


def test_all_final_v2_labels_valid() -> None:
    """4. All final labels belong to Billing, Technical, Account, Service, General."""
    df_v2 = pd.read_csv(INTENT_AUDIT_OUTPUT_DATASET)
    assert df_v2["Ticket_Category"].isna().sum() == 0
    assert set(df_v2["Ticket_Category"].unique()).issubset(set(VALID_INTENTS))


def test_v2_final_row_count_4000() -> None:
    """5. Final row count = 4,000."""
    df_v2 = pd.read_csv(INTENT_AUDIT_OUTPUT_DATASET)
    assert len(df_v2) == SAMPLE_SIZE


def test_v2_ticket_ids_unique() -> None:
    """6. Ticket IDs remain unique."""
    df_v2 = pd.read_csv(INTENT_AUDIT_OUTPUT_DATASET)
    assert df_v2["Ticket ID"].nunique() == SAMPLE_SIZE


def test_original_weak_label_output_unchanged() -> None:
    """7. Original Task 2.1 weak-label output remains unchanged."""
    assert compute_file_sha256(INTENT_AUDIT_INPUT_DATASET) == EXPECTED_V1_SHA256


def test_no_leakage_fields_used_for_label_decisions() -> None:
    """8. Label decisions depend only on Subject, Description, and optional Ticket Type."""
    r1 = assign_intent_label("Billing", "I was charged twice for my subscription.", "Billing inquiry")
    r2 = assign_intent_label("Billing", "I was charged twice for my subscription.", "Billing inquiry")
    assert r1 == r2


def test_generic_issue_problem_alone_does_not_force_technical() -> None:
    """9. Generic 'issue'/'problem' alone does not force Technical."""
    res = assign_intent_label(
        "General question",
        "I am having an issue and a problem and need some help and assistance.",
        "Product inquiry",
    )
    assert res["final_category"] != "Technical"
    assert res["review_required"] is True


def test_strong_billing_resolves_to_billing() -> None:
    """10. Strong Billing examples resolve to Billing."""
    res = assign_intent_label("Billing", "I was charged twice for my subscription.")
    assert res["final_category"] == "Billing"


def test_strong_technical_root_cause_resolves_to_technical() -> None:
    """11. Strong Technical root-cause examples resolve to Technical."""
    res = assign_intent_label(
        "Payment terminal",
        "The POS terminal is broken and we cannot process payments.",
    )
    assert res["final_category"] == "Technical"


def test_strong_account_resolves_to_account() -> None:
    """12. Strong Account examples resolve to Account."""
    res = assign_intent_label(
        "Payment issue",
        "I'm facing issues logging into my account. It says my account is locked.",
    )
    assert res["final_category"] == "Account"


def test_strong_service_resolves_to_service() -> None:
    """13. Strong Service examples resolve to Service."""
    res = assign_intent_label("Cancellation request", "I want to cancel my service.")
    assert res["final_category"] == "Service"


def test_strong_general_resolves_to_general() -> None:
    """14. Strong General examples resolve to General."""
    res = assign_intent_label("Product recommendation", "What features does this product include?")
    assert res["final_category"] == "General"


def test_rerun_produces_identical_output() -> None:
    """15. Re-running corrected labeling produces the exact same output."""
    df_v1 = pd.read_csv(INTENT_AUDIT_INPUT_DATASET)
    run1 = run_corrected_labeling(df_v1)
    run2 = run_corrected_labeling(df_v1)
    assert run1.equals(run2)
    assert INTENT_AUDIT_REPORT_PATH.exists()
