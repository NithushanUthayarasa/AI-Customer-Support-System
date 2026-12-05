"""Automated tests for Task 2.3: Final Label Validation & Quality Control."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import LABEL_VALIDATION_REPORT_PATH
from src.labeling.label_quality import run_all_validations
from src.labeling.run_label_quality import run_task_2_3


def test_dataset_integrity_and_4000_rows() -> None:
    """Verify 4,000 rows, unique Ticket IDs, and zero missing text."""
    res = run_all_validations()
    integ = res["integrity"]
    assert integ["status"] == "PASS"
    assert integ["intent_rows"] == 4000
    assert integ["sentiment_rows"] == 4000
    assert integ["intent_tid_unique"] is True
    assert integ["sent_tid_unique"] is True
    assert integ["tid_sets_equal"] is True
    assert integ["subj_missing"] == 0
    assert integ["desc_missing"] == 0


def test_valid_intent_and_sentiment_vocabulary() -> None:
    """Verify no missing or invalid Intent/Sentiment labels."""
    res = run_all_validations()
    vocab = res["vocabulary"]
    assert vocab["intent_status"] == "PASS"
    assert vocab["sentiment_status"] == "PASS"
    assert vocab["intent_nulls"] == 0
    assert vocab["sentiment_nulls"] == 0


def test_expected_final_distributions() -> None:
    """Verify exact Intent V2 and Sentiment V2 class distributions."""
    res = run_all_validations()
    dist = res["distributions"]
    assert dist["intent_counts"] == {
        "Billing": 493,
        "Technical": 2470,
        "Account": 369,
        "Service": 444,
        "General": 224,
    }
    assert dist["sentiment_counts"] == {
        "Positive": 79,
        "Neutral": 2303,
        "Negative": 1618,
    }


def test_cross_dataset_alignment_and_source_integrity() -> None:
    """Verify 1:1 Ticket ID alignment and unchanged Subject/Description vs raw sample."""
    res = run_all_validations()
    assert res["alignment"]["status"] == "PASS"
    assert res["alignment"]["matched_rows"] == 4000
    assert res["source_integrity"]["status"] == "PASS"
    assert res["source_integrity"]["subject_unchanged"] is True
    assert res["source_integrity"]["description_unchanged"] is True


def test_exact_duplicate_consistency() -> None:
    """Verify 25 exact duplicate groups with zero inconsistent Intent/Sentiment labels."""
    res = run_all_validations()
    edup = res["exact_dups"]
    assert edup["status"] == "PASS"
    assert edup["duplicate_groups"] == 25
    assert edup["inconsistent_intent_groups"] == 0
    assert edup["inconsistent_sentiment_groups"] == 0


def test_leakage_and_pii_exclusion() -> None:
    """Verify leakage and PII audit checks pass."""
    res = run_all_validations()
    lp = res["leakage_pii"]
    assert lp["leakage_status"] == "PASS"
    assert lp["pii_status"] == "PASS"
    assert lp["pii_used_as_model_feature"] is False


def test_v1_to_v2_transitions_and_metadata() -> None:
    """Verify V1->V2 change counts and confidence/review separation."""
    res = run_all_validations()
    assert res["transitions"]["intent_changed"] == 182
    assert res["transitions"]["sentiment_changed"] == 354
    meta = res["metadata_check"]
    assert meta["status"] == "PASS"
    assert meta["sentiment_confidence"] == {"Low": 2579, "Medium": 934, "High": 487}
    assert meta["sentiment_audit_flagged"] == 12
    assert meta["sentiment_review_required"] == 15


def test_deterministic_validation_and_report() -> None:
    """Verify validation pipeline is deterministic and generates the report."""
    out = run_task_2_3()
    assert out["reproducible"] is True
    assert out["results"]["gate"]["overall_status"] == "PASS WITH LIMITATIONS"
    assert LABEL_VALIDATION_REPORT_PATH.exists()
