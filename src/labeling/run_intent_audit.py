"""Executable entry point for Task 2.1.1: Intent Label Audit & Correction."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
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
from src.labeling.intent_audit import (
    build_audit_sample,
    compute_before_after_comparison,
    generate_audit_report,
    quantify_initial_labels,
    run_corrected_labeling,
)


def run_task_2_1_1() -> dict[str, Any]:
    """Execute the complete Task 2.1.1 audit, correction, and reporting pipeline."""
    if not INTENT_AUDIT_INPUT_DATASET.exists():
        raise FileNotFoundError(f"Task 2.1 dataset not found: {INTENT_AUDIT_INPUT_DATASET}")

    v1_sha_before = compute_file_sha256(INTENT_AUDIT_INPUT_DATASET)
    df_v1 = pd.read_csv(INTENT_AUDIT_INPUT_DATASET)
    if len(df_v1) != SAMPLE_SIZE:
        raise ValueError(f"Expected {SAMPLE_SIZE} rows in v1 dataset, got {len(df_v1)}")

    initial_stats = quantify_initial_labels(df_v1)

    review_df = build_audit_sample(df_v1, target_size=130, random_state=RANDOM_STATE)
    INTENT_AUDIT_REVIEW_DATASET.parent.mkdir(parents=True, exist_ok=True)
    review_df.to_csv(INTENT_AUDIT_REVIEW_DATASET, index=False)

    df_v2_run1 = run_corrected_labeling(df_v1)
    df_v2_run2 = run_corrected_labeling(df_v1)
    reproducible = bool(df_v2_run1.equals(df_v2_run2))

    # Validate final v2 labels
    if df_v2_run1["Ticket_Category"].isna().sum() != 0:
        raise RuntimeError("Null Ticket_Category detected in v2 dataset.")
    invalid = set(df_v2_run1["Ticket_Category"].unique()) - set(VALID_INTENTS)
    if invalid:
        raise RuntimeError(f"Invalid Ticket_Category values in v2 dataset: {invalid}")

    INTENT_AUDIT_OUTPUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    df_v2_run1.to_csv(INTENT_AUDIT_OUTPUT_DATASET, index=False)

    v1_sha_after = compute_file_sha256(INTENT_AUDIT_INPUT_DATASET)
    v1_preserved = v1_sha_before == v1_sha_after

    comparison = compute_before_after_comparison(df_v1, df_v2_run1)
    report_path = generate_audit_report(
        initial_stats=initial_stats,
        review_df=review_df,
        comparison=comparison,
        reproducible=reproducible,
        v1_preserved=v1_preserved,
        output_path=INTENT_AUDIT_REPORT_PATH,
    )

    return {
        "initial_stats": initial_stats,
        "comparison": comparison,
        "review_count": len(review_df),
        "reproducible": reproducible,
        "v1_preserved": v1_preserved,
        "output_v2": str(INTENT_AUDIT_OUTPUT_DATASET),
        "review_csv": str(INTENT_AUDIT_REVIEW_DATASET),
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    res = run_task_2_1_1()
    comp = res["comparison"]
    init_tech_pct = res["initial_stats"]["intent_pcts"].get("Technical", 0.0)
    corr_tech_pct = round((comp["after_counts"]["Technical"] / comp["total_rows"]) * 100, 2)
    print(f"Initial Technical %: {init_tech_pct:.2f}%")
    print(f"Corrected Technical %: {corr_tech_pct:.2f}%")
    print(f"Labels changed: {comp['changed_count']} ({comp['changed_pct']:.2f}%)")
    print(f"Records requiring review: {comp['review_required_count']} ({comp['review_required_pct']:.2f}%)")
    print(f"Audit review CSV: {res['review_csv']} ({res['review_count']} rows)")
    print(f"v1 preserved: {'PASS' if res['v1_preserved'] else 'FAIL'}")
    print(f"Reproducible: {'PASS' if res['reproducible'] else 'FAIL'}")
    print(f"Report: {res['report_path']}")
