"""Executable entry point for Task 2.2.1: Sentiment Label Audit & Correction."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    RANDOM_STATE,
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
    build_sentiment_audit_sample,
    compute_sentiment_before_after,
    generate_sentiment_audit_report,
    run_corrected_sentiment_labeling,
)


def run_task_2_2_1() -> dict[str, Any]:
    """Execute the complete Task 2.2.1 sentiment audit and correction pipeline."""
    if not SENTIMENT_AUDIT_INPUT_DATASET.exists():
        raise FileNotFoundError(f"V1 dataset not found: {SENTIMENT_AUDIT_INPUT_DATASET}")

    v1_sha_before = compute_file_sha256(SENTIMENT_AUDIT_INPUT_DATASET)
    df_v1 = pd.read_csv(SENTIMENT_AUDIT_INPUT_DATASET)
    if len(df_v1) != SAMPLE_SIZE:
        raise ValueError(f"Expected {SAMPLE_SIZE} rows, got {len(df_v1)}")

    df_v2_run1 = run_corrected_sentiment_labeling(df_v1)
    df_v2_run2 = run_corrected_sentiment_labeling(df_v1)
    reproducible = bool(df_v2_run1.equals(df_v2_run2))

    if df_v2_run1["sentiment_label_v2"].isna().sum() != 0:
        raise RuntimeError("Null sentiment_label_v2 detected.")
    invalid = set(df_v2_run1["sentiment_label_v2"].unique()) - set(VALID_SENTIMENTS)
    if invalid:
        raise RuntimeError(f"Invalid sentiment labels detected: {invalid}")

    intent_unchanged = bool(df_v1["Ticket_Category"].equals(df_v2_run1["Ticket_Category"]))

    SENTIMENT_AUDIT_OUTPUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    df_v2_run1.to_csv(SENTIMENT_AUDIT_OUTPUT_DATASET, index=False)

    review_df = build_sentiment_audit_sample(df_v2_run1, target_size=180, random_state=RANDOM_STATE)
    SENTIMENT_AUDIT_REVIEW_DATASET.parent.mkdir(parents=True, exist_ok=True)
    review_df.to_csv(SENTIMENT_AUDIT_REVIEW_DATASET, index=False)

    v1_sha_after = compute_file_sha256(SENTIMENT_AUDIT_INPUT_DATASET)
    v1_preserved = v1_sha_before == v1_sha_after

    comp = compute_sentiment_before_after(df_v1, df_v2_run1)
    dup_stats = analyze_duplicate_template_consistency(df_v2_run1)

    report_path = generate_sentiment_audit_report(
        comp=comp,
        dup_stats=dup_stats,
        review_df=review_df,
        v1_preserved=v1_preserved,
        reproducible=reproducible,
        intent_unchanged=intent_unchanged,
        output_path=SENTIMENT_AUDIT_REPORT_PATH,
    )

    return {
        "comp": comp,
        "dup_stats": dup_stats,
        "review_count": len(review_df),
        "v1_preserved": v1_preserved,
        "reproducible": reproducible,
        "intent_unchanged": intent_unchanged,
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    res = run_task_2_2_1()
    c = res["comp"]
    print(f"V1 distribution: {c['v1_counts']}")
    print(f"V2 distribution: {c['v2_counts']}")
    print(f"Labels changed: {c['changed_count']} ({c['changed_pct']:.2f}%)")
    print(f"Review required: {c['review_required_count']} ({c['review_required_pct']:.2f}%)")
    print(f"CSAT agreement V1 -> V2: {c['v1_csat_agree_pct']:.2f}% -> {c['v2_csat_agree_pct']:.2f}%")
    print(f"Duplicate inconsistent groups: {res['dup_stats']['inconsistent_groups']}")
    print(f"Audit review sample: {res['review_count']} rows")
    print(f"V1 preserved: {'PASS' if res['v1_preserved'] else 'FAIL'}")
    print(f"Reproducible: {'PASS' if res['reproducible'] else 'FAIL'}")
