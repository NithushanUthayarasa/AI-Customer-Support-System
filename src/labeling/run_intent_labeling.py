"""Executable entry point for Task 2.1: Intent Label Engineering."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    INTENT_INPUT_DATASET,
    INTENT_MANUAL_REVIEW_DATASET,
    INTENT_OUTPUT_DATASET,
    INTENT_REPORT_PATH,
    RANDOM_STATE,
)
from src.data.eda import load_dataset
from src.labeling.intent_labeler import create_manual_review_sample, label_dataset
from src.labeling.intent_validation import generate_intent_report, validate_intent_labels


def run_task_2_1() -> dict[str, Any]:
    """Execute the complete Task 2.1 intent label engineering pipeline."""
    input_df, metadata = load_dataset(INTENT_INPUT_DATASET)

    labeled_run_1 = label_dataset(input_df)
    labeled_run_2 = label_dataset(input_df)
    reproducible = bool(labeled_run_1.equals(labeled_run_2))

    validation = validate_intent_labels(input_df, labeled_run_1)
    if not validation["passed"]:
        raise RuntimeError(f"Intent label validation failed: {validation}")

    INTENT_OUTPUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    labeled_run_1.to_csv(INTENT_OUTPUT_DATASET, index=False)

    review_df = create_manual_review_sample(labeled_run_1, random_state=RANDOM_STATE)
    INTENT_MANUAL_REVIEW_DATASET.parent.mkdir(parents=True, exist_ok=True)
    review_df.to_csv(INTENT_MANUAL_REVIEW_DATASET, index=False)

    report_path = generate_intent_report(
        validation=validation,
        labeled_df=labeled_run_1,
        review_df=review_df,
        reproducible=reproducible,
        output_path=INTENT_REPORT_PATH,
    )

    return {
        "metadata": metadata,
        "validation": validation,
        "reproducible": reproducible,
        "output_dataset": str(INTENT_OUTPUT_DATASET),
        "review_dataset": str(INTENT_MANUAL_REVIEW_DATASET),
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    summary = run_task_2_1()
    val = summary["validation"]
    print(f"Labeled rows: {val['row_count']}")
    print(f"Final distribution: {val['final_counts']}")
    print(f"Needs_Review (raw): {val['needs_review_count']} ({val['needs_review_pct']}%)")
    print(f"Reproducible: {'PASS' if summary['reproducible'] else 'FAIL'}")
    print(f"Validation: {'PASS' if val['passed'] else 'FAIL'}")
    print(f"Output CSV: {summary['output_dataset']}")
    print(f"Report: {summary['report_path']}")
