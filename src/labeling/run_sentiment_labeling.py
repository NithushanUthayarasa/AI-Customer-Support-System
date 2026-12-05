"""Executable entry point for Task 2.2: Sentiment Annotation & Label Engineering."""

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
    SENTIMENT_INPUT_DATASET,
    SENTIMENT_MANUAL_REVIEW_DATASET,
    SENTIMENT_OUTPUT_DATASET,
    SENTIMENT_REPORT_PATH,
)
from src.data.load_data import compute_file_sha256
from src.labeling.sentiment_labeler import (
    create_sentiment_manual_review_sample,
    label_sentiment_dataset,
)
from src.labeling.sentiment_validation import (
    generate_sentiment_report,
    validate_sentiment_labels,
)


def run_task_2_2() -> dict[str, Any]:
    """Execute the complete Task 2.2 sentiment labeling and validation pipeline."""
    if not SENTIMENT_INPUT_DATASET.exists():
        raise FileNotFoundError(f"Input dataset not found: {SENTIMENT_INPUT_DATASET}")

    sha_before = compute_file_sha256(SENTIMENT_INPUT_DATASET)
    input_df = pd.read_csv(SENTIMENT_INPUT_DATASET)
    if len(input_df) != SAMPLE_SIZE:
        raise ValueError(f"Expected {SAMPLE_SIZE} rows, got {len(input_df)}")

    labeled_run1 = label_sentiment_dataset(input_df)
    labeled_run2 = label_sentiment_dataset(input_df)
    reproducible = bool(labeled_run1.equals(labeled_run2))

    validation = validate_sentiment_labels(input_df, labeled_run1)
    if not validation["passed"]:
        raise RuntimeError(f"Sentiment validation failed: {validation}")

    SENTIMENT_OUTPUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    labeled_run1.to_csv(SENTIMENT_OUTPUT_DATASET, index=False)

    review_df = create_sentiment_manual_review_sample(
        labeled_run1, target_size=130, random_state=RANDOM_STATE
    )
    SENTIMENT_MANUAL_REVIEW_DATASET.parent.mkdir(parents=True, exist_ok=True)
    review_df.to_csv(SENTIMENT_MANUAL_REVIEW_DATASET, index=False)

    sha_after = compute_file_sha256(SENTIMENT_INPUT_DATASET)
    input_preserved = sha_before == sha_after

    report_path = generate_sentiment_report(
        validation=validation,
        review_df=review_df,
        reproducible=reproducible,
        input_preserved=input_preserved,
        output_path=SENTIMENT_REPORT_PATH,
    )

    return {
        "validation": validation,
        "review_count": len(review_df),
        "reproducible": reproducible,
        "input_preserved": input_preserved,
        "output_dataset": str(SENTIMENT_OUTPUT_DATASET),
        "review_dataset": str(SENTIMENT_MANUAL_REVIEW_DATASET),
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    res = run_task_2_2()
    val = res["validation"]
    total = val["row_count"]
    print(f"Total records: {total}")
    for s in ["Positive", "Neutral", "Negative"]:
        cnt = val["label_counts"][s]
        print(f"  {s}: {cnt} ({(cnt / total) * 100:.2f}%)")
    print(f"Confidence counts: {val['confidence_counts']}")
    print(f"CSAT-rated records: {val['csat_rated_count']}")
    print(f"CSAT agreement rate: {val['csat_agreement_rate']:.2f}%")
    print(f"Manual review sample size: {res['review_count']}")
    print(f"Validation status: {'PASS' if val['passed'] else 'FAIL'}")
    print(f"Reproducible: {'PASS' if res['reproducible'] else 'FAIL'}")
