"""Executable entry point for Task 1.2: EDA & ML Problem Definition."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import EDA_REPORT_PATH
from src.data.eda import (
    analyze_anomalies,
    analyze_categorical_features,
    analyze_missing_values,
    analyze_near_duplicates,
    analyze_numerical_features,
    analyze_relationships,
    analyze_target_candidates,
    analyze_text_duplicates,
    analyze_text_features,
    load_dataset,
    summarize_dataset,
)
from src.data.ml_problem_definition import (
    analyze_leakage,
    define_ml_tasks,
    generate_eda_report,
)


def run_task_1_2() -> dict[str, Any]:
    """Execute the complete Task 1.2 EDA and ML problem definition pipeline."""
    df, metadata = load_dataset()
    summary = summarize_dataset(df)
    missing = analyze_missing_values(df)
    numerical = analyze_numerical_features(df)
    categorical = analyze_categorical_features(df)
    text = analyze_text_features(df)
    text_dups = analyze_text_duplicates(df)
    near_dups = analyze_near_duplicates(df)
    targets = analyze_target_candidates(df)
    relationships = analyze_relationships(df)
    anomalies = analyze_anomalies(df)
    leakage = analyze_leakage(df)
    ml_def = define_ml_tasks(targets)

    report_path = generate_eda_report(
        metadata=metadata,
        summary=summary,
        missing=missing,
        numerical=numerical,
        categorical=categorical,
        text=text,
        text_dups=text_dups,
        near_dups=near_dups,
        targets=targets,
        relationships=relationships,
        anomalies=anomalies,
        leakage=leakage,
        ml_def=ml_def,
        output_path=EDA_REPORT_PATH,
    )

    return {
        "metadata": metadata,
        "summary": summary,
        "near_dups": near_dups,
        "targets": targets,
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    result = run_task_1_2()
    print(f"Loaded: {result['metadata']['row_count']} rows, {result['metadata']['column_count']} cols")
    print(
        f"Near-duplicate groups (>= {result['near_dups']['similarity_threshold']}): "
        f"{result['near_dups']['near_duplicate_groups']} "
        f"({result['near_dups']['affected_records']} rows, {result['near_dups']['approximate_duplicate_rate_pct']}%)"
    )
    print(f"Report written to: {result['report_path']}")
