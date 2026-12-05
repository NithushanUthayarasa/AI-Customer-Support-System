"""Executable entry point for Task 3.1: Leakage-Safe Grouped ML Split."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    INTENT_AUDIT_OUTPUT_DATASET,
    ML_DATA_DIR,
    ML_SPLIT_METADATA_PATH,
    ML_SPLIT_REPORT_PATH,
    ML_TEST_PATH,
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    NEAR_DUP_THRESHOLD,
    RANDOM_STATE,
    SAMPLE_SIZE,
    SENTIMENT_AUDIT_OUTPUT_DATASET,
    SPLIT_RATIOS,
)
from src.ml.duplicate_grouping import assign_leakage_groups
from src.ml.grouped_split import perform_grouped_stratified_split
from src.ml.split_validation import (
    ML_OUTPUT_COLUMNS,
    generate_ml_split_report,
    validate_splits,
)
from src.ml.text_preprocessing import (
    build_model_text,
    fit_tfidf_on_train_only,
    transform_splits_with_tfidf,
)


def _load_aligned_ml_source() -> pd.DataFrame:
    """Load and 1:1-align finalized Intent V2 and Sentiment V2 datasets by Ticket ID."""
    intent_df = pd.read_csv(INTENT_AUDIT_OUTPUT_DATASET)
    sent_df = pd.read_csv(SENTIMENT_AUDIT_OUTPUT_DATASET)

    merged = pd.merge(
        intent_df[["Ticket ID", "Ticket Subject", "Ticket Description", "Ticket_Category"]],
        sent_df[["Ticket ID", "sentiment_label_v2"]],
        on="Ticket ID",
        how="inner",
    )
    if len(merged) != SAMPLE_SIZE:
        raise ValueError(f"Expected {SAMPLE_SIZE} aligned rows, got {len(merged)}")

    aligned = merged.rename(
        columns={"Ticket_Category": "Intent", "sentiment_label_v2": "Sentiment"}
    )
    aligned["model_text"] = [
        build_model_text(s, d)
        for s, d in zip(aligned["Ticket Subject"], aligned["Ticket Description"])
    ]
    return aligned


def run_task_3_1() -> dict[str, Any]:
    """Execute the complete Task 3.1 grouped splitting and preprocessing pipeline."""
    aligned_df = _load_aligned_ml_source()

    grouped_1, group_stats = assign_leakage_groups(
        aligned_df, similarity_threshold=NEAR_DUP_THRESHOLD
    )
    grouped_2, _ = assign_leakage_groups(
        aligned_df, similarity_threshold=NEAR_DUP_THRESHOLD
    )

    splits_1 = perform_grouped_stratified_split(
        grouped_1, ratios=SPLIT_RATIOS, random_state=RANDOM_STATE
    )
    splits_2 = perform_grouped_stratified_split(
        grouped_2, ratios=SPLIT_RATIOS, random_state=RANDOM_STATE
    )

    reproducible = (
        grouped_1.equals(grouped_2)
        and splits_1["train"].equals(splits_2["train"])
        and splits_1["validation"].equals(splits_2["validation"])
        and splits_1["test"].equals(splits_2["test"])
    )

    val_res = validate_splits(grouped_1, splits_1)
    if not val_res["passed"]:
        raise RuntimeError(f"Split leakage validation failed: {val_res}")

    # Fit TF-IDF strictly on TRAIN only
    word_vec, char_vec = fit_tfidf_on_train_only(splits_1["train"]["model_text"])
    tfidf_mats = transform_splits_with_tfidf(
        word_vec,
        char_vec,
        splits_1["train"]["model_text"],
        splits_1["validation"]["model_text"],
        splits_1["test"]["model_text"],
    )
    tfidf_shapes = {
        "train_word_shape": list(tfidf_mats["train"][0].shape),
        "train_char_shape": list(tfidf_mats["train"][1].shape),
        "val_word_shape": list(tfidf_mats["validation"][0].shape),
        "test_word_shape": list(tfidf_mats["test"][0].shape),
    }

    # Save ML-safe CSVs (no PII, no leakage columns)
    ML_DATA_DIR.mkdir(parents=True, exist_ok=True)
    splits_1["train"][ML_OUTPUT_COLUMNS].to_csv(ML_TRAIN_PATH, index=False)
    splits_1["validation"][ML_OUTPUT_COLUMNS].to_csv(ML_VAL_PATH, index=False)
    splits_1["test"][ML_OUTPUT_COLUMNS].to_csv(ML_TEST_PATH, index=False)

    metadata = {
        "random_seed": RANDOM_STATE,
        "target_ratios": SPLIT_RATIOS,
        "actual_counts": val_res["actual_counts"],
        "actual_ratios": val_res["actual_ratios"],
        "num_groups": group_stats["num_groups"],
        "num_exact_duplicate_groups": group_stats["num_exact_duplicate_groups"],
        "num_near_duplicate_groups": group_stats["num_near_duplicate_groups"],
        "similarity_threshold": NEAR_DUP_THRESHOLD,
        "group_stats": group_stats,
        "tfidf_shapes": tfidf_shapes,
        "reproducible": reproducible,
    }
    ML_SPLIT_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report_path = generate_ml_split_report(
        group_stats=group_stats,
        val_res=val_res,
        tfidf_shapes=tfidf_shapes,
        reproducible=reproducible,
        output_path=ML_SPLIT_REPORT_PATH,
    )

    return {
        "group_stats": group_stats,
        "validation": val_res,
        "tfidf_shapes": tfidf_shapes,
        "reproducible": reproducible,
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    res = run_task_3_1()
    val = res["validation"]
    gs = res["group_stats"]
    print(f"Total records: {val['actual_counts']['total']}")
    print(f"Total groups: {gs['num_groups']} (exact_dup={gs['num_exact_duplicate_groups']}, near_dup_multi={gs['num_near_duplicate_groups']})")
    print(f"Counts: train={val['actual_counts']['train']}, val={val['actual_counts']['validation']}, test={val['actual_counts']['test']}")
    print(f"Leakage overlaps: id={val['id_overlap']}, exact={val['exact_text_overlap']}, group={val['near_dup_group_overlap']}")
    print(f"Reproducible: {'PASS' if res['reproducible'] else 'FAIL'}")
    print(f"Report: {res['report_path']}")
