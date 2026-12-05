"""Automated tests for Task 3.4: Priority Classification Model Training & Evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    LEAKAGE_COLUMNS,
    ML_TEST_PATH,
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    PRIORITY_METADATA_PATH,
    PRIORITY_MODEL_PATH,
    PRIORITY_MODEL_REPORT_PATH,
    PRIORITY_REPORTS_DIR,
    PRIORITY_VECTORIZER_PATH,
    SAMPLED_OUTPUT_PATH,
    VALID_PRIORITIES,
)
from src.ml.priority_features import build_priority_text, load_priority_splits


def test_priority_inputs_and_split_sizes() -> None:
    """Verify required files exist, sizes are 2799/601/600, and Priority vocabulary is valid."""
    assert ML_TRAIN_PATH.exists()
    assert ML_VAL_PATH.exists()
    assert ML_TEST_PATH.exists()
    assert SAMPLED_OUTPUT_PATH.exists()

    train_df, val_df, test_df = load_priority_splits()
    assert len(train_df) == 2799
    assert len(val_df) == 601
    assert len(test_df) == 600

    forbidden = (set(LEAKAGE_COLUMNS) - {"Ticket Priority"}) | {"Customer Name", "Customer Email"}
    for df in [train_df, val_df, test_df]:
        assert set(df["Ticket Priority"].unique()).issubset(set(VALID_PRIORITIES))
        assert len(forbidden & set(df.columns)) == 0


def test_saved_priority_model_and_vectorizer_predict_deterministically() -> None:
    """Verify saved Priority model & vectorizer load and predict deterministically."""
    assert PRIORITY_MODEL_PATH.exists()
    assert PRIORITY_VECTORIZER_PATH.exists()
    assert PRIORITY_METADATA_PATH.exists()

    model = joblib.load(PRIORITY_MODEL_PATH)
    vectorizer = joblib.load(PRIORITY_VECTORIZER_PATH)

    _, val_df, test_df = load_priority_splits()
    X_val = vectorizer.transform(build_priority_text(val_df))
    X_test = vectorizer.transform(build_priority_text(test_df))

    val_preds = model.predict(X_val)
    test_preds_1 = model.predict(X_test)
    test_preds_2 = model.predict(X_test)

    assert len(val_preds) == len(val_df)
    assert len(test_preds_1) == len(test_df)
    assert np.array_equal(test_preds_1, test_preds_2)
    assert set(test_preds_1).issubset(set(VALID_PRIORITIES))


def test_priority_artifacts_metadata_and_report_exist() -> None:
    """Verify all Task 3.4 report artifacts, metadata, and provenance documentation exist."""
    expected_files = [
        PRIORITY_REPORTS_DIR / "experiment_results.csv",
        PRIORITY_REPORTS_DIR / "validation_metrics.json",
        PRIORITY_REPORTS_DIR / "test_metrics.json",
        PRIORITY_REPORTS_DIR / "validation_errors.csv",
        PRIORITY_REPORTS_DIR / "validation_confusion_matrix.png",
        PRIORITY_REPORTS_DIR / "test_confusion_matrix.png",
        PRIORITY_MODEL_REPORT_PATH,
    ]
    for path in expected_files:
        assert path.exists(), f"Missing expected artifact: {path}"

    meta = json.loads(PRIORITY_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["task"] == "priority_classification"
    assert meta["label_provenance"] == "original_dataset_provided"
    assert meta["random_state"] == 42

    comp_df = pd.read_csv(PRIORITY_REPORTS_DIR / "experiment_results.csv")
    assert len(comp_df) == 40
