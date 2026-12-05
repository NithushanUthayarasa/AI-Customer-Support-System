"""Automated tests for Task 3.2: Intent Classification Model Training & Evaluation."""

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
    INTENT_METADATA_PATH,
    INTENT_MODEL_PATH,
    INTENT_MODEL_REPORT_PATH,
    INTENT_REPORTS_DIR,
    INTENT_VECTORIZER_PATH,
    ML_TEST_PATH,
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    VALID_INTENTS,
)
from src.ml.intent_features import build_intent_text, load_ml_splits


def test_ml_split_datasets_exist_and_valid() -> None:
    """Training, validation, and test splits exist with valid Intent vocabulary and no PII."""
    assert ML_TRAIN_PATH.exists()
    assert ML_VAL_PATH.exists()
    assert ML_TEST_PATH.exists()

    train_df, val_df, test_df = load_ml_splits()
    assert len(train_df) == 2799
    assert len(val_df) == 601
    assert len(test_df) == 600
    for df in [train_df, val_df, test_df]:
        assert "Intent" in df.columns
        assert set(df["Intent"].unique()).issubset(set(VALID_INTENTS))
        assert "Customer Name" not in df.columns
        assert "Customer Email" not in df.columns


def test_saved_model_and_vectorizer_load_and_predict_deterministically() -> None:
    """Saved Intent model and vectorizer load cleanly and produce valid deterministic predictions."""
    assert INTENT_MODEL_PATH.exists()
    assert INTENT_VECTORIZER_PATH.exists()
    assert INTENT_METADATA_PATH.exists()

    model = joblib.load(INTENT_MODEL_PATH)
    vectorizer = joblib.load(INTENT_VECTORIZER_PATH)

    test_df = pd.read_csv(ML_TEST_PATH)
    test_texts = build_intent_text(test_df)
    X_test = vectorizer.transform(test_texts)

    preds_1 = model.predict(X_test)
    preds_2 = model.predict(X_test)
    assert len(preds_1) == len(test_df)
    assert np.array_equal(preds_1, preds_2)
    assert set(preds_1).issubset(set(VALID_INTENTS))


def test_evaluation_artifacts_and_report_exist() -> None:
    """All required evaluation CSVs, JSONs, confusion matrices, and Markdown report exist."""
    expected_files = [
        INTENT_REPORTS_DIR / "model_comparison.csv",
        INTENT_REPORTS_DIR / "validation_metrics.json",
        INTENT_REPORTS_DIR / "test_metrics.json",
        INTENT_REPORTS_DIR / "validation_predictions.csv",
        INTENT_REPORTS_DIR / "test_predictions.csv",
        INTENT_REPORTS_DIR / "validation_errors.csv",
        INTENT_REPORTS_DIR / "validation_confusion_matrix.png",
        INTENT_REPORTS_DIR / "test_confusion_matrix.png",
        INTENT_MODEL_REPORT_PATH,
    ]
    for path in expected_files:
        assert path.exists(), f"Missing expected artifact: {path}"

    meta = json.loads(INTENT_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["task"] == "intent_classification"
    assert meta["random_state"] == 42
    assert meta["selection_metric"] == "validation_macro_f1"
