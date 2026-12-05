"""Automated tests for Task 3.3: Sentiment Classification Model Training & Evaluation."""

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
    ML_TEST_PATH,
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    SENTIMENT_METADATA_PATH,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_MODEL_REPORT_PATH,
    SENTIMENT_REPORTS_DIR,
    SENTIMENT_VECTORIZER_PATH,
    VALID_SENTIMENTS,
)
from src.ml.sentiment_features import build_sentiment_text, load_sentiment_splits


def test_sentiment_splits_exist_with_positive_class() -> None:
    """Train, validation, and test files exist with valid Sentiment labels and Positive examples."""
    assert ML_TRAIN_PATH.exists()
    assert ML_VAL_PATH.exists()
    assert ML_TEST_PATH.exists()

    train_df, val_df, test_df = load_sentiment_splits()
    for df in [train_df, val_df, test_df]:
        assert "Sentiment" in df.columns
        assert set(df["Sentiment"].unique()).issubset(set(VALID_SENTIMENTS))
        assert (df["Sentiment"] == "Positive").sum() > 0
        assert "Customer Satisfaction Rating" not in df.columns
        assert "Customer Name" not in df.columns
        assert "Customer Email" not in df.columns


def test_saved_sentiment_model_and_vectorizer_predict_deterministically() -> None:
    """Saved Sentiment model and vectorizer load and produce deterministic valid predictions."""
    assert SENTIMENT_MODEL_PATH.exists()
    assert SENTIMENT_VECTORIZER_PATH.exists()
    assert SENTIMENT_METADATA_PATH.exists()

    model = joblib.load(SENTIMENT_MODEL_PATH)
    vectorizer = joblib.load(SENTIMENT_VECTORIZER_PATH)

    test_df = pd.read_csv(ML_TEST_PATH)
    test_texts = build_sentiment_text(test_df)
    X_test = vectorizer.transform(test_texts)

    preds_1 = model.predict(X_test)
    preds_2 = model.predict(X_test)
    assert len(preds_1) == len(test_df)
    assert np.array_equal(preds_1, preds_2)
    assert set(preds_1).issubset(set(VALID_SENTIMENTS))


def test_sentiment_evaluation_artifacts_and_report_exist() -> None:
    """All required Sentiment evaluation outputs and report exist."""
    expected_files = [
        SENTIMENT_REPORTS_DIR / "model_comparison.csv",
        SENTIMENT_REPORTS_DIR / "validation_metrics.json",
        SENTIMENT_REPORTS_DIR / "test_metrics.json",
        SENTIMENT_REPORTS_DIR / "validation_predictions.csv",
        SENTIMENT_REPORTS_DIR / "test_predictions.csv",
        SENTIMENT_REPORTS_DIR / "validation_errors.csv",
        SENTIMENT_REPORTS_DIR / "validation_confusion_matrix.png",
        SENTIMENT_REPORTS_DIR / "test_confusion_matrix.png",
        SENTIMENT_MODEL_REPORT_PATH,
    ]
    for path in expected_files:
        assert path.exists(), f"Missing expected artifact: {path}"

    meta = json.loads(SENTIMENT_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["task"] == "sentiment_classification"
    assert meta["random_state"] == 42

    report_txt = SENTIMENT_MODEL_REPORT_PATH.read_text(encoding="utf-8")
    assert "reproduces the engineered weak-supervision labeling policy" in report_txt
