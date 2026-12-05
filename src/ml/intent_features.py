"""Feature loading and train-only TF-IDF preparation for Task 3.2 Intent Classification."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from config.data_config import (
    ML_TEST_PATH,
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    VALID_INTENTS,
)
from src.ml.text_preprocessing import build_model_text


def load_ml_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, and test CSVs and validate required Intent columns."""
    train_df = pd.read_csv(ML_TRAIN_PATH)
    val_df = pd.read_csv(ML_VAL_PATH)
    test_df = pd.read_csv(ML_TEST_PATH)

    for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        for col in ["Ticket ID", "Ticket Subject", "Ticket Description", "Intent"]:
            if col not in df.columns:
                raise KeyError(f"Missing required column '{col}' in {name} split.")
        invalid = set(df["Intent"].unique()) - set(VALID_INTENTS)
        if invalid:
            raise ValueError(f"Invalid Intent labels in {name} split: {invalid}")

    return train_df, val_df, test_df


def build_intent_text(df: pd.DataFrame) -> pd.Series:
    """Build deterministic intake text: normalized Subject [SEP] Description."""
    return pd.Series(
        [
            build_model_text(s, d)
            for s, d in zip(df["Ticket Subject"], df["Ticket Description"])
        ],
        index=df.index,
    )


def build_tfidf_vectorizer(vectorizer_type: str) -> tuple[TfidfVectorizer, dict[str, Any]]:
    """Construct a deterministic word or character TF-IDF vectorizer."""
    if vectorizer_type == "word":
        params = {
            "analyzer": "word",
            "ngram_range": (1, 2),
            "sublinear_tf": True,
            "min_df": 2,
            "max_df": 0.95,
        }
    elif vectorizer_type == "char_wb":
        params = {
            "analyzer": "char_wb",
            "ngram_range": (3, 5),
            "sublinear_tf": True,
            "min_df": 3,
        }
    else:
        raise ValueError(f"Unsupported vectorizer_type: {vectorizer_type}")

    return TfidfVectorizer(**params), params


def fit_transform_train_only(
    vectorizer: TfidfVectorizer,
    train_texts: pd.Series,
    val_texts: pd.Series,
    test_texts: pd.Series,
) -> tuple[Any, Any, Any]:
    """Fit TF-IDF strictly on training texts and transform all three splits."""
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)
    return X_train, X_val, X_test
