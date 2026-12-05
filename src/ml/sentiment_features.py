"""Feature loading and train-only TF-IDF preparation for Task 3.3 Sentiment Classification."""

from __future__ import annotations

import pandas as pd

from config.data_config import (
    ML_TEST_PATH,
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    VALID_SENTIMENTS,
)
from src.ml.text_preprocessing import build_model_text


def load_sentiment_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, and test CSVs and validate required Sentiment columns."""
    train_df = pd.read_csv(ML_TRAIN_PATH)
    val_df = pd.read_csv(ML_VAL_PATH)
    test_df = pd.read_csv(ML_TEST_PATH)

    for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        for col in ["Ticket ID", "Ticket Subject", "Ticket Description", "Sentiment"]:
            if col not in df.columns:
                raise KeyError(f"Missing required column '{col}' in {name} split.")
        invalid = set(df["Sentiment"].unique()) - set(VALID_SENTIMENTS)
        if invalid:
            raise ValueError(f"Invalid Sentiment labels in {name} split: {invalid}")
        if (df["Sentiment"] == "Positive").sum() == 0:
            raise ValueError(f"Positive class missing from {name} split.")

    return train_df, val_df, test_df


def build_sentiment_text(df: pd.DataFrame) -> pd.Series:
    """Build deterministic intake text: normalized Subject [SEP] Description."""
    return pd.Series(
        [
            build_model_text(s, d)
            for s, d in zip(df["Ticket Subject"], df["Ticket Description"])
        ],
        index=df.index,
    )
