"""Feature loading and train-only TF-IDF preparation for Task 3.4 Priority Classification."""

from __future__ import annotations

import pandas as pd

from config.data_config import (
    ML_TEST_PATH,
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    SAMPLED_OUTPUT_PATH,
    VALID_PRIORITIES,
)
from src.ml.text_preprocessing import build_model_text


def load_priority_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Task 3.1 ML splits and attach original dataset Ticket Priority target by Ticket ID."""
    raw_priority = pd.read_csv(SAMPLED_OUTPUT_PATH)[["Ticket ID", "Ticket Priority"]]

    train_df = pd.read_csv(ML_TRAIN_PATH).merge(raw_priority, on="Ticket ID", how="inner")
    val_df = pd.read_csv(ML_VAL_PATH).merge(raw_priority, on="Ticket ID", how="inner")
    test_df = pd.read_csv(ML_TEST_PATH).merge(raw_priority, on="Ticket ID", how="inner")

    expected_sizes = [("train", train_df, 2799), ("validation", val_df, 601), ("test", test_df, 600)]
    for name, df, expected_n in expected_sizes:
        if len(df) != expected_n:
            raise ValueError(f"Expected {expected_n} rows in {name} split, got {len(df)}.")
        for col in ["Ticket ID", "Ticket Subject", "Ticket Description", "Ticket Priority"]:
            if col not in df.columns:
                raise KeyError(f"Missing required column '{col}' in {name} split.")
        invalid = set(df["Ticket Priority"].dropna().unique()) - set(VALID_PRIORITIES)
        if invalid or df["Ticket Priority"].isna().sum() > 0:
            raise ValueError(f"Invalid or missing Ticket Priority values in {name} split: {invalid}")

    return train_df, val_df, test_df


def build_priority_text(df: pd.DataFrame) -> pd.Series:
    """Build deterministic intake text: normalized Subject [SEP] Description."""
    return pd.Series(
        [
            build_model_text(s, d)
            for s, d in zip(df["Ticket Subject"], df["Ticket Description"])
        ],
        index=df.index,
    )
