"""Deterministic text preprocessing and train-only TF-IDF preparation."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def preprocess_text(text: Any) -> str:
    """Normalize text deterministically while preserving negations and technical tokens."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text)).lower()
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def build_model_text(subject: Any, description: Any) -> str:
    """Construct clean intake text representation: Subject [SEP] Description."""
    subj = preprocess_text(subject)
    desc = preprocess_text(description)
    return f"{subj} [SEP] {desc}".strip()


def fit_tfidf_on_train_only(
    train_texts: pd.Series,
) -> tuple[TfidfVectorizer, TfidfVectorizer]:
    """Fit word and character TF-IDF vectorizers strictly on the training split."""
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
    )
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=3,
    )
    word_vectorizer.fit(train_texts)
    char_vectorizer.fit(train_texts)
    return word_vectorizer, char_vectorizer


def transform_splits_with_tfidf(
    word_vectorizer: TfidfVectorizer,
    char_vectorizer: TfidfVectorizer,
    train_texts: pd.Series,
    val_texts: pd.Series,
    test_texts: pd.Series,
) -> dict[str, tuple[Any, Any]]:
    """Transform train, validation, and test texts using train-fitted vectorizers."""
    return {
        "train": (
            word_vectorizer.transform(train_texts),
            char_vectorizer.transform(train_texts),
        ),
        "validation": (
            word_vectorizer.transform(val_texts),
            char_vectorizer.transform(val_texts),
        ),
        "test": (
            word_vectorizer.transform(test_texts),
            char_vectorizer.transform(test_texts),
        ),
    }
