"""Controlled 40-experiment matrix and validation selection for Sentiment Classification."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from config.data_config import VALID_SENTIMENTS
from src.ml.intent_models import (
    CLASS_WEIGHTS,
    C_VALUES,
    MODEL_FAMILIES,
    VECTORIZER_TYPES,
    build_classifier,
)


def run_sentiment_experiment_matrix(
    features_by_vec: dict[str, dict[str, Any]],
    y_train: pd.Series,
    y_val: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train and evaluate 40 configurations on validation, tracking Macro F1 and Positive metrics."""
    records: list[dict[str, Any]] = []
    trained_candidates: dict[str, dict[str, Any]] = {}
    exp_idx = 0

    for vec_type in VECTORIZER_TYPES:
        feat = features_by_vec[vec_type]
        X_train = feat["X_train"]
        X_val = feat["X_val"]
        ngram_str = str(feat["params"]["ngram_range"])

        for model_family in MODEL_FAMILIES:
            for cw in CLASS_WEIGHTS:
                for c_val in C_VALUES:
                    exp_idx += 1
                    exp_id = f"EXP_{exp_idx:02d}"
                    clf = build_classifier(model_family, c_val, cw)

                    t0 = time.perf_counter()
                    clf.fit(X_train, y_train)
                    train_time = round(time.perf_counter() - t0, 4)

                    t_inf0 = time.perf_counter()
                    y_pred = clf.predict(X_val)
                    batch_inf_ms = round((time.perf_counter() - t_inf0) * 1000.0, 4)

                    acc = float(accuracy_score(y_val, y_pred))
                    m_prec = float(precision_score(y_val, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
                    m_rec = float(recall_score(y_val, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
                    m_f1 = float(f1_score(y_val, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
                    w_f1 = float(f1_score(y_val, y_pred, labels=VALID_SENTIMENTS, average="weighted", zero_division=0))

                    p, r, f1, _ = precision_recall_fscore_support(
                        y_val, y_pred, labels=VALID_SENTIMENTS, zero_division=0
                    )

                    rec = {
                        "experiment_id": exp_id,
                        "model": model_family,
                        "vectorizer": vec_type,
                        "ngram_range": ngram_str,
                        "class_weight": str(cw) if cw is not None else "None",
                        "C": c_val,
                        "train_rows": int(X_train.shape[0]),
                        "validation_rows": int(X_val.shape[0]),
                        "accuracy": round(acc, 4),
                        "macro_precision": round(m_prec, 4),
                        "macro_recall": round(m_rec, 4),
                        "macro_f1": round(m_f1, 4),
                        "weighted_f1": round(w_f1, 4),
                        "positive_precision": round(float(p[0]), 4),
                        "positive_recall": round(float(r[0]), 4),
                        "positive_f1": round(float(f1[0]), 4),
                        "training_time_sec": train_time,
                        "batch_inference_ms": batch_inf_ms,
                    }
                    records.append(rec)
                    trained_candidates[exp_id] = {
                        "record": rec,
                        "model": clf,
                        "vectorizer": feat["vectorizer"],
                        "vectorizer_params": feat["params"],
                        "y_val_pred": y_pred,
                    }

    comp_df = pd.DataFrame(records).sort_values(
        by=[
            "macro_f1",
            "positive_recall",
            "positive_f1",
            "macro_recall",
            "accuracy",
            "batch_inference_ms",
        ],
        ascending=[False, False, False, False, False, True],
    ).reset_index(drop=True)

    best_exp_id = str(comp_df.iloc[0]["experiment_id"])
    return comp_df, trained_candidates[best_exp_id]
