"""Controlled experiment matrix, training, latency measurement, and model selection."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC

from config.data_config import RANDOM_STATE, VALID_INTENTS

C_VALUES = [0.25, 0.5, 1.0, 2.0, 4.0]
CLASS_WEIGHTS: list[str | None] = [None, "balanced"]
VECTORIZER_TYPES = ["word", "char_wb"]
MODEL_FAMILIES = ["LogisticRegression", "LinearSVC"]


def build_classifier(
    model_family: str,
    c_value: float,
    class_weight: str | None,
    random_state: int = RANDOM_STATE,
) -> Any:
    """Instantiate a deterministic LogisticRegression or LinearSVC classifier."""
    if model_family == "LogisticRegression":
        return LogisticRegression(
            C=c_value,
            class_weight=class_weight,
            max_iter=2000,
            random_state=random_state,
        )
    if model_family == "LinearSVC":
        return LinearSVC(
            C=c_value,
            class_weight=class_weight,
            max_iter=5000,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model_family: {model_family}")


def measure_inference_latency(model: Any, X: Any, n_warmup: int = 5) -> dict[str, float]:
    """Measure per-ticket inference latency (ms) separately from loading/fitting."""
    n_samples = X.shape[0]
    for i in range(min(n_warmup, n_samples)):
        model.predict(X[i : i + 1])

    latencies_ms: list[float] = []
    for i in range(n_samples):
        t0 = time.perf_counter()
        model.predict(X[i : i + 1])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def extract_confidence_scores(model: Any, X: Any) -> tuple[np.ndarray, str]:
    """Extract max_class_probability (LogReg) or decision_score margin (LinearSVC)."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        return np.max(probs, axis=1), "max_class_probability"
    margins = model.decision_function(X)
    return np.max(margins, axis=1), "decision_score"


def run_experiment_matrix(
    features_by_vec: dict[str, dict[str, Any]],
    y_train: pd.Series,
    y_val: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train and evaluate all controlled configurations on the validation split."""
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
                    m_prec = float(precision_score(y_val, y_pred, labels=VALID_INTENTS, average="macro", zero_division=0))
                    m_rec = float(recall_score(y_val, y_pred, labels=VALID_INTENTS, average="macro", zero_division=0))
                    m_f1 = float(f1_score(y_val, y_pred, labels=VALID_INTENTS, average="macro", zero_division=0))
                    w_f1 = float(f1_score(y_val, y_pred, labels=VALID_INTENTS, average="weighted", zero_division=0))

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
        by=["macro_f1", "macro_recall", "accuracy", "batch_inference_ms"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    best_exp_id = str(comp_df.iloc[0]["experiment_id"])
    return comp_df, trained_candidates[best_exp_id]
