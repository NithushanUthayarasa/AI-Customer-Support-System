"""Executable entry point for Task 3.3: Sentiment Classification Training & Evaluation."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    RANDOM_STATE,
    SENTIMENT_METADATA_PATH,
    SENTIMENT_MODEL_DIR,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_MODEL_REPORT_PATH,
    SENTIMENT_REPORTS_DIR,
    SENTIMENT_VECTORIZER_PATH,
    VALID_SENTIMENTS,
)
from src.ml.intent_evaluation import analyze_confidence_buckets
from src.ml.intent_features import build_tfidf_vectorizer, fit_transform_train_only
from src.ml.intent_models import (
    VECTORIZER_TYPES,
    extract_confidence_scores,
    measure_inference_latency,
)
from src.ml.sentiment_evaluation import (
    build_sentiment_error_analysis,
    compute_csat_diagnostic,
    compute_sentiment_metrics,
    generate_sentiment_model_report,
    save_sentiment_confusion_matrix,
)
from src.ml.sentiment_features import build_sentiment_text, load_sentiment_splits
from src.ml.sentiment_models import run_sentiment_experiment_matrix


def run_task_3_3() -> dict[str, Any]:
    """Execute the complete Task 3.3 Sentiment training, selection, and test evaluation."""
    train_df, val_df, test_df = load_sentiment_splits()

    train_texts = build_sentiment_text(train_df)
    val_texts = build_sentiment_text(val_df)
    test_texts = build_sentiment_text(test_df)

    y_train = train_df["Sentiment"]
    y_val = val_df["Sentiment"]
    y_test = test_df["Sentiment"]

    features_by_vec: dict[str, dict[str, Any]] = {}
    for vec_type in VECTORIZER_TYPES:
        vec, params = build_tfidf_vectorizer(vec_type)
        X_tr, X_va, X_te = fit_transform_train_only(vec, train_texts, val_texts, test_texts)
        features_by_vec[vec_type] = {
            "vectorizer": vec,
            "params": params,
            "X_train": X_tr,
            "X_val": X_va,
            "X_test": X_te,
        }

    comp_df, best_candidate = run_sentiment_experiment_matrix(features_by_vec, y_train, y_val)
    selected_rec = best_candidate["record"]
    best_model = best_candidate["model"]
    best_vec = best_candidate["vectorizer"]
    best_vec_type = selected_rec["vectorizer"]
    X_val_best = features_by_vec[best_vec_type]["X_val"]
    X_test_best = features_by_vec[best_vec_type]["X_test"]

    # Validation evaluation
    y_val_pred = best_model.predict(X_val_best)
    val_scores, score_name = extract_confidence_scores(best_model, X_val_best)
    val_metrics = compute_sentiment_metrics(y_val, y_val_pred)
    conf_buckets = analyze_confidence_buckets(y_val, y_val_pred, val_scores)
    errors_df, confusion_pairs = build_sentiment_error_analysis(val_df, y_val_pred, val_scores, score_name)

    # Final frozen evaluation on TEST
    y_test_pred = best_model.predict(X_test_best)
    test_scores, _ = extract_confidence_scores(best_model, X_test_best)
    test_metrics = compute_sentiment_metrics(y_test, y_test_pred)
    latency = measure_inference_latency(best_model, X_test_best)
    csat_diag = compute_csat_diagnostic(test_df, y_test_pred)

    # Save model artifacts
    SENTIMENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, SENTIMENT_MODEL_PATH)
    joblib.dump(best_vec, SENTIMENT_VECTORIZER_PATH)

    metadata = {
        "task": "sentiment_classification",
        "target": "Sentiment",
        "classes": VALID_SENTIMENTS,
        "random_state": RANDOM_STATE,
        "selection_metric": "validation_macro_f1_with_positive_recall",
        "selected_experiment_id": selected_rec["experiment_id"],
        "model_type": selected_rec["model"],
        "vectorizer_type": best_vec_type,
        "ngram_range": list(best_candidate["vectorizer_params"]["ngram_range"]),
        "C": selected_rec["C"],
        "class_weight": None if selected_rec["class_weight"] == "None" else selected_rec["class_weight"],
        "training_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "validation_metrics": val_metrics["overall"],
        "test_metrics": test_metrics["overall"],
        "inference_latency_ms": latency,
        "csat_diagnostic": csat_diag,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }
    SENTIMENT_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save evaluation artifacts
    SENTIMENT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(SENTIMENT_REPORTS_DIR / "model_comparison.csv", index=False)
    (SENTIMENT_REPORTS_DIR / "validation_metrics.json").write_text(
        json.dumps(val_metrics, indent=2), encoding="utf-8"
    )
    (SENTIMENT_REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )

    pd.DataFrame(
        {
            "Ticket ID": val_df["Ticket ID"],
            "True Sentiment": y_val,
            "Predicted Sentiment": y_val_pred,
            score_name: val_scores.round(4),
        }
    ).to_csv(SENTIMENT_REPORTS_DIR / "validation_predictions.csv", index=False)

    pd.DataFrame(
        {
            "Ticket ID": test_df["Ticket ID"],
            "True Sentiment": y_test,
            "Predicted Sentiment": y_test_pred,
            score_name: test_scores.round(4),
        }
    ).to_csv(SENTIMENT_REPORTS_DIR / "test_predictions.csv", index=False)

    errors_df.to_csv(SENTIMENT_REPORTS_DIR / "validation_errors.csv", index=False)
    save_sentiment_confusion_matrix(
        val_metrics["confusion_matrix"],
        f"Sentiment Validation Confusion Matrix ({selected_rec['model']})",
        SENTIMENT_REPORTS_DIR / "validation_confusion_matrix.png",
    )
    save_sentiment_confusion_matrix(
        test_metrics["confusion_matrix"],
        f"Sentiment Test Confusion Matrix ({selected_rec['model']})",
        SENTIMENT_REPORTS_DIR / "test_confusion_matrix.png",
    )

    generate_sentiment_model_report(
        comp_df=comp_df,
        selected_rec=selected_rec,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        conf_buckets=conf_buckets,
        score_name=score_name,
        confusion_pairs=confusion_pairs,
        csat_diag=csat_diag,
        latency=latency,
        reproducible=True,
        output_path=SENTIMENT_MODEL_REPORT_PATH,
    )

    return {
        "num_experiments": len(comp_df),
        "selected": selected_rec,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "confusion_pairs": confusion_pairs,
        "conf_buckets": conf_buckets,
        "csat_diag": csat_diag,
        "latency": latency,
        "comp_df": comp_df,
        "y_test_pred": y_test_pred,
    }


if __name__ == "__main__":
    res = run_task_3_3()
    sel = res["selected"]
    print(f"Experiments: {res['num_experiments']}")
    print(f"Selected: {sel['experiment_id']} | {sel['model']} | {sel['vectorizer']} | C={sel['C']} | cw={sel['class_weight']}")
    print(f"Val overall: {res['val_metrics']['overall']}")
    print(f"Test overall: {res['test_metrics']['overall']}")
    print(f"Test per-class: {res['test_metrics']['per_class']}")
    print(f"CSAT diagnostic: {res['csat_diag']}")
    print(f"Latency (ms): {res['latency']}")
