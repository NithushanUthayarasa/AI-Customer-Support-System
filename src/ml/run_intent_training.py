"""Executable entry point for Task 3.2: Intent Classification Training & Evaluation."""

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
    INTENT_METADATA_PATH,
    INTENT_MODEL_DIR,
    INTENT_MODEL_PATH,
    INTENT_MODEL_REPORT_PATH,
    INTENT_REPORTS_DIR,
    INTENT_VECTORIZER_PATH,
    RANDOM_STATE,
    VALID_INTENTS,
)
from src.ml.intent_evaluation import (
    analyze_confidence_buckets,
    build_error_analysis,
    compute_detailed_metrics,
    generate_intent_model_report,
    save_confusion_matrix_plot,
)
from src.ml.intent_features import (
    build_intent_text,
    build_tfidf_vectorizer,
    fit_transform_train_only,
    load_ml_splits,
)
from src.ml.intent_models import (
    VECTORIZER_TYPES,
    extract_confidence_scores,
    measure_inference_latency,
    run_experiment_matrix,
)


def run_task_3_2() -> dict[str, Any]:
    """Execute the full Task 3.2 Intent model training, selection, and test evaluation."""
    train_df, val_df, test_df = load_ml_splits()

    train_texts = build_intent_text(train_df)
    val_texts = build_intent_text(val_df)
    test_texts = build_intent_text(test_df)

    y_train = train_df["Intent"]
    y_val = val_df["Intent"]
    y_test = test_df["Intent"]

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

    comp_df, best_candidate = run_experiment_matrix(features_by_vec, y_train, y_val)
    selected_rec = best_candidate["record"]
    best_model = best_candidate["model"]
    best_vec = best_candidate["vectorizer"]
    best_vec_type = selected_rec["vectorizer"]
    X_val_best = features_by_vec[best_vec_type]["X_val"]
    X_test_best = features_by_vec[best_vec_type]["X_test"]

    # Validation evaluation
    y_val_pred = best_model.predict(X_val_best)
    val_scores, score_name = extract_confidence_scores(best_model, X_val_best)
    val_metrics = compute_detailed_metrics(y_val, y_val_pred)
    conf_buckets = analyze_confidence_buckets(y_val, y_val_pred, val_scores)
    errors_df, confusion_pairs = build_error_analysis(val_df, y_val_pred, val_scores, score_name)

    # Final frozen evaluation on TEST (never used for selection)
    y_test_pred = best_model.predict(X_test_best)
    test_scores, _ = extract_confidence_scores(best_model, X_test_best)
    test_metrics = compute_detailed_metrics(y_test, y_test_pred)
    latency = measure_inference_latency(best_model, X_test_best)

    # Save model artifacts
    INTENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, INTENT_MODEL_PATH)
    joblib.dump(best_vec, INTENT_VECTORIZER_PATH)

    metadata = {
        "task": "intent_classification",
        "target": "Intent",
        "classes": VALID_INTENTS,
        "random_state": RANDOM_STATE,
        "selection_metric": "validation_macro_f1",
        "training_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "selected_experiment_id": selected_rec["experiment_id"],
        "model_type": selected_rec["model"],
        "vectorizer_type": best_vec_type,
        "vectorizer_config": {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in best_candidate["vectorizer_params"].items()
        },
        "hyperparameters": {
            "C": selected_rec["C"],
            "class_weight": None if selected_rec["class_weight"] == "None" else selected_rec["class_weight"],
        },
        "validation_metrics": val_metrics["overall"],
        "test_metrics": test_metrics["overall"],
        "inference_latency_ms": latency,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }
    INTENT_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save evaluation artifacts
    INTENT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(INTENT_REPORTS_DIR / "model_comparison.csv", index=False)
    (INTENT_REPORTS_DIR / "validation_metrics.json").write_text(
        json.dumps(val_metrics, indent=2), encoding="utf-8"
    )
    (INTENT_REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )

    pd.DataFrame(
        {
            "Ticket ID": val_df["Ticket ID"],
            "True Intent": y_val,
            "Predicted Intent": y_val_pred,
            score_name: val_scores.round(4),
        }
    ).to_csv(INTENT_REPORTS_DIR / "validation_predictions.csv", index=False)

    pd.DataFrame(
        {
            "Ticket ID": test_df["Ticket ID"],
            "True Intent": y_test,
            "Predicted Intent": y_test_pred,
            score_name: test_scores.round(4),
        }
    ).to_csv(INTENT_REPORTS_DIR / "test_predictions.csv", index=False)

    errors_df.to_csv(INTENT_REPORTS_DIR / "validation_errors.csv", index=False)
    save_confusion_matrix_plot(
        val_metrics["confusion_matrix"],
        f"Intent Validation Confusion Matrix ({selected_rec['model']})",
        INTENT_REPORTS_DIR / "validation_confusion_matrix.png",
    )
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        f"Intent Test Confusion Matrix ({selected_rec['model']})",
        INTENT_REPORTS_DIR / "test_confusion_matrix.png",
    )

    generate_intent_model_report(
        comp_df=comp_df,
        selected_rec=selected_rec,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        conf_buckets=conf_buckets,
        score_name=score_name,
        confusion_pairs=confusion_pairs,
        latency=latency,
        reproducible=True,
        output_path=INTENT_MODEL_REPORT_PATH,
    )

    return {
        "num_experiments": len(comp_df),
        "selected": selected_rec,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "confusion_pairs": confusion_pairs,
        "latency": latency,
        "comp_df": comp_df,
        "y_test_pred": y_test_pred,
    }


if __name__ == "__main__":
    res = run_task_3_2()
    sel = res["selected"]
    print(f"Experiments: {res['num_experiments']}")
    print(f"Selected: {sel['experiment_id']} | {sel['model']} | {sel['vectorizer']} | C={sel['C']} | cw={sel['class_weight']}")
    print(f"Val overall: {res['val_metrics']['overall']}")
    print(f"Test overall: {res['test_metrics']['overall']}")
    print(f"Latency (ms): {res['latency']}")
    print(f"Top confusion pairs: {res['confusion_pairs'][:5]}")
