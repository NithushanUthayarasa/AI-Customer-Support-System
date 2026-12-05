"""Executable entry point for Task 3.4: Priority Classification Training & Evaluation."""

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
    LEAKAGE_COLUMNS,
    PII_COLUMNS,
    PRIORITY_METADATA_PATH,
    PRIORITY_MODEL_DIR,
    PRIORITY_MODEL_PATH,
    PRIORITY_MODEL_REPORT_PATH,
    PRIORITY_REPORTS_DIR,
    PRIORITY_VECTORIZER_PATH,
    RANDOM_STATE,
    VALID_PRIORITIES,
)
from src.ml.intent_evaluation import analyze_confidence_buckets
from src.ml.intent_features import build_tfidf_vectorizer, fit_transform_train_only
from src.ml.intent_models import (
    VECTORIZER_TYPES,
    extract_confidence_scores,
    measure_inference_latency,
)
from src.ml.priority_evaluation import (
    build_priority_error_analysis,
    compute_priority_metrics,
    generate_priority_model_report,
    save_priority_confusion_matrix,
)
from src.ml.priority_features import build_priority_text, load_priority_splits
from src.ml.priority_models import run_priority_experiment_matrix


def run_task_3_4() -> dict[str, Any]:
    """Execute the full Task 3.4 Priority training, selection, and test evaluation."""
    train_df, val_df, test_df = load_priority_splits()

    all_df = pd.concat([train_df, val_df, test_df], axis=0)
    priority_dist = {
        name: {c: int((sdf["Ticket Priority"] == c).sum()) for c in VALID_PRIORITIES}
        for name, sdf in [("overall", all_df), ("train", train_df), ("validation", val_df), ("test", test_df)]
    }

    train_texts = build_priority_text(train_df)
    val_texts = build_priority_text(val_df)
    test_texts = build_priority_text(test_df)

    y_train = train_df["Ticket Priority"]
    y_val = val_df["Ticket Priority"]
    y_test = test_df["Ticket Priority"]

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

    comp_df, best_candidate = run_priority_experiment_matrix(features_by_vec, y_train, y_val)
    selected_rec = best_candidate["record"]
    best_model = best_candidate["model"]
    best_vec = best_candidate["vectorizer"]
    best_vec_type = selected_rec["vectorizer"]
    X_val_best = features_by_vec[best_vec_type]["X_val"]
    X_test_best = features_by_vec[best_vec_type]["X_test"]

    # Validation evaluation
    y_val_pred = best_model.predict(X_val_best)
    val_scores, score_name = extract_confidence_scores(best_model, X_val_best)
    val_metrics = compute_priority_metrics(y_val, y_val_pred)
    conf_buckets = analyze_confidence_buckets(y_val, y_val_pred, val_scores)
    errors_df, confusion_pairs = build_priority_error_analysis(val_df, y_val_pred, val_scores, score_name)

    # Final frozen evaluation on TEST
    y_test_pred = best_model.predict(X_test_best)
    test_scores, _ = extract_confidence_scores(best_model, X_test_best)
    test_metrics = compute_priority_metrics(y_test, y_test_pred)
    latency = measure_inference_latency(best_model, X_test_best)

    # Save model artifacts
    PRIORITY_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, PRIORITY_MODEL_PATH)
    joblib.dump(best_vec, PRIORITY_VECTORIZER_PATH)

    metadata = {
        "task": "priority_classification",
        "target": "Ticket Priority",
        "label_provenance": "original_dataset_provided",
        "classes": VALID_PRIORITIES,
        "random_state": RANDOM_STATE,
        "selection_metric": "validation_macro_f1",
        "experiment_id": selected_rec["experiment_id"],
        "model_family": selected_rec["model"],
        "vectorizer_type": best_vec_type,
        "vectorizer_parameters": {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in best_candidate["vectorizer_params"].items()
        },
        "C": selected_rec["C"],
        "class_weight": None if selected_rec["class_weight"] == "None" else selected_rec["class_weight"],
        "training_row_count": int(len(train_df)),
        "validation_row_count": int(len(val_df)),
        "test_row_count": int(len(test_df)),
        "validation_metrics": val_metrics["overall"],
        "final_test_metrics": test_metrics["overall"],
        "inference_latency_ms": latency,
        "feature_policy": "Ticket Subject + [SEP] + Ticket Description (TF-IDF fit on train only)",
        "leakage_exclusions": sorted(set(LEAKAGE_COLUMNS) | set(PII_COLUMNS) | {"Intent", "Sentiment"}),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }
    PRIORITY_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save evaluation artifacts
    PRIORITY_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(PRIORITY_REPORTS_DIR / "experiment_results.csv", index=False)
    (PRIORITY_REPORTS_DIR / "validation_metrics.json").write_text(
        json.dumps(val_metrics, indent=2), encoding="utf-8"
    )
    (PRIORITY_REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    errors_df.to_csv(PRIORITY_REPORTS_DIR / "validation_errors.csv", index=False)
    save_priority_confusion_matrix(
        val_metrics["confusion_matrix"],
        f"Priority Validation Confusion Matrix ({selected_rec['model']})",
        PRIORITY_REPORTS_DIR / "validation_confusion_matrix.png",
    )
    save_priority_confusion_matrix(
        test_metrics["confusion_matrix"],
        f"Priority Test Confusion Matrix ({selected_rec['model']})",
        PRIORITY_REPORTS_DIR / "test_confusion_matrix.png",
    )

    generate_priority_model_report(
        priority_dist=priority_dist,
        comp_df=comp_df,
        selected_rec=selected_rec,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        conf_buckets=conf_buckets,
        score_name=score_name,
        confusion_pairs=confusion_pairs,
        latency=latency,
        reproducible=True,
        output_path=PRIORITY_MODEL_REPORT_PATH,
    )

    return {
        "num_experiments": len(comp_df),
        "selected": selected_rec,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "latency": latency,
        "comp_df": comp_df,
        "y_test_pred": y_test_pred,
    }


if __name__ == "__main__":
    res = run_task_3_4()
    sel = res["selected"]
    print(f"Experiments: {res['num_experiments']}")
    print(f"Selected: {sel['experiment_id']} | {sel['model']} | {sel['vectorizer']} | C={sel['C']} | cw={sel['class_weight']}")
    print(f"Val overall: {res['val_metrics']['overall']}")
    print(f"Test overall: {res['test_metrics']['overall']}")
    print(f"Test per-class: {res['test_metrics']['per_class']}")
    print(f"Latency (ms): {res['latency']}")
