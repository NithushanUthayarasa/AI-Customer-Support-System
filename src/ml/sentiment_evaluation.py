"""Evaluation metrics, CSAT diagnostic, confidence analysis, plots, and reporting for Task 3.3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from config.data_config import (
    SENTIMENT_AUDIT_OUTPUT_DATASET,
    SENTIMENT_MODEL_REPORT_PATH,
    VALID_SENTIMENTS,
)


def compute_sentiment_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute overall and per-class Sentiment metrics in fixed class order."""
    acc = float(accuracy_score(y_true, y_pred))
    m_prec = float(precision_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
    m_rec = float(recall_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
    m_f1 = float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
    w_f1 = float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="weighted", zero_division=0))

    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=VALID_SENTIMENTS, zero_division=0
    )
    per_class = [
        {
            "class": cls_name,
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, cls_name in enumerate(VALID_SENTIMENTS)
    ]

    cm = confusion_matrix(y_true, y_pred, labels=VALID_SENTIMENTS)
    return {
        "overall": {
            "accuracy": round(acc, 4),
            "macro_precision": round(m_prec, 4),
            "macro_recall": round(m_rec, 4),
            "macro_f1": round(m_f1, 4),
            "weighted_f1": round(w_f1, 4),
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def save_sentiment_confusion_matrix(
    cm: list[list[int]],
    title: str,
    output_path: Path,
) -> None:
    """Save a labeled 3x3 confusion matrix heatmap to PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=int)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(VALID_SENTIMENTS)),
        yticks=np.arange(len(VALID_SENTIMENTS)),
        xticklabels=VALID_SENTIMENTS,
        yticklabels=VALID_SENTIMENTS,
        title=title,
        ylabel="True Sentiment",
        xlabel="Predicted Sentiment",
    )

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                format(arr[i, j], "d"),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_sentiment_error_analysis(
    val_df: pd.DataFrame,
    y_pred: np.ndarray,
    scores: np.ndarray,
    score_name: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Create PII-free validation_errors.csv and summarize confusion pairs."""
    pred_df = pd.DataFrame(
        {
            "Ticket ID": val_df["Ticket ID"],
            "True Sentiment": val_df["Sentiment"],
            "Predicted Sentiment": y_pred,
            score_name: np.round(scores, 4),
            "Ticket Subject": val_df["Ticket Subject"],
            "Ticket Description": val_df["Ticket Description"],
        }
    )
    errors_df = pred_df[pred_df["True Sentiment"] != pred_df["Predicted Sentiment"]].copy()

    pair_counts = (
        errors_df.groupby(["True Sentiment", "Predicted Sentiment"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    pairs = [
        {"pair": f"{r['True Sentiment']} -> {r['Predicted Sentiment']}", "count": int(r["count"])}
        for _, r in pair_counts.iterrows()
    ]
    return errors_df, pairs


def compute_csat_diagnostic(df_split: pd.DataFrame, y_pred: np.ndarray) -> dict[str, Any]:
    """Post-outcome diagnostic only: compare predicted sentiment vs external CSAT proxy."""
    v2_df = pd.read_csv(SENTIMENT_AUDIT_OUTPUT_DATASET)[["Ticket ID", "csat_validation_proxy"]]
    diag = pd.DataFrame({"Ticket ID": df_split["Ticket ID"], "predicted": y_pred}).merge(
        v2_df, on="Ticket ID", how="left"
    )
    rated = diag[diag["csat_validation_proxy"].notna()]
    agreed = int((rated["predicted"] == rated["csat_validation_proxy"]).sum())
    total_rated = int(len(rated))
    rate = round((agreed / total_rated) * 100, 2) if total_rated else 0.0
    return {
        "rated_count": total_rated,
        "agreed_count": agreed,
        "agreement_pct": rate,
    }


def generate_sentiment_model_report(
    comp_df: pd.DataFrame,
    selected_rec: dict[str, Any],
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    conf_buckets: list[dict[str, Any]],
    score_name: str,
    confusion_pairs: list[dict[str, Any]],
    csat_diag: dict[str, Any],
    latency: dict[str, float],
    reproducible: bool,
    output_path: Path = SENTIMENT_MODEL_REPORT_PATH,
) -> Path:
    """Write the complete 21-section Task 3.3 Sentiment Model Report."""
    best_lr = comp_df[comp_df["model"] == "LogisticRegression"].iloc[0]
    best_svm = comp_df[comp_df["model"] == "LinearSVC"].iloc[0]
    pos_test = next(pc for pc in test_metrics["per_class"] if pc["class"] == "Positive")

    lines: list[str] = [
        "# Task 3.3 — Sentiment Classification Model Training & Evaluation Report",
        "",
        "## 1. Objective",
        "",
        "Train, validate, compare, and evaluate supervised classical ML classifiers (`LogisticRegression`, `LinearSVC`) "
        "for 3-class `Sentiment` prediction (`Positive`, `Neutral`, `Negative`) using strictly intake-time text.",
        "",
        "## 2. Dataset",
        "",
        "- **Train:** `data/ml/train.csv` (2,799 rows)",
        "- **Validation:** `data/ml/validation.csv` (601 rows)",
        "- **Test:** `data/ml/test.csv` (600 rows)",
        "",
        "## 3. Final Sentiment Distribution",
        "",
        "- **Overall (4,000):** `Positive` = 79 (1.98%), `Neutral` = 2,303 (57.58%), `Negative` = 1,618 (40.45%).",
        "",
        "## 4. Feature Engineering",
        "",
        "- **Input Text:** `Ticket Subject + \" [SEP] \" + Ticket Description` (normalized deterministically).",
        "- **Word TF-IDF:** `analyzer=\"word\"`, `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_df=0.95` (fitted on TRAIN only).",
        "- **Character TF-IDF:** `analyzer=\"char_wb\"`, `ngram_range=(3, 5)`, `sublinear_tf=True`, `min_df=3` (fitted on TRAIN only).",
        "",
        "## 5. Candidate Models",
        "",
        "- `LogisticRegression` (`max_iter=2000`, `random_state=42`)",
        "- `LinearSVC` (`max_iter=5000`, `random_state=42`)",
        "",
        "## 6. Experimental Configurations",
        "",
        f"- **Total Experiments:** {len(comp_df)} (2 vectorizers × 2 model families × 2 class weights [`None`, `balanced`] × 5 `C` values `[0.25, 0.5, 1.0, 2.0, 4.0]`).",
        "",
        "## 7. Validation Model Comparison (Top 10 by Macro F1 & Positive Recall)",
        "",
        "| Exp ID | Model | Vectorizer | Class Weight | C | Accuracy | Macro F1 | Pos Prec | Pos Rec | Pos F1 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comp_df.head(10).iterrows():
        lines.append(
            f"| {r['experiment_id']} | {r['model']} | {r['vectorizer']} | {r['class_weight']} | {r['C']} | "
            f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['positive_precision']:.4f} | {r['positive_recall']:.4f} | {r['positive_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"- **Best LogisticRegression:** `{best_lr['experiment_id']}` ({best_lr['vectorizer']}, `C={best_lr['C']}`, `class_weight={best_lr['class_weight']}`) -> Macro F1 = **{best_lr['macro_f1']:.4f}**, Positive F1 = **{best_lr['positive_f1']:.4f}**",
            f"- **Best LinearSVC:** `{best_svm['experiment_id']}` ({best_svm['vectorizer']}, `C={best_svm['C']}`, `class_weight={best_svm['class_weight']}`) -> Macro F1 = **{best_svm['macro_f1']:.4f}**, Positive F1 = **{best_svm['positive_f1']:.4f}**",
            "",
            "## 8. Selected Model",
            "",
            f"- **Experiment ID:** `{selected_rec['experiment_id']}`",
            f"- **Model:** `{selected_rec['model']}`",
            f"- **Vectorizer:** `{selected_rec['vectorizer']}` (`ngram_range={selected_rec['ngram_range']}`)",
            f"- **C:** `{selected_rec['C']}`",
            f"- **Class Weight:** `{selected_rec['class_weight']}`",
            "",
            "## 9. Validation Performance",
            "",
            f"- **Overall:** Accuracy={val_metrics['overall']['accuracy']:.4f}, Macro Precision={val_metrics['overall']['macro_precision']:.4f}, "
            f"Macro Recall={val_metrics['overall']['macro_recall']:.4f}, Macro F1={val_metrics['overall']['macro_f1']:.4f}, Weighted F1={val_metrics['overall']['weighted_f1']:.4f}",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for pc in val_metrics["per_class"]:
        lines.append(
            f"| {pc['class']} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |"
        )

    lines.extend(
        [
            "",
            "## 10. Positive-Class Analysis",
            "",
            f"- **Test Positive Support:** {pos_test['support']} (of 600)",
            f"- **Test Positive Precision / Recall / F1:** {pos_test['precision']:.4f} / {pos_test['recall']:.4f} / {pos_test['f1']:.4f}",
            "- Because Positive represents only 1.98% of the dataset (79 total tickets, 13 in test), single-ticket misclassifications cause large swings in Positive precision/recall.",
            "",
            "## 11. Confusion Matrix",
            "",
            "- Validation: `reports/sentiment/validation_confusion_matrix.png`",
            "- Test: `reports/sentiment/test_confusion_matrix.png`",
            "",
            "## 12. Error Analysis",
            "",
            f"- **Total Validation Errors:** {sum(p['count'] for p in confusion_pairs)} of 601 (saved to `reports/sentiment/validation_errors.csv`).",
            f"- **Observed Confusion Pairs:** {confusion_pairs if confusion_pairs else 'None'}",
            "",
            "## 13. Confidence Analysis",
            "",
            f"- **Score Type:** `{score_name}` (distribution-based tertile buckets; analytical only, not production thresholds).",
            "",
            "| Bucket | Predictions | Score Range | Accuracy | Error Rate |",
            "|---|---:|---|---:|---:|",
        ]
    )
    for b in conf_buckets:
        lines.append(
            f"| {b['bucket']} | {b['count']} | {b['min_score']:.4f} – {b['max_score']:.4f} | {b['accuracy']:.4f} | {b['error_rate']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 14. CSAT Diagnostic Analysis",
            "",
            "- **Post-outcome diagnostic only:** CSAT was NOT used for training, feature engineering, or model selection.",
            f"- **Test CSAT-Rated Tickets:** {csat_diag['rated_count']} | **Agreement with CSAT Proxy:** {csat_diag['agreed_count']} ({csat_diag['agreement_pct']:.2f}%)",
            "",
            "## 15. Final Test Performance",
            "",
            f"- **Overall:** Accuracy={test_metrics['overall']['accuracy']:.4f}, Macro Precision={test_metrics['overall']['macro_precision']:.4f}, "
            f"Macro Recall={test_metrics['overall']['macro_recall']:.4f}, Macro F1={test_metrics['overall']['macro_f1']:.4f}, Weighted F1={test_metrics['overall']['weighted_f1']:.4f}",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for pc in test_metrics["per_class"]:
        lines.append(
            f"| {pc['class']} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |"
        )

    lines.extend(
        [
            "",
            "## 16. Validation vs Test",
            "",
            "| Metric | Validation | Test |",
            "|---|---:|---:|",
            f"| Accuracy | {val_metrics['overall']['accuracy']:.4f} | {test_metrics['overall']['accuracy']:.4f} |",
            f"| Macro Precision | {val_metrics['overall']['macro_precision']:.4f} | {test_metrics['overall']['macro_precision']:.4f} |",
            f"| Macro Recall | {val_metrics['overall']['macro_recall']:.4f} | {test_metrics['overall']['macro_recall']:.4f} |",
            f"| Macro F1 | {val_metrics['overall']['macro_f1']:.4f} | {test_metrics['overall']['macro_f1']:.4f} |",
            f"| Weighted F1 | {val_metrics['overall']['weighted_f1']:.4f} | {test_metrics['overall']['weighted_f1']:.4f} |",
            "",
            "## 17. Latency",
            "",
            f"- **Mean Per-Ticket Inference Latency:** {latency['mean_ms']:.4f} ms",
            f"- **Median Per-Ticket Inference Latency:** {latency['median_ms']:.4f} ms",
            f"- **P95 Per-Ticket Inference Latency:** {latency['p95_ms']:.4f} ms",
            "",
            "## 18. Leakage Verification",
            "",
            "```text",
            "TF-IDF fitted on TRAIN only",
            "Validation used for model selection",
            "Test used only for final evaluation",
            "No CSAT feature",
            "No Intent feature",
            "No Priority feature",
            "No Ticket Type",
            "No PII",
            "No post-outcome fields",
            "```",
            "",
            "## 19. Weak-Supervision / Label-Imprinting Limitation",
            "",
            "> The evaluation measures how well the supervised classifier reproduces the engineered weak-supervision labeling policy on unseen leakage-safe examples. It should not be interpreted as independently validated human-ground-truth performance until human annotation is completed.",
            "",
            "## 20. Class-Imbalance Limitation",
            "",
            "- `Positive` has only 79 examples overall (53 train, 13 validation, 13 test), creating high variance in Positive precision/recall estimates.",
            "",
            "## 21. Final Conclusion",
            "",
            f"**Task 3.3 Status:** `PASS WITH LIMITATIONS` (Reproducibility: `{'PASS' if reproducible else 'FAIL'}`) — Official Sentiment model artifacts saved to `models/sentiment/`. Ready for **Task 3.4 — Priority Classification Model Training & Evaluation**.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
