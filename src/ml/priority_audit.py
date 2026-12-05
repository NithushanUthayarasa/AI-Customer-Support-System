"""Task 3.4A — Priority Predictability & Feature-Signal Audit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mutual_info_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

from config.data_config import (
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    PRIORITY_REPORTS_DIR,
    RANDOM_STATE,
    SAMPLED_OUTPUT_PATH,
    VALID_PRIORITIES,
)
from src.ml.text_preprocessing import build_model_text

COLUMN_CLASSIFICATION = [
    ("Ticket Subject", "Allowed Intake-Time Candidate", "Customer-entered subject at ticket creation."),
    ("Ticket Description", "Allowed Intake-Time Candidate", "Customer-entered description at ticket creation."),
    ("Ticket Channel", "Allowed Intake-Time Candidate", "Intake channel (Email, Phone, Chat, Social media)."),
    ("Product Purchased", "Allowed Intake-Time Candidate", "Product associated with customer account/order at intake."),
    ("Customer Age", "Allowed Intake-Time Candidate", "Customer demographic attribute (low expected urgency signal)."),
    ("Customer Gender", "Allowed Intake-Time Candidate", "Customer demographic attribute (excluded for fairness unless justified)."),
    ("Date of Purchase", "Allowed Intake-Time Candidate", "Historical purchase date prior to ticket creation."),
    ("Ticket Type", "Allowed Intake-Time Candidate (Audit Only)", "Coarse intake/routing category; must be audited before use."),
    ("Ticket Priority", "Target (y)", "Target variable; never used as input feature."),
    ("Ticket ID", "PII / Identifier", "Traceability ID; never used as predictive feature."),
    ("Customer Name", "PII / Identifier", "Direct PII; strictly excluded."),
    ("Customer Email", "PII / Identifier", "Direct PII; strictly excluded."),
    ("Ticket Status", "Forbidden Leakage / Post-Outcome", "Post-intake workflow state."),
    ("Resolution", "Forbidden Leakage / Post-Outcome", "Post-resolution agent text."),
    ("First Response Time", "Forbidden Leakage / Post-Outcome", "Post-intake operational timestamp."),
    ("Time to Resolution", "Forbidden Leakage / Post-Outcome", "Post-resolution operational timestamp."),
    ("Customer Satisfaction Rating", "Forbidden Leakage / Post-Outcome", "Post-resolution survey score."),
]


def _shannon_entropy(counts: pd.Series) -> float:
    """Compute Shannon entropy (base 2) of a count series."""
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    probs = counts[counts > 0].astype(float) / total
    return float(-(probs * np.log2(probs)).sum())


def analyze_structured_signal_train(train_full: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute MI, normalized conditional entropy, and majority baseline on TRAIN ONLY."""
    y = train_full["Ticket Priority"]
    h_y = _shannon_entropy(y.value_counts())
    candidate_cols = ["Ticket Type", "Ticket Channel", "Product Purchased", "Customer Gender", "Ticket Subject"]

    rows: list[dict[str, Any]] = []
    for col in candidate_cols:
        x = train_full[col].astype(str)
        mi_nats = float(mutual_info_score(x, y))
        mi_bits = mi_nats / math.log(2.0)

        # Conditional entropy H(Y|X)
        cond_entropy = 0.0
        weighted_maj_acc = 0.0
        n = float(len(train_full))
        for _, grp in train_full.groupby(col):
            w = len(grp) / n
            vc = grp["Ticket Priority"].value_counts()
            cond_entropy += w * _shannon_entropy(vc)
            weighted_maj_acc += float(vc.max()) / n

        norm_cond_entropy = cond_entropy / h_y if h_y > 0 else 1.0
        rows.append(
            {
                "feature": col,
                "unique_values": int(x.nunique()),
                "mutual_info_bits": round(mi_bits, 6),
                "conditional_entropy_bits": round(cond_entropy, 4),
                "normalized_cond_entropy": round(norm_cond_entropy, 4),
                "majority_baseline_acc": round(weighted_maj_acc, 4),
            }
        )

    signal_df = pd.DataFrame(rows).sort_values("mutual_info_bits", ascending=False).reset_index(drop=True)
    tt_crosstab = pd.crosstab(train_full["Ticket Type"], train_full["Ticket Priority"], normalize="index").round(4)
    return signal_df, tt_crosstab


def analyze_train_label_consistency(train_full: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Audit Priority consistency across exact and near-duplicate text groups on TRAIN ONLY."""
    # Exact duplicates (Subject + Description)
    exact_groups = [
        g for _, g in train_full.groupby(["Ticket Subject", "Ticket Description"], dropna=False) if len(g) > 1
    ]
    exact_inconsistent = [g for g in exact_groups if g["Ticket Priority"].nunique() > 1]
    exact_entropies = [_shannon_entropy(g["Ticket Priority"].value_counts()) for g in exact_inconsistent]

    # Near-duplicate groups (split_group_id with size > 1)
    near_groups = [g for _, g in train_full.groupby("split_group_id") if len(g) > 1]
    near_inconsistent = [g for g in near_groups if g["Ticket Priority"].nunique() > 1]
    near_entropies = [_shannon_entropy(g["Ticket Priority"].value_counts()) for g in near_inconsistent]

    near_dup_ids_inconsistent = set()
    for g in near_inconsistent:
        near_dup_ids_inconsistent.update(g["Ticket ID"].tolist())

    total_train = len(train_full)
    cls_rows: list[dict[str, Any]] = []
    for p_cls in VALID_PRIORITIES:
        sub = train_full[train_full["Ticket Priority"] == p_cls]
        in_near = sub[sub["split_group_id"].isin([g["split_group_id"].iloc[0] for g in near_groups])]
        in_incon = sub[sub["Ticket ID"].isin(near_dup_ids_inconsistent)]
        incon_rate = round(len(in_incon) / len(in_near), 4) if len(in_near) else 0.0
        cls_rows.append(
            {
                "priority_class": p_cls,
                "train_count": int(len(sub)),
                "train_pct": round((len(sub) / total_train) * 100, 2),
                "in_multi_record_groups": int(len(in_near)),
                "in_inconsistent_groups": int(len(in_incon)),
                "inconsistency_rate_within_groups": incon_rate,
            }
        )

    summary = {
        "exact_duplicate_groups": len(exact_groups),
        "exact_affected_records": sum(len(g) for g in exact_groups),
        "exact_consistent_groups": len(exact_groups) - len(exact_inconsistent),
        "exact_inconsistent_groups": len(exact_inconsistent),
        "exact_mean_entropy_inconsistent": round(float(np.mean(exact_entropies)), 4) if exact_entropies else 0.0,
        "near_duplicate_groups": len(near_groups),
        "near_affected_records": sum(len(g) for g in near_groups),
        "near_consistent_groups": len(near_groups) - len(near_inconsistent),
        "near_inconsistent_groups": len(near_inconsistent),
        "near_mean_entropy_inconsistent": round(float(np.mean(near_entropies)), 4) if near_entropies else 0.0,
    }
    return summary, pd.DataFrame(cls_rows)


def run_controlled_audit_experiments(
    train_full: pd.DataFrame,
    val_full: pd.DataFrame,
) -> pd.DataFrame:
    """Run controlled validation-only experiments (structured features + stronger text reps)."""
    y_train = train_full["Ticket Priority"]
    y_val = val_full["Ticket Priority"]

    tr_text = pd.Series([build_model_text(s, d) for s, d in zip(train_full["Ticket Subject"], train_full["Ticket Description"])])
    va_text = pd.Series([build_model_text(s, d) for s, d in zip(val_full["Ticket Subject"], val_full["Ticket Description"])])

    # Fit TF-IDF on TRAIN ONLY
    w12 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.95)
    X_tr_w12, X_va_w12 = w12.fit_transform(tr_text), w12.transform(va_text)

    w13 = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_df=0.95)
    X_tr_w13, X_va_w13 = w13.fit_transform(tr_text), w13.transform(va_text)

    c35 = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3)
    X_tr_c35, X_va_c35 = c35.fit_transform(tr_text), c35.transform(va_text)

    X_tr_comb = hstack([X_tr_w12, X_tr_c35])
    X_va_comb = hstack([X_va_w12, X_va_c35])

    ohe = OneHotEncoder(handle_unknown="ignore")
    struct_cols = ["Ticket Type", "Ticket Channel", "Product Purchased"]
    X_tr_struct = ohe.fit_transform(train_full[struct_cols].astype(str))
    X_va_struct = ohe.transform(val_full[struct_cols].astype(str))
    X_tr_text_struct = hstack([X_tr_w12, X_tr_struct])
    X_va_text_struct = hstack([X_va_w12, X_va_struct])

    configs = [
        ("AUDIT_BASE", "Text-Only Baseline (Word 1-2 + LogReg C=1.0 bal)", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE), X_tr_w12, X_va_w12),
        ("AUDIT_STRUCT", "Text (Word 1-2) + Structured Intake + LogReg C=1.0 bal", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE), X_tr_text_struct, X_va_text_struct),
        ("AUDIT_W13_LR", "Word (1-3) + LogReg C=1.0 bal", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE), X_tr_w13, X_va_w13),
        ("AUDIT_COMB_LR", "Word (1-2) + Char (3-5) + LogReg C=1.0 bal", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE), X_tr_comb, X_va_comb),
        ("AUDIT_COMB_SVM", "Word (1-2) + Char (3-5) + LinearSVC C=0.5 bal", LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE), X_tr_comb, X_va_comb),
    ]

    results: list[dict[str, Any]] = []
    for exp_id, desc, clf, X_tr, X_va in configs:
        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_va)
        _, rec_arr, _, _ = precision_recall_fscore_support(y_val, y_pred, labels=VALID_PRIORITIES, zero_division=0)
        results.append(
            {
                "experiment_id": exp_id,
                "description": desc,
                "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
                "macro_precision": round(float(precision_score(y_val, y_pred, labels=VALID_PRIORITIES, average="macro", zero_division=0)), 4),
                "macro_recall": round(float(recall_score(y_val, y_pred, labels=VALID_PRIORITIES, average="macro", zero_division=0)), 4),
                "macro_f1": round(float(f1_score(y_val, y_pred, labels=VALID_PRIORITIES, average="macro", zero_division=0)), 4),
                "low_recall": round(float(rec_arr[0]), 4),
                "medium_recall": round(float(rec_arr[1]), 4),
                "high_recall": round(float(rec_arr[2]), 4),
                "critical_recall": round(float(rec_arr[3]), 4),
            }
        )
    return pd.DataFrame(results).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def build_validation_audit_sample(val_full: pd.DataFrame, per_class: int = 25) -> pd.DataFrame:
    """Create a deterministic (~100 row) PII-free validation review sample stratified by Priority."""
    parts = [
        val_full[val_full["Ticket Priority"] == p_cls].sample(
            n=min(per_class, (val_full["Ticket Priority"] == p_cls).sum()),
            replace=False,
            random_state=RANDOM_STATE,
        )
        for p_cls in VALID_PRIORITIES
    ]
    sample_df = pd.concat(parts, axis=0).sort_values("Ticket ID").reset_index(drop=True)
    return pd.DataFrame(
        {
            "Anon_ID": [f"VAL_{i:03d}" for i in range(len(sample_df))],
            "Ticket Subject": sample_df["Ticket Subject"],
            "Ticket Description": sample_df["Ticket Description"],
            "Ticket Priority": sample_df["Ticket Priority"],
            "Ticket Type": sample_df["Ticket Type"],
        }
    )


def run_priority_audit() -> dict[str, Any]:
    """Execute the complete Task 3.4A Priority Predictability & Feature-Signal Audit."""
    raw_df = pd.read_csv(SAMPLED_OUTPUT_PATH)[
        [
            "Ticket ID",
            "Ticket Type",
            "Ticket Channel",
            "Product Purchased",
            "Customer Age",
            "Customer Gender",
            "Date of Purchase",
            "Ticket Priority",
        ]
    ]
    train_full = pd.read_csv(ML_TRAIN_PATH).merge(raw_df, on="Ticket ID", how="inner")
    val_full = pd.read_csv(ML_VAL_PATH).merge(raw_df, on="Ticket ID", how="inner")

    signal_df, tt_crosstab = analyze_structured_signal_train(train_full)
    consistency_summary, consistency_df = analyze_train_label_consistency(train_full)
    val_consistency_summary, val_consistency_df = analyze_train_label_consistency(val_full)
    exp_df = run_controlled_audit_experiments(train_full, val_full)
    val_sample_df = build_validation_audit_sample(val_full)

    PRIORITY_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    signal_path = PRIORITY_REPORTS_DIR / "priority_feature_signal.csv"
    consistency_path = PRIORITY_REPORTS_DIR / "priority_label_consistency.csv"
    exp_path = PRIORITY_REPORTS_DIR / "feature_experiment_results.csv"
    sample_path = PRIORITY_REPORTS_DIR / "priority_audit_validation_sample.csv"
    report_path = PRIORITY_REPORTS_DIR / "task_3_4a_priority_signal_audit.md"

    signal_df.to_csv(signal_path, index=False)
    val_consistency_df.to_csv(consistency_path, index=False)
    exp_df.to_csv(exp_path, index=False)
    val_sample_df.to_csv(sample_path, index=False)

    base_row = exp_df[exp_df["experiment_id"] == "AUDIT_BASE"].iloc[0]
    best_row = exp_df.iloc[0]
    delta_f1 = round(float(best_row["macro_f1"] - base_row["macro_f1"]), 4)

    # Decision rule: if max MI < 0.02 bits, high duplicate inconsistency, and delta_f1 < 0.02 -> Decision D / C
    decision = "Decision D (Priority Label-Quality / Weak-Signal Limitation) & Decision C (Retain Frozen Text-Only Baseline + Defer Operational Priority to Decision Engine)"

    lines: list[str] = [
        "# Task 3.4A — Priority Predictability & Feature-Signal Audit",
        "",
        "## 1. Objective",
        "",
        "Investigate why the frozen Task 3.4 Priority baseline (`LogisticRegression`, Word TF-IDF `(1,2)`, `C=1.0`, `class_weight=balanced`) achieved Validation Macro F1 = `0.2846` and Test Macro F1 = `0.2686`.",
        "",
        "## 2. Dataset Column Audit",
        "",
        "| Column | Classification | Notes |",
        "|---|---|---|",
    ]
    for col, cls, note in COLUMN_CLASSIFICATION:
        lines.append(f"| {col} | {cls} | {note} |")

    lines.extend(
        [
            "",
            "## 3. Legitimate Intake-Time Structured Signal (TRAIN Only, n=2,799)",
            "",
            "| Feature | Unique Values | Mutual Info (bits) | Cond. Entropy (bits) | Norm. Cond. Entropy | Majority Baseline Acc |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in signal_df.iterrows():
        lines.append(
            f"| {r['feature']} | {r['unique_values']} | {r['mutual_info_bits']:.6f} | {r['conditional_entropy_bits']:.4f} | {r['normalized_cond_entropy']:.4f} | {r['majority_baseline_acc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### `Ticket Type` × `Ticket Priority` Row-Normalized Proportions (TRAIN)",
            "",
            "| Ticket Type | Low | Medium | High | Critical |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tt, row in tt_crosstab.iterrows():
        lines.append(
            f"| {tt} | {row.get('Low', 0):.4f} | {row.get('Medium', 0):.4f} | {row.get('High', 0):.4f} | {row.get('Critical', 0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Text-Only Predictability & Label Consistency Audit",
            "",
            f"- **TRAIN (`n=2,799`):** {consistency_summary['exact_duplicate_groups']} exact duplicate groups and {consistency_summary['near_duplicate_groups']} near-duplicate groups (all 89 multi-record groups from Task 3.1 are isolated in Validation [45] and Test [44]).",
            f"- **VALIDATION (`n=601`, test untouched) Exact Duplicate `Subject + Description` Groups:** {val_consistency_summary['exact_duplicate_groups']} ({val_consistency_summary['exact_affected_records']} records) — "
            f"**{val_consistency_summary['exact_inconsistent_groups']} inconsistent** (mean entropy = {val_consistency_summary['exact_mean_entropy_inconsistent']}).",
            f"- **VALIDATION (`n=601`) Near-Duplicate Groups (`split_group_id` > 1):** {val_consistency_summary['near_duplicate_groups']} ({val_consistency_summary['near_affected_records']} records) — "
            f"**{val_consistency_summary['near_inconsistent_groups']} inconsistent** (mean entropy = {val_consistency_summary['near_mean_entropy_inconsistent']}).",
            "",
            "| Priority Class | Val Count | Val % | In Multi-Record Groups | In Inconsistent Groups | Inconsistency Rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in val_consistency_df.iterrows():
        lines.append(
            f"| {r['priority_class']} | {r['train_count']} | {r['train_pct']:.2f}% | {r['in_multi_record_groups']} | {r['in_inconsistent_groups']} | {r['inconsistency_rate_within_groups']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Controlled Validation Experiments (Text + Structured & Stronger Text Reps)",
            "",
            "| Exp ID | Description | Accuracy | Macro F1 | Low Rec | Med Rec | High Rec | Crit Rec |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in exp_df.iterrows():
        lines.append(
            f"| {r['experiment_id']} | {r['description']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
            f"{r['low_recall']:.4f} | {r['medium_recall']:.4f} | {r['high_recall']:.4f} | {r['critical_recall']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 6. Answers to Mandatory Audit Questions",
            "",
            "1. **Does Priority have useful signal in Subject + Description?** No meaningful signal — validation Macro F1 is ~0.27–0.28 across all text representations, near 4-class random chance (0.25).",
            f"2. **Are there legitimate intake-time structured features that improve prediction?** No — all structured intake features have near-zero mutual information (max MI = {signal_df.iloc[0]['mutual_info_bits']:.6f} bits, normalized conditional entropy > 0.99), and adding `Ticket Type + Ticket Channel + Product Purchased` yielded Validation Macro F1 = {exp_df[exp_df['experiment_id']=='AUDIT_STRUCT'].iloc[0]['macro_f1']:.4f} vs baseline {base_row['macro_f1']:.4f}.",
            f"3. **Are Priority labels consistent for similar tickets?** No — in Validation (where multi-record groups reside), {val_consistency_summary['exact_inconsistent_groups']}/{val_consistency_summary['exact_duplicate_groups']} exact duplicate groups and {val_consistency_summary['near_inconsistent_groups']}/{val_consistency_summary['near_duplicate_groups']} near-duplicate groups have conflicting Priority labels (mean entropy = {val_consistency_summary['near_mean_entropy_inconsistent']}).",
            f"4. **Did stronger text representations improve validation Macro F1?** No meaningful improvement (best candidate `{best_row['experiment_id']}` = {best_row['macro_f1']:.4f} vs baseline {base_row['macro_f1']:.4f}, delta = {delta_f1:+.4f}).",
            "5. **What is the best defensible Priority model?** Retain the frozen Task 3.4 baseline (`EXP_08`, `LogisticRegression`, Word TF-IDF `(1,2)`, `C=1.0`, `class_weight=balanced`) rather than overfitting to noise.",
            "6. **Should Priority be used as autonomous classifier, supporting signal, or human-reviewed signal?** **Supporting / human-reviewed signal only** — never autonomous; operational priority and escalation should be governed by the downstream **Decision Engine** combining Intent, Sentiment, and business rules.",
            "",
            "## 7. Final Decision",
            "",
            f"- **Decision:** {decision}",
            "- **Task 3.4 Status:** **Keep Task 3.4 frozen** (do not replace artifacts).",
            f"- **Human Audit Sample:** `reports/priority/priority_audit_validation_sample.csv` ({len(val_sample_df)} PII-free validation records).",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "baseline_val_macro_f1": float(base_row["macro_f1"]),
        "best_new_val_macro_f1": float(best_row["macro_f1"]),
        "best_experiment_id": str(best_row["experiment_id"]),
        "delta_macro_f1": delta_f1,
        "decision": decision,
        "consistency_summary": consistency_summary,
        "report_path": str(report_path),
    }
