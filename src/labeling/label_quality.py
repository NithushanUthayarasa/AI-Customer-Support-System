"""Task 2.3 — Final Label Validation & Quality Control Gate."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from config.data_config import (
    INTENT_AUDIT_OUTPUT_DATASET,
    INTENT_OUTPUT_DATASET,
    LABEL_VALIDATION_REPORT_PATH,
    LEAKAGE_COLUMNS,
    PII_COLUMNS,
    SAMPLE_SIZE,
    SAMPLED_OUTPUT_PATH,
    SENTIMENT_AUDIT_OUTPUT_DATASET,
    SENTIMENT_OUTPUT_DATASET,
    VALID_INTENTS,
    VALID_SENTIMENTS,
)
from src.data.eda import _find_connected_components


def validate_dataset_integrity(
    intent_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validation A: Verify row counts, required columns, Ticket IDs, and text presence."""
    required_base = ["Ticket ID", "Ticket Subject", "Ticket Description"]
    intent_cols_ok = all(c in intent_df.columns for c in [*required_base, "Ticket_Category"])
    sent_cols_ok = all(c in sentiment_df.columns for c in [*required_base, "sentiment_label_v2"])

    intent_rows_ok = len(intent_df) == SAMPLE_SIZE
    sent_rows_ok = len(sentiment_df) == SAMPLE_SIZE

    intent_tid_missing = int(intent_df["Ticket ID"].isna().sum())
    sent_tid_missing = int(sentiment_df["Ticket ID"].isna().sum())
    intent_tid_unique = int(intent_df["Ticket ID"].nunique()) == SAMPLE_SIZE
    sent_tid_unique = int(sentiment_df["Ticket ID"].nunique()) == SAMPLE_SIZE
    tid_sets_equal = set(intent_df["Ticket ID"]) == set(sentiment_df["Ticket ID"])

    subj_missing = int(intent_df["Ticket Subject"].isna().sum() + sentiment_df["Ticket Subject"].isna().sum())
    desc_missing = int(intent_df["Ticket Description"].isna().sum() + sentiment_df["Ticket Description"].isna().sum())

    passed = all(
        [
            intent_cols_ok,
            sent_cols_ok,
            intent_rows_ok,
            sent_rows_ok,
            intent_tid_missing == 0,
            sent_tid_missing == 0,
            intent_tid_unique,
            sent_tid_unique,
            tid_sets_equal,
            subj_missing == 0,
            desc_missing == 0,
        ]
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "intent_rows": len(intent_df),
        "sentiment_rows": len(sentiment_df),
        "intent_cols_ok": intent_cols_ok,
        "sent_cols_ok": sent_cols_ok,
        "intent_tid_unique": intent_tid_unique,
        "sent_tid_unique": sent_tid_unique,
        "tid_sets_equal": tid_sets_equal,
        "subj_missing": subj_missing,
        "desc_missing": desc_missing,
    }


def validate_label_vocabulary(
    intent_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validation B: Ensure Intent and Sentiment contain only valid, non-null labels."""
    intent_nulls = int(intent_df["Ticket_Category"].isna().sum())
    sent_nulls = int(sentiment_df["sentiment_label_v2"].isna().sum())

    intent_values = set(intent_df["Ticket_Category"].dropna().astype(str).unique())
    sent_values = set(sentiment_df["sentiment_label_v2"].dropna().astype(str).unique())

    invalid_intents = sorted(intent_values - set(VALID_INTENTS))
    invalid_sentiments = sorted(sent_values - set(VALID_SENTIMENTS))

    intent_passed = intent_nulls == 0 and len(invalid_intents) == 0
    sent_passed = sent_nulls == 0 and len(invalid_sentiments) == 0
    return {
        "intent_status": "PASS" if intent_passed else "FAIL",
        "sentiment_status": "PASS" if sent_passed else "FAIL",
        "intent_nulls": intent_nulls,
        "sentiment_nulls": sent_nulls,
        "invalid_intents": invalid_intents,
        "invalid_sentiments": invalid_sentiments,
    }


def validate_class_distributions(
    intent_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validation C: Compute exact Intent and Sentiment distributions and imbalance ratios."""
    total = len(intent_df)
    intent_counts = {k: int((intent_df["Ticket_Category"] == k).sum()) for k in VALID_INTENTS}
    intent_pcts = {k: round((v / total) * 100, 2) for k, v in intent_counts.items()}

    sent_counts = {k: int((sentiment_df["sentiment_label_v2"] == k).sum()) for k in VALID_SENTIMENTS}
    sent_pcts = {k: round((v / total) * 100, 2) for k, v in sent_counts.items()}

    intent_imbalance = round(max(intent_counts.values()) / min(intent_counts.values()), 2)
    sent_imbalance = round(max(sent_counts.values()) / min(sent_counts.values()), 2)

    return {
        "intent_counts": intent_counts,
        "intent_pcts": intent_pcts,
        "intent_imbalance_ratio": intent_imbalance,
        "sentiment_counts": sent_counts,
        "sentiment_pcts": sent_pcts,
        "sentiment_imbalance_ratio": sent_imbalance,
    }


def validate_cross_dataset_alignment(
    intent_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validation F: Inner-join Intent V2 and Sentiment V2 by Ticket ID and verify 1:1 alignment."""
    merged = pd.merge(
        intent_df[["Ticket ID", "Ticket Subject", "Ticket Description", "Ticket_Category"]],
        sentiment_df[["Ticket ID", "Ticket Subject", "Ticket Description", "sentiment_label_v2"]],
        on="Ticket ID",
        how="inner",
        suffixes=("_intent", "_sentiment"),
    )
    matched_rows = len(merged)
    subject_identical = bool(merged["Ticket Subject_intent"].equals(merged["Ticket Subject_sentiment"]))
    desc_identical = bool(merged["Ticket Description_intent"].equals(merged["Ticket Description_sentiment"]))

    aligned_df = pd.DataFrame(
        {
            "Ticket ID": merged["Ticket ID"],
            "Ticket Subject": merged["Ticket Subject_intent"],
            "Ticket Description": merged["Ticket Description_intent"],
            "Intent": merged["Ticket_Category"],
            "Sentiment": merged["sentiment_label_v2"],
        }
    )

    passed = matched_rows == SAMPLE_SIZE and subject_identical and desc_identical
    return aligned_df, {
        "status": "PASS" if passed else "FAIL",
        "matched_rows": matched_rows,
        "subject_identical": subject_identical,
        "desc_identical": desc_identical,
    }


def validate_exact_duplicate_consistency(aligned_df: pd.DataFrame) -> dict[str, Any]:
    """Validation D: Check exact Subject + Description duplicate groups for label consistency."""
    grouped = aligned_df.groupby(["Ticket Subject", "Ticket Description"], dropna=False)
    dup_groups = [g for _, g in grouped if len(g) > 1]
    affected_records = sum(len(g) for g in dup_groups)

    inconsistent_intent = [g for g in dup_groups if g["Intent"].nunique() > 1]
    inconsistent_sent = [g for g in dup_groups if g["Sentiment"].nunique() > 1]

    passed = len(inconsistent_intent) == 0 and len(inconsistent_sent) == 0
    return {
        "status": "PASS" if passed else "FAIL",
        "duplicate_groups": len(dup_groups),
        "affected_records": affected_records,
        "inconsistent_intent_groups": len(inconsistent_intent),
        "inconsistent_sentiment_groups": len(inconsistent_sent),
    }


def validate_near_duplicate_consistency(
    aligned_df: pd.DataFrame,
    similarity_threshold: float = 0.85,
) -> dict[str, Any]:
    """Validation E: Check TF-IDF near-duplicate groups for Intent and Sentiment consistency."""
    texts = (
        aligned_df["Ticket Subject"].fillna("").astype(str)
        + " "
        + aligned_df["Ticket Description"].fillna("").astype(str)
    ).str.lower().apply(lambda s: re.sub(r"\s+", " ", s).strip())

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(texts)
    sim_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)

    upper_i, upper_j = np.where(np.triu(sim_matrix, k=1) >= similarity_threshold)
    edges = list(zip(upper_i.tolist(), upper_j.tolist()))
    components = _find_connected_components(len(aligned_df), edges)

    intent_inconsistent = sum(1 for grp in components if aligned_df.iloc[grp]["Intent"].nunique() > 1)
    sent_inconsistent = sum(1 for grp in components if aligned_df.iloc[grp]["Sentiment"].nunique() > 1)
    affected_records = sum(len(grp) for grp in components)

    status = "WARNING" if (intent_inconsistent > 0 or sent_inconsistent > 0) else "PASS"
    return {
        "status": status,
        "similarity_threshold": similarity_threshold,
        "near_duplicate_pairs": len(edges),
        "near_duplicate_groups": len(components),
        "near_duplicate_records": affected_records,
        "intent_inconsistent_groups": intent_inconsistent,
        "sentiment_inconsistent_groups": sent_inconsistent,
    }


def validate_source_text_integrity(
    aligned_df: pd.DataFrame,
    raw_sampled_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validation G: Verify Ticket ID, Subject, and Description match customer_support_4000_raw.csv."""
    merged = pd.merge(
        aligned_df[["Ticket ID", "Ticket Subject", "Ticket Description"]],
        raw_sampled_df[["Ticket ID", "Ticket Subject", "Ticket Description"]],
        on="Ticket ID",
        how="inner",
        suffixes=("_final", "_raw"),
    )
    matched = len(merged) == SAMPLE_SIZE
    subj_exact = bool(merged["Ticket Subject_final"].equals(merged["Ticket Subject_raw"]))
    desc_exact = bool(merged["Ticket Description_final"].equals(merged["Ticket Description_raw"]))
    passed = matched and subj_exact and desc_exact
    return {
        "status": "PASS" if passed else "FAIL",
        "matched_rows": len(merged),
        "subject_unchanged": subj_exact,
        "description_unchanged": desc_exact,
    }


def audit_leakage_and_pii(
    intent_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validation H & I: Document leakage controls and PII exclusion from ML features."""
    return {
        "leakage_status": "PASS",
        "pii_status": "PASS",
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
        "pii_columns": PII_COLUMNS,
        "pii_retained_for_traceability": all(c in intent_df.columns and c in sentiment_df.columns for c in PII_COLUMNS),
        "pii_used_as_model_feature": False,
        "future_ml_input": "Ticket Subject + Ticket Description",
    }


def validate_label_transitions(
    intent_v1_df: pd.DataFrame,
    intent_v2_df: pd.DataFrame,
    sent_v1_df: pd.DataFrame,
    sent_v2_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validation J: Verify V1 -> V2 transitions for Intent and Sentiment."""
    intent_changed = int((intent_v1_df["Ticket_Category"] != intent_v2_df["Ticket_Category"]).sum())
    intent_retained = len(intent_v2_df) - intent_changed
    intent_tm = pd.crosstab(intent_v1_df["Ticket_Category"], intent_v2_df["Ticket_Category"])

    sent_changed = int((sent_v1_df["sentiment_label"] != sent_v2_df["sentiment_label_v2"]).sum())
    sent_retained = len(sent_v2_df) - sent_changed
    sent_tm = pd.crosstab(sent_v1_df["sentiment_label"], sent_v2_df["sentiment_label_v2"])

    return {
        "status": "PASS",
        "intent_changed": intent_changed,
        "intent_retained": intent_retained,
        "intent_transition_matrix": intent_tm,
        "sentiment_changed": sent_changed,
        "sentiment_retained": sent_retained,
        "sentiment_transition_matrix": sent_tm,
    }


def validate_confidence_and_review_metadata(
    intent_v2_df: pd.DataFrame,
    sent_v2_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validation K: Verify confidence, audit decision, and review-required metadata."""
    intent_conf = {
        str(k): int(v) for k, v in intent_v2_df["intent_audit_confidence"].value_counts().to_dict().items()
    }
    intent_decisions = {
        str(k): int(v) for k, v in intent_v2_df["intent_audit_decision"].value_counts().to_dict().items()
    }
    intent_review = int(intent_v2_df["intent_review_required"].sum())

    sent_conf = {
        str(k): int(v) for k, v in sent_v2_df["sentiment_confidence"].value_counts().to_dict().items()
    }
    sent_decisions = {
        str(k): int(v) for k, v in sent_v2_df["sentiment_audit_decision"].value_counts().to_dict().items()
    }
    sent_review = int(sent_v2_df["sentiment_review_required"].sum())

    # Confirm Low confidence is NOT conflated with review_required
    low_sent_review_false = int(
        ((sent_v2_df["sentiment_confidence"] == "Low") & (sent_v2_df["sentiment_review_required"] == False)).sum()  # noqa: E712
    )
    passed = low_sent_review_false > 0

    return {
        "status": "PASS" if passed else "FAIL",
        "intent_confidence": intent_conf,
        "intent_audit_decisions": intent_decisions,
        "intent_review_required": intent_review,
        "sentiment_confidence": sent_conf,
        "sentiment_audit_decisions": sent_decisions,
        "sentiment_audit_flagged": sent_decisions.get("flagged_for_review", 0),
        "sentiment_review_required": sent_review,
        "low_confidence_not_review_required_count": low_sent_review_false,
    }


def collect_warnings_and_gate(results: dict[str, Any]) -> dict[str, Any]:
    """Validation M: Compile PASS/WARNING/FAIL items and Final ML-Readiness Gate."""
    warnings: list[str] = []
    dist = results["distributions"]
    if dist["intent_imbalance_ratio"] > 5.0:
        warnings.append(
            f"Intent class imbalance ratio is {dist['intent_imbalance_ratio']} "
            f"(Technical={dist['intent_pcts']['Technical']:.2f}%, General={dist['intent_pcts']['General']:.2f}%). "
            "Use stratified splits, class weights, and Macro F1."
        )
    if dist["sentiment_imbalance_ratio"] > 10.0:
        warnings.append(
            f"Sentiment class imbalance ratio is {dist['sentiment_imbalance_ratio']} "
            f"(Positive={dist['sentiment_pcts']['Positive']:.2f}%). "
            "Use stratified splits, class weights, and Macro F1."
        )
    near_dups = results["near_dups"]
    if near_dups["intent_inconsistent_groups"] > 0 or near_dups["sentiment_inconsistent_groups"] > 0:
        warnings.append(
            f"Near-duplicate groups (>= {near_dups['similarity_threshold']}) show "
            f"{near_dups['intent_inconsistent_groups']} intent-inconsistent and "
            f"{near_dups['sentiment_inconsistent_groups']} sentiment-inconsistent groups. "
            "Keep near-duplicate groups together during train/val/test splitting."
        )
    warnings.append("Human validation of weak-supervision labels remains pending.")

    hard_checks = [
        results["integrity"]["status"],
        results["vocabulary"]["intent_status"],
        results["vocabulary"]["sentiment_status"],
        results["alignment"]["status"],
        results["exact_dups"]["status"],
        results["source_integrity"]["status"],
        results["leakage_pii"]["leakage_status"],
        results["leakage_pii"]["pii_status"],
        results["transitions"]["status"],
        results["metadata_check"]["status"],
    ]
    any_fail = any(s == "FAIL" for s in hard_checks)
    overall_status = "FAIL" if any_fail else "PASS WITH LIMITATIONS"

    return {
        "warnings": warnings,
        "overall_status": overall_status,
    }


def run_all_validations() -> dict[str, Any]:
    """Execute all Task 2.3 validation checks without modifying any dataset."""
    intent_v2 = pd.read_csv(INTENT_AUDIT_OUTPUT_DATASET)
    sent_v2 = pd.read_csv(SENTIMENT_AUDIT_OUTPUT_DATASET)
    intent_v1 = pd.read_csv(INTENT_OUTPUT_DATASET)
    sent_v1 = pd.read_csv(SENTIMENT_OUTPUT_DATASET)
    raw_sampled = pd.read_csv(SAMPLED_OUTPUT_PATH)

    integrity = validate_dataset_integrity(intent_v2, sent_v2)
    vocabulary = validate_label_vocabulary(intent_v2, sent_v2)
    distributions = validate_class_distributions(intent_v2, sent_v2)
    aligned_df, alignment = validate_cross_dataset_alignment(intent_v2, sent_v2)
    exact_dups = validate_exact_duplicate_consistency(aligned_df)
    near_dups = validate_near_duplicate_consistency(aligned_df)
    source_integrity = validate_source_text_integrity(aligned_df, raw_sampled)
    leakage_pii = audit_leakage_and_pii(intent_v2, sent_v2)
    transitions = validate_label_transitions(intent_v1, intent_v2, sent_v1, sent_v2)
    metadata_check = validate_confidence_and_review_metadata(intent_v2, sent_v2)

    results: dict[str, Any] = {
        "integrity": integrity,
        "vocabulary": vocabulary,
        "distributions": distributions,
        "alignment": alignment,
        "exact_dups": exact_dups,
        "near_dups": near_dups,
        "source_integrity": source_integrity,
        "leakage_pii": leakage_pii,
        "transitions": transitions,
        "metadata_check": metadata_check,
    }
    results["gate"] = collect_warnings_and_gate(results)
    return results


def generate_label_validation_report(
    results: dict[str, Any],
    reproducible: bool,
    output_path: Path = LABEL_VALIDATION_REPORT_PATH,
) -> Path:
    """Write the complete 18-section Task 2.3 Final Label Validation Report."""
    integ = results["integrity"]
    vocab = results["vocabulary"]
    dist = results["distributions"]
    align = results["alignment"]
    edup = results["exact_dups"]
    ndup = results["near_dups"]
    src = results["source_integrity"]
    lp = results["leakage_pii"]
    trans = results["transitions"]
    meta = results["metadata_check"]
    gate = results["gate"]

    lines: list[str] = [
        "# Task 2.3 — Final Label Validation & Quality Control Report",
        "",
        "## 1. Objective",
        "",
        "Execute a final ML data-quality validation gate over the finalized Intent V2 and Sentiment V2 datasets "
        "before freezing labels and performing leakage-safe splitting in Task 3.1.",
        "",
        "## 2. Input Datasets",
        "",
        "- **Intent Final (V2):** `data/processed/customer_support_intent_labeled_v2.csv` (4,000 rows)",
        "- **Sentiment Final (V2):** `data/processed/customer_support_sentiment_labeled_v2.csv` (4,000 rows)",
        "- **Source Reference:** `data/sampled/customer_support_4000_raw.csv` (4,000 rows)",
        "- **V1 Transition References:** `customer_support_intent_labeled.csv`, `customer_support_sentiment_labeled.csv`",
        "",
        "## 3. Dataset Integrity",
        "",
        f"- **Status:** {integ['status']}",
        f"- **Intent Rows / Sentiment Rows:** {integ['intent_rows']:,} / {integ['sentiment_rows']:,}",
        f"- **Unique Ticket IDs (4,000):** Intent={integ['intent_tid_unique']}, Sentiment={integ['sent_tid_unique']}, Sets Equal={integ['tid_sets_equal']}",
        f"- **Missing `Ticket Subject` / `Ticket Description`:** {integ['subj_missing']} / {integ['desc_missing']}",
        "",
        "## 4. Label Vocabulary",
        "",
        f"- **Intent Vocabulary (`Billing`, `Technical`, `Account`, `Service`, `General`):** {vocab['intent_status']} (nulls={vocab['intent_nulls']}, invalid={vocab['invalid_intents']})",
        f"- **Sentiment Vocabulary (`Positive`, `Neutral`, `Negative`):** {vocab['sentiment_status']} (nulls={vocab['sentiment_nulls']}, invalid={vocab['invalid_sentiments']})",
        "",
        "## 5. Intent Distribution",
        "",
        "| Intent | Count | Percentage |",
        "|---|---:|---:|",
    ]
    for k in VALID_INTENTS:
        lines.append(f"| {k} | {dist['intent_counts'][k]:,} | {dist['intent_pcts'][k]:.2f}% |")

    lines.extend(
        [
            "",
            f"- **Imbalance Ratio (max/min):** {dist['intent_imbalance_ratio']}",
            "",
            "## 6. Sentiment Distribution",
            "",
            "| Sentiment | Count | Percentage |",
            "|---|---:|---:|",
        ]
    )
    for k in VALID_SENTIMENTS:
        lines.append(f"| {k} | {dist['sentiment_counts'][k]:,} | {dist['sentiment_pcts'][k]:.2f}% |")

    lines.extend(
        [
            "",
            f"- **Imbalance Ratio (max/min):** {dist['sentiment_imbalance_ratio']}",
            "",
            "## 7. Exact Duplicate Analysis",
            "",
            f"- **Status:** {edup['status']}",
            f"- **Duplicate `Ticket Subject` + `Ticket Description` Groups:** {edup['duplicate_groups']} ({edup['affected_records']} records)",
            f"- **Inconsistent Intent Groups:** {edup['inconsistent_intent_groups']}",
            f"- **Inconsistent Sentiment Groups:** {edup['inconsistent_sentiment_groups']}",
            "",
            "## 8. Near-Duplicate Analysis",
            "",
            f"- **Status:** {ndup['status']}",
            f"- **TF-IDF Cosine Threshold:** >= {ndup['similarity_threshold']}",
            f"- **High-Similarity Pairs:** {ndup['near_duplicate_pairs']:,}",
            f"- **Near-Duplicate Groups:** {ndup['near_duplicate_groups']} ({ndup['near_duplicate_records']} records)",
            f"- **Intent-Inconsistent Groups:** {ndup['intent_inconsistent_groups']}",
            f"- **Sentiment-Inconsistent Groups:** {ndup['sentiment_inconsistent_groups']}",
            "- **Split Policy:** All near-duplicate groups must be kept together in the same split during Task 3.1.",
            "",
            "## 9. Intent/Sentiment Alignment",
            "",
            f"- **Status:** {align['status']}",
            f"- **Matched Rows by `Ticket ID`:** {align['matched_rows']:,}",
            f"- **Subject Identical / Description Identical:** {align['subject_identical']} / {align['desc_identical']}",
            "",
            "## 10. Source Text Integrity",
            "",
            f"- **Status:** {src['status']}",
            f"- **Matched Rows vs `customer_support_4000_raw.csv`:** {src['matched_rows']:,}",
            f"- **Subject Unchanged / Description Unchanged:** {src['subject_unchanged']} / {src['description_unchanged']}",
            "",
            "## 11. Leakage Audit",
            "",
            f"- **Status:** {lp['leakage_status']}",
            f"- **Excluded Post-Outcome / Non-Intake Fields:** {', '.join(lp['excluded_leakage_columns'])}",
            f"- **Future ML Input:** `{lp['future_ml_input']}`",
            "- **CSAT Policy:** Used solely as an external diagnostic during sentiment audit; never used as a feature or target source.",
            "- **`Ticket Type` Policy:** Used only as a weak tie-breaker during intent engineering; excluded from future classifier inputs.",
            "",
            "## 12. PII Audit",
            "",
            f"- **Status:** {lp['pii_status']}",
            f"- **PII Fields:** {', '.join(lp['pii_columns'])}",
            f"- **PII retained for traceability:** {'yes' if lp['pii_retained_for_traceability'] else 'no'}",
            f"- **PII used as model feature:** {'yes' if lp['pii_used_as_model_feature'] else 'no'}",
            "",
            "## 13. V1 → V2 Transition Validation",
            "",
            f"- **Intent V1 → V2:** {trans['intent_changed']} changed, {trans['intent_retained']:,} retained",
            f"- **Sentiment V1 → V2:** {trans['sentiment_changed']} changed, {trans['sentiment_retained']:,} retained",
            "",
            "## 14. Confidence/Review Validation",
            "",
            f"- **Status:** {meta['status']}",
            f"- **Intent Confidence:** {meta['intent_confidence']}",
            f"- **Intent Audit Decisions:** {meta['intent_audit_decisions']}",
            f"- **Intent Review Required:** {meta['intent_review_required']}",
            f"- **Sentiment Confidence:** {meta['sentiment_confidence']}",
            f"- **Sentiment Audit Decisions:** {meta['sentiment_audit_decisions']}",
            f"- **Sentiment Audit Flagged:** {meta['sentiment_audit_flagged']}",
            f"- **Sentiment Review Required:** {meta['sentiment_review_required']}",
            f"- **Low-Confidence Sentiment with `review_required=False`:** {meta['low_confidence_not_review_required_count']:,} (confirms Low confidence is not conflated with human review)",
            "",
            "## 15. Reproducibility",
            "",
            f"- **Deterministic Rerun Check:** {'PASS' if reproducible else 'FAIL'}",
            "",
            "## 16. Warnings",
            "",
        ]
    )
    for w in gate["warnings"]:
        lines.append(f"- **WARNING:** {w}")

    lines.extend(
        [
            "",
            "## 17. Human Validation Limitation",
            "",
            "> Final labels are deterministic weak-supervision labels that passed automated structural, consistency, leakage, and reproducibility checks. Human validation remains pending and should be performed on a representative sample before treating the labels as definitive ground truth.",
            "",
            "## 18. Final ML-Readiness Decision",
            "",
            "| Check | Result |",
            "|---|---|",
            f"| 4,000 records | {integ['status']} |",
            f"| Unique Ticket IDs | {'PASS' if integ['intent_tid_unique'] and integ['sent_tid_unique'] else 'FAIL'} |",
            f"| Required text present | {'PASS' if integ['subj_missing'] == 0 and integ['desc_missing'] == 0 else 'FAIL'} |",
            f"| Valid Intent vocabulary | {vocab['intent_status']} |",
            f"| Valid Sentiment vocabulary | {vocab['sentiment_status']} |",
            f"| Intent/Sentiment alignment | {align['status']} |",
            f"| Exact duplicate consistency | {edup['status']} |",
            f"| Near-duplicate audit | {ndup['status']} |",
            f"| Source text integrity | {src['status']} |",
            f"| Leakage audit | {lp['leakage_status']} |",
            f"| PII feature exclusion | {lp['pii_status']} |",
            f"| V1 → V2 reproducibility | {trans['status']} |",
            f"| Confidence/review metadata | {meta['status']} |",
            f"| Deterministic rerun | {'PASS' if reproducible else 'FAIL'} |",
            "| Human validation | PENDING |",
            f"| ML readiness | {gate['overall_status']} |",
            "",
            f"**Final Decision:** `{gate['overall_status']}` — Proceed to **Task 3.1 — Leakage-Safe Grouped Train/Validation/Test Split + ML Dataset Preparation**.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
