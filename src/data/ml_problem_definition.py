"""ML problem definition, feature leakage classification, and report generation for Task 1.2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config.data_config import EDA_REPORT_PATH, RANDOM_STATE


def analyze_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Classify all dataset columns into Safe, Risky, Leakage-Prone, and PII/Identifier."""
    classification = {
        "safe_features": [
            {
                "column": "Ticket Subject",
                "present": "Ticket Subject" in df.columns,
                "reason": "Available at ticket intake; primary short-text signal.",
            },
            {
                "column": "Ticket Description",
                "present": "Ticket Description" in df.columns,
                "reason": "Available at ticket intake; primary detailed-text signal.",
            },
            {
                "column": "Ticket Channel",
                "present": "Ticket Channel" in df.columns,
                "reason": "Known at intake (Email, Phone, Chat, Social media); safe metadata.",
            },
            {
                "column": "Product Purchased",
                "present": "Product Purchased" in df.columns,
                "reason": "Known at intake; useful context (especially where description has {product_purchased} placeholder).",
            },
            {
                "column": "Customer Age",
                "present": "Customer Age" in df.columns,
                "reason": "Known customer attribute; low predictive signal for text tasks, use only if justified.",
            },
            {
                "column": "Customer Gender",
                "present": "Customer Gender" in df.columns,
                "reason": "Known customer attribute; avoid unless fairness-audited and justified.",
            },
            {
                "column": "Date of Purchase",
                "present": "Date of Purchase" in df.columns,
                "reason": "Known at intake; could derive product tenure if needed, not primary text feature.",
            },
        ],
        "risky_features": [
            {
                "column": "Ticket Type",
                "present": "Ticket Type" in df.columns,
                "reason": "Original dataset category. May inform weak supervision for Intent, but MUST NOT be an input feature to the Intent classifier.",
            }
        ],
        "leakage_prone_fields": [
            {
                "column": "Resolution",
                "present": "Resolution" in df.columns,
                "reason": "Post-resolution agent text; unavailable when a new ticket arrives.",
            },
            {
                "column": "Ticket Status",
                "present": "Ticket Status" in df.columns,
                "reason": "Post-intake lifecycle state (Open/Pending/Closed); leaks resolution progress.",
            },
            {
                "column": "First Response Time",
                "present": "First Response Time" in df.columns,
                "reason": "Operational timestamp recorded after intake; unavailable at routing time.",
            },
            {
                "column": "Time to Resolution",
                "present": "Time to Resolution" in df.columns,
                "reason": "Post-resolution timestamp; unavailable at intake.",
            },
            {
                "column": "Customer Satisfaction Rating",
                "present": "Customer Satisfaction Rating" in df.columns,
                "reason": "Post-resolution survey outcome; proxy for sentiment labeling ONLY, NEVER an input feature.",
            },
            {
                "column": "Ticket Priority",
                "present": "Ticket Priority" in df.columns,
                "reason": "Target variable for Priority Prediction; must not be used as an input feature for Priority.",
            },
        ],
        "pii_identifiers": [
            {
                "column": "Ticket ID",
                "present": "Ticket ID" in df.columns,
                "reason": "Arbitrary record identifier; no generalizable predictive signal.",
            },
            {
                "column": "Customer Name",
                "present": "Customer Name" in df.columns,
                "reason": "Direct PII; must be excluded from ML features.",
            },
            {
                "column": "Customer Email",
                "present": "Customer Email" in df.columns,
                "reason": "Direct PII; must be excluded from ML features.",
            },
        ],
    }
    return classification


def define_ml_tasks(target_analysis: dict[str, Any]) -> dict[str, Any]:
    """Formalize Task A (Intent), Task B (Sentiment), and Task C (Priority) definitions."""
    return {
        "tasks": [
            {
                "id": "Task A",
                "name": "Intent Classification",
                "input": "Ticket Subject + Ticket Description",
                "target_classes": ["Billing", "Technical", "Account", "Service", "General"],
                "task_type": "Multiclass text classification",
                "candidate_models": ["TF-IDF + Logistic Regression", "TF-IDF + Linear SVM"],
                "labeling_note": (
                    "Ticket Type provides weak supervision (Billing inquiry / Refund request -> Billing, "
                    "Technical issue -> Technical, Product inquiry -> General, Cancellation request -> Account/Service) "
                    "to be refined with text-based annotation in Task 2."
                ),
            },
            {
                "id": "Task B",
                "name": "Sentiment Classification",
                "input": "Ticket Subject + Ticket Description",
                "target_classes": ["Positive", "Neutral", "Negative"],
                "task_type": "Multiclass text classification",
                "candidate_models": ["TF-IDF + Logistic Regression", "TF-IDF + Linear SVM"],
                "labeling_note": (
                    f"Customer Satisfaction Rating is available for {target_analysis['sentiment_candidate']['rated_rows']:,} "
                    f"of {target_analysis['intent_candidate']['total_rows']:,} tickets "
                    f"({target_analysis['sentiment_candidate']['missing_pct']:.2f}% missing). "
                    "1-2 -> Negative, 3 -> Neutral, 4-5 -> Positive serves only as weak proxy; "
                    "text-based labeling/validation is required in Task 2."
                ),
            },
            {
                "id": "Task C",
                "name": "Priority Classification",
                "input": "Ticket Subject + Ticket Description (plus safe intake metadata if justified)",
                "target_classes": ["Low", "Medium", "High", "Critical"],
                "task_type": "Multiclass classification",
                "candidate_models": ["TF-IDF + Logistic Regression", "TF-IDF + Linear SVM"],
                "labeling_note": (
                    "Ticket Priority is directly available for all 4,000 rows with balanced classes "
                    f"(imbalance ratio {target_analysis['priority_candidate']['imbalance_ratio']}). "
                    "All post-outcome fields (Resolution, Ticket Status, Time to Resolution, CSAT) are strictly excluded."
                ),
            },
        ],
        "splitting_strategy": {
            "train_pct": 70,
            "validation_pct": 15,
            "test_pct": 15,
            "random_state": RANDOM_STATE,
            "requirements": [
                "Stratify by target where appropriate",
                "Group near-duplicate tickets together so highly similar texts never span train/val/test",
                "Keep test split untouched until final evaluation",
            ],
        },
        "evaluation_metrics": [
            "Accuracy",
            "Precision",
            "Recall",
            "Macro F1",
            "Confusion Matrix",
            "Inference Latency",
        ],
    }


def generate_eda_report(
    metadata: dict[str, Any],
    summary: dict[str, Any],
    missing: dict[str, Any],
    numerical: dict[str, Any],
    categorical: dict[str, Any],
    text: dict[str, Any],
    text_dups: dict[str, Any],
    near_dups: dict[str, Any],
    targets: dict[str, Any],
    relationships: dict[str, Any],
    anomalies: dict[str, Any],
    leakage: dict[str, Any],
    ml_def: dict[str, Any],
    output_path: Path = EDA_REPORT_PATH,
) -> Path:
    """Write the complete 23-section EDA & ML Problem Definition Markdown report."""
    lines: list[str] = [
        "# Task 1.2 — Exploratory Data Analysis & ML Problem Definition",
        "",
        "## 1. Executive Summary",
        "",
        f"Exploratory data analysis was performed on the validated **{summary['row_count']:,}-ticket** sample "
        f"(`{metadata['source_path']}`, {summary['column_count']} columns). "
        "All text fields (`Ticket Subject`, `Ticket Description`) are 100% populated, while post-interaction fields "
        "(`Resolution`, `Time to Resolution`, `Customer Satisfaction Rating`) are missing in 67.30% of records (corresponding to non-closed tickets). "
        f"TF-IDF cosine similarity (>= {near_dups['similarity_threshold']}) identified **{near_dups['near_duplicate_groups']} near-duplicate groups** "
        f"affecting **{near_dups['affected_records']} records ({near_dups['approximate_duplicate_rate_pct']:.2f}%)**, confirming that group-aware splitting is required to prevent train/test leakage. "
        "Based on these findings, three multiclass classification tasks—**Intent**, **Sentiment**, and **Priority**—are formally defined using intake-time text (`Ticket Subject + Ticket Description`) and leakage-free features.",
        "",
        "## 2. Dataset Overview",
        "",
        f"- **Input Dataset:** `{metadata['source_path']}`",
        f"- **SHA-256:** `{metadata['sha256']}`",
        f"- **Rows:** {summary['row_count']:,}",
        f"- **Columns:** {summary['column_count']}",
        f"- **Constant Columns:** {summary['constant_columns'] if summary['constant_columns'] else 'None'}",
        f"- **High-Cardinality Columns (>50 unique):** {', '.join(summary['high_cardinality_columns'])}",
        "",
        "| Column | Dtype | Unique Values | Missing Count | Missing % |",
        "|---|---|---:|---:|---:|",
    ]
    for col in summary["columns"]:
        lines.append(
            f"| {col['column']} | `{col['dtype']}` | {col['unique_count']:,} | {col['missing_count']:,} | {col['missing_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Data Quality Findings",
            "",
            f"- **Total Missing Cells:** {missing['total_missing_cells']:,}",
            f"- **Columns with Missing Values:** {missing['columns_with_missing']} of {summary['column_count']}",
            "- **String-Encoded Missing Markers (`\"\"`, `\" \"`, `\"N/A\"`, `\"NA\"`, `\"null\"`, `\"None\"`):** "
            f"{'Detected' if missing['string_marker_hits'] else 'None detected'}",
            "- **Key Pattern:** `Resolution`, `Time to Resolution`, and `Customer Satisfaction Rating` are missing for the exact same non-closed tickets (67.30% of rows).",
            "",
            "## 4. Numerical Analysis",
            "",
            "> **Note:** `Ticket ID` is an identifier and is excluded from numerical feature statistics.",
            "",
            "| Feature | Count | Missing | Mean | Median | Std | Min | Q1 | Q3 | Max | IQR Outliers |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for col_name, nstats in numerical["summary"].items():
        lines.append(
            f"| {col_name} | {nstats['count']:,} | {nstats['missing_count']:,} | {nstats['mean']} | "
            f"{nstats['median']} | {nstats['std']} | {nstats['min']} | {nstats['q1']} | {nstats['q3']} | "
            f"{nstats['max']} | {nstats['iqr_outliers']} |"
        )

    age_det = numerical["age_details"]
    lines.extend(
        [
            "",
            f"- **`Customer Age` Checks:** negative={age_det['negative']}, under 18={age_det['under_18']}, over 100={age_det['over_100']}.",
            "- **`Customer Satisfaction Rating` Distribution (non-null):**",
            "",
            "| Rating | Count | % of Rated |",
            "|---:|---:|---:|",
        ]
    )
    for item in numerical["csat_distribution"]:
        lines.append(f"| {item['rating']} | {item['count']:,} | {item['pct_of_rated']:.2f}% |")

    lines.extend(["", "## 5. Categorical Analysis", ""])
    for col_name, cinfo in categorical.items():
        lines.append(
            f"### {col_name} (Unique: {cinfo['unique_count']}, Missing: {cinfo['missing_count']}, "
            f"Case/Whitespace Inconsistencies: {cinfo['case_or_whitespace_inconsistencies']})"
        )
        lines.append("")
        lines.append("| Category | Count | Percentage |")
        lines.append("|---|---:|---:|")
        dist = cinfo["distribution"]
        show = dist if len(dist) <= 12 else dist[:12]
        for row in show:
            lines.append(f"| {row['value']} | {row['count']:,} | {row['percentage']:.2f}% |")
        if len(dist) > 12:
            lines.append(f"| *... ({len(dist) - 12} more categories)* | — | — |")
        lines.append("")

    qp = text["quality_patterns"]
    lines.extend(
        [
            "## 6. Text Analysis",
            "",
            "| Text Representation | Missing | Empty | Char Min | Char Max | Char Mean | Char Median | Word Min | Word Max | Word Mean | Word Median | Very Short | Very Long |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fname, fstats in text["field_stats"].items():
        lines.append(
            f"| {fname} | {fstats['missing_count']} | {fstats['empty_count']} | "
            f"{fstats['char_min']} | {fstats['char_max']} | {fstats['char_mean']} | {fstats['char_median']} | "
            f"{fstats['word_min']} | {fstats['word_max']} | {fstats['word_mean']} | {fstats['word_median']} | "
            f"{fstats['very_short_count']} (<{fstats['very_short_threshold']}) | {fstats['very_long_count']} (>{fstats['very_long_threshold']}) |"
        )

    lines.extend(
        [
            "",
            "### Qualitative Text Observations",
            "",
            f"- **Unique `Ticket Subject` values:** {qp['unique_subjects']} (short 2-word topic labels such as *Product compatibility*, *Refund request*).",
            f"- **Unique `Ticket Description` values:** {qp['unique_descriptions']:,}.",
            f"- **Template Placeholder (`{{product_purchased}}`):** Present in {qp['descriptions_with_template_placeholder']:,} descriptions ({qp['descriptions_with_template_placeholder_pct']:.2f}%).",
            f"- **Generic Opening Phrase (`I'm having an issue with the...`):** Present in {qp['descriptions_with_generic_opening']:,} descriptions ({qp['descriptions_with_generic_opening_pct']:.2f}%).",
            "- **Subject vs. Description vs. Combined:** `Ticket Subject` alone is a 2-word header and misses complaint details; `Ticket Description` carries the full customer context but often begins with a generic template; **combining `Ticket Subject + Ticket Description`** provides the strongest signal for Intent, Sentiment, and Priority.",
            "",
            "## 7. Text Duplication / Near-Duplicate Analysis",
            "",
            f"- **Exact `Ticket Subject` duplicates:** {text_dups['subject_duplicate_rows']:,} rows (expected since Subject uses 16 recurring topic headers).",
            f"- **Exact `Ticket Description` duplicates:** {text_dups['description_duplicate_rows']:,} rows.",
            f"- **Exact `Subject + Description` duplicates:** {text_dups['subject_description_duplicate_rows']} rows across {text_dups['subject_description_duplicate_groups']} groups ({text_dups['subject_description_affected_records']} affected records).",
            f"- **Near-Duplicates (TF-IDF Cosine Similarity >= {near_dups['similarity_threshold']}):** {near_dups['near_duplicate_pairs']} pairs, {near_dups['near_duplicate_groups']} groups, {near_dups['affected_records']} affected records ({near_dups['approximate_duplicate_rate_pct']:.2f}%).",
            "- **Recommended Handling Strategy:** Group exact and near-duplicate tickets together **before** train/validation/test splitting so highly similar texts never appear across different splits.",
            "",
            "## 8. Target Variable Investigation",
            "",
            "### Intent Target (`Billing`, `Technical`, `Account`, `Service`, `General`)",
            "",
            f"- Existing `Ticket Type` has {len(targets['intent_candidate']['distribution'])} balanced categories: {targets['intent_candidate']['distribution']}.",
            "- `Ticket Type` is **not** identical to the 5 project intent classes, so Task 2 should use weak supervision + text-based validation:",
            "  - `Billing inquiry` -> `Billing`",
            "  - `Refund request` -> typically `Billing`",
            "  - `Technical issue` -> `Technical`",
            "  - `Product inquiry` -> typically `General`",
            "  - `Cancellation request` -> `Account` or `Service` depending on ticket text",
            "",
            "## 9. Sentiment Proxy Analysis",
            "",
            f"- `Customer Satisfaction Rating` is present for **{targets['sentiment_candidate']['rated_rows']:,}** tickets and missing for **{targets['sentiment_candidate']['missing_ratings']:,}** ({targets['sentiment_candidate']['missing_pct']:.2f}%).",
            f"- Proxy distribution on rated tickets (`1-2 -> Negative`, `3 -> Neutral`, `4-5 -> Positive`): {targets['sentiment_candidate']['proxy_distribution']}.",
            "- **Limitations:** Missing for all non-closed tickets; post-interaction rating may reflect agent resolution rather than initial ticket text sentiment.",
            "- **Policy:** `Customer Satisfaction Rating` must **NEVER** be used as an input feature for the sentiment model.",
            "",
            "## 10. Priority Analysis",
            "",
            f"- `Ticket Priority` is 100% populated across all 4,000 rows: {targets['priority_candidate']['distribution']}.",
            f"- **Imbalance Ratio:** {targets['priority_candidate']['imbalance_ratio']}.",
            "- **Feature Policy:** Priority prediction must use only intake-time features (`Ticket Subject + Ticket Description` and safe intake metadata) and exclude `Resolution`, `Time to Resolution`, `Ticket Status`, and `Customer Satisfaction Rating`.",
            "",
            "## 11. Feature Leakage Analysis",
            "",
            "| Column | Classification | Rationale |",
            "|---|---|---|",
        ]
    )
    for group_key, label in [
        ("safe_features", "A. Safe / Intake-Time"),
        ("risky_features", "B. Potentially Risky"),
        ("leakage_prone_fields", "C. Post-Outcome / Leakage-Prone"),
        ("pii_identifiers", "D. PII / Identifier"),
    ]:
        for item in leakage[group_key]:
            lines.append(f"| {item['column']} | {label} | {item['reason']} |")

    lines.extend(
        [
            "",
            "## 12. PII Analysis",
            "",
            "- `Customer Name`, `Customer Email`, and `Ticket ID` are direct PII/identifiers and are **strictly excluded** from all ML model feature sets.",
            "",
            "## 13. Class Imbalance Analysis",
            "",
            "| Target Candidate | Majority Class | Minority Class | Imbalance Ratio | Stratification & Metric Note |",
            "|---|---|---|---:|---|",
            f"| Intent (`Ticket Type` proxy) | {targets['intent_candidate']['majority_class']} | {targets['intent_candidate']['minority_class']} | {targets['intent_candidate']['imbalance_ratio']} | Balanced; stratify splits and track Macro F1 |",
            f"| Sentiment (CSAT proxy, rated only) | {targets['sentiment_candidate']['majority_class']} | {targets['sentiment_candidate']['minority_class']} | {targets['sentiment_candidate']['imbalance_ratio']} | Moderate imbalance; use Macro F1 + class weights if needed |",
            f"| Priority (`Ticket Priority`) | {targets['priority_candidate']['majority_class']} | {targets['priority_candidate']['minority_class']} | {targets['priority_candidate']['imbalance_ratio']} | Balanced; stratify splits and track Macro F1 |",
            "",
            "## 14. Relationship Analysis",
            "",
            "### `Ticket Priority` × `Customer Satisfaction Rating`",
            "",
            "| Ticket Priority | Rated Count | Mean CSAT | Median CSAT |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in relationships["priority_x_csat"]:
        lines.append(f"| {row['Ticket Priority']} | {int(row['count']):,} | {row['mean']} | {row['median']} |")

    lines.extend(
        [
            "",
            "### `Ticket Status` × `Customer Satisfaction Rating`",
            "",
            "| Ticket Status | Rated Count | Mean CSAT | Median CSAT |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in relationships["status_x_csat"]:
        lines.append(f"| {row['Ticket Status']} | {int(row['count']):,} | {row['mean']} | {row['median']} |")

    lines.extend(
        [
            "",
            "## 15. Anomaly Analysis",
            "",
            f"- **Invalid Ages (<0 or >120):** {anomalies['invalid_ages']}",
            f"- **Invalid CSAT Ratings (<1 or >5):** {anomalies['invalid_ratings']}",
            f"- **Malformed Purchase Dates:** {anomalies['malformed_purchase_dates']} (range: {anomalies['min_purchase_date']} to {anomalies['max_purchase_date']})",
            f"- **Negative Resolution Duration (`Time to Resolution < First Response Time`):** {anomalies['negative_resolution_duration_count']:,} of {anomalies['both_response_and_resolution_present']:,} ({anomalies['negative_resolution_duration_pct']:.2f}%)",
            f"- **Unreplaced `{{product_purchased}}` Template Placeholders:** {anomalies['template_placeholder_count']:,} descriptions",
            "",
            "## 16. ML Problem Definition",
            "",
        ]
    )
    for task in ml_def["tasks"]:
        lines.extend(
            [
                f"### {task['id']} — {task['name']}",
                f"- **Task Type:** {task['task_type']}",
                f"- **Input:** `{task['input']}`",
                f"- **Target Classes:** {', '.join(task['target_classes'])}",
                f"- **Candidate Models:** {', '.join(task['candidate_models'])}",
                f"- **Notes:** {task['labeling_note']}",
                "",
            ]
        )

    lines.extend(
        [
            "## 17. Recommended Features",
            "",
            "- Primary text input: `Ticket Subject + Ticket Description`",
            "- Optional intake-time metadata (only if validated in ablation): `Ticket Channel`, `Product Purchased`",
            "",
            "## 18. Features Excluded and Why",
            "",
            "- **PII/Identifiers (`Ticket ID`, `Customer Name`, `Customer Email`):** Privacy risk and zero generalization.",
            "- **Post-Outcome Leakage (`Resolution`, `Ticket Status`, `First Response Time`, `Time to Resolution`, `Customer Satisfaction Rating`):** Unavailable at ticket arrival.",
            "- **Target/Label Sources (`Ticket Type`, `Ticket Priority`):** Must not be fed as inputs to their corresponding prediction tasks.",
            "",
            "## 19. Future Data Splitting Strategy",
            "",
            f"- **Split Ratio:** Train {ml_def['splitting_strategy']['train_pct']}% / Validation {ml_def['splitting_strategy']['validation_pct']}% / Test {ml_def['splitting_strategy']['test_pct']}%",
            f"- **Random Seed:** `{ml_def['splitting_strategy']['random_state']}`",
            "- **Leakage Guard:** Group near-duplicate tickets together before splitting and stratify by target.",
            "",
            "## 20. Future Modeling Strategy",
            "",
            "```text",
            "Raw Ticket -> Text Cleaning -> Subject + Description -> Group-Aware Stratified Split -> TF-IDF -> Logistic Regression / Linear SVM -> Evaluation -> Best Model Selection",
            "```",
            "",
            "## 21. Evaluation Strategy",
            "",
            f"- **Metrics:** {', '.join(ml_def['evaluation_metrics'])}",
            "- **Primary Selection Metric:** Macro F1 (complemented by Accuracy, Confusion Matrix, and Inference Latency on held-out test data).",
            "",
            "## 22. Risks and Limitations",
            "",
            "- 67.30% of tickets lack `Customer Satisfaction Rating`, requiring text-based sentiment labeling in Task 2.",
            "- `Ticket Description` contains template-like phrasing and `{product_purchased}` placeholders across most rows.",
            "- Near-duplicate ticket templates (~"
            f"{near_dups['approximate_duplicate_rate_pct']:.2f}%) can inflate metrics if not grouped before splitting.",
            "",
            "## 23. Conclusions",
            "",
            "The 4,000-ticket dataset is verified, free of missing text inputs, and ready for Task 2 (label engineering, text preprocessing, and group-aware splitting) with clear leakage boundaries and well-defined Intent, Sentiment, and Priority ML tasks.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
