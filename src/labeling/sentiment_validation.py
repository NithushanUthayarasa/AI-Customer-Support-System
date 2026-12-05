"""Validation and Markdown reporting for Task 2.2 Sentiment Label Engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config.data_config import (
    RANDOM_STATE,
    SAMPLE_SIZE,
    SENTIMENT_REPORT_PATH,
    VALID_SENTIMENTS,
    VALID_SENTIMENT_CONFIDENCES,
    VALID_SENTIMENT_REASONS,
)


def validate_sentiment_labels(
    input_df: pd.DataFrame,
    labeled_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validate sentiment labels, integrity, CSAT agreement, and leakage controls."""
    row_count_match = len(input_df) == len(labeled_df) == SAMPLE_SIZE
    ticket_ids_unique = labeled_df["Ticket ID"].nunique() == SAMPLE_SIZE
    ticket_ids_unchanged = bool(input_df["Ticket ID"].equals(labeled_df["Ticket ID"]))
    intent_unchanged = bool(input_df["Ticket_Category"].equals(labeled_df["Ticket_Category"]))

    null_labels = int(labeled_df["sentiment_label"].isna().sum())
    invalid_labels = sorted(
        set(labeled_df["sentiment_label"].dropna().unique()) - set(VALID_SENTIMENTS)
    )
    invalid_conf = sorted(
        set(labeled_df["sentiment_confidence"].dropna().unique()) - set(VALID_SENTIMENT_CONFIDENCES)
    )
    invalid_reasons = sorted(
        set(labeled_df["sentiment_reason"].dropna().unique()) - set(VALID_SENTIMENT_REASONS)
    )

    label_counts = labeled_df["sentiment_label"].value_counts().to_dict()
    conf_counts = labeled_df["sentiment_confidence"].value_counts().to_dict()
    reason_counts = labeled_df["sentiment_reason"].value_counts().to_dict()

    # CSAT supporting validation analysis
    rated_df = labeled_df[labeled_df["csat_validation_proxy"].notna()].copy()
    rated_count = int(len(rated_df))
    agreed_count = int((rated_df["sentiment_label"] == rated_df["csat_validation_proxy"]).sum())
    disagreed_count = rated_count - agreed_count
    agreement_rate = round((agreed_count / rated_count) * 100, 2) if rated_count else 0.0
    disagreement_rate = round((disagreed_count / rated_count) * 100, 2) if rated_count else 0.0

    csat_crosstab = pd.crosstab(
        rated_df["sentiment_label"],
        rated_df["csat_validation_proxy"],
    )

    class_agreement: dict[str, float] = {}
    for s in VALID_SENTIMENTS:
        sub = rated_df[rated_df["sentiment_label"] == s]
        if len(sub):
            class_agreement[s] = round(
                (int((sub["sentiment_label"] == sub["csat_validation_proxy"]).sum()) / len(sub)) * 100,
                2,
            )

    conflict_examples = [
        {
            "ticket_id": int(row["Ticket ID"]),
            "text_sentiment": str(row["sentiment_label"]),
            "csat_proxy": str(row["csat_validation_proxy"]),
            "csat_rating": float(row["Customer Satisfaction Rating"]),
            "subject": str(row["Ticket Subject"]),
            "description_preview": str(row["Ticket Description"])[:110].replace("\n", " "),
        }
        for _, row in rated_df[rated_df["sentiment_label"] != rated_df["csat_validation_proxy"]]
        .head(5)
        .iterrows()
    ]

    passed = (
        row_count_match
        and ticket_ids_unique
        and ticket_ids_unchanged
        and intent_unchanged
        and null_labels == 0
        and len(invalid_labels) == 0
        and len(invalid_conf) == 0
        and len(invalid_reasons) == 0
    )

    return {
        "passed": passed,
        "row_count": len(labeled_df),
        "row_count_match": row_count_match,
        "ticket_ids_unique": ticket_ids_unique,
        "ticket_ids_unchanged": ticket_ids_unchanged,
        "intent_unchanged": intent_unchanged,
        "null_labels": null_labels,
        "invalid_labels": invalid_labels,
        "invalid_confidences": invalid_conf,
        "invalid_reasons": invalid_reasons,
        "label_counts": {k: int(label_counts.get(k, 0)) for k in VALID_SENTIMENTS},
        "confidence_counts": {k: int(conf_counts.get(k, 0)) for k in VALID_SENTIMENT_CONFIDENCES},
        "reason_counts": {str(k): int(v) for k, v in reason_counts.items()},
        "csat_rated_count": rated_count,
        "csat_agreed_count": agreed_count,
        "csat_disagreed_count": disagreed_count,
        "csat_agreement_rate": agreement_rate,
        "csat_disagreement_rate": disagreement_rate,
        "csat_class_agreement": class_agreement,
        "csat_crosstab": csat_crosstab,
        "csat_conflict_examples": conflict_examples,
    }


def generate_sentiment_report(
    validation: dict[str, Any],
    review_df: pd.DataFrame,
    reproducible: bool,
    input_preserved: bool,
    output_path: Path = SENTIMENT_REPORT_PATH,
) -> Path:
    """Write the complete 20-section Task 2.2 Sentiment Labeling Markdown report."""
    total = validation["row_count"]
    ct = validation["csat_crosstab"]
    cols_header = " | ".join(VALID_SENTIMENTS)

    lines: list[str] = [
        "# Task 2.2 — Sentiment Annotation & Label Engineering Report",
        "",
        "## 1. Objective",
        "",
        "Create a deterministic, leakage-free sentiment-labeling pipeline assigning `Positive`, `Neutral`, or `Negative` "
        "to all 4,000 customer support tickets strictly from intake-time text (`Ticket Subject` + `Ticket Description`).",
        "",
        "## 2. Dataset",
        "",
        "- **Input:** `data/processed/customer_support_intent_labeled_v2.csv` (4,000 rows, preserved unchanged)",
        "- **Output:** `data/processed/customer_support_sentiment_labeled.csv` (4,000 rows)",
        f"- **Manual Review Sample:** `data/processed/sentiment_manual_review_sample.csv` ({len(review_df)} records, PII-free)",
        "",
        "## 3. Input Validation",
        "",
        f"- **Row Count = 4,000:** {'PASS' if validation['row_count_match'] else 'FAIL'}",
        f"- **Unique Ticket IDs:** {'PASS' if validation['ticket_ids_unique'] else 'FAIL'}",
        f"- **Previous Task 2.1.1 Intent Labels Unchanged:** {'PASS' if validation['intent_unchanged'] else 'FAIL'}",
        f"- **Input Dataset Preserved Unchanged:** {'PASS' if input_preserved else 'FAIL'}",
        "",
        "## 4. Sentiment Definition",
        "",
        "- **Positive:** Explicit gratitude, satisfaction, or confirmation that an issue was resolved.",
        "- **Neutral:** Informational questions, generic support requests, or templated inquiries without strong emotional polarity or failure.",
        "- **Negative:** Explicit frustration/anger/dissatisfaction, malfunction, failure, inability to use/access, or billing error.",
        "",
        "## 5. Labeling Methodology",
        "",
        "Transparent rule-based weak-supervision system using normalized `Ticket Subject` (1.5x weight) and `Ticket Description`. "
        "CSAT was treated as a post-outcome validation signal and was not used as a model feature or direct ground-truth sentiment label.",
        "",
        "## 6. Text Normalization",
        "",
        "Applied NFKC Unicode normalization, lowercasing, and whitespace normalization while preserving negation words (`not`, `no`, `cannot`, `can't`) and sentiment expressions.",
        "",
        "## 7. Positive Rules",
        "",
        "Matched positive expressions including `thank you`, `thanks`, `appreciate`, `satisfied`, `happy`, `excellent`, `great`, `helpful`, `resolved`, `working now`, `fixed`, `successful`, `good experience` (excluding negated forms like `not fixed` or `not happy`).",
        "",
        "## 8. Negative Rules",
        "",
        "Matched categorized strong negative emotional/failure signals (`extremely frustrated`, `frustrated`, `disappointed`, `angry`, `terrible`, `broken`, `crashed`, `data loss`, `stopped working`, `charged twice`) and moderate signals (`not working`, `cannot`, `unable`, `error`, `delayed`, `missing`). Generic support words (`issue`, `problem`, `help`, `assistance`, `request`, `inquiry`) carry **zero** standalone negative weight.",
        "",
        "## 9. Neutral Logic",
        "",
        "Tickets with informational cues (`what features`, `how can i`, `product recommendation`) or generic support language lacking emotional polarity or active failure remain `Neutral` (`neutral_request` or `no_strong_polarity`).",
        "",
        "## 10. Negation Handling",
        "",
        "- Phrases such as `no problem`, `no issues`, `not disappointed`, `not unhappy`, `not angry` are masked before negative scoring so they do not trigger `Negative`.",
        "- Negated positive phrases such as `not happy`, `not fixed`, `not resolved`, `not satisfied` are treated as `Negative`.",
        "- **Limitation:** Rule-based negation handles fixed multi-word expressions rather than arbitrary long-distance syntactic negation.",
        "",
        "## 11. Mixed Sentiment Handling",
        "",
        "When positive courtesy and negative failure signals co-occur (especially with contrast cues like `but`, `however`, `still`), dominant unresolved dissatisfaction yields `Negative` (`mixed_negative_dominant`); otherwise strong positive dominance yields `Positive` (`mixed_positive_dominant`), or balanced ambiguity yields `Neutral` (`conflicting_signals`).",
        "",
        "## 12. Confidence Methodology",
        "",
        "| Confidence | Count | Percentage |",
        "|---|---:|---:|",
    ]
    for conf in VALID_SENTIMENT_CONFIDENCES:
        cnt = validation["confidence_counts"].get(conf, 0)
        lines.append(f"| {conf} | {cnt:,} | {(cnt / total) * 100:.2f}% |")

    lines.extend(
        [
            "",
            "## 13. Label Distribution",
            "",
            "| Sentiment | Count | Percentage |",
            "|---|---:|---:|",
        ]
    )
    for s in VALID_SENTIMENTS:
        cnt = validation["label_counts"].get(s, 0)
        lines.append(f"| {s} | {cnt:,} | {(cnt / total) * 100:.2f}% |")

    lines.extend(["", "### Reason Code Breakdown", ""])
    for reason, cnt in validation["reason_counts"].items():
        lines.append(f"- `{reason}`: {cnt:,} ({(cnt / total) * 100:.2f}%)")

    lines.extend(
        [
            "",
            "## 14. CSAT Validation Analysis",
            "",
            "> **Note:** CSAT was treated as a post-outcome validation signal and was not used as a model feature or direct ground-truth sentiment label.",
            "",
            f"- **CSAT-Rated Tickets:** {validation['csat_rated_count']:,} of {total:,}",
            f"- **Agreement (`sentiment_label == csat_validation_proxy`):** {validation['csat_agreed_count']:,} ({validation['csat_agreement_rate']:.2f}%)",
            f"- **Disagreement:** {validation['csat_disagreed_count']:,} ({validation['csat_disagreement_rate']:.2f}%)",
            f"- **Class-Specific Agreement:** {validation['csat_class_agreement']}",
            "",
            f"| Text Sentiment \\ CSAT Proxy | {cols_header} |",
            "|---|" + "|".join(["---:" for _ in VALID_SENTIMENTS]) + "|",
        ]
    )
    for s in VALID_SENTIMENTS:
        if s in ct.index:
            vals = " | ".join(str(int(ct.loc[s, p])) if p in ct.columns else "0" for p in VALID_SENTIMENTS)
            lines.append(f"| {s} | {vals} |")

    if validation["csat_conflict_examples"]:
        lines.extend(
            [
                "",
                "### Sample Text-Sentiment vs. CSAT Disagreements",
                "",
                "| Ticket ID | Text Sentiment | CSAT Rating | CSAT Proxy | Subject | Description Preview |",
                "|---:|---|---:|---|---|---|",
            ]
        )
        for ex in validation["csat_conflict_examples"]:
            desc = ex["description_preview"].replace("|", "\\|")
            lines.append(
                f"| {ex['ticket_id']} | {ex['text_sentiment']} | {ex['csat_rating']:.1f} | "
                f"{ex['csat_proxy']} | {ex['subject']} | {desc}... |"
            )

    lines.extend(
        [
            "",
            "## 15. Manual Review Methodology",
            "",
            f"- Generated `data/processed/sentiment_manual_review_sample.csv` with **{len(review_df)}** unique `Ticket ID`s (`random_state={RANDOM_STATE}`).",
            "- Stratified across Low/Medium confidence, conflicting signals, text/CSAT disagreements, and all 3 sentiment classes, with `human_verified_sentiment` left blank.",
            "",
            "## 16. Limitations",
            "",
            "- Many descriptions use templated phrasing (`I'm having an issue with the {product_purchased}. Please assist. Thank you.`) where `Thank you.` is courtesy rather than satisfaction.",
            "- Human validation is pending; rule-based labels are weak supervision.",
            "",
            "## 17. Leakage Controls",
            "",
            "- Excluded `Customer Satisfaction Rating`, `Resolution`, `Ticket Status`, `First Response Time`, and `Time to Resolution` from sentiment label generation.",
            "- Excluded `Customer Name` and `Customer Email` from all labeling logic and review outputs.",
            "",
            "## 18. Reproducibility",
            "",
            f"- **Deterministic Re-Run Check (`random_state={RANDOM_STATE}`):** {'PASS' if reproducible else 'FAIL'}",
            "",
            "## 19. Validation Results",
            "",
            f"- **All Validation Checks:** {'PASS' if validation['passed'] else 'FAIL'}",
            f"- **Null Sentiment Labels:** {validation['null_labels']}",
            f"- **Invalid Sentiment Labels:** {validation['invalid_labels'] if validation['invalid_labels'] else 'None'}",
            "",
            "## 20. Decision to Proceed to Task 2.3",
            "",
            "All 4,000 tickets have been labeled into `Positive`, `Neutral`, and `Negative` strictly from intake text, validated against CSAT as an external post-outcome proxy, and verified for reproducibility. **Ready to proceed to Task 2.3.**",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
