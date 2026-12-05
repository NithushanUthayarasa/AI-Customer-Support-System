"""Intent labeling orchestration and manual-review sample generation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config.data_config import RANDOM_STATE, VALID_INTENTS
from src.labeling.intent_rules import (
    combine_ticket_text,
    detect_account_intent,
    detect_billing_intent,
    detect_general_intent,
    detect_service_intent,
    detect_technical_intent,
    resolve_intent_conflict,
)


def assign_label_confidence(decision: dict[str, Any]) -> str:
    """Return the label confidence level (High, Medium, Low)."""
    return str(decision["confidence"])


def assign_intent_label(
    subject: Any,
    description: Any,
    ticket_type: Any = None,
) -> dict[str, Any]:
    """Assign primary intent label, raw category, confidence, source, and review flag."""
    subj_norm, desc_norm, _ = combine_ticket_text(subject, description)

    billing_score, _ = detect_billing_intent(subj_norm, desc_norm)
    technical_score, _ = detect_technical_intent(subj_norm, desc_norm)
    account_score, _ = detect_account_intent(subj_norm, desc_norm)
    service_score, _ = detect_service_intent(subj_norm, desc_norm)
    general_score, _ = detect_general_intent(subj_norm, desc_norm)

    scores = {
        "Billing": billing_score,
        "Technical": technical_score,
        "Account": account_score,
        "Service": service_score,
        "General": general_score,
    }
    return resolve_intent_conflict(
        scores=scores,
        subject_norm=subj_norm,
        desc_norm=desc_norm,
        ticket_type=None if pd.isna(ticket_type) else str(ticket_type),
    )


def label_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic intent labeling to all rows without altering original columns."""
    out_df = df.copy()
    decisions = [
        assign_intent_label(
            subject=row["Ticket Subject"],
            description=row["Ticket Description"],
            ticket_type=row["Ticket Type"],
        )
        for _, row in out_df.iterrows()
    ]

    out_df["Ticket_Category_Raw"] = [d["raw_category"] for d in decisions]
    out_df["Ticket_Category"] = [d["final_category"] for d in decisions]
    out_df["intent_label_confidence"] = [assign_label_confidence(d) for d in decisions]
    out_df["intent_label_source"] = [d["source"] for d in decisions]
    out_df["intent_review_required"] = [bool(d["review_required"]) for d in decisions]
    out_df["intent_reason_code"] = [d["reason_code"] for d in decisions]
    return out_df


def create_manual_review_sample(
    labeled_df: pd.DataFrame,
    per_class_n: int = 10,
    low_conf_n: int = 25,
    mismatch_n: int = 25,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Build a reproducible, PII-free manual-review sample across classes and edge cases."""
    parts: list[pd.DataFrame] = []

    # Representative sample from each final class
    for intent in VALID_INTENTS:
        subset = labeled_df[labeled_df["Ticket_Category"] == intent]
        if not subset.empty:
            parts.append(
                subset.sample(
                    n=min(per_class_n, len(subset)),
                    replace=False,
                    random_state=random_state,
                )
            )

    # Low-confidence / Needs_Review records
    low_conf = labeled_df[
        (labeled_df["intent_label_confidence"] == "Low")
        | (labeled_df["Ticket_Category_Raw"] == "Needs_Review")
    ]
    if not low_conf.empty:
        parts.append(
            low_conf.sample(
                n=min(low_conf_n, len(low_conf)),
                replace=False,
                random_state=random_state,
            )
        )

    # Cases where text-first Ticket_Category differs from naive Ticket Type mapping
    naive_map = {
        "Billing inquiry": "Billing",
        "Refund request": "Billing",
        "Technical issue": "Technical",
        "Product inquiry": "General",
        "Cancellation request": "Service",
    }
    unusual = labeled_df[
        labeled_df["Ticket Type"].map(naive_map).fillna("") != labeled_df["Ticket_Category"]
    ]
    if not unusual.empty:
        parts.append(
            unusual.sample(
                n=min(mismatch_n, len(unusual)),
                replace=False,
                random_state=random_state,
            )
        )

    review_df = pd.concat(parts, axis=0).drop_duplicates(subset=["Ticket ID"]).sort_index()
    review_columns = [
        "Ticket ID",
        "Ticket Type",
        "Ticket Subject",
        "Ticket Description",
        "Ticket_Category",
        "intent_label_confidence",
        "intent_label_source",
        "intent_review_required",
    ]
    return review_df[review_columns].reset_index(drop=True)
