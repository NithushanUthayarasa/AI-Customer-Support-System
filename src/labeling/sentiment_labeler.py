"""Sentiment labeling orchestration, CSAT validation proxy, and manual review sampling."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config.data_config import RANDOM_STATE, VALID_SENTIMENTS
from src.labeling.sentiment_rules import classify_intake_sentiment


def assign_sentiment_label(subject: Any, description: Any) -> dict[str, Any]:
    """Assign intake-text sentiment strictly from Subject and Description (no CSAT/leakage)."""
    return classify_intake_sentiment(subject=subject, description=description)


def compute_csat_validation_proxy(rating: Any) -> str | None:
    """Map post-outcome CSAT (1-5) to a supporting validation proxy, never ground truth."""
    if rating is None or pd.isna(rating):
        return None
    val = float(rating)
    if val <= 2.0:
        return "Negative"
    if val == 3.0:
        return "Neutral"
    return "Positive"


def label_sentiment_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic intake-text sentiment labeling to all 4,000 rows."""
    out_df = df.copy()
    decisions = [
        assign_sentiment_label(
            subject=row["Ticket Subject"],
            description=row["Ticket Description"],
        )
        for _, row in out_df.iterrows()
    ]

    out_df["sentiment_label"] = [d["sentiment_label"] for d in decisions]
    out_df["sentiment_confidence"] = [d["sentiment_confidence"] for d in decisions]
    out_df["sentiment_reason"] = [d["sentiment_reason"] for d in decisions]
    out_df["sentiment_source"] = [d["sentiment_source"] for d in decisions]

    csat_proxies = [
        compute_csat_validation_proxy(r) for r in out_df["Customer Satisfaction Rating"]
    ]
    out_df["csat_validation_proxy"] = csat_proxies
    out_df["sentiment_csat_agreement"] = [
        (s == p) if p is not None else pd.NA
        for s, p in zip(out_df["sentiment_label"], csat_proxies)
    ]
    return out_df


def create_sentiment_manual_review_sample(
    labeled_df: pd.DataFrame,
    target_size: int = 130,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Create a deterministic, PII-free manual review sample (~100-150 rows)."""
    parts: list[pd.DataFrame] = []

    # 1. Low-confidence predictions
    low_conf = labeled_df[labeled_df["sentiment_confidence"] == "Low"]
    if not low_conf.empty:
        parts.append(low_conf.sample(n=min(25, len(low_conf)), replace=False, random_state=random_state))

    # 2. Medium-confidence predictions
    med_conf = labeled_df[labeled_df["sentiment_confidence"] == "Medium"]
    if not med_conf.empty:
        parts.append(med_conf.sample(n=min(20, len(med_conf)), replace=False, random_state=random_state))

    # 3. Conflicting / mixed sentiment signals
    conflicts = labeled_df[
        labeled_df["sentiment_reason"].isin(
            ["conflicting_signals", "mixed_negative_dominant", "mixed_positive_dominant"]
        )
    ]
    if not conflicts.empty:
        parts.append(conflicts.sample(n=min(20, len(conflicts)), replace=False, random_state=random_state))

    # 4. Text / CSAT disagreements
    disagreements = labeled_df[labeled_df["sentiment_csat_agreement"] == False]  # noqa: E712
    if not disagreements.empty:
        parts.append(
            disagreements.sample(n=min(25, len(disagreements)), replace=False, random_state=random_state)
        )

    # 5. Representative examples from each sentiment class
    for sentiment in VALID_SENTIMENTS:
        cls_df = labeled_df[labeled_df["sentiment_label"] == sentiment]
        if not cls_df.empty:
            parts.append(cls_df.sample(n=min(15, len(cls_df)), replace=False, random_state=random_state))

    combined = pd.concat(parts, axis=0).drop_duplicates(subset=["Ticket ID"])

    if len(combined) < target_size:
        remaining = labeled_df[~labeled_df["Ticket ID"].isin(combined["Ticket ID"])]
        need = min(target_size - len(combined), len(remaining))
        if need > 0:
            combined = pd.concat(
                [combined, remaining.sample(n=need, replace=False, random_state=random_state)],
                axis=0,
            )

    combined = combined.sort_values("Ticket ID").reset_index(drop=True)

    return pd.DataFrame(
        {
            "Ticket ID": combined["Ticket ID"],
            "Ticket Subject": combined["Ticket Subject"],
            "Ticket Description": combined["Ticket Description"],
            "sentiment_label": combined["sentiment_label"],
            "sentiment_confidence": combined["sentiment_confidence"],
            "sentiment_reason": combined["sentiment_reason"],
            "csat_validation_proxy": combined["csat_validation_proxy"],
            "human_verified_sentiment": "",
            "human_review_notes": "",
        }
    )
