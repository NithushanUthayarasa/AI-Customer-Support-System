"""Proportional stratified sampling (largest-remainder) and validation utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from config.data_config import (
    ID_COLUMN,
    RANDOM_STATE,
    SAMPLE_SIZE,
    SAMPLED_OUTPUT_PATH,
    STRATIFY_COLUMN,
)


def calculate_proportional_allocation(
    df: pd.DataFrame,
    stratify_col: str = STRATIFY_COLUMN,
    sample_size: int = SAMPLE_SIZE,
) -> tuple[dict[str, float], dict[str, int]]:
    """Compute exact proportional allocations and integer counts via largest-remainder."""
    if stratify_col not in df.columns:
        raise KeyError(f"Stratification column '{stratify_col}' not found in dataset.")

    total_rows = len(df)
    if total_rows < sample_size:
        raise ValueError(
            f"Cannot sample {sample_size} rows from dataset with only {total_rows} rows."
        )

    counts = df[stratify_col].value_counts(dropna=False)
    exact_allocations: dict[str, float] = {}
    floored_allocations: dict[str, int] = {}
    remainders: dict[str, float] = {}

    for category, count in counts.items():
        cat_key = str(category)
        exact = (int(count) / total_rows) * sample_size
        floored = math.floor(exact)
        exact_allocations[cat_key] = exact
        floored_allocations[cat_key] = floored
        remainders[cat_key] = exact - floored

    remaining_to_allocate = sample_size - sum(floored_allocations.values())
    final_allocations = dict(floored_allocations)

    # Deterministic tie-breaking: highest remainder first, then alphabetical category name
    ranked_categories = sorted(
        remainders.keys(),
        key=lambda cat: (-remainders[cat], cat),
    )
    for cat in ranked_categories[:remaining_to_allocate]:
        final_allocations[cat] += 1

    if sum(final_allocations.values()) != sample_size:
        raise RuntimeError(
            f"Allocation sum mismatch: expected {sample_size}, got {sum(final_allocations.values())}"
        )

    return exact_allocations, final_allocations


def sample_by_ticket_type(
    df: pd.DataFrame,
    allocations: dict[str, int],
    stratify_col: str = STRATIFY_COLUMN,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Independently sample exact allocated counts within each Ticket Type."""
    sampled_parts: list[pd.DataFrame] = []

    for category in sorted(allocations.keys()):
        target_n = allocations[category]
        subset = df[df[stratify_col].astype(str) == category]
        if len(subset) < target_n:
            raise ValueError(
                f"Category '{category}' has {len(subset)} rows, fewer than allocated {target_n}."
            )
        sampled_subset = subset.sample(
            n=target_n,
            replace=False,
            random_state=random_state,
        )
        sampled_parts.append(sampled_subset)

    sampled_df = pd.concat(sampled_parts, axis=0).sort_index()
    return sampled_df


def validate_sample(
    original_df: pd.DataFrame,
    sampled_df: pd.DataFrame,
    exact_allocations: dict[str, float],
    final_allocations: dict[str, int],
    stratify_col: str = STRATIFY_COLUMN,
    id_col: str = ID_COLUMN,
    expected_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    """Validate sample size, uniqueness, Ticket Type proportions, and duplicates."""
    selected_rows = len(sampled_df)
    unique_selected_indices = int(sampled_df.index.nunique())

    ticket_id_unique = False
    if id_col in sampled_df.columns:
        ticket_id_unique = bool(sampled_df[id_col].nunique(dropna=False) == selected_rows)

    orig_counts = original_df[stratify_col].value_counts(dropna=False)
    sample_counts = sampled_df[stratify_col].value_counts(dropna=False)
    orig_total = len(original_df)

    distribution_rows: list[dict[str, Any]] = []
    for category, orig_cnt in orig_counts.items():
        cat_key = str(category)
        samp_cnt = int(sample_counts.get(category, 0))
        distribution_rows.append(
            {
                "ticket_type": cat_key,
                "original_count": int(orig_cnt),
                "original_pct": round((int(orig_cnt) / orig_total) * 100, 2),
                "calculated_allocation": round(exact_allocations[cat_key], 4),
                "final_sample": samp_cnt,
                "sample_pct": round((samp_cnt / selected_rows) * 100, 2) if selected_rows else 0.0,
                "matches_allocation": samp_cnt == final_allocations[cat_key],
            }
        )

    exact_dups = int(sampled_df.duplicated(keep="first").sum())
    dup_ids = (
        int(sampled_df[id_col].duplicated(keep="first").sum())
        if id_col in sampled_df.columns
        else 0
    )
    dup_subject_desc = 0
    if "Ticket Subject" in sampled_df.columns and "Ticket Description" in sampled_df.columns:
        dup_subject_desc = int(
            sampled_df.duplicated(subset=["Ticket Subject", "Ticket Description"], keep="first").sum()
        )

    return {
        "selected_rows": selected_rows,
        "exactly_expected_size": selected_rows == expected_size,
        "unique_selected_rows": unique_selected_indices,
        "all_selected_rows_unique": unique_selected_indices == selected_rows,
        "ticket_id_unique": ticket_id_unique,
        "proportional_match": all(r["matches_allocation"] for r in distribution_rows),
        "distribution": distribution_rows,
        "sample_duplicates": {
            "exact_duplicate_rows": exact_dups,
            "duplicate_ticket_ids": dup_ids,
            "duplicate_subject_description": dup_subject_desc,
        },
    }


def check_reproducibility(
    df: pd.DataFrame,
    allocations: dict[str, int],
    stratify_col: str = STRATIFY_COLUMN,
    id_col: str = ID_COLUMN,
    random_state: int = RANDOM_STATE,
) -> bool:
    """Verify two independent sampling runs with the same seed select identical Ticket IDs."""
    run_one = sample_by_ticket_type(df, allocations, stratify_col=stratify_col, random_state=random_state)
    run_two = sample_by_ticket_type(df, allocations, stratify_col=stratify_col, random_state=random_state)

    indices_match = bool(run_one.index.equals(run_two.index))
    if id_col in df.columns:
        ids_match = bool(run_one[id_col].equals(run_two[id_col]))
        return indices_match and ids_match
    return indices_match


def save_sampled_dataset(
    sampled_df: pd.DataFrame,
    output_path: Path = SAMPLED_OUTPUT_PATH,
) -> Path:
    """Save the raw 4,000-ticket sampled dataset to CSV without altering original values."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sampled_df.to_csv(output_path, index=False)
    return output_path
