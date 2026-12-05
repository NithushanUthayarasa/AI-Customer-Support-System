"""Data-quality, duplicate, text, categorical, numerical, PII, and leakage analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config.data_config import (
    CATEGORICAL_COLUMNS,
    ID_COLUMN,
    LEAKAGE_COLUMNS,
    MISSING_STRING_REPRESENTATIONS,
    NUMERICAL_COLUMNS,
    PII_COLUMNS,
    TEXT_COLUMNS,
)


def analyze_missing_values(
    df: pd.DataFrame,
    string_markers: list[str] = MISSING_STRING_REPRESENTATIONS,
) -> dict[str, Any]:
    """Analyze standard NaN missing values and string-encoded missing markers per column."""
    total_rows = len(df)
    per_column: list[dict[str, Any]] = []
    marker_hits: list[dict[str, Any]] = []

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
        per_column.append(
            {
                "column": col,
                "total_rows": total_rows,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
            }
        )

        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            non_null = df[col].dropna().astype(str)
            counts_by_marker: dict[str, int] = {}
            for marker in string_markers:
                if marker in {"", " "}:
                    cnt = int((non_null == marker).sum())
                else:
                    cnt = int((non_null.str.strip() == marker).sum())
                if cnt > 0:
                    counts_by_marker[repr(marker)] = cnt
            if counts_by_marker:
                marker_hits.append({"column": col, "markers": counts_by_marker})

    total_missing_cells = int(df.isna().sum().sum())
    return {
        "total_rows": total_rows,
        "total_missing_cells": total_missing_cells,
        "columns_with_missing": sum(1 for c in per_column if c["missing_count"] > 0),
        "per_column": per_column,
        "string_marker_hits": marker_hits,
    }


def analyze_duplicates(df: pd.DataFrame, id_col: str = ID_COLUMN) -> dict[str, Any]:
    """Analyze exact row duplicates, Ticket ID duplicates, and Subject+Description duplicates."""
    total_rows = len(df)
    exact_dup_mask = df.duplicated(keep="first")
    exact_dup_count = int(exact_dup_mask.sum())
    exact_dup_pct = round((exact_dup_count / total_rows) * 100, 2) if total_rows else 0.0

    id_analysis: dict[str, Any] = {"present": id_col in df.columns}
    if id_col in df.columns:
        id_counts = df[id_col].value_counts(dropna=False)
        dup_ids = id_counts[id_counts > 1]
        id_analysis.update(
            {
                "total_ids": int(df[id_col].notna().sum()),
                "unique_ids": int(df[id_col].nunique(dropna=True)),
                "duplicate_id_values": int(len(dup_ids)),
                "affected_records": int(dup_ids.sum()),
                "top_duplicated_ids": [
                    {"ticket_id": int(k) if pd.notna(k) else None, "count": int(v)}
                    for k, v in dup_ids.head(20).items()
                ],
            }
        )

    text_dup_analysis: dict[str, Any] = {
        "present": "Ticket Subject" in df.columns and "Ticket Description" in df.columns
    }
    if text_dup_analysis["present"]:
        pair_counts = (
            df.groupby(["Ticket Subject", "Ticket Description"], dropna=False)
            .size()
            .reset_index(name="count")
        )
        dup_pairs = pair_counts[pair_counts["count"] > 1].sort_values(
            "count", ascending=False
        )
        text_dup_analysis.update(
            {
                "duplicated_combinations": int(len(dup_pairs)),
                "affected_records": int(dup_pairs["count"].sum()),
                "top_duplicate_groups": [
                    {
                        "subject": str(row["Ticket Subject"]),
                        "description_preview": str(row["Ticket Description"])[:100],
                        "count": int(row["count"]),
                    }
                    for _, row in dup_pairs.head(10).iterrows()
                ],
            }
        )

    return {
        "total_rows": total_rows,
        "exact_duplicate_rows": exact_dup_count,
        "exact_duplicate_pct": exact_dup_pct,
        "ticket_id_duplicates": id_analysis,
        "subject_description_duplicates": text_dup_analysis,
    }


def analyze_text_quality(
    df: pd.DataFrame,
    text_cols: list[str] = TEXT_COLUMNS,
) -> dict[str, Any]:
    """Compute raw text quality metrics without modifying any text."""
    results: dict[str, Any] = {}
    for col in text_cols:
        if col not in df.columns:
            continue
        series = df[col]
        missing_count = int(series.isna().sum())
        non_null = series.dropna().astype(str)
        empty_count = int((non_null == "").sum())
        whitespace_only_count = int(((non_null.str.strip() == "") & (non_null != "")).sum())

        char_lengths = non_null.str.len()
        word_counts = non_null.str.split().str.len()
        short_threshold = 10 if col == "Ticket Subject" else 20
        extremely_short_count = int((char_lengths < short_threshold).sum())

        results[col] = {
            "total_rows": len(series),
            "missing_count": missing_count,
            "empty_string_count": empty_count,
            "whitespace_only_count": whitespace_only_count,
            "char_length": {
                "min": int(char_lengths.min()) if len(char_lengths) else 0,
                "max": int(char_lengths.max()) if len(char_lengths) else 0,
                "mean": round(float(char_lengths.mean()), 2) if len(char_lengths) else 0.0,
                "median": round(float(char_lengths.median()), 2) if len(char_lengths) else 0.0,
            },
            "word_count": {
                "min": int(word_counts.min()) if len(word_counts) else 0,
                "max": int(word_counts.max()) if len(word_counts) else 0,
                "mean": round(float(word_counts.mean()), 2) if len(word_counts) else 0.0,
                "median": round(float(word_counts.median()), 2) if len(word_counts) else 0.0,
            },
            "short_threshold_chars": short_threshold,
            "extremely_short_count": extremely_short_count,
        }
    return results


def analyze_categorical_values(
    df: pd.DataFrame,
    cat_cols: list[str] = CATEGORICAL_COLUMNS,
) -> dict[str, Any]:
    """Inspect unique values and frequency distributions for categorical fields."""
    total_rows = len(df)
    results: dict[str, Any] = {}

    for col in cat_cols:
        if col not in df.columns:
            continue
        counts = df[col].value_counts(dropna=False)
        distribution = [
            {
                "value": str(val) if pd.notna(val) else "<MISSING>",
                "count": int(cnt),
                "percentage": round((int(cnt) / total_rows) * 100, 2) if total_rows else 0.0,
            }
            for val, cnt in counts.items()
        ]
        results[col] = {
            "unique_count": int(df[col].nunique(dropna=True)),
            "missing_count": int(df[col].isna().sum()),
            "distribution": distribution,
        }
    return results


def analyze_numerical_values(
    df: pd.DataFrame,
    num_cols: list[str] = NUMERICAL_COLUMNS,
) -> dict[str, Any]:
    """Validate numerical and timestamp/duration fields without altering data."""
    numeric_summary: dict[str, Any] = {}
    time_summary: dict[str, Any] = {}

    for col in num_cols:
        if col not in df.columns:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            series = df[col]
            valid = series.dropna()
            invalid_notes: list[str] = []

            if col == "Customer Age":
                neg_count = int((valid < 0).sum())
                impossible_count = int((valid > 120).sum())
                under_18_count = int((valid < 18).sum())
                if neg_count:
                    invalid_notes.append(f"Negative age values: {neg_count}")
                if impossible_count:
                    invalid_notes.append(f"Age > 120 values: {impossible_count}")
                if not invalid_notes:
                    invalid_notes.append(f"No negative or >120 ages (min={int(valid.min())}, under 18={under_18_count})")
            elif col == "Customer Satisfaction Rating":
                out_of_scale = int(((valid < 1) | (valid > 5)).sum())
                if out_of_scale:
                    invalid_notes.append(f"Ratings outside [1, 5]: {out_of_scale}")
                else:
                    invalid_notes.append("All non-null ratings fall within [1.0, 5.0]")

            numeric_summary[col] = {
                "count": int(valid.count()),
                "missing_count": int(series.isna().sum()),
                "mean": round(float(valid.mean()), 2) if len(valid) else None,
                "median": round(float(valid.median()), 2) if len(valid) else None,
                "std": round(float(valid.std()), 2) if len(valid) else None,
                "min": round(float(valid.min()), 2) if len(valid) else None,
                "p25": round(float(np.percentile(valid, 25)), 2) if len(valid) else None,
                "p75": round(float(np.percentile(valid, 75)), 2) if len(valid) else None,
                "max": round(float(valid.max()), 2) if len(valid) else None,
                "validation_notes": invalid_notes,
            }
        else:
            parsed = pd.to_datetime(df[col], errors="coerce")
            non_null_raw = int(df[col].notna().sum())
            parsed_valid = int(parsed.notna().sum())
            unparseable = non_null_raw - parsed_valid
            time_summary[col] = {
                "raw_dtype": str(df[col].dtype),
                "non_null_count": non_null_raw,
                "missing_count": int(df[col].isna().sum()),
                "parsed_valid_timestamps": parsed_valid,
                "unparseable_count": unparseable,
                "min_timestamp": str(parsed.min()) if parsed_valid else None,
                "max_timestamp": str(parsed.max()) if parsed_valid else None,
            }

    # Cross-field check: Time to Resolution earlier than First Response Time
    cross_field_notes: dict[str, Any] = {}
    if "First Response Time" in df.columns and "Time to Resolution" in df.columns:
        frt = pd.to_datetime(df["First Response Time"], errors="coerce")
        ttr = pd.to_datetime(df["Time to Resolution"], errors="coerce")
        both_valid = frt.notna() & ttr.notna()
        duration_hours = (ttr[both_valid] - frt[both_valid]).dt.total_seconds() / 3600.0
        negative_duration_count = int((duration_hours < 0).sum())
        cross_field_notes = {
            "both_timestamps_present": int(both_valid.sum()),
            "negative_resolution_duration_count": negative_duration_count,
            "negative_resolution_duration_pct": round(
                (negative_duration_count / int(both_valid.sum())) * 100, 2
            )
            if both_valid.sum()
            else 0.0,
            "min_duration_hours": round(float(duration_hours.min()), 2) if len(duration_hours) else None,
            "max_duration_hours": round(float(duration_hours.max()), 2) if len(duration_hours) else None,
        }

    return {
        "numeric_fields": numeric_summary,
        "time_fields": time_summary,
        "cross_field_time_checks": cross_field_notes,
    }


def assess_pii_and_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Document PII fields and ML data-leakage risks without altering the raw dataset."""
    pii_review = [
        {
            "column": col,
            "present": col in df.columns,
            "category": "Direct PII / Identifier",
            "policy": "Preserve in raw/sampled CSV; NEVER use as ML model input feature.",
        }
        for col in PII_COLUMNS
    ]

    leakage_reasons = {
        "Ticket Type": "Original dataset label; may inform label engineering for Ticket_Category, must NOT be an input feature for intent classification.",
        "Ticket Priority": "Target/post-triage attribute; must NOT be an input feature for priority or intake-time models.",
        "Resolution": "Post-resolution text unavailable when a ticket is received; causes severe target/temporal leakage.",
        "Ticket Status": "Post-intake lifecycle state (e.g., Closed, Pending); unavailable at ticket arrival.",
        "First Response Time": "Operational timestamp recorded after ticket intake; unavailable at initial routing.",
        "Time to Resolution": "Post-resolution timestamp unavailable at intake.",
        "Customer Satisfaction Rating": "Post-resolution survey score; may serve as sentiment label proxy, must NOT be an input feature.",
    }

    leakage_review = [
        {
            "column": col,
            "present": col in df.columns,
            "risk": leakage_reasons[col],
        }
        for col in LEAKAGE_COLUMNS
    ]

    return {
        "pii_fields": pii_review,
        "leakage_fields": leakage_review,
        "primary_ml_inputs": ["Ticket Subject", "Ticket Description"],
    }
