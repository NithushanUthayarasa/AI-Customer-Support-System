"""Exploratory Data Analysis (EDA) functions for the 4,000-ticket dataset."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from config.data_config import (
    CATEGORICAL_COLUMNS,
    EXPECTED_SEMANTIC_TYPES,
    ID_COLUMN,
    SAMPLE_SIZE,
    SAMPLED_OUTPUT_PATH,
    TEXT_COLUMNS,
)
from src.data.data_quality import (
    analyze_missing_values as _base_missing_values,
)
from src.data.load_data import compute_file_sha256


def load_dataset(file_path: Path = SAMPLED_OUTPUT_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate the 4,000-ticket sampled dataset."""
    target_path = Path(file_path)
    if not target_path.exists():
        raise FileNotFoundError(f"Sampled dataset not found: {target_path}")

    df = pd.read_csv(target_path)
    if len(df) != SAMPLE_SIZE:
        raise ValueError(
            f"Expected {SAMPLE_SIZE} rows in sampled dataset, found {len(df)}."
        )

    missing_cols = [col for col in EXPECTED_SEMANTIC_TYPES if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns in sampled dataset: {missing_cols}")

    metadata = {
        "source_path": str(target_path),
        "sha256": compute_file_sha256(target_path),
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
    }
    return df, metadata


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Produce a full structural summary of the dataset."""
    total_rows = len(df)
    column_summaries: list[dict[str, Any]] = []
    constant_columns: list[str] = []
    high_cardinality_columns: list[str] = []

    for col in df.columns:
        unique_cnt = int(df[col].nunique(dropna=True))
        missing_cnt = int(df[col].isna().sum())
        missing_pct = round((missing_cnt / total_rows) * 100, 2) if total_rows else 0.0
        if df[col].nunique(dropna=False) <= 1:
            constant_columns.append(col)
        if unique_cnt > 50:
            high_cardinality_columns.append(col)

        column_summaries.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "unique_count": unique_cnt,
                "missing_count": missing_cnt,
                "missing_pct": missing_pct,
            }
        )

    return {
        "row_count": total_rows,
        "column_count": int(df.shape[1]),
        "columns": column_summaries,
        "constant_columns": constant_columns,
        "high_cardinality_columns": high_cardinality_columns,
    }


def analyze_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze missingness across all columns of the 4,000-row dataset."""
    return _base_missing_values(df)


def analyze_numerical_features(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze true numerical features (Customer Age, Customer Satisfaction Rating)."""
    numeric_cols = ["Customer Age", "Customer Satisfaction Rating"]
    stats_by_col: dict[str, Any] = {}

    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = df[col]
        valid = series.dropna()
        q1 = float(np.percentile(valid, 25))
        q2 = float(np.percentile(valid, 50))
        q3 = float(np.percentile(valid, 75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        iqr_outliers = int(((valid < lower_fence) | (valid > upper_fence)).sum())

        stats_by_col[col] = {
            "count": int(valid.count()),
            "missing_count": int(series.isna().sum()),
            "missing_pct": round((int(series.isna().sum()) / len(df)) * 100, 2),
            "mean": round(float(valid.mean()), 2),
            "median": round(q2, 2),
            "std": round(float(valid.std()), 2),
            "min": round(float(valid.min()), 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "max": round(float(valid.max()), 2),
            "iqr_outliers": iqr_outliers,
        }

    # Detailed Customer Age check
    age_valid = df["Customer Age"].dropna()
    age_details = {
        "under_18": int((age_valid < 18).sum()),
        "over_100": int((age_valid > 100).sum()),
        "negative": int((age_valid < 0).sum()),
    }

    # Detailed Customer Satisfaction Rating distribution and relationships
    csat_counts = (
        df["Customer Satisfaction Rating"]
        .dropna()
        .value_counts()
        .sort_index()
    )
    total_rated = int(csat_counts.sum())
    csat_dist = [
        {
            "rating": int(k),
            "count": int(v),
            "pct_of_rated": round((int(v) / total_rated) * 100, 2) if total_rated else 0.0,
        }
        for k, v in csat_counts.items()
    ]

    csat_by_status = (
        df.groupby("Ticket Status")["Customer Satisfaction Rating"]
        .agg(["count", "mean", "median"])
        .reset_index()
        .to_dict(orient="records")
    )
    csat_by_type = (
        df.groupby("Ticket Type")["Customer Satisfaction Rating"]
        .agg(["count", "mean", "median"])
        .reset_index()
        .to_dict(orient="records")
    )
    csat_by_priority = (
        df.groupby("Ticket Priority")["Customer Satisfaction Rating"]
        .agg(["count", "mean", "median"])
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "summary": stats_by_col,
        "age_details": age_details,
        "csat_distribution": csat_dist,
        "csat_by_status": csat_by_status,
        "csat_by_type": csat_by_type,
        "csat_by_priority": csat_by_priority,
    }


def analyze_categorical_features(
    df: pd.DataFrame,
    cat_cols: list[str] = CATEGORICAL_COLUMNS,
) -> dict[str, Any]:
    """Analyze categorical distributions, rare categories, and formatting consistency."""
    total_rows = len(df)
    results: dict[str, Any] = {}

    for col in cat_cols:
        if col not in df.columns:
            continue
        series = df[col]
        counts = series.value_counts(dropna=False)
        distribution = [
            {
                "value": str(val) if pd.notna(val) else "<MISSING>",
                "count": int(cnt),
                "percentage": round((int(cnt) / total_rows) * 100, 2),
            }
            for val, cnt in counts.items()
        ]
        rare_categories = [
            item["value"] for item in distribution if item["percentage"] < 1.0
        ]

        non_null = series.dropna().astype(str)
        lower_unique = non_null.str.strip().str.lower().nunique()
        exact_unique = non_null.nunique()
        case_or_ws_inconsistencies = exact_unique - lower_unique

        results[col] = {
            "unique_count": int(series.nunique(dropna=True)),
            "missing_count": int(series.isna().sum()),
            "distribution": distribution,
            "rare_categories_count": len(rare_categories),
            "case_or_whitespace_inconsistencies": int(case_or_ws_inconsistencies),
        }

    return results


def analyze_text_features(
    df: pd.DataFrame,
    text_cols: list[str] = TEXT_COLUMNS,
) -> dict[str, Any]:
    """Analyze Ticket Subject, Ticket Description, and combined text characteristics."""
    combined_series = (
        df["Ticket Subject"].fillna("").astype(str)
        + " "
        + df["Ticket Description"].fillna("").astype(str)
    ).str.strip()

    fields: dict[str, pd.Series] = {
        col: df[col] for col in text_cols if col in df.columns
    }
    fields["Ticket Subject + Ticket Description (in-memory)"] = combined_series

    field_stats: dict[str, Any] = {}
    for name, series in fields.items():
        missing_count = int(series.isna().sum())
        non_null = series.dropna().astype(str)
        empty_count = int((non_null == "").sum())
        char_len = non_null.str.len()
        word_len = non_null.str.split().str.len()

        short_thresh = 10 if name == "Ticket Subject" else 50
        long_thresh = 20 if name == "Ticket Subject" else 380

        field_stats[name] = {
            "missing_count": missing_count,
            "empty_count": empty_count,
            "char_min": int(char_len.min()),
            "char_max": int(char_len.max()),
            "char_mean": round(float(char_len.mean()), 2),
            "char_median": round(float(char_len.median()), 2),
            "word_min": int(word_len.min()),
            "word_max": int(word_len.max()),
            "word_mean": round(float(word_len.mean()), 2),
            "word_median": round(float(word_len.median()), 2),
            "very_short_count": int((char_len < short_thresh).sum()),
            "very_short_threshold": short_thresh,
            "very_long_count": int((char_len > long_thresh).sum()),
            "very_long_threshold": long_thresh,
        }

    desc = df["Ticket Description"].fillna("").astype(str)
    placeholder_count = int(desc.str.contains(r"\{product_purchased\}", regex=True).sum())
    generic_opening_count = int(
        desc.str.startswith("I'm having an issue with the").sum()
    )

    return {
        "field_stats": field_stats,
        "quality_patterns": {
            "descriptions_with_template_placeholder": placeholder_count,
            "descriptions_with_template_placeholder_pct": round(
                (placeholder_count / len(df)) * 100, 2
            ),
            "descriptions_with_generic_opening": generic_opening_count,
            "descriptions_with_generic_opening_pct": round(
                (generic_opening_count / len(df)) * 100, 2
            ),
            "unique_subjects": int(df["Ticket Subject"].nunique()),
            "unique_descriptions": int(df["Ticket Description"].nunique()),
        },
    }


def analyze_text_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze exact duplicates on Subject, Description, and Subject + Description."""
    subj_dups = int(df["Ticket Subject"].duplicated(keep="first").sum())
    desc_dups = int(df["Ticket Description"].duplicated(keep="first").sum())
    pair_dups = int(
        df.duplicated(subset=["Ticket Subject", "Ticket Description"], keep="first").sum()
    )

    pair_groups = (
        df.groupby(["Ticket Subject", "Ticket Description"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    dup_pair_groups = pair_groups[pair_groups["count"] > 1]

    return {
        "subject_duplicate_rows": subj_dups,
        "description_duplicate_rows": desc_dups,
        "subject_description_duplicate_rows": pair_dups,
        "subject_description_duplicate_groups": int(len(dup_pair_groups)),
        "subject_description_affected_records": int(dup_pair_groups["count"].sum()),
    }


def _find_connected_components(n_items: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Group indices into connected components using Union-Find."""
    parent = list(range(n_items))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in edges:
        union(a, b)

    groups: dict[int, list[int]] = {}
    for idx in range(n_items):
        root = find(idx)
        groups.setdefault(root, []).append(idx)

    return [members for members in groups.values() if len(members) > 1]


def analyze_near_duplicates(
    df: pd.DataFrame,
    similarity_threshold: float = 0.85,
) -> dict[str, Any]:
    """Detect near-duplicate tickets using TF-IDF cosine similarity."""
    texts = (
        df["Ticket Subject"].fillna("").astype(str)
        + " "
        + df["Ticket Description"].fillna("").astype(str)
    ).str.lower().apply(lambda s: re.sub(r"\s+", " ", s).strip())

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(texts)
    sim_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)

    # Upper triangle pairs exceeding threshold
    upper_i, upper_j = np.where(np.triu(sim_matrix, k=1) >= similarity_threshold)
    edges = list(zip(upper_i.tolist(), upper_j.tolist()))
    components = _find_connected_components(len(df), edges)

    affected_records = sum(len(g) for g in components)
    approx_rate = round((affected_records / len(df)) * 100, 2) if len(df) else 0.0

    sample_groups: list[dict[str, Any]] = []
    for grp in sorted(components, key=len, reverse=True)[:5]:
        first_idx = grp[0]
        sample_groups.append(
            {
                "group_size": len(grp),
                "ticket_types": sorted(df.iloc[grp]["Ticket Type"].astype(str).unique().tolist()),
                "subject": str(df.iloc[first_idx]["Ticket Subject"]),
                "description_preview": str(df.iloc[first_idx]["Ticket Description"])[:110],
            }
        )

    return {
        "similarity_threshold": similarity_threshold,
        "near_duplicate_pairs": len(edges),
        "near_duplicate_groups": len(components),
        "affected_records": affected_records,
        "approximate_duplicate_rate_pct": approx_rate,
        "sample_groups": sample_groups,
    }


def analyze_target_candidates(df: pd.DataFrame) -> dict[str, Any]:
    """Investigate Intent, Sentiment, and Priority target candidates and class imbalance."""
    total_rows = len(df)

    # 1. Intent candidate: Ticket Type
    tt_counts = df["Ticket Type"].value_counts()
    tt_max, tt_min = int(tt_counts.max()), int(tt_counts.min())
    intent_imbalance = round(tt_max / tt_min, 2) if tt_min else None

    # 2. Sentiment proxy candidate: Customer Satisfaction Rating
    csat = df["Customer Satisfaction Rating"].dropna()
    sentiment_proxy_counts = {
        "Negative (1-2)": int((csat <= 2).sum()),
        "Neutral (3)": int((csat == 3).sum()),
        "Positive (4-5)": int((csat >= 4).sum()),
    }
    rated_total = int(len(csat))
    sent_max = max(sentiment_proxy_counts.values())
    sent_min = min(sentiment_proxy_counts.values())
    sentiment_imbalance = round(sent_max / sent_min, 2) if sent_min else None

    # 3. Priority candidate: Ticket Priority
    pr_counts = df["Ticket Priority"].value_counts()
    pr_max, pr_min = int(pr_counts.max()), int(pr_counts.min())
    priority_imbalance = round(pr_max / pr_min, 2) if pr_min else None

    return {
        "intent_candidate": {
            "source_column": "Ticket Type",
            "total_rows": total_rows,
            "missing_count": int(df["Ticket Type"].isna().sum()),
            "distribution": {str(k): int(v) for k, v in tt_counts.items()},
            "majority_class": str(tt_counts.idxmax()),
            "minority_class": str(tt_counts.idxmin()),
            "imbalance_ratio": intent_imbalance,
        },
        "sentiment_candidate": {
            "proxy_column": "Customer Satisfaction Rating",
            "rated_rows": rated_total,
            "missing_ratings": int(df["Customer Satisfaction Rating"].isna().sum()),
            "missing_pct": round((int(df["Customer Satisfaction Rating"].isna().sum()) / total_rows) * 100, 2),
            "proxy_distribution": sentiment_proxy_counts,
            "majority_class": max(sentiment_proxy_counts, key=sentiment_proxy_counts.get),
            "minority_class": min(sentiment_proxy_counts, key=sentiment_proxy_counts.get),
            "imbalance_ratio": sentiment_imbalance,
        },
        "priority_candidate": {
            "source_column": "Ticket Priority",
            "total_rows": total_rows,
            "missing_count": int(df["Ticket Priority"].isna().sum()),
            "distribution": {str(k): int(v) for k, v in pr_counts.items()},
            "majority_class": str(pr_counts.idxmax()),
            "minority_class": str(pr_counts.idxmin()),
            "imbalance_ratio": priority_imbalance,
        },
    }


def analyze_relationships(df: pd.DataFrame) -> dict[str, Any]:
    """Compute key cross-tabulations and group summaries between variables."""
    type_x_priority = pd.crosstab(df["Ticket Type"], df["Ticket Priority"]).to_dict()
    type_x_status = pd.crosstab(df["Ticket Type"], df["Ticket Status"]).to_dict()
    type_x_channel = pd.crosstab(df["Ticket Type"], df["Ticket Channel"]).to_dict()

    priority_x_csat = (
        df.groupby("Ticket Priority")["Customer Satisfaction Rating"]
        .agg(["count", "mean", "median"])
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )
    status_x_csat = (
        df.groupby("Ticket Status")["Customer Satisfaction Rating"]
        .agg(["count", "mean", "median"])
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "type_x_priority": type_x_priority,
        "type_x_status": type_x_status,
        "type_x_channel": type_x_channel,
        "priority_x_csat": priority_x_csat,
        "status_x_csat": status_x_csat,
    }


def analyze_anomalies(df: pd.DataFrame) -> dict[str, Any]:
    """Identify anomalies across numerical, date, time, and text fields."""
    frt = pd.to_datetime(df["First Response Time"], errors="coerce")
    ttr = pd.to_datetime(df["Time to Resolution"], errors="coerce")
    both_valid = frt.notna() & ttr.notna()
    negative_duration_count = int(((ttr[both_valid] - frt[both_valid]).dt.total_seconds() < 0).sum())

    purchase_dates = pd.to_datetime(df["Date of Purchase"], errors="coerce")
    malformed_dates = int(purchase_dates.isna().sum())

    age = df["Customer Age"]
    invalid_ages = int(((age < 0) | (age > 120)).sum())

    csat = df["Customer Satisfaction Rating"].dropna()
    invalid_ratings = int(((csat < 1) | (csat > 5)).sum())

    desc_len = df["Ticket Description"].fillna("").astype(str).str.len()
    placeholder_count = int(
        df["Ticket Description"].fillna("").astype(str).str.contains(r"\{product_purchased\}", regex=True).sum()
    )

    return {
        "invalid_ages": invalid_ages,
        "invalid_ratings": invalid_ratings,
        "malformed_purchase_dates": malformed_dates,
        "min_purchase_date": str(purchase_dates.min().date()) if purchase_dates.notna().any() else None,
        "max_purchase_date": str(purchase_dates.max().date()) if purchase_dates.notna().any() else None,
        "both_response_and_resolution_present": int(both_valid.sum()),
        "negative_resolution_duration_count": negative_duration_count,
        "negative_resolution_duration_pct": round(
            (negative_duration_count / int(both_valid.sum())) * 100, 2
        )
        if both_valid.sum()
        else 0.0,
        "min_description_chars": int(desc_len.min()),
        "max_description_chars": int(desc_len.max()),
        "template_placeholder_count": placeholder_count,
    }
