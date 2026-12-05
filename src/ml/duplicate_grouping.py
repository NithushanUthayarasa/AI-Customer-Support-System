"""Deterministic exact-duplicate and TF-IDF near-duplicate grouping."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from config.data_config import NEAR_DUP_THRESHOLD
from src.ml.text_preprocessing import preprocess_text


def _connected_components(n_items: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Compute connected components deterministically using Union-Find."""
    parent = list(range(n_items))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b in edges:
        union(a, b)

    groups: dict[int, list[int]] = {}
    for idx in range(n_items):
        root = find(idx)
        groups.setdefault(root, []).append(idx)
    return list(groups.values())


def assign_leakage_groups(
    df: pd.DataFrame,
    similarity_threshold: float = NEAR_DUP_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign exact_text_group_id and unified split_group_id (exact + near-duplicates)."""
    work_df = df.sort_values("Ticket ID").reset_index(drop=True).copy()

    norm_subj = work_df["Ticket Subject"].apply(preprocess_text)
    norm_desc = work_df["Ticket Description"].apply(preprocess_text)
    combined_norm = (norm_subj + " " + norm_desc).str.strip()

    # Level 1: Exact normalized Subject + Description groups
    exact_map: dict[str, int] = {}
    exact_group_ids: list[str] = []
    for txt in combined_norm:
        if txt not in exact_map:
            exact_map[txt] = len(exact_map)
        exact_group_ids.append(f"EXACT_{exact_map[txt]:04d}")
    work_df["exact_text_group_id"] = exact_group_ids

    # Count exact duplicate groups (size > 1)
    exact_sizes = work_df["exact_text_group_id"].value_counts()
    num_exact_dup_groups = int((exact_sizes > 1).sum())

    # Level 2: TF-IDF cosine similarity >= threshold
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(combined_norm)
    sim_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)

    upper_i, upper_j = np.where(np.triu(sim_matrix, k=1) >= similarity_threshold)
    edges = list(zip(upper_i.tolist(), upper_j.tolist()))

    # Also ensure identical exact_text_group_id rows are explicitly connected
    by_exact: dict[str, list[int]] = {}
    for idx, eg in enumerate(exact_group_ids):
        by_exact.setdefault(eg, []).append(idx)
    for idxs in by_exact.values():
        if len(idxs) > 1:
            base = idxs[0]
            for other in idxs[1:]:
                edges.append((base, other))

    components = _connected_components(len(work_df), edges)
    # Sort components deterministically by smallest index
    components.sort(key=lambda grp: min(grp))

    split_group_ids = [""] * len(work_df)
    for gid, members in enumerate(components):
        label = f"GRP_{gid:04d}"
        for m in members:
            split_group_ids[m] = label
    work_df["split_group_id"] = split_group_ids

    group_sizes = pd.Series([len(c) for c in components])
    multi_groups = int((group_sizes > 1).sum())
    singleton_groups = int((group_sizes == 1).sum())

    stats = {
        "total_records": len(work_df),
        "num_groups": len(components),
        "singleton_groups": singleton_groups,
        "multi_record_groups": multi_groups,
        "num_exact_duplicate_groups": num_exact_dup_groups,
        "num_near_duplicate_groups": multi_groups,
        "similarity_threshold": similarity_threshold,
        "largest_group_size": int(group_sizes.max()),
        "mean_group_size": round(float(group_sizes.mean()), 4),
        "median_group_size": round(float(group_sizes.median()), 2),
    }
    return work_df, stats
