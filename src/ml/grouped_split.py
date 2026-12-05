"""Deterministic group-level multi-target stratified Train/Validation/Test split."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config.data_config import (
    RANDOM_STATE,
    SPLIT_RATIOS,
    VALID_INTENTS,
    VALID_SENTIMENTS,
)


def perform_grouped_stratified_split(
    grouped_df: pd.DataFrame,
    ratios: dict[str, float] = SPLIT_RATIOS,
    random_state: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame]:
    """Allocate whole split_group_id groups to train/validation/test minimizing multi-target deviation."""
    splits = ["train", "validation", "test"]
    total_rows = len(grouped_df)

    global_intent = {k: int((grouped_df["Intent"] == k).sum()) for k in VALID_INTENTS}
    global_sent = {k: int((grouped_df["Sentiment"] == k).sum()) for k in VALID_SENTIMENTS}

    target_size = {s: ratios[s] * total_rows for s in splits}
    target_intent = {s: {k: ratios[s] * global_intent[k] for k in VALID_INTENTS} for s in splits}
    target_sent = {s: {k: ratios[s] * global_sent[k] for k in VALID_SENTIMENTS} for s in splits}

    # Build group summaries
    group_records: list[dict[str, Any]] = []
    for gid, grp in grouped_df.groupby("split_group_id", sort=True):
        icounts = {k: int((grp["Intent"] == k).sum()) for k in VALID_INTENTS}
        scounts = {k: int((grp["Sentiment"] == k).sum()) for k in VALID_SENTIMENTS}
        group_records.append(
            {
                "split_group_id": gid,
                "size": len(grp),
                "has_positive": scounts["Positive"] > 0,
                "intent": icounts,
                "sentiment": scounts,
            }
        )

    # Deterministic shuffle for tie-breaking, then prioritize Positive-containing and multi-record groups
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(group_records))
    shuffled = [group_records[i] for i in perm]
    shuffled.sort(key=lambda g: (not g["has_positive"], -g["size"]))

    cur_size = {s: 0 for s in splits}
    cur_intent = {s: {k: 0 for k in VALID_INTENTS} for s in splits}
    cur_sent = {s: {k: 0 for k in VALID_SENTIMENTS} for s in splits}
    group_to_split: dict[str, str] = {}

    def _split_cost(s: str, add_size: int, add_i: dict[str, int], add_s: dict[str, int]) -> float:
        new_size = cur_size[s] + add_size
        size_err = ((new_size - target_size[s]) / max(target_size[s], 1.0)) ** 2
        intent_err = sum(
            (((cur_intent[s][k] + add_i[k]) - target_intent[s][k]) / max(target_intent[s][k], 1.0)) ** 2
            for k in VALID_INTENTS
        )
        sent_err = sum(
            (((cur_sent[s][k] + add_s[k]) - target_sent[s][k]) / max(target_sent[s][k], 1.0)) ** 2
            for k in VALID_SENTIMENTS
        )
        # Weight size and rare sentiment slightly higher to keep ratios tight
        return 2.0 * size_err + intent_err + 1.5 * sent_err

    for g in shuffled:
        # Marginal cost of adding g to each split
        best_split = min(
            splits,
            key=lambda s: _split_cost(s, g["size"], g["intent"], g["sentiment"]) - _split_cost(
                s, 0, {k: 0 for k in VALID_INTENTS}, {k: 0 for k in VALID_SENTIMENTS}
            ),
        )
        group_to_split[g["split_group_id"]] = best_split
        cur_size[best_split] += g["size"]
        for k in VALID_INTENTS:
            cur_intent[best_split][k] += g["intent"][k]
        for k in VALID_SENTIMENTS:
            cur_sent[best_split][k] += g["sentiment"][k]

    assigned = grouped_df["split_group_id"].map(group_to_split)
    result: dict[str, pd.DataFrame] = {}
    for s in splits:
        result[s] = grouped_df[assigned == s].sort_values("Ticket ID").reset_index(drop=True)
    return result
