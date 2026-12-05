"""Automated tests for Task 3.1: Leakage-Safe Grouped ML Split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    LEAKAGE_COLUMNS,
    ML_SPLIT_METADATA_PATH,
    ML_SPLIT_REPORT_PATH,
    ML_TEST_PATH,
    ML_TRAIN_PATH,
    ML_VAL_PATH,
    NEAR_DUP_THRESHOLD,
    RANDOM_STATE,
    SAMPLE_SIZE,
    SPLIT_RATIOS,
    VALID_INTENTS,
    VALID_SENTIMENTS,
)
from src.ml.duplicate_grouping import assign_leakage_groups
from src.ml.grouped_split import perform_grouped_stratified_split
from src.ml.run_ml_split import _load_aligned_ml_source
from src.ml.text_preprocessing import preprocess_text


def test_ml_split_files_and_4000_coverage() -> None:
    """Verify train + validation + test = 4,000 rows and all artifacts exist."""
    assert ML_TRAIN_PATH.exists()
    assert ML_VAL_PATH.exists()
    assert ML_TEST_PATH.exists()
    assert ML_SPLIT_METADATA_PATH.exists()
    assert ML_SPLIT_REPORT_PATH.exists()

    tr = pd.read_csv(ML_TRAIN_PATH)
    va = pd.read_csv(ML_VAL_PATH)
    te = pd.read_csv(ML_TEST_PATH)
    assert len(tr) + len(va) + len(te) == SAMPLE_SIZE


def test_no_ticket_id_or_group_overlap() -> None:
    """Verify zero Ticket ID overlap and zero split_group_id isolation violations."""
    tr = pd.read_csv(ML_TRAIN_PATH)
    va = pd.read_csv(ML_VAL_PATH)
    te = pd.read_csv(ML_TEST_PATH)

    tr_ids, va_ids, te_ids = set(tr["Ticket ID"]), set(va["Ticket ID"]), set(te["Ticket ID"])
    assert len(tr_ids & va_ids) == 0
    assert len(tr_ids & te_ids) == 0
    assert len(va_ids & te_ids) == 0

    tr_grp = set(tr["split_group_id"])
    va_grp = set(va["split_group_id"])
    te_grp = set(te["split_group_id"])
    assert len(tr_grp & va_grp) == 0
    assert len(tr_grp & te_grp) == 0
    assert len(va_grp & te_grp) == 0


def test_required_labels_and_text_availability() -> None:
    """Verify all splits have valid Intent/Sentiment labels and non-missing text."""
    for path in [ML_TRAIN_PATH, ML_VAL_PATH, ML_TEST_PATH]:
        df = pd.read_csv(path)
        assert df["Ticket Subject"].isna().sum() == 0
        assert df["Ticket Description"].isna().sum() == 0
        assert df["Intent"].isna().sum() == 0
        assert df["Sentiment"].isna().sum() == 0
        assert set(df["Intent"].unique()).issubset(set(VALID_INTENTS))
        assert set(df["Sentiment"].unique()).issubset(set(VALID_SENTIMENTS))


def test_no_pii_or_leakage_columns_in_ml_splits() -> None:
    """Verify PII and post-outcome leakage fields are excluded from ML CSVs."""
    forbidden = set(LEAKAGE_COLUMNS) | {"Customer Name", "Customer Email"}
    for path in [ML_TRAIN_PATH, ML_VAL_PATH, ML_TEST_PATH]:
        df = pd.read_csv(path)
        assert len(forbidden & set(df.columns)) == 0


def test_preprocessing_preserves_negations() -> None:
    """Verify deterministic preprocessing preserves negation tokens."""
    out = preprocess_text("  I CANNOT log in; it's NOT working & NEVER connects!  ")
    assert "cannot" in out
    assert "not" in out
    assert "never" in out


def test_determinism_and_metadata() -> None:
    """Verify repeated execution produces identical deterministic assignments."""
    aligned_df = _load_aligned_ml_source()
    g1, _ = assign_leakage_groups(aligned_df, similarity_threshold=NEAR_DUP_THRESHOLD)
    g2, _ = assign_leakage_groups(aligned_df, similarity_threshold=NEAR_DUP_THRESHOLD)
    assert g1.equals(g2)

    s1 = perform_grouped_stratified_split(g1, ratios=SPLIT_RATIOS, random_state=RANDOM_STATE)
    s2 = perform_grouped_stratified_split(g2, ratios=SPLIT_RATIOS, random_state=RANDOM_STATE)
    assert s1["train"].equals(s2["train"])
    assert s1["validation"].equals(s2["validation"])
    assert s1["test"].equals(s2["test"])

    meta = json.loads(ML_SPLIT_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["random_seed"] == 42
    assert meta["reproducible"] is True
