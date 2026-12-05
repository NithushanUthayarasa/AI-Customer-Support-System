"""Safe dataset discovery, loading, and schema inspection utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from config.data_config import EXPECTED_SEMANTIC_TYPES, RAW_DATA_DIR


def compute_file_sha256(file_path: Path) -> str:
    """Compute the SHA-256 checksum of a file without modifying it."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_raw_dataset(raw_dir: Path = RAW_DATA_DIR) -> dict[str, Any]:
    """Inspect the raw directory and identify the customer-support CSV dataset."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    candidates: list[dict[str, Any]] = []
    for path in sorted(raw_dir.iterdir()):
        if path.is_file():
            candidates.append(
                {
                    "name": path.name,
                    "extension": path.suffix.lower(),
                    "size_bytes": path.stat().st_size,
                    "path": path,
                }
            )

    csv_candidates = [c for c in candidates if c["extension"] == ".csv"]
    if not csv_candidates:
        raise FileNotFoundError(f"No CSV dataset found in raw directory: {raw_dir}")

    # Prefer a CSV whose name references support/ticket if multiple CSVs exist
    selected = next(
        (
            c
            for c in csv_candidates
            if "ticket" in c["name"].lower() or "support" in c["name"].lower()
        ),
        csv_candidates[0],
    )

    return {
        "raw_dir": str(raw_dir),
        "candidates": [
            {k: str(v) if isinstance(v, Path) else v for k, v in c.items()}
            for c in candidates
        ],
        "selected_file": selected["path"],
        "selected_filename": selected["name"],
        "sha256": compute_file_sha256(selected["path"]),
    }


def load_dataset(file_path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the raw dataset safely using pandas and return (DataFrame, metadata)."""
    discovery_info: dict[str, Any] = {}
    if file_path is None:
        discovery_info = discover_raw_dataset()
        target_path = Path(discovery_info["selected_file"])
    else:
        target_path = Path(file_path)
        if not target_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {target_path}")
        discovery_info = {
            "raw_dir": str(target_path.parent),
            "candidates": [
                {
                    "name": target_path.name,
                    "extension": target_path.suffix.lower(),
                    "size_bytes": target_path.stat().st_size,
                    "path": str(target_path),
                }
            ],
            "selected_file": str(target_path),
            "selected_filename": target_path.name,
            "sha256": compute_file_sha256(target_path),
        }

    df = pd.read_csv(target_path)
    if df.empty:
        raise ValueError(f"Loaded dataset is empty: {target_path}")

    metadata = {
        "source_filename": target_path.name,
        "source_path": str(target_path),
        "sha256_before": discovery_info["sha256"],
        "candidates": discovery_info["candidates"],
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    return df, metadata


def _assess_dtype_alignment(series: pd.Series, expected_semantic: str) -> str:
    """Assess whether a pandas dtype aligns with its expected semantic type."""
    dtype_str = str(series.dtype)
    if expected_semantic == "identifier":
        return "OK" if pd.api.types.is_integer_dtype(series) or pd.api.types.is_string_dtype(series) else f"Unexpected ({dtype_str})"
    if expected_semantic == "numerical":
        return "OK" if pd.api.types.is_numeric_dtype(series) else f"Unexpected ({dtype_str})"
    if expected_semantic in {"text", "identifier/PII", "categorical", "categorical/text"}:
        return "OK" if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series) else f"Unexpected ({dtype_str})"
    if expected_semantic == "date":
        return f"Stored as {dtype_str} (date string; parseable on demand)"
    if expected_semantic == "numerical/time":
        return f"Stored as {dtype_str} (timestamp string rather than numeric duration)"
    return f"Unmapped ({dtype_str})"


def inspect_schema(
    df: pd.DataFrame,
    expected_types: dict[str, str] = EXPECTED_SEMANTIC_TYPES,
) -> dict[str, Any]:
    """Validate dataset columns, data types, and missing percentages against expectations."""
    total_rows = len(df)
    column_records: list[dict[str, Any]] = []

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows else 0.0
        expected_sem = expected_types.get(col, "unexpected/unmapped")
        column_records.append(
            {
                "column": col,
                "found": col in expected_types,
                "dtype": str(df[col].dtype),
                "expected_semantic_type": expected_sem,
                "type_assessment": _assess_dtype_alignment(df[col], expected_sem),
                "missing_count": missing_count,
                "missing_pct": missing_pct,
            }
        )

    missing_expected = [col for col in expected_types if col not in df.columns]
    unexpected_columns = [col for col in df.columns if col not in expected_types]

    return {
        "columns": column_records,
        "missing_expected_columns": missing_expected,
        "unexpected_columns": unexpected_columns,
    }
