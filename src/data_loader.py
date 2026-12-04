"""Module A: Data collection, CSV loading, schema validation, and quality inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, IO

import pandas as pd

from src.config import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    FEATURE_SPECS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)


class DatasetLoadError(ValueError):
    """Raised when an agricultural CSV dataset cannot be loaded or fails validation."""


def load_csv_dataset(source: str | Path | IO[bytes] | IO[str] | None = None) -> pd.DataFrame:
    """Load an agricultural CSV dataset from a path or uploaded file-like buffer.

    Args:
        source: File path or file-like object. Defaults to ``DEFAULT_DATASET_PATH``.

    Returns:
        Loaded Pandas DataFrame with stripped column headers.

    Raises:
        DatasetLoadError: If file is missing, unreadable, empty, or lacks required columns.
    """
    target = DEFAULT_DATASET_PATH if source is None else source

    try:
        if isinstance(target, (str, Path)):
            path = Path(target)
            if not path.exists():
                raise DatasetLoadError(
                    f"Dataset file not found at '{path}'. "
                    "Run 'python scripts/generate_sample_data.py' to create the sample dataset."
                )
            df = pd.read_csv(path)
        else:
            if hasattr(target, "seek"):
                target.seek(0)
            df = pd.read_csv(target)
    except DatasetLoadError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError("The uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetLoadError(f"Could not parse CSV file: {exc}") from exc
    except Exception as exc:
        raise DatasetLoadError(f"Failed to load dataset: {exc}") from exc

    if df.empty:
        raise DatasetLoadError("The loaded CSV dataset contains 0 rows.")

    df.columns = [str(col).strip() for col in df.columns]
    schema_check = validate_dataset_schema(df)
    if not schema_check["is_valid"]:
        missing = ", ".join(schema_check["missing_columns"])
        raise DatasetLoadError(
            f"Missing required agricultural columns: {missing}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    return df


def validate_dataset_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Validate that a DataFrame contains all required crop dataset columns."""
    cols = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in cols]
    extra_cols = [c for c in cols if c not in REQUIRED_COLUMNS]
    return {
        "is_valid": len(missing_cols) == 0,
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "present_columns": cols,
    }


def inspect_dataset_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect missing values, duplicates, non-numeric entries, out-of-range values, and crops."""
    working = df.copy()
    working.columns = [str(c).strip() for c in working.columns]

    missing_by_col: dict[str, int] = {}
    non_numeric_by_col: dict[str, int] = {}
    out_of_range_by_col: dict[str, int] = {}

    for col in REQUIRED_COLUMNS:
        if col not in working.columns:
            missing_by_col[col] = len(working)
            continue

        if col == TARGET_COLUMN:
            series = working[col]
            blank_mask = series.isna() | (series.astype(str).str.strip() == "")
            missing_by_col[col] = int(blank_mask.sum())
        else:
            raw_series = working[col]
            raw_na = raw_series.isna() | (raw_series.astype(str).str.strip() == "")
            numeric_series = pd.to_numeric(raw_series, errors="coerce")
            invalid_text_mask = (~raw_na) & numeric_series.isna()

            missing_by_col[col] = int(raw_na.sum())
            non_numeric_by_col[col] = int(invalid_text_mask.sum())

            spec = FEATURE_SPECS[col]
            oor_mask = numeric_series.notna() & (
                (numeric_series < spec["min"]) | (numeric_series > spec["max"])
            )
            out_of_range_by_col[col] = int(oor_mask.sum())

    total_missing = int(sum(missing_by_col.values()))
    total_non_numeric = int(sum(non_numeric_by_col.values()))
    total_out_of_range = int(sum(out_of_range_by_col.values()))
    duplicate_rows = int(working.duplicated().sum())

    if TARGET_COLUMN in working.columns:
        clean_labels = (
            working[TARGET_COLUMN]
            .dropna()
            .astype(str)
            .str.strip()
            .str.lower()
        )
        clean_labels = clean_labels[clean_labels != ""]
        crop_counts = clean_labels.value_counts().to_dict()
        crop_categories = int(clean_labels.nunique())
    else:
        crop_counts = {}
        crop_categories = 0

    is_clean = (
        total_missing == 0
        and total_non_numeric == 0
        and total_out_of_range == 0
        and duplicate_rows == 0
    )

    return {
        "total_rows": int(len(working)),
        "total_columns": int(len(working.columns)),
        "columns": list(working.columns),
        "missing_values_by_col": missing_by_col,
        "total_missing_values": total_missing,
        "non_numeric_by_col": non_numeric_by_col,
        "total_non_numeric_values": total_non_numeric,
        "out_of_range_by_col": out_of_range_by_col,
        "total_out_of_range_values": total_out_of_range,
        "duplicate_rows": duplicate_rows,
        "crop_categories": crop_categories,
        "crop_counts": crop_counts,
        "is_clean": is_clean,
    }


def get_dataset_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for numeric agricultural features."""
    numeric_df = pd.DataFrame()
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            numeric_df[col] = pd.to_numeric(df[col], errors="coerce")

    if numeric_df.empty:
        return pd.DataFrame()

    stats = numeric_df.describe().T.round(3)
    stats.index.name = "Feature"
    return stats.reset_index()
