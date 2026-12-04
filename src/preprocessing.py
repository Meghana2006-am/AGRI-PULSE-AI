"""Data cleaning, validation, and preprocessing utilities for AGRI-PULSE AI."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.config import FEATURE_COLUMNS, FEATURE_SPECS, REQUIRED_COLUMNS, TARGET_COLUMN


def clean_agricultural_dataset(
    df: pd.DataFrame,
    missing_strategy: str = "drop",
    remove_duplicates: bool = True,
    enforce_ranges: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and validate an agricultural dataset for Spark & ML processing.

    Args:
        df: Input DataFrame containing N, P, K, temperature, humidity, ph, rainfall, label.
        missing_strategy: ``"drop"`` to drop rows with missing numeric features, or
            ``"median"`` to impute missing numeric features with column medians.
        remove_duplicates: Whether to drop exact duplicate rows.
        enforce_ranges: Whether to drop rows outside configured valid parameter ranges.

    Returns:
        Tuple of ``(cleaned_dataframe, cleaning_report_dict)``.
    """
    if missing_strategy not in {"drop", "median"}:
        raise ValueError("missing_strategy must be either 'drop' or 'median'.")

    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"Cannot preprocess dataset; missing columns: {', '.join(missing_cols)}")

    # Retain required columns in canonical order
    cleaned = cleaned[REQUIRED_COLUMNS].copy()
    initial_rows = int(len(cleaned))

    # Normalize target crop labels and remove blank labels
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].where(cleaned[TARGET_COLUMN].notna(), "")
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(str).str.strip().str.lower()
    valid_label_mask = cleaned[TARGET_COLUMN] != ""
    missing_label_rows_removed = int((~valid_label_mask).sum())
    cleaned = cleaned.loc[valid_label_mask].copy()

    # Coerce numeric columns and count non-numeric values that turn into NaN
    invalid_numeric_cells = 0
    for col in FEATURE_COLUMNS:
        raw_series = cleaned[col]
        raw_missing = raw_series.isna() | (raw_series.astype(str).str.strip() == "")
        coerced = pd.to_numeric(raw_series, errors="coerce")
        invalid_numeric_cells += int(((~raw_missing) & coerced.isna()).sum())
        cleaned[col] = coerced

    # Handle missing / NaN numeric values
    rows_before_missing = int(len(cleaned))
    if missing_strategy == "drop":
        cleaned = cleaned.dropna(subset=FEATURE_COLUMNS).copy()
        missing_feature_rows_removed = rows_before_missing - int(len(cleaned))
        imputed_cells = 0
    else:
        imputed_cells = int(cleaned[FEATURE_COLUMNS].isna().sum().sum())
        for col in FEATURE_COLUMNS:
            if cleaned[col].isna().any():
                median_val = cleaned[col].median()
                if pd.isna(median_val):
                    median_val = FEATURE_SPECS[col]["default"]
                cleaned[col] = cleaned[col].fillna(float(median_val))
        missing_feature_rows_removed = 0

    # Remove out-of-range invalid records if requested
    out_of_range_rows_removed = 0
    if enforce_ranges and not cleaned.empty:
        in_range_mask = pd.Series(True, index=cleaned.index)
        for col in FEATURE_COLUMNS:
            spec = FEATURE_SPECS[col]
            in_range_mask &= (cleaned[col] >= spec["min"]) & (cleaned[col] <= spec["max"])
        out_of_range_rows_removed = int((~in_range_mask).sum())
        cleaned = cleaned.loc[in_range_mask].copy()

    # Remove duplicates if requested
    duplicates_removed = 0
    if remove_duplicates and not cleaned.empty:
        rows_before_dedup = int(len(cleaned))
        cleaned = cleaned.drop_duplicates().copy()
        duplicates_removed = rows_before_dedup - int(len(cleaned))

    cleaned = cleaned.reset_index(drop=True)

    report = {
        "initial_rows": initial_rows,
        "invalid_numeric_cells": invalid_numeric_cells,
        "missing_label_rows_removed": missing_label_rows_removed,
        "missing_feature_rows_removed": missing_feature_rows_removed,
        "imputed_cells": imputed_cells,
        "out_of_range_rows_removed": out_of_range_rows_removed,
        "duplicates_removed": duplicates_removed,
        "final_rows": int(len(cleaned)),
        "missing_strategy": missing_strategy,
    }
    return cleaned, report


def validate_single_input(inputs: dict[str, Any]) -> tuple[bool, list[str], dict[str, float]]:
    """Validate and convert a single crop-prediction input dictionary.

    Checks that every required agricultural parameter is present, numeric, finite,
    and within configured agronomic bounds.
    """
    errors: list[str] = []
    cleaned_inputs: dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        spec = FEATURE_SPECS[col]
        label = spec["display_name"]

        if col not in inputs or inputs[col] is None or str(inputs[col]).strip() == "":
            errors.append(f"{label} is required.")
            continue

        raw_val = inputs[col]
        if isinstance(raw_val, bool):
            errors.append(f"{label} must be a numeric value, not a boolean.")
            continue

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid numeric value (received '{raw_val}').")
            continue

        if not math.isfinite(num_val):
            errors.append(f"{label} must be a finite number.")
            continue

        if num_val < spec["min"] or num_val > spec["max"]:
            errors.append(
                f"{label} ({num_val} {spec['unit']}) is outside the valid range "
                f"[{spec['min']}, {spec['max']}] {spec['unit']}."
            )
            continue

        cleaned_inputs[col] = num_val

    return len(errors) == 0, errors, cleaned_inputs
