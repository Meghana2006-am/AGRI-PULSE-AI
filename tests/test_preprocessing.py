"""Unit tests for data cleaning, preprocessing, and single-input validation."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import clean_agricultural_dataset, validate_single_input


def test_clean_dataset_drop_strategy():
    df = pd.DataFrame(
        [
            {"N": 80, "P": 48, "K": 40, "temperature": 23.5, "humidity": 82.0, "ph": 6.4, "rainfall": 230.0, "label": " Rice "},
            {"N": 80, "P": 48, "K": 40, "temperature": 23.5, "humidity": 82.0, "ph": 6.4, "rainfall": 230.0, "label": "rice"},
            {"N": "invalid", "P": 48, "K": 40, "temperature": 23.5, "humidity": 82.0, "ph": 6.4, "rainfall": 230.0, "label": "rice"},
            {"N": 40, "P": 68, "K": 80, "temperature": 19.0, "humidity": 17.0, "ph": 19.0, "rainfall": 80.0, "label": "chickpea"},
            {"N": 40, "P": 68, "K": 80, "temperature": 19.0, "humidity": 17.0, "ph": 7.2, "rainfall": 80.0, "label": ""},
        ]
    )
    cleaned, report = clean_agricultural_dataset(df, missing_strategy="drop")
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["label"] == "rice"
    assert report["invalid_numeric_cells"] == 1
    assert report["missing_label_rows_removed"] == 1
    assert report["out_of_range_rows_removed"] == 1
    assert report["duplicates_removed"] == 1


def test_clean_dataset_median_imputation():
    df = pd.DataFrame(
        [
            {"N": 80, "P": 48, "K": 40, "temperature": 24.0, "humidity": 80.0, "ph": 6.5, "rainfall": 200.0, "label": "rice"},
            {"N": None, "P": 50, "K": 42, "temperature": 25.0, "humidity": 82.0, "ph": 6.6, "rainfall": 210.0, "label": "rice"},
        ]
    )
    cleaned, report = clean_agricultural_dataset(df, missing_strategy="median", remove_duplicates=False)
    assert len(cleaned) == 2
    assert report["imputed_cells"] == 1
    assert cleaned.loc[1, "N"] == 80.0


def test_validate_single_input_valid():
    ok, errors, cleaned = validate_single_input(
        {"N": "90", "P": 42, "K": 43, "temperature": 21.5, "humidity": 82, "ph": 6.5, "rainfall": 202.9}
    )
    assert ok is True
    assert errors == []
    assert cleaned["N"] == 90.0


def test_validate_single_input_rejects_invalid_and_out_of_range():
    ok, errors, _ = validate_single_input(
        {"N": "abc", "P": 42, "K": 43, "temperature": 21.5, "humidity": 150.0, "ph": -1.0, "rainfall": True}
    )
    assert ok is False
    assert len(errors) >= 4
