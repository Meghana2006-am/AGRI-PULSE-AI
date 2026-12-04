"""Unit tests for Module A: dataset loading, schema validation, and quality checks."""

from __future__ import annotations

import io
from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_DATASET_PATH, REQUIRED_COLUMNS
from src.data_loader import (
    DatasetLoadError,
    get_dataset_statistics,
    inspect_dataset_quality,
    load_csv_dataset,
    validate_dataset_schema,
)


def test_load_default_dataset():
    df = load_csv_dataset(DEFAULT_DATASET_PATH)
    assert len(df) == 2200
    assert list(df.columns) == REQUIRED_COLUMNS
    assert df["label"].nunique() == 22


def test_load_csv_from_buffer():
    csv_text = (
        "N,P,K,temperature,humidity,ph,rainfall,label\n"
        "80,45,40,24.5,82.0,6.5,220.0,rice\n"
        "40,65,78,19.0,17.5,7.3,80.0,chickpea\n"
    )
    buf = io.BytesIO(csv_text.encode("utf-8"))
    df = load_csv_dataset(buf)
    assert len(df) == 2
    assert validate_dataset_schema(df)["is_valid"] is True


def test_load_missing_file_raises():
    with pytest.raises(DatasetLoadError):
        load_csv_dataset(PROJECT_ROOT / "data" / "does_not_exist.csv")


def test_load_missing_columns_raises():
    bad_csv = io.BytesIO(b"N,P,K,label\n10,20,30,rice\n")
    with pytest.raises(DatasetLoadError):
        load_csv_dataset(bad_csv)


def test_inspect_dataset_quality_detects_issues():
    dirty_df = pd.DataFrame(
        [
            {"N": 80, "P": 45, "K": 40, "temperature": 24.0, "humidity": 82.0, "ph": 6.5, "rainfall": 210.0, "label": "rice"},
            {"N": 80, "P": 45, "K": 40, "temperature": 24.0, "humidity": 82.0, "ph": 6.5, "rainfall": 210.0, "label": "rice"},
            {"N": "bad", "P": 45, "K": 40, "temperature": 24.0, "humidity": 150.0, "ph": 6.5, "rainfall": None, "label": ""},
        ]
    )
    quality = inspect_dataset_quality(dirty_df)
    assert quality["duplicate_rows"] == 1
    assert quality["total_non_numeric_values"] == 1
    assert quality["total_out_of_range_values"] == 1
    assert quality["total_missing_values"] == 2
    assert quality["is_clean"] is False


def test_get_dataset_statistics():
    df = load_csv_dataset(DEFAULT_DATASET_PATH)
    stats = get_dataset_statistics(df)
    assert len(stats) == 7
    assert "mean" in stats.columns
