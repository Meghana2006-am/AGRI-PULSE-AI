"""Integration tests for Module B: PySpark local DataFrame processing and aggregations."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_DATASET_PATH
from src.spark_processing import create_spark_session, run_spark_analysis


@pytest.fixture(scope="module")
def spark_session():
    spark, _ = create_spark_session("AGRI-PULSE-AI-TEST")
    yield spark
    spark.stop()


def test_spark_session_local_mode(spark_session):
    assert spark_session is not None
    assert spark_session.sparkContext.master.startswith("local")


def test_spark_analysis_on_default_dataset(spark_session):
    result = run_spark_analysis(
        source=DEFAULT_DATASET_PATH,
        save_summary_csv=False,
        spark_session=spark_session,
    )
    assert result["status"] == "success"
    assert result["initial_count"] == 2200
    assert result["cleaned_count"] == 2200
    assert len(result["schema_info"]) == 8
    assert len(result["sample_records"]) == 10
    assert len(result["crop_aggregations"]) == 22
    assert "avg_N" in result["crop_aggregations"].columns
    assert not result["soil_ph_distribution"].empty
    assert not result["spark_summary"].empty


def test_spark_analysis_cleaning_and_filtering(spark_session):
    sample_df = pd.DataFrame(
        [
            {"N": 80, "P": 48, "K": 40, "temperature": 24.0, "humidity": 82.0, "ph": 6.4, "rainfall": 235.0, "label": "rice"},
            {"N": 80, "P": 48, "K": 40, "temperature": 24.0, "humidity": 82.0, "ph": 6.4, "rainfall": 235.0, "label": "rice"},
            {"N": None, "P": 48, "K": 40, "temperature": 24.0, "humidity": 82.0, "ph": 6.4, "rainfall": 235.0, "label": "rice"},
            {"N": 40, "P": 68, "K": 80, "temperature": 18.5, "humidity": 17.0, "ph": 7.3, "rainfall": 80.0, "label": "chickpea"},
        ]
    )
    result = run_spark_analysis(
        source=sample_df,
        filters={"crops": ["rice"]},
        save_summary_csv=False,
        spark_session=spark_session,
    )
    assert result["initial_count"] == 4
    assert result["cleaned_count"] == 2
    assert result["filtered_count"] == 1
    assert list(result["crop_aggregations"]["label"]) == ["rice"]
