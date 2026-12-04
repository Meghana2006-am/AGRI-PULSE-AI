"""Tests for Module C & D & E: Naive Bayes training, crop prediction, monitoring, and app imports."""

from __future__ import annotations

import py_compile
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_PATH
from src.model_training import train_and_evaluate_model
from src.monitoring import (
    SIMULATION_NOTICE,
    evaluate_sensor_statuses,
    generate_next_sensor_reading,
    load_sensor_history,
)
from src.prediction import ModelNotFoundError, load_trained_model, predict_crop


def test_model_training_and_metrics(tmp_path):
    model_file = tmp_path / "nb_test.pkl"
    meta_file = tmp_path / "nb_meta.json"
    results = train_and_evaluate_model(
        save_artifacts=True,
        model_path=model_file,
        metadata_path=meta_file,
    )
    assert model_file.exists()
    assert meta_file.exists()
    metrics = results["metrics"]
    assert 0.85 <= metrics["accuracy"] <= 1.0
    assert 0.85 <= metrics["precision_weighted"] <= 1.0
    assert 0.85 <= metrics["recall_weighted"] <= 1.0
    assert 0.85 <= metrics["f1_weighted"] <= 1.0
    assert len(results["confusion_matrix"]) == 22


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_trained_model(tmp_path / "missing_model.pkl")


def test_crop_prediction_realistic_inputs():
    assert MODEL_PATH.exists(), "Run scripts/train_model.py before testing predictions."
    rice_res = predict_crop(
        {"N": 82, "P": 48, "K": 40, "temperature": 23.5, "humidity": 83.0, "ph": 6.4, "rainfall": 240.0}
    )
    assert rice_res["predicted_crop"] == "rice"
    assert rice_res["confidence"] > 50.0
    assert abs(sum(rice_res["all_probabilities"].values()) - 100.0) < 0.5

    chickpea_res = predict_crop(
        {"N": 40, "P": 68, "K": 80, "temperature": 18.8, "humidity": 17.0, "ph": 7.3, "rainfall": 80.0}
    )
    assert chickpea_res["predicted_crop"] == "chickpea"


def test_crop_prediction_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        predict_crop(
            {"N": -10, "P": 48, "K": 40, "temperature": 23.5, "humidity": 83.0, "ph": 6.4, "rainfall": 240.0}
        )


def test_simulated_monitoring_generation():
    assert "SIMULATED SENSOR DATA" in SIMULATION_NOTICE
    history = load_sensor_history()
    assert not history.empty
    reading = generate_next_sensor_reading(history_df=history, scenario="Monsoon / High Moisture", seed=7)
    assert reading["data_source"] == "SIMULATED"
    statuses = evaluate_sensor_statuses(reading)
    assert len(statuses) == 7


def test_dashboard_files_compile_cleanly():
    targets = [
        PROJECT_ROOT / "app.py",
        *sorted((PROJECT_ROOT / "pages").glob("*.py")),
    ]
    assert len(targets) == 7
    for py_file in targets:
        py_compile.compile(str(py_file), doraise=True)
