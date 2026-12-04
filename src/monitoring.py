"""Module E: Simulated real-time agricultural sensor monitoring (clearly synthetic)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import SENSOR_DATA_PATH

SIMULATION_NOTICE = (
    "SIMULATED SENSOR DATA: Readings shown here are locally generated synthetic values "
    "for academic demonstration. No physical IoT sensors, hardware gateways, or live "
    "external weather APIs are connected."
)

MONITORING_SCENARIOS = {
    "Normal Field Drift": {
        "description": "Gentle realistic fluctuations around balanced field conditions.",
        "targets": {"N": 76.0, "P": 49.0, "K": 42.0, "temperature": 26.5, "humidity": 74.0, "ph": 6.55, "rainfall": 115.0},
    },
    "Monsoon / High Moisture": {
        "description": "Simulates heavy rainy-season moisture and elevated humidity.",
        "targets": {"N": 82.0, "P": 47.0, "K": 40.0, "temperature": 24.5, "humidity": 86.0, "ph": 6.3, "rainfall": 230.0},
    },
    "Dry / Arid Spell": {
        "description": "Simulates warm, dry conditions with low rainfall and low humidity.",
        "targets": {"N": 35.0, "P": 55.0, "K": 25.0, "temperature": 31.0, "humidity": 38.0, "ph": 7.2, "rainfall": 45.0},
    },
    "Nutrient-Rich Orchard Soil": {
        "description": "Simulates elevated Phosphorus and Potassium suitable for horticultural crops.",
        "targets": {"N": 25.0, "P": 125.0, "K": 185.0, "temperature": 23.0, "humidity": 84.0, "ph": 6.0, "rainfall": 95.0},
    },
    "Nutrient-Depleted / Acidic": {
        "description": "Simulates low NPK fertility and acidic soil pH requiring soil amendment.",
        "targets": {"N": 16.0, "P": 18.0, "K": 18.0, "temperature": 28.0, "humidity": 55.0, "ph": 4.9, "rainfall": 70.0},
    },
}


def load_sensor_history(sensor_path: Path = SENSOR_DATA_PATH) -> pd.DataFrame:
    """Load simulated historical sensor readings from CSV, generating defaults if missing."""
    path = Path(sensor_path)
    if not path.exists():
        from scripts.generate_sample_data import generate_simulated_sensor_history

        return generate_simulated_sensor_history(output_path=path)

    df = pd.read_csv(path)
    if "data_source" not in df.columns:
        df["data_source"] = "SIMULATED"
    return df


def generate_next_sensor_reading(
    history_df: pd.DataFrame | None = None,
    scenario: str = "Normal Field Drift",
    field_zone: str = "Zone-A (North Plot)",
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate one new simulated sensor telemetry snapshot anchored to recent history."""
    rng = np.random.default_rng(seed)
    scenario_cfg = MONITORING_SCENARIOS.get(scenario, MONITORING_SCENARIOS["Normal Field Drift"])
    targets = scenario_cfg["targets"]

    if history_df is not None and not history_df.empty:
        last = history_df.iloc[-1]
        prev = {
            "N": float(last["N"]),
            "P": float(last["P"]),
            "K": float(last["K"]),
            "temperature": float(last["temperature"]),
            "humidity": float(last["humidity"]),
            "ph": float(last["ph"]),
            "rainfall": float(last["rainfall"]),
        }
    else:
        prev = dict(targets)

    # Mean-reverting stochastic step toward the selected scenario target
    alpha = 0.35
    reading = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "field_zone": field_zone,
        "N": round(float(np.clip(prev["N"] + alpha * (targets["N"] - prev["N"]) + rng.normal(0, 3.0), 5.0, 150.0)), 1),
        "P": round(float(np.clip(prev["P"] + alpha * (targets["P"] - prev["P"]) + rng.normal(0, 2.5), 5.0, 145.0)), 1),
        "K": round(float(np.clip(prev["K"] + alpha * (targets["K"] - prev["K"]) + rng.normal(0, 3.0), 5.0, 210.0)), 1),
        "temperature": round(float(np.clip(prev["temperature"] + alpha * (targets["temperature"] - prev["temperature"]) + rng.normal(0, 0.7), 8.0, 45.0)), 2),
        "humidity": round(float(np.clip(prev["humidity"] + alpha * (targets["humidity"] - prev["humidity"]) + rng.normal(0, 2.2), 12.0, 99.0)), 2),
        "ph": round(float(np.clip(prev["ph"] + alpha * (targets["ph"] - prev["ph"]) + rng.normal(0, 0.08), 3.8, 9.2)), 2),
        "rainfall": round(float(np.clip(prev["rainfall"] + alpha * (targets["rainfall"] - prev["rainfall"]) + rng.normal(0, 6.0), 10.0, 310.0)), 2),
        "data_source": "SIMULATED",
    }
    return reading


def append_sensor_reading(
    reading: dict[str, Any],
    sensor_path: Path = SENSOR_DATA_PATH,
    max_rows: int = 200,
) -> pd.DataFrame:
    """Append a simulated sensor snapshot to the CSV log and keep recent history."""
    history_df = load_sensor_history(sensor_path=sensor_path)
    updated = pd.concat([history_df, pd.DataFrame([reading])], ignore_index=True)
    if len(updated) > max_rows:
        updated = updated.iloc[-max_rows:].reset_index(drop=True)
    Path(sensor_path).parent.mkdir(parents=True, exist_ok=True)
    updated.to_csv(sensor_path, index=False)
    return updated


def evaluate_sensor_statuses(reading: dict[str, Any]) -> list[dict[str, str]]:
    """Classify each current simulated sensor reading into simple status indicators."""
    n_val = float(reading["N"])
    p_val = float(reading["P"])
    k_val = float(reading["K"])
    temp_val = float(reading["temperature"])
    hum_val = float(reading["humidity"])
    ph_val = float(reading["ph"])
    rain_val = float(reading["rainfall"])

    def _range_status(val: float, low: float, high: float, low_label: str = "Low", ok_label: str = "Optimal", high_label: str = "High") -> tuple[str, str]:
        if val < low:
            return low_label, "warning"
        if val > high:
            return high_label, "info"
        return ok_label, "success"

    n_status, n_level = _range_status(n_val, 30.0, 110.0, "Low Nitrogen", "Balanced", "High Nitrogen")
    p_status, p_level = _range_status(p_val, 25.0, 95.0, "Low Phosphorus", "Balanced", "High Phosphorus")
    k_status, k_level = _range_status(k_val, 20.0, 120.0, "Low Potassium", "Balanced", "High Potassium")
    t_status, t_level = _range_status(temp_val, 15.0, 34.0, "Cool", "Optimal", "Heat Stress Risk")
    h_status, h_level = _range_status(hum_val, 35.0, 88.0, "Dry Air", "Optimal", "Very Humid")

    if ph_val < 5.5:
        ph_status, ph_level = "Strongly Acidic", "warning"
    elif ph_val < 6.5:
        ph_status, ph_level = "Slightly Acidic", "success"
    elif ph_val <= 7.5:
        ph_status, ph_level = "Neutral Optimal", "success"
    else:
        ph_status, ph_level = "Alkaline", "warning"

    r_status, r_level = _range_status(rain_val, 50.0, 200.0, "Low Moisture", "Adequate", "Heavy Rainfall")

    return [
        {"parameter": "Nitrogen (N)", "value": f"{n_val:.1f} kg/ha", "status": n_status, "level": n_level},
        {"parameter": "Phosphorus (P)", "value": f"{p_val:.1f} kg/ha", "status": p_status, "level": p_level},
        {"parameter": "Potassium (K)", "value": f"{k_val:.1f} kg/ha", "status": k_status, "level": k_level},
        {"parameter": "Temperature", "value": f"{temp_val:.1f} °C", "status": t_status, "level": t_level},
        {"parameter": "Humidity", "value": f"{hum_val:.1f} %", "status": h_status, "level": h_level},
        {"parameter": "Soil pH", "value": f"{ph_val:.2f}", "status": ph_status, "level": ph_level},
        {"parameter": "Rainfall", "value": f"{rain_val:.1f} mm", "status": r_status, "level": r_level},
    ]
