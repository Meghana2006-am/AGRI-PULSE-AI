"""Page 3: Simulated Real-Time Agricultural Monitoring (Module E)."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_sample_data import generate_simulated_sensor_history
from src.config import MODEL_PATH, PROJECT_NAME, SENSOR_DATA_PATH
from src.monitoring import (
    MONITORING_SCENARIOS,
    SIMULATION_NOTICE,
    append_sensor_reading,
    evaluate_sensor_statuses,
    generate_next_sensor_reading,
    load_sensor_history,
)
from src.prediction import predict_crop
from src.ui_theme import (
    apply_custom_theme,
    init_shared_session_state,
    render_page_header,
    render_sidebar_status,
    render_simulation_banner,
)
from src.visualization import (
    plot_sensor_timeseries_environment,
    plot_sensor_timeseries_npk,
)

st.set_page_config(page_title=f"Real-Time Monitoring | {PROJECT_NAME}", page_icon="📡", layout="wide")
apply_custom_theme()
init_shared_session_state()
render_sidebar_status()

render_page_header(
    title="📡 Simulated Real-Time Agricultural Monitoring",
    subtitle="Monitor simulated soil NPK, pH, temperature, humidity, and rainfall telemetry with interactive trend charts and status indicators.",
    badge_text="MODULE E • SIMULATED SENSOR TELEMETRY",
)

render_simulation_banner(f"⚠️ {SIMULATION_NOTICE}")

sensor_df = load_sensor_history(SENSOR_DATA_PATH)

# Simulation Controls
ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.4, 1.1, 1, 1])
with ctrl1:
    scenario = st.selectbox(
        "Simulation Scenario",
        options=list(MONITORING_SCENARIOS.keys()),
        help="Choose a synthetic weather/soil drift scenario for newly generated sensor readings.",
    )
with ctrl2:
    field_zone = st.selectbox(
        "Simulated Field Zone",
        options=["Zone-A (North Plot)", "Zone-B (Central Plot)", "Zone-C (South Plot)"],
    )
with ctrl3:
    st.write("")
    st.write("")
    refresh_clicked = st.button("🔄 Refresh / Generate Reading", type="primary", use_container_width=True)
with ctrl4:
    st.write("")
    st.write("")
    reset_clicked = st.button("↺ Reset Simulated Log", use_container_width=True)

st.caption(f"Scenario info: {MONITORING_SCENARIOS[scenario]['description']}")

if refresh_clicked:
    new_reading = generate_next_sensor_reading(
        history_df=sensor_df,
        scenario=scenario,
        field_zone=field_zone,
    )
    sensor_df = append_sensor_reading(new_reading, sensor_path=SENSOR_DATA_PATH)
    st.success(f"Generated new SIMULATED sensor snapshot at {new_reading['timestamp']} ({field_zone}).")

if reset_clicked:
    sensor_df = generate_simulated_sensor_history(output_path=SENSOR_DATA_PATH)
    st.info("Simulated sensor log reset to baseline 36 historical readings.")

if sensor_df.empty:
    st.warning("No simulated sensor readings available.")
    st.stop()

latest = sensor_df.iloc[-1]
prev = sensor_df.iloc[-2] if len(sensor_df) > 1 else latest

st.subheader(
    f"Current Readings — `SIMULATED SENSOR DATA` ({latest.get('field_zone', 'Zone-A')} | {latest['timestamp']})"
)

# Current sensor KPI cards with delta vs prior reading
r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
r1_c1.metric("Nitrogen (N)", f"{latest['N']:.1f} kg/ha", f"{latest['N'] - prev['N']:+.1f}")
r1_c2.metric("Phosphorus (P)", f"{latest['P']:.1f} kg/ha", f"{latest['P'] - prev['P']:+.1f}")
r1_c3.metric("Potassium (K)", f"{latest['K']:.1f} kg/ha", f"{latest['K'] - prev['K']:+.1f}")
r1_c4.metric("Soil pH", f"{latest['ph']:.2f}", f"{latest['ph'] - prev['ph']:+.2f}")

r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
r2_c1.metric("Temperature", f"{latest['temperature']:.2f} °C", f"{latest['temperature'] - prev['temperature']:+.2f}")
r2_c2.metric("Humidity", f"{latest['humidity']:.2f} %", f"{latest['humidity'] - prev['humidity']:+.2f}")
r2_c3.metric("Rainfall", f"{latest['rainfall']:.2f} mm", f"{latest['rainfall'] - prev['rainfall']:+.2f}")

with r2_c4:
    if MODEL_PATH.exists():
        sim_inputs = {
            "N": float(latest["N"]),
            "P": float(latest["P"]),
            "K": float(latest["K"]),
            "temperature": float(latest["temperature"]),
            "humidity": float(latest["humidity"]),
            "ph": float(latest["ph"]),
            "rainfall": float(latest["rainfall"]),
        }
        try:
            pred = predict_crop(sim_inputs, model_path=MODEL_PATH)
            st.metric(
                "Suggested Crop (Naive Bayes)",
                pred["predicted_crop"].title(),
                f"{pred['confidence']:.1f}% confidence",
            )
        except Exception:
            st.metric("Suggested Crop", "Unavailable", "Check model")
    else:
        st.metric("Suggested Crop", "Model Missing", "Train model first")

if st.button("🌾 Send Current Simulated Readings to Crop Prediction Page"):
    st.session_state["prefill_prediction_inputs"] = {
        "N": float(latest["N"]),
        "P": float(latest["P"]),
        "K": float(latest["K"]),
        "temperature": float(latest["temperature"]),
        "humidity": float(latest["humidity"]),
        "ph": float(latest["ph"]),
        "rainfall": float(latest["rainfall"]),
    }
    st.switch_page("pages/2_Crop_Prediction.py")

st.markdown("---")

# Status indicators & Time-series charts
status_col, chart_col = st.columns([0.9, 2.1])

with status_col:
    st.subheader("Parameter Status Indicators")
    statuses = evaluate_sensor_statuses(latest.to_dict())
    for item in statuses:
        badge_color = "#2E7D32" if item["level"] == "success" else ("#E65100" if item["level"] == "warning" else "#0277BD")
        st.markdown(
            f"""
            <div class="agri-status-card">
                <div style="font-size:0.85rem;color:#546E5A;">{item['parameter']}</div>
                <div style="display:flex;justify-content:space-between;align-items:center;margin-top:0.2rem;">
                    <strong style="font-size:1.05rem;">{item['value']}</strong>
                    <span style="background:{badge_color};color:#fff;padding:0.15rem 0.55rem;border-radius:999px;font-size:0.78rem;font-weight:600;">
                        {item['status']}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with chart_col:
    st.subheader("Interactive Time-Series Telemetry (Simulated)")
    if len(sensor_df) > 10:
        history_window = st.slider(
            "Readings to display in charts",
            min_value=10,
            max_value=min(100, len(sensor_df)),
            value=min(36, len(sensor_df)),
        )
        window_df = sensor_df.tail(history_window)
    else:
        window_df = sensor_df
    st.plotly_chart(plot_sensor_timeseries_npk(window_df), use_container_width=True)
    st.plotly_chart(plot_sensor_timeseries_environment(window_df), use_container_width=True)

with st.expander("📜 Historical Simulated Sensor Readings Table"):
    st.dataframe(sensor_df.iloc[::-1].reset_index(drop=True), use_container_width=True, hide_index=True)
