"""Page 2: Intelligent Crop Prediction (Module D)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, FEATURE_SPECS, MODEL_PATH, PROJECT_NAME
from src.model_training import train_and_evaluate_model
from src.prediction import ModelNotFoundError, predict_crop
from src.ui_theme import (
    apply_custom_theme,
    init_shared_session_state,
    render_page_header,
    render_sidebar_status,
)
from src.visualization import plot_prediction_probabilities

st.set_page_config(page_title=f"Crop Prediction | {PROJECT_NAME}", page_icon="🌾", layout="wide")
apply_custom_theme()
init_shared_session_state()
render_sidebar_status()

render_page_header(
    title="🌾 Intelligent Crop Prediction",
    subtitle="Enter soil nutrients (N, P, K, pH) and weather parameters to recommend the best crop using our trained Gaussian Naive Bayes classifier.",
    badge_text="MODULE D • GAUSSIAN NAIVE BAYES PREDICTION ENGINE",
)

# Handle missing trained model gracefully
if not MODEL_PATH.exists():
    st.error(
        "No trained Naive Bayes model was found at `models/naive_bayes_model.pkl`."
    )
    if st.button("Train Gaussian Naive Bayes Model Now", type="primary"):
        with st.spinner("Training model on active dataset..."):
            res = train_and_evaluate_model(df=st.session_state.get("active_clean_df"))
            st.success(f"Model trained successfully! Test accuracy: {res['metrics']['accuracy'] * 100:.2f}%")
            st.rerun()
    st.stop()

# Preset sample loader buttons
PRESETS = {
    "Balanced Default": {"N": 50.0, "P": 50.0, "K": 45.0, "temperature": 25.0, "humidity": 70.0, "ph": 6.5, "rainfall": 110.0},
    "Monsoon Paddy Sample": {"N": 82.0, "P": 48.0, "K": 40.0, "temperature": 23.5, "humidity": 83.0, "ph": 6.4, "rainfall": 240.0},
    "Dry Cool Pulse Sample": {"N": 38.0, "P": 67.0, "K": 78.0, "temperature": 18.8, "humidity": 17.5, "ph": 7.3, "rainfall": 78.0},
    "Orchard / High-K Sample": {"N": 22.0, "P": 132.0, "K": 198.0, "temperature": 22.8, "humidity": 91.5, "ph": 6.0, "rainfall": 108.0},
}

if "pred_inputs" not in st.session_state:
    st.session_state["pred_inputs"] = dict(PRESETS["Balanced Default"])

if "prefill_prediction_inputs" in st.session_state:
    st.session_state["pred_inputs"] = dict(st.session_state.pop("prefill_prediction_inputs"))
    st.info("Loaded simulated telemetry values from the Real-Time Monitoring page.")

st.markdown("**Quick Parameter Presets (Optional):**")
p_cols = st.columns(len(PRESETS))
for idx, (preset_name, preset_vals) in enumerate(PRESETS.items()):
    with p_cols[idx]:
        if st.button(preset_name, use_container_width=True):
            st.session_state["pred_inputs"] = dict(preset_vals)
            st.rerun()

st.markdown("---")

with st.form("crop_prediction_form"):
    st.subheader("Enter Agricultural Parameters")
    col_soil, col_env = st.columns(2)

    current_vals = st.session_state["pred_inputs"]
    submitted_inputs: dict[str, float] = {}

    with col_soil:
        st.markdown("##### 🧪 Soil Nutrient & Chemistry Inputs")
        for feat in ["N", "P", "K", "ph"]:
            spec = FEATURE_SPECS[feat]
            submitted_inputs[feat] = st.number_input(
                f"{spec['display_name']} ({spec['unit']})",
                min_value=float(spec["min"]),
                max_value=float(spec["max"]),
                value=float(current_vals.get(feat, spec["default"])),
                step=float(spec["step"]),
                help=spec["help"],
            )

    with col_env:
        st.markdown("##### 🌦️ Weather & Moisture Inputs")
        for feat in ["temperature", "humidity", "rainfall"]:
            spec = FEATURE_SPECS[feat]
            submitted_inputs[feat] = st.number_input(
                f"{spec['display_name']} ({spec['unit']})",
                min_value=float(spec["min"]),
                max_value=float(spec["max"]),
                value=float(current_vals.get(feat, spec["default"])),
                step=float(spec["step"]),
                help=spec["help"],
            )

    predict_btn = st.form_submit_button("🌱 Predict Suitable Crop", type="primary", use_container_width=True)

if predict_btn:
    st.session_state["pred_inputs"] = dict(submitted_inputs)
    try:
        result = predict_crop(submitted_inputs, model_path=MODEL_PATH, top_k=5)
        st.session_state["last_prediction_result"] = result
    except (ValueError, ModelNotFoundError) as exc:
        st.error(f"Prediction error: {exc}")

result = st.session_state.get("last_prediction_result")
if result:
    predicted_crop = result["predicted_crop"]
    confidence = result["confidence"]
    explanation = result["explanation"]

    st.markdown(
        f"""
        <div class="agri-pred-box">
            <div style="font-size:0.85rem;font-weight:700;color:#2E7D32;letter-spacing:0.05em;">
                RECOMMENDED CROP (GAUSSIAN NAIVE BAYES)
            </div>
            <div style="font-size:2.2rem;font-weight:800;color:#1B5E20;margin:0.2rem 0;">
                🌿 {predicted_crop.title()}
            </div>
            <div style="font-size:1rem;color:#2C4A30;">
                <strong>Model Confidence:</strong> {confidence:.2f}% &nbsp;|&nbsp;
                <strong>Typical Season:</strong> {explanation['season']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    res_col1, res_col2 = st.columns([1.15, 1])

    with res_col1:
        st.subheader("Top Prediction Probabilities")
        st.plotly_chart(
            plot_prediction_probabilities(result["top_recommendations"]),
            use_container_width=True,
        )

    with res_col2:
        st.subheader("Submitted Input Summary")
        input_summary_rows = [
            {
                "Parameter": FEATURE_SPECS[f]["display_name"],
                "Submitted Value": f"{result['inputs'][f]:.2f} {FEATURE_SPECS[f]['unit']}",
            }
            for f in FEATURE_COLUMNS
        ]
        st.dataframe(pd.DataFrame(input_summary_rows), use_container_width=True, hide_index=True)

        st.subheader("Candidate Probability Breakdown")
        st.dataframe(pd.DataFrame(result["top_recommendations"]), use_container_width=True, hide_index=True)

    st.subheader("Simple Explanation & Agronomic Guidance")
    st.markdown(explanation["summary_text"])
    st.info(f"**Cultivation Guidance:** {explanation['agronomic_advice']}")

    if explanation["feature_comparisons"]:
        with st.expander("🔍 Compare Your Inputs vs. Naive Bayes Learned Crop Averages"):
            st.dataframe(
                pd.DataFrame(explanation["feature_comparisons"]),
                use_container_width=True,
                hide_index=True,
            )
