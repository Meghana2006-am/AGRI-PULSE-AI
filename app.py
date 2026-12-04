"""AGRI-PULSE AI — Home Dashboard (Main Streamlit Entry Point)."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import compute_crop_summary
from src.config import MODEL_PATH, OFFICIAL_PROJECT_TITLE, PROJECT_NAME
from src.data_loader import inspect_dataset_quality
from src.model_training import load_model_metadata
from src.monitoring import SIMULATION_NOTICE, evaluate_sensor_statuses, load_sensor_history
from src.ui_theme import (
    apply_custom_theme,
    init_shared_session_state,
    render_page_header,
    render_sidebar_status,
    render_simulation_banner,
)
from src.visualization import plot_crop_distribution

st.set_page_config(
    page_title=f"{PROJECT_NAME} | Smart Agriculture Analytics",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
init_shared_session_state()
render_sidebar_status()

render_page_header(
    title=f"🌱 {PROJECT_NAME}",
    subtitle=OFFICIAL_PROJECT_TITLE,
    badge_text="B.TECH CSE (AI & ML) MINI PROJECT • BIG DATA + NAIVE BAYES",
)

clean_df = st.session_state.get("active_clean_df")
dataset_label = st.session_state.get("active_dataset_label", "No dataset loaded")
metadata = load_model_metadata()
spark_results = st.session_state.get("spark_results")

if not st.session_state.get("is_custom_dataset", False):
    render_simulation_banner(
        f"DEMO DATA NOTICE: Currently using the {dataset_label}. "
        "Monitoring readings are locally simulated. Upload any custom CSV in Data Analysis."
    )

# Top KPI summary row
col1, col2, col3, col4 = st.columns(4)

if clean_df is not None:
    quality = inspect_dataset_quality(clean_df)
    total_records = f"{quality['total_rows']:,}"
    crop_categories = str(quality["crop_categories"])
else:
    total_records = "0"
    crop_categories = "0"

with col1:
    st.metric("Total Dataset Records", total_records, help="Cleaned records ready for analysis & ML")
with col2:
    st.metric("Crop Categories", crop_categories, help="Distinct crop classes in active dataset")
with col3:
    if MODEL_PATH.exists() and metadata:
        acc_pct = metadata["metrics"]["accuracy"] * 100
        st.metric("Naive Bayes Model", "Trained & Ready", f"{acc_pct:.2f}% Test Accuracy")
    elif MODEL_PATH.exists():
        st.metric("Naive Bayes Model", "Saved", "Run evaluation to refresh metrics")
    else:
        st.metric("Naive Bayes Model", "Not Trained", "Train on Model Performance page")
with col4:
    if spark_results:
        st.metric(
            "PySpark Big Data Engine",
            f"v{spark_results['spark_version']} ({spark_results['master']})",
            f"{spark_results['cleaned_count']:,} rows processed",
        )
    else:
        st.metric("PySpark Big Data Engine", "Ready (Local Mode)", "master=local[2]")

st.markdown("---")

# Project introduction & Architecture overview
intro_col, arch_col = st.columns([1.2, 1])

with intro_col:
    st.subheader("Welcome to AGRI-PULSE AI")
    st.markdown(
        """
        <div class="agri-card">
            <strong>AGRI-PULSE AI</strong> is an end-to-end smart agriculture analytics and crop
            recommendation platform combining <strong>Apache Spark (PySpark)</strong> for scalable
            data processing and <strong>Gaussian Naive Bayes</strong> for probabilistic crop
            classification across 7 core agricultural indicators:
            <ul>
                <li><strong>Soil Nutrients:</strong> Nitrogen (N), Phosphorus (P), Potassium (K)</li>
                <li><strong>Soil Chemistry:</strong> Soil pH level</li>
                <li><strong>Climate Conditions:</strong> Temperature (°C), Relative Humidity (%), Rainfall (mm)</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Quick Module Navigation")
    nav_c1, nav_c2, nav_c3 = st.columns(3)
    with nav_c1:
        st.page_link("pages/1_Data_Analysis.py", label="📊 Data Analysis", use_container_width=True)
        st.page_link("pages/4_Big_Data_Analytics.py", label="⚡ Big Data (Spark)", use_container_width=True)
    with nav_c2:
        st.page_link("pages/2_Crop_Prediction.py", label="🌾 Crop Prediction", use_container_width=True)
        st.page_link("pages/5_Model_Performance.py", label="🎯 Model Metrics", use_container_width=True)
    with nav_c3:
        st.page_link("pages/3_Real_Time_Monitoring.py", label="📡 Live Simulation", use_container_width=True)
        st.page_link("pages/6_About_Project.py", label="📘 About Project", use_container_width=True)

with arch_col:
    st.subheader("System Pipeline Flow")
    st.markdown(
        """
        <div class="agri-card-earth">
            <strong>End-to-End Architecture</strong><br><br>
            1️⃣ <strong>Data Collection & Validation</strong> → CSV ingestion & quality checks<br>
            2️⃣ <strong>Preprocessing</strong> → Missing-value, type & range normalization<br>
            3️⃣ <strong>Apache Spark (PySpark)</strong> → Local Spark DataFrame ETL & aggregations<br>
            4️⃣ <strong>Gaussian Naive Bayes</strong> → Stratified training & posterior probabilities<br>
            5️⃣ <strong>Smart Crop Prediction</strong> → Real-time user query + explanation<br>
            6️⃣ <strong>Simulated Sensor Feed</strong> → Synthetic time-series telemetry & alerts
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# Overview visual + latest simulated telemetry snapshot
chart_col, sim_col = st.columns([1.35, 1])

with chart_col:
    st.subheader("Dataset Crop Overview")
    if clean_df is not None and not clean_df.empty:
        crop_summary = compute_crop_summary(clean_df)
        st.plotly_chart(plot_crop_distribution(crop_summary), use_container_width=True)
    else:
        st.info("No active dataset loaded. Upload a CSV dataset in the Data Analysis page.")

with sim_col:
    st.subheader("Latest Simulated Telemetry Snapshot")
    st.caption(SIMULATION_NOTICE)
    sensor_history = load_sensor_history()
    if not sensor_history.empty:
        latest = sensor_history.iloc[-1].to_dict()
        st.markdown(
            f"**Timestamp:** `{latest['timestamp']}`  \n"
            f"**Zone:** `{latest.get('field_zone', 'Zone-A')}` • **Source:** `SIMULATED`"
        )
        statuses = evaluate_sensor_statuses(latest)
        for item in statuses:
            st.markdown(
                f"""
                <div class="agri-status-card">
                    <strong>{item['parameter']}:</strong> {item['value']}
                    <span style="float:right;color:#2E7D32;font-weight:600;">{item['status']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No simulated sensor history found.")
