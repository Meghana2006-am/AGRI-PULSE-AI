"""Page 6: About Project, Architecture, and Academic Overview (Module G)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import OFFICIAL_PROJECT_TITLE, PROJECT_NAME
from src.spark_processing import LOCAL_VS_CLUSTER_EXPLANATION
from src.ui_theme import (
    apply_custom_theme,
    init_shared_session_state,
    render_page_header,
    render_sidebar_status,
)

st.set_page_config(page_title=f"About Project | {PROJECT_NAME}", page_icon="📘", layout="wide")
apply_custom_theme()
init_shared_session_state()
render_sidebar_status()

render_page_header(
    title=f"📘 About {PROJECT_NAME}",
    subtitle=OFFICIAL_PROJECT_TITLE,
    badge_text="ACADEMIC OVERVIEW • ARCHITECTURE & DESIGN",
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Project Overview & Problem Statement")
    st.markdown(
        """
        <div class="agri-card">
            <strong>Problem Statement:</strong><br>
            Farmers often choose crops based on intuition or traditional habits without analyzing
            multi-dimensional soil nutrient levels (Nitrogen, Phosphorus, Potassium, pH) alongside
            climatic patterns (temperature, humidity, rainfall). This leads to suboptimal yields,
            soil nutrient depletion, and wasted resources.<br><br>
            <strong>Proposed Solution:</strong><br>
            <strong>AGRI-PULSE AI</strong> combines <strong>Apache Spark (PySpark)</strong> for
            structured agricultural data processing with a <strong>Gaussian Naive Bayes</strong>
            classifier to recommend suitable crops probabilistically and present real-time simulated
            monitoring and analytics via an interactive <strong>Streamlit</strong> dashboard.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("2. Key Project Objectives")
    st.markdown(
        """
        - Load, validate, and clean agricultural CSV datasets with automated quality checks.
        - Perform genuine **PySpark** DataFrame transformations, filtering, and crop-wise aggregations.
        - Train and evaluate a **Gaussian Naive Bayes** classification model with real test metrics.
        - Deliver instant crop predictions with confidence probabilities and plain-language explanations.
        - Provide a clearly labeled **simulated sensor monitoring** dashboard for time-series telemetry.
        """
    )

with col2:
    st.subheader("3. System Architecture")
    st.code(
        """
        Agricultural Dataset (CSV / Uploaded)
                       │
                       ▼
           Data Collection & Validation
                       │
                       ▼
           Data Cleaning & Preprocessing
                       │
                       ▼
          Apache Spark / PySpark (local[2])
                       │
                       ▼
       Big Data Aggregations & Analytics
                       │
                       ▼
        Gaussian Naive Bayes Classifier
                       │
                       ▼
           Smart Crop Recommendation
                       │
                       ▼
      Streamlit Dashboard & Plotly Charts
       ▲
       │ (Independent Local Telemetry Feed)
       Simulated Sensor Monitoring Module
        """,
        language="text",
    )

st.markdown("---")

st.subheader("4. Technologies Used")
tech_rows = [
    {"Layer": "Programming Language", "Technology": "Python 3.x", "Purpose": "Core application logic and scripting"},
    {"Layer": "Big Data Processing", "Technology": "Apache Spark (PySpark)", "Purpose": "Local DataFrame ETL, filtering, aggregations"},
    {"Layer": "Machine Learning", "Technology": "Scikit-learn (GaussianNB)", "Purpose": "Multi-class crop classification & probability estimates"},
    {"Layer": "Data Manipulation", "Technology": "Pandas & NumPy", "Purpose": "CSV validation, numeric preprocessing, synthetic data generation"},
    {"Layer": "Model Persistence", "Technology": "Joblib", "Purpose": "Saving and loading trained Naive Bayes model artifacts"},
    {"Layer": "Visualization", "Technology": "Plotly & Matplotlib", "Purpose": "Interactive agricultural charts, heatmaps, and time-series graphs"},
    {"Layer": "Web Dashboard", "Technology": "Streamlit", "Purpose": "Responsive multi-page interactive UI"},
    {"Layer": "Testing", "Technology": "Pytest", "Purpose": "Automated unit & integration checks"},
]
st.dataframe(pd.DataFrame(tech_rows), use_container_width=True, hide_index=True)

st.markdown("---")

c_app, c_fut = st.columns(2)
with c_app:
    st.subheader("5. Applications & Scope")
    st.markdown(
        """
        - **Precision Agriculture Support:** Assists agronomists and students in mapping soil NPK and climate profiles to suitable crops.
        - **Big Data Education:** Demonstrates practical Spark DataFrame ETL pipelines locally on standard 8 GB RAM laptops.
        - **Rapid Decision Prototyping:** Connects soil testing reports directly to interpretable Naive Bayes probability scores.
        """
    )

    st.subheader("6. Honest Academic Transparency")
    st.markdown(LOCAL_VS_CLUSTER_EXPLANATION)

with c_fut:
    st.subheader("7. Limitations & Future Scope")
    st.markdown(
        """
        **Current Scope & Limitations:**
        - Default crop dataset is a **synthetic demonstration dataset** modeled on agronomic ranges rather than live regional farm trials.
        - Real-time monitoring displays **locally simulated sensor data** rather than hardware IoT telemetry.
        - Spark runs in **local single-JVM mode (`local[2]`)**, not a distributed multi-node cluster.

        **Future Enhancements:**
        - Integrate live MQTT/REST feeds from ESP32/Arduino NPK, moisture, and weather sensors.
        - Add regional yield forecasting, fertilizer dosage optimization, and multilingual farmer interfaces.
        - Deploy Spark jobs to cloud clusters (AWS EMR / Databricks / Kubernetes) when processing multi-gigabyte satellite and sensor logs.
        """
    )
