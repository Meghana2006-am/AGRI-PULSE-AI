"""Page 4: Big Data Analytics using Apache Spark / PySpark (Module B & Module F)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import compare_crops
from src.config import PROJECT_NAME, TARGET_COLUMN
from src.spark_processing import LOCAL_VS_CLUSTER_EXPLANATION, run_spark_analysis
from src.ui_theme import (
    apply_custom_theme,
    init_shared_session_state,
    render_page_header,
    render_sidebar_status,
)
from src.visualization import (
    plot_climate_metric_by_crop,
    plot_crop_comparison_grouped,
    plot_crop_distribution,
    plot_npk_by_crop,
    plot_soil_ph_distribution,
)

st.set_page_config(page_title=f"Big Data Analytics | {PROJECT_NAME}", page_icon="⚡", layout="wide")
apply_custom_theme()
init_shared_session_state()
render_sidebar_status()

render_page_header(
    title="⚡ Big Data Analytics with Apache Spark (PySpark)",
    subtitle="Genuine PySpark DataFrame ingestion, schema inspection, cleaning, SQL-style filtering, and crop-wise aggregations running in lightweight local mode.",
    badge_text="MODULE B & F • APACHE SPARK DATA PROCESSING",
)

with st.expander("ℹ️ Local Spark Execution vs. Distributed Multi-Node Cluster (Important Academic Note)", expanded=False):
    st.markdown(LOCAL_VS_CLUSTER_EXPLANATION)

raw_df = st.session_state.get("active_raw_df")
clean_df = st.session_state.get("active_clean_df")

if raw_df is None or clean_df is None:
    st.warning("No dataset loaded. Please visit Data Analysis to load a dataset.")
    st.stop()

# PySpark Query Filter Controls
st.subheader("Spark DataFrame Filter Controls")
all_crops = sorted(clean_df[TARGET_COLUMN].unique().tolist())

f_col1, f_col2, f_col3, f_col4 = st.columns([1.4, 1, 1, 1])
with f_col1:
    selected_crops = st.multiselect("Filter Crops (Empty = All Crops)", options=all_crops, default=[])
with f_col2:
    temp_min, temp_max = float(clean_df["temperature"].min()), float(clean_df["temperature"].max())
    temp_range = st.slider("Temperature (°C)", min_value=temp_min, max_value=max(temp_max, temp_min + 0.1), value=(temp_min, temp_max))
with f_col3:
    rain_min, rain_max = float(clean_df["rainfall"].min()), float(clean_df["rainfall"].max())
    rain_range = st.slider("Rainfall (mm)", min_value=rain_min, max_value=max(rain_max, rain_min + 0.1), value=(rain_min, rain_max))
with f_col4:
    ph_min, ph_max = float(clean_df["ph"].min()), float(clean_df["ph"].max())
    ph_range = st.slider("Soil pH", min_value=ph_min, max_value=max(ph_max, ph_min + 0.1), value=(ph_min, ph_max))

spark_filters = {
    "crops": selected_crops or None,
    "min_temp": temp_range[0],
    "max_temp": temp_range[1],
    "min_rainfall": rain_range[0],
    "max_rainfall": rain_range[1],
    "min_ph": ph_range[0],
    "max_ph": ph_range[1],
}

run_clicked = st.button("⚡ Execute PySpark Processing & Aggregations", type="primary")

if run_clicked or "spark_results" not in st.session_state:
    with st.spinner("Running Apache Spark (PySpark) DataFrame pipeline in local[2] mode..."):
        try:
            spark_res = run_spark_analysis(source=raw_df, filters=spark_filters, save_summary_csv=True)
            st.session_state["spark_results"] = spark_res
        except Exception as exc:
            st.error(
                f"PySpark execution failed: {exc}. "
                "Verify Java 17/21 and PySpark dependencies are installed."
            )
            st.stop()

spark_res = st.session_state["spark_results"]

# Spark Execution KPIs
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Spark Version", f"v{spark_res['spark_version']}")
k2.metric("Execution Master", spark_res["master"], "Local Single JVM")
k3.metric("Cleaned Rows", f"{spark_res['cleaned_count']:,}", f"-{spark_res['removed_during_cleaning']} removed")
k4.metric("Filtered Rows", f"{spark_res['filtered_count']:,}")
k5.metric("Processing Time", f"{spark_res['processing_time_sec']} s")

st.caption(
    f"**Runtime Environment:** {spark_res['env_info']['java_note']} | "
    f"Shuffle Partitions: `{spark_res['shuffle_partitions']}` | "
    f"Driver Memory: `{spark_res['driver_memory']}`"
)

if spark_res["filtered_count"] == 0:
    st.warning("No records match the current Spark filter criteria. Widen the filters and re-run PySpark.")
    st.stop()

tab_agg, tab_charts, tab_schema, tab_compare = st.tabs(
    [
        "📊 Spark Aggregations & Stats",
        "📈 Big Data Visual Insights",
        "🧬 Spark Schema & Sample Data",
        "⚖️ Crop Parameter Comparison",
    ]
)

crop_agg = spark_res["crop_aggregations"]
ph_dist = spark_res["soil_ph_distribution"]

with tab_agg:
    st.subheader("Crop-Wise Aggregations Computed via PySpark `groupBy().agg()`")
    st.dataframe(crop_agg, use_container_width=True, hide_index=True)

    csv_bytes = crop_agg.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Spark Crop Aggregation CSV",
        data=csv_bytes,
        file_name="spark_crop_aggregations.csv",
        mime="text/csv",
    )

    col_ph, col_stat = st.columns([1, 1.3])
    with col_ph:
        st.subheader("Soil pH Band Aggregation (Spark)")
        st.dataframe(ph_dist, use_container_width=True, hide_index=True)
    with col_stat:
        st.subheader("Spark `.summary()` Statistical Output")
        st.dataframe(spark_res["spark_summary"], use_container_width=True, hide_index=True)

with tab_charts:
    st.plotly_chart(plot_npk_by_crop(crop_agg), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_climate_metric_by_crop(
                crop_agg,
                metric_col="avg_temperature",
                title="Average Temperature by Crop (Spark)",
                y_label="Avg Temperature (°C)",
                bar_color="#E65100",
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            plot_climate_metric_by_crop(
                crop_agg,
                metric_col="avg_humidity",
                title="Average Humidity by Crop (Spark)",
                y_label="Avg Humidity (%)",
                bar_color="#00897B",
            ),
            use_container_width=True,
        )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            plot_climate_metric_by_crop(
                crop_agg,
                metric_col="avg_rainfall",
                title="Average Rainfall by Crop (Spark)",
                y_label="Avg Rainfall (mm)",
                bar_color="#1565C0",
            ),
            use_container_width=True,
        )
    with c4:
        st.plotly_chart(plot_soil_ph_distribution(ph_dist), use_container_width=True)

    st.plotly_chart(plot_crop_distribution(crop_agg), use_container_width=True)

with tab_schema:
    sc1, sc2 = st.columns(2)
    with sc1:
        st.subheader("Spark DataFrame Schema")
        st.dataframe(pd.DataFrame(spark_res["schema_info"]), use_container_width=True, hide_index=True)
        st.code(spark_res["schema_tree"], language="text")
    with sc2:
        st.subheader("Spark Null Detection Report")
        null_df = pd.DataFrame(
            [{"Column": k, "Null / Cast-Failed Count": v} for k, v in spark_res["spark_null_counts"].items()]
        )
        st.dataframe(null_df, use_container_width=True, hide_index=True)

    st.subheader("Sample Spark DataFrame Records (`limit(10)`)")
    st.dataframe(spark_res["sample_records"], use_container_width=True, hide_index=True)

with tab_compare:
    st.subheader("Compare Agricultural Requirements Across Selected Crops")
    default_compare = [c for c in ["rice", "maize", "chickpea", "cotton"] if c in all_crops] or all_crops[:3]
    chosen_crops = st.multiselect(
        "Select 2 to 6 crops to compare",
        options=all_crops,
        default=default_compare,
        max_selections=6,
    )
    if chosen_crops:
        comp_df = compare_crops(spark_res["cleaned_dataframe"], chosen_crops)
        st.plotly_chart(plot_crop_comparison_grouped(comp_df), use_container_width=True)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    else:
        st.info("Select at least one crop to view the comparison chart.")
