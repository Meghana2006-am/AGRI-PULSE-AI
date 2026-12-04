"""Page 1: Agricultural Data Analysis & Dataset Management (Module A)."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import compute_correlation_matrix, compute_crop_summary
from src.config import FEATURE_COLUMNS, FEATURE_SPECS, PROJECT_NAME
from src.data_loader import (
    DatasetLoadError,
    get_dataset_statistics,
    inspect_dataset_quality,
    load_csv_dataset,
)
from src.preprocessing import clean_agricultural_dataset
from src.spark_processing import run_spark_analysis
from src.ui_theme import (
    apply_custom_theme,
    init_shared_session_state,
    render_page_header,
    render_sidebar_status,
    render_simulation_banner,
    reset_to_default_dataset,
)
from src.visualization import (
    plot_climate_metric_by_crop,
    plot_correlation_heatmap,
    plot_crop_distribution,
    plot_npk_by_crop,
    plot_parameter_boxplot,
    plot_parameter_scatter,
)

st.set_page_config(page_title=f"Data Analysis | {PROJECT_NAME}", page_icon="📊", layout="wide")
apply_custom_theme()
init_shared_session_state()
render_sidebar_status()

render_page_header(
    title="📊 Agricultural Data Analysis & Dataset Management",
    subtitle="Upload CSV datasets, inspect quality metrics, clean invalid records, and explore crop-wise agricultural patterns.",
    badge_text="MODULE A • DATA COLLECTION & EXPLORATORY ANALYTICS",
)

if not st.session_state.get("is_custom_dataset", False):
    render_simulation_banner(
        f"DATASET SOURCE: {st.session_state.get('active_dataset_label')} — "
        "Explicitly labeled synthetic demonstration data."
    )
else:
    st.success(f"Active Custom Dataset: {st.session_state.get('active_dataset_label')}")

# Upload & preprocessing controls
with st.expander("📁 Upload a New Agricultural CSV Dataset & Cleaning Options", expanded=False):
    st.markdown(
        "Required columns: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`, `label`"
    )
    up_col, opt_col1, opt_col2 = st.columns([2, 1, 1])
    with up_col:
        uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
    with opt_col1:
        missing_strategy = st.selectbox(
            "Missing Values Strategy",
            options=["drop", "median"],
            format_func=lambda x: "Drop rows with missing values" if x == "drop" else "Impute with column median",
        )
    with opt_col2:
        remove_dups = st.checkbox("Remove duplicates", value=True)
        enforce_ranges = st.checkbox("Remove out-of-range values", value=True)

    btn_c1, btn_c2 = st.columns(2)
    with btn_c1:
        if uploaded_file is not None and st.button("Load & Clean Uploaded Dataset", type="primary"):
            try:
                raw_uploaded = load_csv_dataset(uploaded_file)
                cleaned_uploaded, report = clean_agricultural_dataset(
                    raw_uploaded,
                    missing_strategy=missing_strategy,
                    remove_duplicates=remove_dups,
                    enforce_ranges=enforce_ranges,
                )
                if cleaned_uploaded.empty:
                    st.error("All rows were removed during cleaning. Adjust cleaning options or check CSV values.")
                else:
                    st.session_state["active_raw_df"] = raw_uploaded
                    st.session_state["active_clean_df"] = cleaned_uploaded
                    st.session_state["active_cleaning_report"] = report
                    st.session_state["active_dataset_label"] = f"Uploaded CSV: {uploaded_file.name}"
                    st.session_state["is_custom_dataset"] = True
                    st.session_state.pop("spark_results", None)
                    st.success(f"Loaded '{uploaded_file.name}' ({len(cleaned_uploaded):,} clean rows).")
                    st.rerun()
            except DatasetLoadError as exc:
                st.error(f"Dataset error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error processing dataset: {exc}")
    with btn_c2:
        if st.session_state.get("is_custom_dataset", False):
            if st.button("Restore Default Sample Dataset"):
                reset_to_default_dataset()
                st.rerun()

raw_df = st.session_state.get("active_raw_df")
clean_df = st.session_state.get("active_clean_df")
cleaning_report = st.session_state.get("active_cleaning_report")

if raw_df is None or clean_df is None:
    st.warning("No dataset available. Please upload a valid agricultural CSV file above.")
    st.stop()

raw_quality = inspect_dataset_quality(raw_df)

# Top Data Quality KPIs
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Raw Records", f"{raw_quality['total_rows']:,}")
m2.metric("Clean Records", f"{len(clean_df):,}")
m3.metric("Columns", str(raw_quality["total_columns"]))
m4.metric("Missing Values (Raw)", str(raw_quality["total_missing_values"]))
m5.metric("Duplicates (Raw)", str(raw_quality["duplicate_rows"]))

# Dataset Preview & Data Quality Audit
tab_preview, tab_quality, tab_visuals, tab_spark = st.tabs(
    [
        "📋 Dataset Preview & Stats",
        "🧹 Data Quality & Cleaning Audit",
        "📈 Parameter & Crop Analytics",
        "⚡ Quick Spark Summary",
    ]
)

with tab_preview:
    p_col1, p_col2 = st.columns([1.2, 1])
    with p_col1:
        st.subheader("Dataset Preview (Cleaned)")
        row_count = st.slider("Preview rows", min_value=5, max_value=50, value=15, step=5)
        st.dataframe(clean_df.head(row_count), use_container_width=True)
    with p_col2:
        st.subheader("Descriptive Statistics")
        stats_df = get_dataset_statistics(clean_df)
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

with tab_quality:
    st.subheader("Raw Dataset Quality Inspection")
    q_rows = []
    for col in raw_quality["columns"]:
        q_rows.append(
            {
                "Column": col,
                "Missing Values": raw_quality["missing_values_by_col"].get(col, 0),
                "Invalid Non-Numeric": raw_quality["non_numeric_by_col"].get(col, 0),
                "Out-of-Range Values": raw_quality["out_of_range_by_col"].get(col, 0),
            }
        )
    st.dataframe(q_rows, use_container_width=True, hide_index=True)

    if cleaning_report:
        st.subheader("Preprocessing Summary")
        c_col1, c_col2, c_col3, c_col4 = st.columns(4)
        c_col1.metric("Invalid Numeric Cells", cleaning_report["invalid_numeric_cells"])
        c_col2.metric("Missing Rows Removed", cleaning_report["missing_feature_rows_removed"] + cleaning_report["missing_label_rows_removed"])
        c_col3.metric("Out-of-Range Removed", cleaning_report["out_of_range_rows_removed"])
        c_col4.metric("Duplicates Removed", cleaning_report["duplicates_removed"])

with tab_visuals:
    crop_summary = compute_crop_summary(clean_df)

    st.plotly_chart(plot_crop_distribution(crop_summary), use_container_width=True)
    st.plotly_chart(plot_npk_by_crop(crop_summary), use_container_width=True)

    st.markdown("### Parameter Distribution & Relationships")
    sel_c1, sel_c2, sel_c3 = st.columns(3)
    with sel_c1:
        box_feat = st.selectbox(
            "Select Parameter for Box Plot",
            options=FEATURE_COLUMNS,
            format_func=lambda f: FEATURE_SPECS[f]["display_name"],
        )
    with sel_c2:
        x_feat = st.selectbox(
            "Scatter X-Axis",
            options=FEATURE_COLUMNS,
            index=3,
            format_func=lambda f: FEATURE_SPECS[f]["display_name"],
        )
    with sel_c3:
        y_feat = st.selectbox(
            "Scatter Y-Axis",
            options=FEATURE_COLUMNS,
            index=4,
            format_func=lambda f: FEATURE_SPECS[f]["display_name"],
        )

    st.plotly_chart(plot_parameter_boxplot(clean_df, box_feat), use_container_width=True)

    sc_col, corr_col = st.columns([1.2, 1])
    with sc_col:
        st.plotly_chart(plot_parameter_scatter(clean_df, x_feat, y_feat), use_container_width=True)
    with corr_col:
        corr_df = compute_correlation_matrix(clean_df)
        st.plotly_chart(plot_correlation_heatmap(corr_df), use_container_width=True)

    st.plotly_chart(
        plot_climate_metric_by_crop(
            crop_summary,
            metric_col="avg_rainfall",
            title="Average Rainfall Requirement by Crop",
            y_label="Average Rainfall (mm)",
            bar_color="#00897B",
        ),
        use_container_width=True,
    )

with tab_spark:
    st.subheader("PySpark Big Data Processing Output")
    st.info(
        "Run Apache Spark (`local[2]`) directly on the active dataset to compute schema inspection, "
        "Spark DataFrame cleaning, and crop-wise aggregations."
    )
    if st.button("Run PySpark Aggregation on Active Dataset", type="primary"):
        with st.spinner("Starting local SparkSession and processing DataFrame..."):
            try:
                res = run_spark_analysis(source=raw_df, save_summary_csv=True)
                st.session_state["spark_results"] = res
            except Exception as exc:
                st.error(f"Spark execution failed: {exc}")

    spark_res = st.session_state.get("spark_results")
    if spark_res:
        s1, s2, s3 = st.columns(3)
        s1.metric("Spark Version", spark_res["spark_version"])
        s2.metric("Spark Cleaned Rows", f"{spark_res['cleaned_count']:,}")
        s3.metric("Execution Time", f"{spark_res['processing_time_sec']} s")
        st.dataframe(spark_res["crop_aggregations"], use_container_width=True, hide_index=True)
    else:
        st.caption("Click the button above or visit the **Big Data Analytics** page for full Spark controls.")
