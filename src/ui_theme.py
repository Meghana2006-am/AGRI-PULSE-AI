"""Shared Streamlit styling, header banners, and session-state management."""

from __future__ import annotations

import streamlit as st

from src.config import (
    DATASET_SOURCE_LABEL,
    DEFAULT_DATASET_PATH,
    MODEL_PATH,
    OFFICIAL_PROJECT_TITLE,
    PROJECT_NAME,
)
from src.data_loader import inspect_dataset_quality, load_csv_dataset
from src.model_training import load_model_metadata
from src.preprocessing import clean_agricultural_dataset


def apply_custom_theme() -> None:
    """Inject consistent agriculture-green, white, and earthy CSS styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAF6;
        }
        .agri-hero {
            background: linear-gradient(125deg, #1B5E20 0%, #2E7D32 62%, #4E7A51 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 18px rgba(27, 94, 32, 0.16);
        }
        .agri-hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.35);
            color: #F1F8E9;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .agri-hero h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .agri-hero p {
            margin: 0.4rem 0 0 0;
            color: #E8F5E9;
            font-size: 0.96rem;
        }
        .agri-card {
            background: #FFFFFF;
            border: 1px solid #DCE7DC;
            border-left: 5px solid #2E7D32;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(27, 42, 30, 0.05);
            margin-bottom: 0.85rem;
        }
        .agri-card-earth {
            background: #FCF9F4;
            border: 1px solid #E8DCCB;
            border-left: 5px solid #8D6E63;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }
        .agri-sim-banner {
            background: #FFF8E1;
            border: 1px solid #FFE082;
            border-left: 6px solid #F9A825;
            color: #5D4037;
            padding: 0.85rem 1.1rem;
            border-radius: 10px;
            font-size: 0.92rem;
            font-weight: 600;
            margin-bottom: 1rem;
        }
        .agri-status-card {
            background: #FFFFFF;
            border: 1px solid #DDE7DD;
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.5rem;
        }
        .agri-pred-box {
            background: linear-gradient(135deg, #E8F5E9 0%, #F1F8E9 100%);
            border: 2px solid #2E7D32;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            margin: 0.75rem 0 1rem 0;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE7DC;
            padding: 0.85rem 1rem;
            border-radius: 12px;
            box-shadow: 0 2px 6px rgba(27, 42, 30, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge_text: str = PROJECT_NAME) -> None:
    """Render a consistent branded hero banner at the top of each page."""
    st.markdown(
        f"""
        <div class="agri-hero">
            <div class="agri-hero-badge">{badge_text}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_simulation_banner(message: str) -> None:
    """Render a prominent notice identifying simulated or synthetic data."""
    st.markdown(f'<div class="agri-sim-banner">{message}</div>', unsafe_allow_html=True)


def init_shared_session_state() -> None:
    """Initialize shared dataset state across multipage Streamlit views."""
    if "active_raw_df" not in st.session_state:
        if DEFAULT_DATASET_PATH.exists():
            raw_df = load_csv_dataset(DEFAULT_DATASET_PATH)
            cleaned_df, report = clean_agricultural_dataset(raw_df)
            st.session_state["active_raw_df"] = raw_df
            st.session_state["active_clean_df"] = cleaned_df
            st.session_state["active_cleaning_report"] = report
            st.session_state["active_dataset_label"] = DATASET_SOURCE_LABEL
            st.session_state["is_custom_dataset"] = False
        else:
            st.session_state["active_raw_df"] = None
            st.session_state["active_clean_df"] = None
            st.session_state["active_cleaning_report"] = None
            st.session_state["active_dataset_label"] = "No dataset loaded"
            st.session_state["is_custom_dataset"] = False


def reset_to_default_dataset() -> None:
    """Restore the built-in synthetic demonstration dataset into session state."""
    raw_df = load_csv_dataset(DEFAULT_DATASET_PATH)
    cleaned_df, report = clean_agricultural_dataset(raw_df)
    st.session_state["active_raw_df"] = raw_df
    st.session_state["active_clean_df"] = cleaned_df
    st.session_state["active_cleaning_report"] = report
    st.session_state["active_dataset_label"] = DATASET_SOURCE_LABEL
    st.session_state["is_custom_dataset"] = False
    st.session_state.pop("spark_results", None)


def render_sidebar_status() -> None:
    """Render concise platform status summary inside the Streamlit sidebar."""
    init_shared_session_state()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="background:#1B5E20;color:#fff;padding:0.9rem 1rem;border-radius:10px;margin-bottom:0.8rem;">
                <div style="font-weight:700;font-size:1.05rem;">{PROJECT_NAME}</div>
                <div style="font-size:0.74rem;color:#DCEEDC;margin-top:0.2rem;">{OFFICIAL_PROJECT_TITLE}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        clean_df = st.session_state.get("active_clean_df")
        if clean_df is not None:
            quality = inspect_dataset_quality(clean_df)
            st.caption(
                f"**Active Dataset:** {quality['total_rows']:,} rows | {quality['crop_categories']} crops"
            )
        else:
            st.warning("No dataset loaded.")

        metadata = load_model_metadata()
        if MODEL_PATH.exists() and metadata:
            acc = metadata["metrics"]["accuracy"] * 100
            st.caption(f"**Naive Bayes Model:** Ready ({acc:.2f}% test acc.)")
        elif MODEL_PATH.exists():
            st.caption("**Naive Bayes Model:** Saved on disk")
        else:
            st.warning("Model not trained yet.")

        spark_res = st.session_state.get("spark_results")
        if spark_res:
            st.caption(
                f"**PySpark ({spark_res['master']}):** v{spark_res['spark_version']} active"
            )
        else:
            st.caption("**PySpark Engine:** Ready (Local Mode `local[2]`)")

        if st.session_state.get("is_custom_dataset"):
            if st.button("Reset to Default Dataset", use_container_width=True):
                reset_to_default_dataset()
                st.rerun()
