"""Page 5: Machine Learning Model Training & Evaluation Performance (Module C)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_PATH, PROJECT_NAME
from src.model_training import (
    get_classification_report_dataframe,
    load_model_metadata,
    train_and_evaluate_model,
)
from src.ui_theme import (
    apply_custom_theme,
    init_shared_session_state,
    render_page_header,
    render_sidebar_status,
)
from src.visualization import plot_confusion_matrix

st.set_page_config(page_title=f"Model Performance | {PROJECT_NAME}", page_icon="🎯", layout="wide")
apply_custom_theme()
init_shared_session_state()
render_sidebar_status()

render_page_header(
    title="🎯 Machine Learning Performance — Gaussian Naive Bayes",
    subtitle="Train the Scikit-learn GaussianNB classifier on cleaned agricultural data and inspect real test-set accuracy, precision, recall, F1-score, and confusion matrix.",
    badge_text="MODULE C • SUPERVISED CLASSIFICATION EVALUATION",
)

# Model retraining controls
with st.expander("⚙️ Train / Retrain Gaussian Naive Bayes Model", expanded=not MODEL_PATH.exists()):
    t_col1, t_col2, t_col3 = st.columns([1, 1, 1.3])
    with t_col1:
        test_pct = st.slider("Test Split (%)", min_value=10, max_value=40, value=20, step=5)
    with t_col2:
        random_seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)
    with t_col3:
        st.write("")
        st.write("")
        train_btn = st.button("🚀 Train & Evaluate on Active Dataset", type="primary", use_container_width=True)

    if train_btn:
        active_clean_df = st.session_state.get("active_clean_df")
        active_label = st.session_state.get("active_dataset_label", "Active Dataset")
        if active_clean_df is None or active_clean_df.empty:
            st.error("Cannot train model because no valid cleaned dataset is loaded.")
        else:
            with st.spinner("Training GaussianNB and evaluating on held-out test set..."):
                try:
                    results = train_and_evaluate_model(
                        df=active_clean_df,
                        test_size=test_pct / 100.0,
                        random_state=int(random_seed),
                        save_artifacts=True,
                        dataset_label=active_label,
                    )
                    st.success(
                        f"Model trained & saved! Test Accuracy: **{results['metrics']['accuracy'] * 100:.2f}%** "
                        f"({results['test_samples']} test samples)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

metadata = load_model_metadata()
if not MODEL_PATH.exists() or metadata is None:
    st.warning("Model evaluation metadata is not yet available. Click **Train & Evaluate on Active Dataset** above.")
    st.stop()

metrics = metadata["metrics"]

st.subheader("Test-Set Evaluation Metrics (Computed Dynamically on Held-Out Split)")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
m2.metric("Precision (Weighted)", f"{metrics['precision_weighted'] * 100:.2f}%")
m3.metric("Recall (Weighted)", f"{metrics['recall_weighted'] * 100:.2f}%")
m4.metric("F1-Score (Weighted)", f"{metrics['f1_weighted'] * 100:.2f}%")

info1, info2, info3, info4 = st.columns(4)
info1.metric("Total Samples", f"{metadata['total_samples']:,}")
info2.metric("Training Split", f"{metadata['train_samples']:,}")
info3.metric("Testing Split", f"{metadata['test_samples']:,}")
info4.metric("Crop Classes", str(metadata["num_classes"]))

st.caption(
    f"**Algorithm:** `{metadata['algorithm']}` | **Trained At:** `{metadata['trained_at']}` | "
    f"**Macro F1:** `{metrics['f1_macro'] * 100:.2f}%` | **Dataset:** {metadata['dataset_source']}"
)

st.markdown("---")

tab_cm, tab_report, tab_means = st.tabs(
    [
        "🟩 Confusion Matrix",
        "📑 Classification Report",
        "📐 Learned Gaussian Class Means",
    ]
)

with tab_cm:
    st.plotly_chart(
        plot_confusion_matrix(metadata["confusion_matrix"], metadata["classes"]),
        use_container_width=True,
    )

with tab_report:
    report_df = get_classification_report_dataframe(metadata)
    st.dataframe(report_df, use_container_width=True, hide_index=True)
    with st.expander("Raw Scikit-learn Text Report"):
        st.code(metadata.get("classification_report_text", ""), language="text")

with tab_means:
    st.markdown(
        "Gaussian Naive Bayes models each feature per crop as a normal distribution $\\mathcal{N}(\\mu_{c,i}, \\sigma^2_{c,i})$. "
        "Below are the **actual learned class means** (`model.theta_`) stored in the trained classifier:"
    )
    means_dict = metadata.get("class_feature_means", {})
    if means_dict:
        means_df = pd.DataFrame.from_dict(means_dict, orient="index")
        means_df.index.name = "Crop"
        st.dataframe(means_df.reset_index(), use_container_width=True, hide_index=True)
