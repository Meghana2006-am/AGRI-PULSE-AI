"""Module C: Gaussian Naive Bayes model training, evaluation, and persistence."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

from src.config import (
    DATASET_SOURCE_LABEL,
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    TARGET_COLUMN,
)
from src.data_loader import load_csv_dataset
from src.preprocessing import clean_agricultural_dataset


def train_and_evaluate_model(
    df: pd.DataFrame | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifacts: bool = True,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    dataset_label: str = DATASET_SOURCE_LABEL,
) -> dict[str, Any]:
    """Train a Gaussian Naive Bayes classifier and compute real test-set metrics.

    Args:
        df: Optional agricultural DataFrame. If None, loads ``DEFAULT_DATASET_PATH``.
        test_size: Fraction of records reserved for the test split.
        random_state: Random seed for reproducible stratified splitting.
        save_artifacts: Whether to persist the trained model (.pkl) and metadata (.json).
        model_path: Destination path for the serialized Joblib model.
        metadata_path: Destination path for JSON evaluation metrics.
        dataset_label: Human-readable label identifying dataset provenance.

    Returns:
        Dictionary containing the trained model, metrics, confusion matrix,
        classification report, and dataset split details.
    """
    if df is None:
        raw_df = load_csv_dataset(DEFAULT_DATASET_PATH)
    else:
        raw_df = df.copy()

    cleaned_df, cleaning_report = clean_agricultural_dataset(raw_df)
    if cleaned_df.empty:
        raise ValueError("Cannot train Naive Bayes model: cleaned dataset has 0 rows.")

    unique_classes = sorted(cleaned_df[TARGET_COLUMN].unique().tolist())
    if len(unique_classes) < 2:
        raise ValueError(
            "Cannot train classifier: dataset must contain at least 2 distinct crop classes."
        )

    X = cleaned_df[FEATURE_COLUMNS].astype(float)
    y = cleaned_df[TARGET_COLUMN].astype(str)

    # Use stratified split when every class has >= 2 samples
    class_counts = y.value_counts()
    use_stratify = (class_counts.min() >= 2) and (int(len(cleaned_df) * test_size) >= len(unique_classes))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if use_stratify else None,
    )

    model = GaussianNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    classes = [str(c) for c in model.classes_]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    precision_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, y_pred, zero_division=0)

    # Learned Gaussian parameters per class (mean and std for model interpretability)
    class_feature_means = {
        cls: {
            feat: round(float(model.theta_[idx, f_idx]), 3)
            for f_idx, feat in enumerate(FEATURE_COLUMNS)
        }
        for idx, cls in enumerate(classes)
    }

    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    metadata: dict[str, Any] = {
        "algorithm": "Gaussian Naive Bayes (sklearn.naive_bayes.GaussianNB)",
        "trained_at": trained_at,
        "dataset_source": dataset_label,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "classes": classes,
        "num_classes": len(classes),
        "total_samples": int(len(cleaned_df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_size": float(test_size),
        "random_state": int(random_state),
        "stratified": bool(use_stratify),
        "cleaning_report": cleaning_report,
        "metrics": {
            "accuracy": round(accuracy, 6),
            "precision_weighted": round(precision_weighted, 6),
            "recall_weighted": round(recall_weighted, 6),
            "f1_weighted": round(f1_weighted, 6),
            "precision_macro": round(precision_macro, 6),
            "recall_macro": round(recall_macro, 6),
            "f1_macro": round(f1_macro, 6),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "class_feature_means": class_feature_means,
    }

    if save_artifacts:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    return {
        "model": model,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        **metadata,
    }


def load_model_metadata(metadata_path: Path = MODEL_METADATA_PATH) -> dict[str, Any] | None:
    """Load saved evaluation metrics and model metadata JSON if available."""
    if not metadata_path.exists():
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_classification_report_dataframe(metadata: dict[str, Any]) -> pd.DataFrame:
    """Convert the stored classification report dictionary into a tidy DataFrame."""
    report = metadata.get("classification_report", {})
    rows = []
    for key, val in report.items():
        if isinstance(val, dict):
            rows.append(
                {
                    "Class / Summary": str(key),
                    "Precision": round(float(val.get("precision", 0.0)), 4),
                    "Recall": round(float(val.get("recall", 0.0)), 4),
                    "F1-Score": round(float(val.get("f1-score", 0.0)), 4),
                    "Support": int(val.get("support", 0)),
                }
            )
        elif key == "accuracy":
            rows.append(
                {
                    "Class / Summary": "overall accuracy",
                    "Precision": round(float(val), 4),
                    "Recall": round(float(val), 4),
                    "F1-Score": round(float(val), 4),
                    "Support": int(metadata.get("test_samples", 0)),
                }
            )
    return pd.DataFrame(rows)
