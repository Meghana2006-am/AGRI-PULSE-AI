"""Module D: Trained Naive Bayes model loading, input validation, and crop prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import CROP_PROFILES, FEATURE_COLUMNS, FEATURE_SPECS, MODEL_PATH
from src.preprocessing import validate_single_input


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained Naive Bayes model file cannot be located."""


def load_trained_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the saved Joblib Gaussian Naive Bayes classifier from disk."""
    path = Path(model_path)
    if not path.exists():
        raise ModelNotFoundError(
            f"Trained model not found at '{path}'. "
            "Run 'python scripts/train_model.py' or train the model from the Model Performance page."
        )
    return joblib.load(path)


def _build_prediction_explanation(
    predicted_crop: str,
    cleaned_inputs: dict[str, float],
    model: Any,
    confidence_pct: float,
) -> dict[str, Any]:
    """Explain the Naive Bayes prediction in plain language using learned class parameters."""
    classes = [str(c) for c in getattr(model, "classes_", [])]
    feature_comparisons = []

    if predicted_crop in classes and hasattr(model, "theta_") and hasattr(model, "var_"):
        cls_idx = classes.index(predicted_crop)
        means = model.theta_[cls_idx]
        stds = np.sqrt(model.var_[cls_idx])

        for f_idx, feat in enumerate(FEATURE_COLUMNS):
            user_val = cleaned_inputs[feat]
            mean_val = float(means[f_idx])
            std_val = max(float(stds[f_idx]), 1e-6)
            z_score = abs(user_val - mean_val) / std_val

            if z_score <= 1.0:
                alignment = "Close match"
            elif z_score <= 2.0:
                alignment = "Moderate match"
            else:
                alignment = "Notable deviation"

            spec = FEATURE_SPECS[feat]
            feature_comparisons.append(
                {
                    "Parameter": spec["display_name"],
                    "Your Input": f"{user_val:.2f} {spec['unit']}",
                    f"{predicted_crop.title()} Learned Avg": f"{mean_val:.2f} {spec['unit']}",
                    "Alignment": alignment,
                }
            )

    close_params = [
        item["Parameter"] for item in feature_comparisons if item["Alignment"] == "Close match"
    ]
    deviating_params = [
        item["Parameter"] for item in feature_comparisons if item["Alignment"] == "Notable deviation"
    ]

    crop_profile = CROP_PROFILES.get(predicted_crop, {})
    season = crop_profile.get("season", "Seasonal / Regional")
    advice = crop_profile.get(
        "advice",
        "Consult local agricultural extension guidelines for exact sowing schedules and soil amendments.",
    )

    summary_parts = [
        f"The trained Gaussian Naive Bayes classifier predicted **{predicted_crop.title()}** "
        f"with **{confidence_pct:.1f}%** posterior probability."
    ]
    if close_params:
        summary_parts.append(
            f"Your **{', '.join(close_params)}** values align closely with typical {predicted_crop} growing conditions learned during training."
        )
    if deviating_params:
        summary_parts.append(
            f"Note that **{', '.join(deviating_params)}** differ noticeably from the average {predicted_crop} profile, so verify local soil management before planting."
        )

    return {
        "summary_text": " ".join(summary_parts),
        "season": season,
        "agronomic_advice": advice,
        "feature_comparisons": feature_comparisons,
    }


def predict_crop(
    inputs: dict[str, Any],
    model_path: Path = MODEL_PATH,
    top_k: int = 5,
) -> dict[str, Any]:
    """Validate agricultural inputs and predict the most suitable crop using Naive Bayes.

    Args:
        inputs: Dictionary containing N, P, K, temperature, humidity, ph, and rainfall.
        model_path: Path to the saved Joblib GaussianNB model.
        top_k: Number of top probability candidates to return.

    Returns:
        Dictionary with ``predicted_crop``, ``confidence``, ``top_recommendations``,
        ``all_probabilities``, ``inputs``, and ``explanation``.

    Raises:
        ValueError: If any input is missing, non-numeric, or outside configured bounds.
        ModelNotFoundError: If the trained model file does not exist.
    """
    is_valid, errors, cleaned_inputs = validate_single_input(inputs)
    if not is_valid:
        raise ValueError("Invalid agricultural input(s): " + " | ".join(errors))

    model = load_trained_model(model_path=model_path)
    feature_row = pd.DataFrame([cleaned_inputs], columns=FEATURE_COLUMNS)

    predicted_crop = str(model.predict(feature_row)[0])

    all_probabilities: dict[str, float] = {}
    top_recommendations: list[dict[str, Any]] = []
    confidence_pct = 100.0

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feature_row)[0]
        classes = [str(c) for c in model.classes_]
        paired = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
        all_probabilities = {cls: round(float(prob) * 100.0, 2) for cls, prob in paired}
        top_recommendations = [
            {"Crop": cls, "Probability (%)": round(float(prob) * 100.0, 2)}
            for cls, prob in paired[:top_k]
        ]
        confidence_pct = all_probabilities.get(predicted_crop, round(float(paired[0][1]) * 100.0, 2))
    else:
        top_recommendations = [{"Crop": predicted_crop, "Probability (%)": 100.0}]
        all_probabilities = {predicted_crop: 100.0}

    explanation = _build_prediction_explanation(
        predicted_crop=predicted_crop,
        cleaned_inputs=cleaned_inputs,
        model=model,
        confidence_pct=confidence_pct,
    )

    return {
        "predicted_crop": predicted_crop,
        "confidence": confidence_pct,
        "top_recommendations": top_recommendations,
        "all_probabilities": all_probabilities,
        "inputs": cleaned_inputs,
        "explanation": explanation,
    }
