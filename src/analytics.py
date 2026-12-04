"""Module F: Advanced agricultural analytics helper computations."""

from __future__ import annotations

import pandas as pd

from src.config import FEATURE_COLUMNS, TARGET_COLUMN


def compute_crop_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute crop-wise record counts and average NPK + weather/soil metrics."""
    if df.empty:
        return pd.DataFrame()

    summary = (
        df.groupby(TARGET_COLUMN, as_index=False)
        .agg(
            record_count=(TARGET_COLUMN, "count"),
            avg_N=("N", "mean"),
            avg_P=("P", "mean"),
            avg_K=("K", "mean"),
            avg_temperature=("temperature", "mean"),
            avg_humidity=("humidity", "mean"),
            avg_ph=("ph", "mean"),
            avg_rainfall=("rainfall", "mean"),
        )
        .sort_values(by=["record_count", TARGET_COLUMN], ascending=[False, True])
        .reset_index(drop=True)
    )

    numeric_cols = [c for c in summary.columns if c.startswith("avg_")]
    summary[numeric_cols] = summary[numeric_cols].round(2)
    return summary


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix across agricultural numeric features."""
    return df[FEATURE_COLUMNS].corr().round(3)


def compute_ph_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Categorize agricultural records into Acidic, Neutral, and Alkaline soil bands."""
    working = df.copy()

    def _classify_ph(val: float) -> str:
        if val < 6.5:
            return "Acidic (< 6.5)"
        if val <= 7.5:
            return "Neutral (6.5 - 7.5)"
        return "Alkaline (> 7.5)"

    working["soil_ph_category"] = working["ph"].apply(_classify_ph)
    grouped = (
        working.groupby("soil_ph_category", as_index=False)
        .agg(
            record_count=(TARGET_COLUMN, "count"),
            avg_N=("N", "mean"),
            avg_P=("P", "mean"),
            avg_K=("K", "mean"),
            avg_rainfall=("rainfall", "mean"),
        )
        .sort_values(by="record_count", ascending=False)
        .reset_index(drop=True)
    )
    for col in ("avg_N", "avg_P", "avg_K", "avg_rainfall"):
        grouped[col] = grouped[col].round(2)
    return grouped


def compare_crops(df: pd.DataFrame, crops: list[str]) -> pd.DataFrame:
    """Return average parameter profiles for selected crops side by side."""
    if not crops:
        return pd.DataFrame()
    subset = df[df[TARGET_COLUMN].isin(crops)]
    if subset.empty:
        return pd.DataFrame()
    return compute_crop_summary(subset)
