"""Plotly visualization helpers for AGRI-PULSE AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import FEATURE_SPECS, THEME_COLORS


def _apply_common_layout(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    """Apply consistent AGRI-PULSE AI typography, margins, and colors to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color=THEME_COLORS["text_dark"])),
        height=height,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color=THEME_COLORS["text_dark"], family="sans-serif"),
        margin=dict(l=40, r=24, t=56, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E8EFE9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E8EFE9", zeroline=False)
    return fig


def plot_crop_distribution(crop_summary_df: pd.DataFrame) -> go.Figure:
    """Bar chart of record counts per crop category."""
    df = crop_summary_df.sort_values("record_count", ascending=True)
    fig = px.bar(
        df,
        x="record_count",
        y="label",
        orientation="h",
        text="record_count",
        color="record_count",
        color_continuous_scale=["#A5D6A7", "#2E7D32", "#1B5E20"],
        labels={"label": "Crop", "record_count": "Record Count"},
    )
    fig.update_traces(textposition="outside")
    fig.update_coloraxes(showscale=False)
    return _apply_common_layout(fig, "Crop-Wise Record Distribution", height=540)


def plot_npk_by_crop(crop_summary_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of average N, P, and K levels by crop."""
    df = crop_summary_df.sort_values("label")
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Nitrogen (N)", x=df["label"], y=df["avg_N"], marker_color="#2E7D32"))
    fig.add_trace(go.Bar(name="Phosphorus (P)", x=df["label"], y=df["avg_P"], marker_color="#00897B"))
    fig.add_trace(go.Bar(name="Potassium (K)", x=df["label"], y=df["avg_K"], marker_color="#D4A373"))
    fig.update_layout(barmode="group", xaxis_tickangle=-40, yaxis_title="Average Nutrient (kg/ha)", xaxis_title="Crop")
    return _apply_common_layout(fig, "Average NPK Nutrient Levels by Crop", height=480)


def plot_climate_metric_by_crop(
    crop_summary_df: pd.DataFrame,
    metric_col: str,
    title: str,
    y_label: str,
    bar_color: str = "#2E7D32",
) -> go.Figure:
    """Bar chart showing an average environmental/soil metric across all crops."""
    df = crop_summary_df.sort_values(metric_col, ascending=False)
    fig = px.bar(
        df,
        x="label",
        y=metric_col,
        text=metric_col,
        labels={"label": "Crop", metric_col: y_label},
    )
    fig.update_traces(marker_color=bar_color, texttemplate="%{text:.1f}", textposition="outside")
    fig.update_layout(xaxis_tickangle=-40)
    return _apply_common_layout(fig, title, height=450)


def plot_soil_ph_distribution(ph_df: pd.DataFrame) -> go.Figure:
    """Pie/donut chart of records grouped by soil pH band."""
    fig = px.pie(
        ph_df,
        names="soil_ph_category",
        values="record_count",
        hole=0.45,
        color="soil_ph_category",
        color_discrete_map={
            "Acidic (< 6.5)": "#D4A373",
            "Neutral (6.5 - 7.5)": "#2E7D32",
            "Alkaline (> 7.5)": "#00897B",
        },
    )
    fig.update_traces(textinfo="percent+label+value")
    return _apply_common_layout(fig, "Soil pH Category Distribution", height=400)


def plot_parameter_scatter(df: pd.DataFrame, x_col: str, y_col: str) -> go.Figure:
    """Interactive scatter plot of two agricultural parameters colored by crop."""
    x_spec = FEATURE_SPECS[x_col]
    y_spec = FEATURE_SPECS[y_col]
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color="label",
        opacity=0.78,
        labels={
            x_col: f"{x_spec['display_name']} ({x_spec['unit']})",
            y_col: f"{y_spec['display_name']} ({y_spec['unit']})",
            "label": "Crop",
        },
    )
    fig.update_layout(legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02))
    return _apply_common_layout(
        fig,
        f"{x_spec['display_name']} vs. {y_spec['display_name']} by Crop",
        height=500,
    )


def plot_parameter_boxplot(df: pd.DataFrame, feature_col: str) -> go.Figure:
    """Box plot showing feature distribution per crop."""
    spec = FEATURE_SPECS[feature_col]
    fig = px.box(
        df,
        x="label",
        y=feature_col,
        color="label",
        labels={"label": "Crop", feature_col: f"{spec['display_name']} ({spec['unit']})"},
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-40)
    return _apply_common_layout(fig, f"{spec['display_name']} Distribution Across Crops", height=460)


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Annotated Pearson correlation matrix heatmap."""
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="YlGn",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    return _apply_common_layout(fig, "Agricultural Feature Correlation Matrix", height=460)


def plot_prediction_probabilities(top_recommendations: list[dict]) -> go.Figure:
    """Horizontal bar chart displaying Naive Bayes crop prediction probabilities."""
    prob_df = pd.DataFrame(top_recommendations).sort_values("Probability (%)", ascending=True)
    fig = px.bar(
        prob_df,
        x="Probability (%)",
        y="Crop",
        orientation="h",
        text="Probability (%)",
        color="Probability (%)",
        color_continuous_scale=["#C8E6C9", "#2E7D32", "#1B5E20"],
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(range=[0, 110])
    return _apply_common_layout(fig, "Naive Bayes Top Crop Prediction Probabilities", height=360)


def plot_confusion_matrix(cm: list[list[int]], classes: list[str]) -> go.Figure:
    """Interactive confusion matrix heatmap from test-set evaluation."""
    fig = px.imshow(
        cm,
        x=classes,
        y=classes,
        text_auto=True,
        color_continuous_scale="Greens",
        labels=dict(x="Predicted Crop", y="Actual Crop", color="Count"),
        aspect="auto",
    )
    fig.update_xaxes(tickangle=-45)
    return _apply_common_layout(fig, "Test-Set Confusion Matrix (Gaussian Naive Bayes)", height=680)


def plot_sensor_timeseries_npk(sensor_df: pd.DataFrame) -> go.Figure:
    """Time-series line chart of simulated Nitrogen, Phosphorus, and Potassium readings."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sensor_df["timestamp"], y=sensor_df["N"], mode="lines+markers", name="Nitrogen (N)", line=dict(color="#2E7D32", width=2.5)))
    fig.add_trace(go.Scatter(x=sensor_df["timestamp"], y=sensor_df["P"], mode="lines+markers", name="Phosphorus (P)", line=dict(color="#00897B", width=2.5)))
    fig.add_trace(go.Scatter(x=sensor_df["timestamp"], y=sensor_df["K"], mode="lines+markers", name="Potassium (K)", line=dict(color="#D4A373", width=2.5)))
    fig.update_layout(xaxis_title="Timestamp (Simulated)", yaxis_title="Soil Nutrient (kg/ha)")
    return _apply_common_layout(fig, "Simulated Soil NPK Trend Over Time", height=400)


def plot_sensor_timeseries_environment(sensor_df: pd.DataFrame) -> go.Figure:
    """2x2 subplot of simulated temperature, humidity, soil pH, and rainfall trends."""
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Temperature (°C)",
            "Relative Humidity (%)",
            "Soil pH",
            "Rainfall (mm)",
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.10,
    )

    fig.add_trace(
        go.Scatter(x=sensor_df["timestamp"], y=sensor_df["temperature"], mode="lines+markers", name="Temperature", line=dict(color="#E65100")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=sensor_df["timestamp"], y=sensor_df["humidity"], mode="lines+markers", name="Humidity", line=dict(color="#00897B")),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=sensor_df["timestamp"], y=sensor_df["ph"], mode="lines+markers", name="Soil pH", line=dict(color="#6A1B9A")),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=sensor_df["timestamp"], y=sensor_df["rainfall"], mode="lines+markers", name="Rainfall", line=dict(color="#1565C0")),
        row=2, col=2,
    )

    fig.update_layout(
        title=dict(text="Simulated Environmental & Soil Telemetry Trends", font=dict(size=17, color=THEME_COLORS["text_dark"])),
        height=540,
        showlegend=False,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=40, r=24, t=64, b=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E8EFE9")
    fig.update_yaxes(showgrid=True, gridcolor="#E8EFE9")
    return fig


def plot_crop_comparison_grouped(compare_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing average parameters across selected crops."""
    metrics = [
        ("avg_N", "Avg N (kg/ha)"),
        ("avg_P", "Avg P (kg/ha)"),
        ("avg_K", "Avg K (kg/ha)"),
        ("avg_temperature", "Avg Temp (°C)"),
        ("avg_humidity", "Avg Humidity (%)"),
        ("avg_rainfall", "Avg Rainfall (mm)"),
    ]
    fig = go.Figure()
    palette = THEME_COLORS["chart_palette"]
    for idx, (_, row) in enumerate(compare_df.iterrows()):
        fig.add_trace(
            go.Bar(
                name=str(row["label"]).title(),
                x=[label for _, label in metrics],
                y=[row[col] for col, _ in metrics],
                marker_color=palette[idx % len(palette)],
            )
        )
    fig.update_layout(barmode="group", yaxis_title="Average Value", xaxis_title="Agricultural Parameter")
    return _apply_common_layout(fig, "Side-by-Side Crop Parameter Comparison", height=440)
