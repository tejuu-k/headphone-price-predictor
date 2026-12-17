"""Reusable Plotly chart functions for the EDA and performance pages."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PALETTE = px.colors.qualitative.Set2


def price_distribution_chart(df: pd.DataFrame):
    fig = px.histogram(
        df, x="price_inr", nbins=50,
        title="Price Distribution",
        labels={"price_inr": "Price (INR)"},
        color_discrete_sequence=["#4C72B0"],
        marginal="box",
    )
    fig.update_layout(bargap=0.05, showlegend=False)
    return fig


def brand_price_chart(df: pd.DataFrame):
    top_brands = df["brand"].value_counts().head(15).index
    filtered = df[df["brand"].isin(top_brands)]
    fig = px.box(
        filtered, x="brand", y="price_inr",
        title="Price Distribution by Brand (Top 15)",
        labels={"price_inr": "Price (INR)", "brand": "Brand"},
        color="brand",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-40)
    return fig


def connectivity_price_chart(df: pd.DataFrame):
    fig = px.violin(
        df, x="connectivity", y="price_inr", box=True, points="outliers",
        title="Price vs Connectivity",
        labels={"price_inr": "Price (INR)", "connectivity": "Connectivity"},
        color="connectivity",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(showlegend=False)
    return fig


def form_factor_price_chart(df: pd.DataFrame):
    agg = df.groupby("form_factor")["price_inr"].mean().reset_index()
    agg.columns = ["form_factor", "avg_price"]
    fig = px.bar(
        agg, x="form_factor", y="avg_price",
        title="Average Price by Form Factor",
        labels={"avg_price": "Avg Price (INR)", "form_factor": "Form Factor"},
        color="form_factor",
        color_discrete_sequence=PALETTE,
        text_auto=".0f",
    )
    fig.update_layout(showlegend=False)
    return fig


def noise_cancellation_price_chart(df: pd.DataFrame):
    agg = df.groupby("noise_cancellation")["price_inr"].mean().reset_index()
    agg.columns = ["noise_cancellation", "avg_price"]
    fig = px.bar(
        agg, x="noise_cancellation", y="avg_price",
        title="Average Price by Noise Cancellation",
        labels={"avg_price": "Avg Price (INR)", "noise_cancellation": "Noise Cancellation"},
        color="noise_cancellation",
        color_discrete_sequence=PALETTE,
        text_auto=".0f",
    )
    fig.update_layout(showlegend=False)
    return fig


def rating_vs_price_chart(df: pd.DataFrame):
    fig = px.scatter(
        df, x="rating", y="price_inr",
        color="brand",
        title="Rating vs Price",
        labels={"price_inr": "Price (INR)", "rating": "Customer Rating"},
        hover_data=["product_name", "brand"] if "product_name" in df.columns else ["brand"],
        opacity=0.7,
    )
    fig.update_traces(marker_size=7)
    return fig


def battery_vs_price_chart(df: pd.DataFrame):
    bt_df = df[df["battery_hours"] > 0].copy()
    fig = px.scatter(
        bt_df, x="battery_hours", y="price_inr",
        color="connectivity",
        title="Battery Life vs Price (Wireless / Both)",
        labels={"price_inr": "Price (INR)", "battery_hours": "Battery Life (hours)"},
        opacity=0.7,
    )
    fig.update_traces(marker_size=7)
    # Manual average-price-per-battery-bin line (no statsmodels needed)
    bt_df["batt_bin"] = (bt_df["battery_hours"] // 10 * 10).clip(0, 100)
    avg = bt_df.groupby("batt_bin")["price_inr"].mean().reset_index()
    fig.add_scatter(
        x=avg["batt_bin"], y=avg["price_inr"],
        mode="lines+markers",
        line=dict(color="red", width=2, dash="dash"),
        name="Avg price per tier",
    )
    return fig


def correlation_heatmap(df: pd.DataFrame):
    num_cols = ["price_inr", "rating", "num_reviews", "battery_hours",
                "bluetooth_version", "driver_size_mm", "warranty_years"]
    num_cols = [c for c in num_cols if c in df.columns]
    corr = df[num_cols].corr()
    fig = px.imshow(
        corr, text_auto=".2f",
        title="Correlation Heatmap (Numeric Features)",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
    )
    return fig


def feature_importance_chart(features: list, importances: list):
    pairs = sorted(zip(importances, features), reverse=True)[:20]
    imp_sorted, feat_sorted = zip(*pairs)
    fig = go.Figure(go.Bar(
        x=list(imp_sorted)[::-1],
        y=list(feat_sorted)[::-1],
        orientation="h",
        marker_color="#C44E52",
    ))
    fig.update_layout(
        title="Feature Importance (Top 20)",
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=500,
    )
    return fig


def actual_vs_predicted_chart(actual, predicted):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actual, y=predicted, mode="markers",
        marker=dict(color="#4C72B0", opacity=0.7, size=8),
        name="Predictions",
    ))
    mn, mx = min(min(actual), min(predicted)), max(max(actual), max(predicted))
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx],
        mode="lines",
        line=dict(color="red", dash="dash"),
        name="Perfect Fit",
    ))
    fig.update_layout(
        title="Actual vs Predicted Price",
        xaxis_title="Actual Price (INR)",
        yaxis_title="Predicted Price (INR)",
    )
    return fig


def model_comparison_chart(model_results: list):
    """model_results: list of dicts with keys model, cv_r2, cv_rmse"""
    df = pd.DataFrame(model_results)
    fig = px.bar(
        df, x="model", y="cv_r2",
        title="Model Comparison — CV R2",
        labels={"cv_r2": "CV R2", "model": "Model"},
        color="model",
        color_discrete_sequence=PALETTE,
        text_auto=".3f",
    )
    fig.update_layout(showlegend=False, yaxis_range=[0, 1])
    return fig


def all_models_test_chart(all_metrics: list):
    """all_metrics: list of dicts from all_models_report.json
       keys: name, mae, rmse, r2, mape
    """
    df = pd.DataFrame(all_metrics)
    fig = go.Figure()
    metrics = [("R2 Score", "r2", "#4C72B0"), ("MAE (INR)", "mae", "#55A868"), ("RMSE (INR)", "rmse", "#C44E52")]
    for label, col, color in metrics:
        fig.add_trace(go.Bar(
            name=label,
            x=df["name"],
            y=df[col],
            text=df[col].round(2),
            textposition="outside",
            marker_color=color,
        ))
    fig.update_layout(
        barmode="group",
        title="All Models — Test Set Comparison (RF vs GB vs XGBoost)",
        xaxis_title="Model",
        legend_title="Metric",
    )
    return fig
