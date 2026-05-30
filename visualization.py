# visualization.py
# All chart functions used by the Streamlit dashboard.

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns


# ── 1. Stock Closing Price Trend ──────────────────────────────────────────────

def plot_closing_price(df: pd.DataFrame, ticker: str):
    fig = px.line(
        df, x="Date", y="Close",
        title=f"{ticker} — Closing Price Trend",
        labels={"Close": "Close Price (USD)", "Date": "Date"},
        color_discrete_sequence=["#636EFA"],
    )
    fig.update_layout(hovermode="x unified")
    return fig


# ── 2. Volatility Trend ───────────────────────────────────────────────────────

def plot_volatility(df: pd.DataFrame, ticker: str):
    fig = px.line(
        df, x="Date", y="Volatility",
        title=f"{ticker} — 7-Day Rolling Volatility",
        labels={"Volatility": "Volatility (std)", "Date": "Date"},
        color_discrete_sequence=["#EF553B"],
    )
    fig.add_hline(
        y=df["Volatility"].quantile(0.67),
        line_dash="dash", line_color="orange",
        annotation_text="High Risk Threshold",
    )
    fig.update_layout(hovermode="x unified")
    return fig


# ── 3. Risk Level Distribution ────────────────────────────────────────────────

def plot_risk_distribution(df: pd.DataFrame):
    counts = df["Risk_Level"].value_counts().reset_index()
    counts.columns = ["Risk_Level", "Count"]
    color_map = {
        "Low Risk":    "#00CC96",
        "Medium Risk": "#FFA15A",
        "High Risk":   "#EF553B",
    }
    fig = px.bar(
        counts, x="Risk_Level", y="Count",
        title="Risk Level Distribution",
        color="Risk_Level", color_discrete_map=color_map,
        text="Count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    return fig


# ── 4. Moving Average Chart ───────────────────────────────────────────────────

def plot_moving_averages(df: pd.DataFrame, ticker: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"],
        mode="lines", name="Close",
        line=dict(color="#636EFA", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["MA_7"],
        mode="lines", name="MA 7",
        line=dict(color="#FFA15A", dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["MA_30"],
        mode="lines", name="MA 30",
        line=dict(color="#EF553B", dash="dot"),
    ))
    fig.update_layout(
        title=f"{ticker} — Moving Averages",
        xaxis_title="Date", yaxis_title="Price (USD)",
        hovermode="x unified",
    )
    return fig


# ── 5. Feature Importance ─────────────────────────────────────────────────────

def plot_feature_importance(fi_df: pd.DataFrame):
    fig = px.bar(
        fi_df, x="Importance", y="Feature",
        orientation="h",
        title="Feature Importance — Risk Classifier",
        color="Importance",
        color_continuous_scale="Blues",
        text=fi_df["Importance"].round(3),
    )
    fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
    fig.update_traces(textposition="outside")
    return fig


# ── 6. Confusion Matrix Heatmap ───────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, class_names):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    return fig


# ── 7. Future Price Forecast ──────────────────────────────────────────────────

def plot_forecast(df: pd.DataFrame, forecast_df: pd.DataFrame, ticker: str):
    color_map = {
        "Low Risk":    "#00CC96",
        "Medium Risk": "#FFA15A",
        "High Risk":   "#EF553B",
    }
    marker_colors = forecast_df["Predicted_Risk"].map(color_map).fillna("#AB63FA")

    fig = go.Figure()

    # Historical close (last 60 rows for context)
    hist = df.tail(60)
    fig.add_trace(go.Scatter(
        x=hist["Date"], y=hist["Close"],
        mode="lines", name="Historical Close",
        line=dict(color="#636EFA", width=2),
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=forecast_df["Date"], y=forecast_df["Predicted_Close"],
        mode="lines+markers", name="Forecast",
        line=dict(color="#AB63FA", dash="dash", width=2),
        marker=dict(color=marker_colors, size=8, line=dict(width=1, color="white")),
        hovertemplate=(
            "<b>%{x|%Y-%m-%d}</b><br>"
            "Price: $%{y:.2f}<br>"
            "Risk: %{customdata}<extra></extra>"
        ),
        customdata=forecast_df["Predicted_Risk"],
    ))

    fig.update_layout(
        title=f"{ticker} — Future Price Forecast",
        xaxis_title="Date", yaxis_title="Price (USD)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
