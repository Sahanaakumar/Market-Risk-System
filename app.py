# app.py
# Market Risk Early Warning System — Streamlit Dashboard
# Run with:  streamlit run app.py

import io
import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd

from data_collection      import fetch_stock_data, START_DATE, END_DATE
from data_preprocessing   import preprocess
from feature_engineering  import engineer_features, FEATURE_COLS
from model_training       import train_classifier, train_regressor
from prediction           import predict_current_risk, forecast_prices
from visualization        import (
    plot_closing_price, plot_volatility, plot_risk_distribution,
    plot_moving_averages, plot_feature_importance,
    plot_confusion_matrix, plot_forecast,
)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Market Risk Early Warning System",
    page_icon="📉",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 8px;
        color: #a6e3a1;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📉 Market Risk Early Warning System")
st.markdown(
    "Powered by **Yahoo Finance** · **Random Forest Classifier** (Risk) "
    "+ **Random Forest Regressor** (Price Forecast)"
)
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    ticker = st.text_input("Stock Ticker Symbol", value="AAPL").upper().strip()
    forecast_days = st.slider(
        "Forecast Days", min_value=7, max_value=180, value=30, step=7,
        help="Number of future trading days to forecast",
    )
    fetch_btn = st.button("🚀 Fetch Data & Run Analysis", use_container_width=True)
    st.markdown("---")
    st.caption(f"Data range: {START_DATE} → {END_DATE}")
    st.caption("Models: RandomForestClassifier + RandomForestRegressor")

# ── Session State ─────────────────────────────────────────────────────────────
for key in ["df_raw", "df_clean", "df_feat", "clf", "reg", "le",
            "metrics", "reg_metrics", "fi", "cm", "classes",
            "risk_label", "forecast_df", "ticker_used"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ── Main Pipeline (triggered by button) ───────────────────────────────────────
if fetch_btn:
    with st.spinner(f"Downloading {ticker} data from Yahoo Finance…"):
        try:
            df_raw = fetch_stock_data(ticker)
            st.session_state.df_raw = df_raw
            st.session_state.ticker_used = ticker
        except ValueError as e:
            st.error(str(e))
            st.stop()

    with st.spinner("Preprocessing data…"):
        df_clean = preprocess(df_raw)
        st.session_state.df_clean = df_clean

    with st.spinner("Engineering features…"):
        df_feat = engineer_features(df_clean)
        st.session_state.df_feat = df_feat

    if len(df_feat) < 10:
        st.error(
            "Not enough data rows after feature engineering. "
            "Try a ticker with more trading history."
        )
        st.stop()

    with st.spinner("Training Risk Classifier…"):
        clf, le, metrics, fi, cm, _, _, _, classes = train_classifier(df_feat)
        st.session_state.update(
            clf=clf, le=le, metrics=metrics, fi=fi, cm=cm, classes=classes
        )

    with st.spinner("Training Price Regressor…"):
        reg, reg_metrics = train_regressor(df_feat)
        st.session_state.update(reg=reg, reg_metrics=reg_metrics)

    with st.spinner("Generating predictions & forecast…"):
        risk_label  = predict_current_risk(df_feat, clf, le)
        forecast_df = forecast_prices(df_feat, reg, clf, le, days=forecast_days)
        st.session_state.update(risk_label=risk_label, forecast_df=forecast_df)
        st.session_state.alert = None  # alert system removed

    st.success(f"✅ Analysis complete for **{ticker}**!")

# ── Display Results (only when data is available) ─────────────────────────────
if st.session_state.df_feat is not None:
    df_raw    = st.session_state.df_raw
    df_clean  = st.session_state.df_clean
    df_feat   = st.session_state.df_feat
    clf       = st.session_state.clf
    reg       = st.session_state.reg
    le        = st.session_state.le
    metrics   = st.session_state.metrics
    reg_metrics = st.session_state.reg_metrics
    fi        = st.session_state.fi
    cm        = st.session_state.cm
    classes   = st.session_state.classes
    risk_label  = st.session_state.risk_label
    forecast_df = st.session_state.forecast_df
    used_ticker = st.session_state.ticker_used

    # ── Section 1: Dataset Preview ────────────────────────────────────────────
    st.subheader("📋 1. Dataset Preview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows",   f"{len(df_raw):,}")
    c2.metric("Date From",    str(df_raw["Date"].min().date()))
    c3.metric("Date To",      str(df_raw["Date"].max().date()))
    c4.metric("Missing Values", int(df_raw.isnull().sum().sum()))

    with st.expander("View Raw Data", expanded=False):
        st.dataframe(df_raw, use_container_width=True)

    st.markdown("---")

    # ── Section 2: Preprocessing ──────────────────────────────────────────────
    st.subheader("🔧 2. Data Preprocessing")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Steps Applied:**")
        st.markdown("""
        - ✅ Converted `Date` to datetime
        - ✅ Removed duplicate rows
        - ✅ Forward-filled & back-filled missing values
        - ✅ Sorted chronologically
        """)
    with col2:
        st.markdown("**Before vs After:**")
        st.markdown(f"- Raw rows: **{len(df_raw):,}**")
        st.markdown(f"- Clean rows: **{len(df_clean):,}**")
        st.markdown(f"- Duplicates removed: **{len(df_raw) - len(df_clean.drop_duplicates()):,}**")

    with st.expander("View Cleaned Data", expanded=False):
        st.dataframe(df_clean, use_container_width=True)

    st.markdown("---")

    # ── Section 3: Feature Engineering ───────────────────────────────────────
    st.subheader("⚙️ 3. Feature Engineering")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Features Created:**")
        st.markdown("""
        | Feature | Description |
        |---|---|
        | `Daily_Return` | % change in Close price |
        | `Volatility` | 7-day rolling std of returns |
        | `MA_7` | 7-day moving average |
        | `MA_30` | 30-day moving average |
        | `Momentum` | Close − Close[5 days ago] |
        | `Volume_Change` | % change in Volume |
        | `Risk_Level` | Low / Medium / High (qcut) |
        """)
    with col2:
        risk_counts = df_feat["Risk_Level"].value_counts()
        st.markdown("**Risk Level Distribution:**")
        for label, count in risk_counts.items():
            pct = count / len(df_feat) * 100
            icon = "🟢" if "Low" in str(label) else ("🟡" if "Medium" in str(label) else "🔴")
            st.markdown(f"{icon} **{label}**: {count} rows ({pct:.1f}%)")

    with st.expander("View Feature-Engineered Data", expanded=False):
        st.dataframe(
            df_feat[["Date", "Close", "Daily_Return", "Volatility",
                      "MA_7", "MA_30", "Momentum", "Volume_Change", "Risk_Level"]],
            use_container_width=True,
        )

    st.markdown("---")

    # ── Section 4: Model Training Results ────────────────────────────────────
    st.subheader("🤖 4. Model Training Results")

    st.markdown("**Risk Classifier (RandomForestClassifier)**")
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Accuracy",  f"{metrics['Accuracy']:.2%}")
    mc2.metric("Precision", f"{metrics['Precision']:.2%}")
    mc3.metric("Recall",    f"{metrics['Recall']:.2%}")
    mc4.metric("F1-Score",  f"{metrics['F1-Score']:.2%}")

    st.markdown("**Price Regressor (RandomForestRegressor)**")
    rc1, rc2 = st.columns(2)
    rc1.metric("MAE",  f"${reg_metrics['MAE']:.4f}")
    rc2.metric("RMSE", f"${reg_metrics['RMSE']:.4f}")

    st.markdown("---")

    # ── Section 5: Visualizations ─────────────────────────────────────────────
    st.subheader("📊 5. Visualizations")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Price Trend", "📉 Volatility", "🏷️ Risk Distribution",
        "📊 Moving Averages", "🌲 Feature Importance", "🔲 Confusion Matrix",
    ])

    with tab1:
        st.plotly_chart(plot_closing_price(df_feat, used_ticker), use_container_width=True)

    with tab2:
        st.plotly_chart(plot_volatility(df_feat, used_ticker), use_container_width=True)

    with tab3:
        st.plotly_chart(plot_risk_distribution(df_feat), use_container_width=True)

    with tab4:
        st.plotly_chart(plot_moving_averages(df_feat, used_ticker), use_container_width=True)

    with tab5:
        st.plotly_chart(plot_feature_importance(fi), use_container_width=True)

    with tab6:
        fig_cm = plot_confusion_matrix(cm, classes)
        st.pyplot(fig_cm)

    st.markdown("---")

    # ── Section 6: Future Price Forecast ─────────────────────────────────────
    st.subheader(f"📅 6. Future Price Forecast — Next {forecast_days} Trading Days")

    st.plotly_chart(plot_forecast(df_feat, forecast_df, used_ticker), use_container_width=True)

    # Summary metrics
    fc1, fc2, fc3, fc4 = st.columns(4)
    fc1.metric("Forecast Start", str(forecast_df["Date"].min().date()))
    fc2.metric("Forecast End",   str(forecast_df["Date"].max().date()))
    price_now  = df_feat["Close"].iloc[-1]
    price_end  = forecast_df["Predicted_Close"].iloc[-1]
    price_chg  = price_end - price_now
    fc3.metric("Predicted End Price", f"${price_end:,.2f}", delta=f"${price_chg:+,.2f}")
    high_days  = (forecast_df["Predicted_Risk"] == "High Risk").sum()
    fc4.metric("High Risk Days", int(high_days))

    # Risk breakdown
    st.markdown("**Forecasted Risk Breakdown:**")
    rb1, rb2, rb3 = st.columns(3)
    rb1.metric("🟢 Low Risk Days",    int((forecast_df["Predicted_Risk"] == "Low Risk").sum()))
    rb2.metric("🟡 Medium Risk Days", int((forecast_df["Predicted_Risk"] == "Medium Risk").sum()))
    rb3.metric("🔴 High Risk Days",   int(high_days))

    with st.expander("📋 Full Forecast Table"):
        st.dataframe(forecast_df, use_container_width=True)

    st.markdown("---")

    # ── Section 7: Downloads ──────────────────────────────────────────────────
    st.subheader("⬇️ 7. Download Results")

    col1, col2, col3 = st.columns(3)

    # Processed dataset
    csv_data = df_feat[
        ["Date", "Open", "High", "Low", "Close", "Volume",
         "Daily_Return", "Volatility", "MA_7", "MA_30",
         "Momentum", "Volume_Change", "Risk_Level"]
    ].to_csv(index=False).encode("utf-8")

    col1.download_button(
        "📥 Processed Dataset (CSV)",
        data=csv_data,
        file_name=f"{used_ticker}_processed_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # Forecast CSV
    csv_forecast = forecast_df.to_csv(index=False).encode("utf-8")
    col2.download_button(
        "📥 Forecast Results (CSV)",
        data=csv_forecast,
        file_name=f"{used_ticker}_forecast.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # Prediction report (text)
    report_lines = [
        "=" * 55,
        "  MARKET RISK EARLY WARNING SYSTEM — PREDICTION REPORT",
        "=" * 55,
        f"  Ticker          : {used_ticker}",
        f"  Data Range      : {df_feat['Date'].min().date()} to {df_feat['Date'].max().date()}",
        f"  Total Rows      : {len(df_feat)}",
        "",
        "  CLASSIFIER METRICS",
        f"  Accuracy        : {metrics['Accuracy']:.2%}",
        f"  Precision       : {metrics['Precision']:.2%}",
        f"  Recall          : {metrics['Recall']:.2%}",
        f"  F1-Score        : {metrics['F1-Score']:.2%}",
        "",
        "  REGRESSOR METRICS",
        f"  MAE             : ${reg_metrics['MAE']:.4f}",
        f"  RMSE            : ${reg_metrics['RMSE']:.4f}",
        "",
        "  CURRENT RISK PREDICTION",
        f"  Risk Level      : {risk_label}",
        "",
        "  FORECAST SUMMARY",
        f"  Forecast Days   : {forecast_days}",
        f"  End Price       : ${price_end:,.2f}  (change: ${price_chg:+,.2f})",
        f"  High Risk Days  : {high_days}",
        "=" * 55,
    ]
    report_text = "\n".join(report_lines).encode("utf-8")

    col3.download_button(
        "📥 Prediction Report (TXT)",
        data=report_text,
        file_name=f"{used_ticker}_risk_report.txt",
        mime="text/plain",
        use_container_width=True,
    )

else:
    # Landing state — no data yet
    st.info(
        "👈 Enter a stock ticker in the sidebar and click **Fetch Data & Run Analysis** to begin."
    )
    st.markdown("""
    ### What this system does:
    | Step | Description |
    |---|---|
    | 📡 Data Collection | Downloads OHLCV data from Yahoo Finance |
    | 🔧 Preprocessing | Cleans missing values, duplicates, sorts by date |
    | ⚙️ Feature Engineering | Daily Return, Volatility, MA7/30, Momentum, Volume Change |
    | 🤖 Risk Classifier | RandomForest predicts Low / Medium / High Risk |
    | 📈 Price Regressor | RandomForest forecasts future Close prices |
    | 📊 Visualizations | 6 interactive charts |
    | ⬇️ Downloads | Processed data, forecast CSV, prediction report |
    """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.85rem;'>"
    "Market Risk Early Warning System &nbsp;|&nbsp; "
    "Yahoo Finance + Scikit-learn + Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
