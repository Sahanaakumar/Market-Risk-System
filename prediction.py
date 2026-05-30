# prediction.py
# Handles current risk prediction and future price forecasting.

import numpy as np
import pandas as pd
from feature_engineering import FEATURE_COLS


# ── Current Risk Prediction ───────────────────────────────────────────────────

def predict_current_risk(df: pd.DataFrame, clf, le) -> str:
    """
    Predict risk level using the most recent data row.
    Returns a human-readable label: 'Low Risk', 'Medium Risk', or 'High Risk'.
    """
    latest = df[FEATURE_COLS].iloc[[-1]]
    encoded = clf.predict(latest)[0]
    return le.inverse_transform([encoded])[0]


# ── Future Price Forecasting ──────────────────────────────────────────────────

def forecast_prices(df: pd.DataFrame, reg, clf, le, days: int = 30) -> pd.DataFrame:
    """
    Iteratively forecast Close prices and Risk levels for `days` future trading days.

    Strategy:
      - Seed from the last known row.
      - Each iteration predicts the next Close, then updates all features
        (Daily_Return, Volatility, MA_7, MA_30, Momentum, Volume_Change)
        using a rolling window maintained in memory.
    """
    # Rolling history buffers
    close_hist  = list(df["Close"].values)
    return_hist = list(df["Daily_Return"].dropna().values)
    volume_hist = list(df["Volume"].values)

    last_date = df["Date"].iloc[-1]
    current   = df[FEATURE_COLS].iloc[-1].copy()

    results = []

    for i in range(1, days + 1):
        # Predict next Close
        feat_df    = pd.DataFrame([current.values], columns=FEATURE_COLS)
        pred_close = reg.predict(feat_df)[0]
        risk_enc   = clf.predict(feat_df)[0]
        risk_label = le.inverse_transform([risk_enc])[0]

        # Advance date (skip weekends for realism)
        next_date = last_date + pd.Timedelta(days=i)
        while next_date.weekday() >= 5:          # 5=Sat, 6=Sun
            next_date += pd.Timedelta(days=1)

        results.append({
            "Date":            next_date,
            "Predicted_Close": round(pred_close, 4),
            "Predicted_Risk":  risk_label,
        })

        # Update rolling buffers
        prev_close = close_hist[-1]
        daily_ret  = (pred_close - prev_close) / prev_close if prev_close != 0 else 0.0
        close_hist.append(pred_close)
        return_hist.append(daily_ret)

        # Simulate volume (random walk ±2 %)
        new_vol = volume_hist[-1] * (1 + np.random.uniform(-0.02, 0.02))
        prev_vol = volume_hist[-1]
        vol_chg  = (new_vol - prev_vol) / prev_vol if prev_vol != 0 else 0.0
        volume_hist.append(new_vol)

        # Recompute features for next iteration
        volatility  = float(np.std(return_hist[-7:]))  if len(return_hist) >= 7  else current["Volatility"]
        ma7         = float(np.mean(close_hist[-7:]))   if len(close_hist)  >= 7  else pred_close
        ma30        = float(np.mean(close_hist[-30:]))  if len(close_hist)  >= 30 else pred_close
        momentum    = pred_close - close_hist[-6]       if len(close_hist)  >= 6  else current["Momentum"]

        current = pd.Series({
            "Daily_Return":  daily_ret,
            "Volatility":    volatility,
            "MA_7":          ma7,
            "MA_30":         ma30,
            "Momentum":      momentum,
            "Volume_Change": vol_chg,
        })

    return pd.DataFrame(results)
