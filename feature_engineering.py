# feature_engineering.py
# Creates technical indicators and the Risk_Level target variable.

import pandas as pd
import numpy as np


FEATURE_COLS = [
    "Daily_Return",
    "Volatility",
    "MA_7",
    "MA_30",
    "Momentum",
    "Volume_Change",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the following features to the DataFrame:
      - Daily_Return   : % change in Close price
      - Volatility     : 7-day rolling std of Daily_Return
      - MA_7           : 7-day moving average of Close
      - MA_30          : 30-day moving average of Close
      - Momentum       : Close - Close[5 days ago]
      - Volume_Change  : % change in Volume
      - Risk_Level     : Low Risk / Medium Risk / High Risk (qcut on Volatility)

    Drops rows with NaN values introduced by rolling windows.
    """
    df = df.copy()

    # 1. Daily Return
    df["Daily_Return"] = df["Close"].pct_change()

    # 2. Volatility (7-day rolling std of daily returns)
    df["Volatility"] = df["Daily_Return"].rolling(window=7).std()

    # 3. Moving Averages
    df["MA_7"]  = df["Close"].rolling(window=7).mean()
    df["MA_30"] = df["Close"].rolling(window=30).mean()

    # 4. Momentum (Close - Close 5 days ago)
    df["Momentum"] = df["Close"] - df["Close"].shift(5)

    # 5. Volume Change
    df["Volume_Change"] = df["Volume"].pct_change()

    # Drop rows with NaN from rolling calculations
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    # 6. Risk Level target variable using quantile-based binning
    df["Risk_Level"] = pd.qcut(
        df["Volatility"],
        q=3,
        labels=["Low Risk", "Medium Risk", "High Risk"],
        duplicates="drop",
    )

    return df
