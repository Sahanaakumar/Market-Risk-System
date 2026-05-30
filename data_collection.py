# data_collection.py
# Handles downloading historical stock data from Yahoo Finance using yfinance.

import yfinance as yf
import pandas as pd


START_DATE = "2025-05-07"
END_DATE   = "2026-05-05"


def fetch_stock_data(ticker: str, start: str = START_DATE, end: str = END_DATE) -> pd.DataFrame:
    """
    Download OHLCV data for the given ticker from Yahoo Finance.
    Returns a clean DataFrame with columns: Date, Open, High, Low, Close, Volume.
    Raises ValueError if no data is returned.
    """
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}'. "
            "Check the symbol or try a different date range."
        )

    # Flatten MultiIndex columns that yfinance sometimes produces
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]

    raw = raw.reset_index()

    # Keep only the required columns
    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    available = [c for c in required if c in raw.columns]
    df = raw[available].copy()

    # Ensure Date is datetime
    df["Date"] = pd.to_datetime(df["Date"])

    return df
