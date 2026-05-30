# data_preprocessing.py
# Cleans raw OHLCV data: handles missing values, duplicates, sorting.

import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw stock DataFrame:
      1. Convert Date to datetime
      2. Remove duplicate rows
      3. Forward-fill then back-fill missing values
      4. Sort chronologically by Date
      5. Reset index
    Returns the cleaned DataFrame.
    """
    df = df.copy()

    # 1. Ensure Date is datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # 2. Drop duplicate rows
    df = df.drop_duplicates()

    # 3. Handle missing values (forward fill, then back fill for leading NaNs)
    df = df.ffill().bfill()

    # 4. Sort by date
    df = df.sort_values("Date").reset_index(drop=True)

    return df
