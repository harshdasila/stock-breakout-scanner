import pandas as pd
import numpy as np


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Calculates Average True Range (ATR14), ATR %, and ATR percentile.
    Appends them as columns: 'ATR14', 'ATR%', and 'ATR_percentile'.

    Does not modify the original DataFrame.

    Raises:
        ValueError: If 'High', 'Low', or 'Close' columns are missing.
    """
    required_cols = ["High", "Low", "Close"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain a '{col}' column to calculate ATR.")

    # Create a copy to prevent modifying the original DataFrame
    result = df.copy()

    if len(result) == 0:
        result["ATR14"] = pd.Series(dtype=float)
        result["ATR%"] = pd.Series(dtype=float)
        result["ATR_percentile"] = pd.Series(dtype=float)
        return result

    # Calculate True Range (TR)
    high = result["High"]
    low = result["Low"]
    prev_close = result["Close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Calculate ATR using Wilder's smoothing technique
    atr = pd.Series(np.nan, index=result.index, dtype=float)

    if len(result) >= period:
        # First ATR value is the Simple Moving Average of the first 'period' TR values
        atr.iloc[period - 1] = tr.iloc[0:period].mean()

        # Subsequent values are calculated iteratively
        for i in range(period, len(result)):
            atr.iloc[i] = (atr.iloc[i - 1] * (period - 1) + tr.iloc[i]) / period

    result["ATR14"] = atr
    result["ATR%"] = (result["ATR14"] / result["Close"]) * 100

    # Calculate ATR percentile (percentile rank of ATR14 over the history of the stock, scaled 0-100)
    # NaNs are ignored in rank calculation by default
    result["ATR_percentile"] = result["ATR14"].rank(pct=True) * 100

    return result
