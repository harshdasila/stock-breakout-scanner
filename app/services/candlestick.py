import pandas as pd
import numpy as np


def calculate_candlestick_patterns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Calculates candlestick metrics and patterns for all candles in the DataFrame:
    - Body %: Percentage of the candle total range occupied by the body (|Close - Open|).
    - Upper wick %: Percentage of the candle range between High and the top of the body.
    - Lower wick %: Percentage of the candle range between the bottom of the body and Low.
    - Bullish (bool): True if Close > Open.
    - Bearish (bool): True if Close < Open.
    - Inside bar (bool): True if High <= High_prev and Low >= Low_prev.
    - Outside bar (bool): True if High > High_prev and Low < Low_prev.

    Does not modify the original DataFrame.

    Returns:
        tuple[pd.DataFrame, dict]:
            - The modified stock DataFrame with new columns: 'Body_pct', 'Upper_wick_pct',
              'Lower_wick_pct', 'Bullish', 'Bearish', 'Inside_bar', 'Outside_bar'.
            - A summary dictionary representing these patterns for the LATEST candle (last row).

    Raises:
        ValueError: If 'Open', 'High', 'Low', or 'Close' columns are missing.
    """
    required_cols = ["Open", "High", "Low", "Close"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain a '{col}' column to calculate candlestick patterns.")

    # Create copy to prevent modifying original
    result = df.copy()

    # Initialize summary
    summary = {
        "date": None,
        "open": None,
        "high": None,
        "low": None,
        "close": None,
        "body_pct": 0.0,
        "upper_wick_pct": 0.0,
        "lower_wick_pct": 0.0,
        "bullish": False,
        "bearish": False,
        "inside_bar": False,
        "outside_bar": False
    }

    if len(result) == 0:
        for col in ["Body_pct", "Upper_wick_pct", "Lower_wick_pct"]:
            result[col] = pd.Series(dtype=float)
        for col in ["Bullish", "Bearish", "Inside_bar", "Outside_bar"]:
            result[col] = pd.Series(dtype=bool)
        return result, summary

    open_val = result["Open"]
    high_val = result["High"]
    low_val = result["Low"]
    close_val = result["Close"]

    # Calculate ranges
    total_range = high_val - low_val
    body = (close_val - open_val).abs()
    body_top = np.maximum(open_val, close_val)
    body_bottom = np.minimum(open_val, close_val)

    upper_wick = high_val - body_top
    lower_wick = body_bottom - low_val

    # Avoid division by zero when total range is 0
    safe_range = total_range.replace(0, np.nan)

    result["Body_pct"] = (body / safe_range * 100).fillna(0.0)
    result["Upper_wick_pct"] = (upper_wick / safe_range * 100).fillna(0.0)
    result["Lower_wick_pct"] = (lower_wick / safe_range * 100).fillna(0.0)

    # Bullish and Bearish flags
    result["Bullish"] = close_val > open_val
    result["Bearish"] = close_val < open_val

    # Shift columns to get previous day's High/Low
    prev_high = result["High"].shift(1)
    prev_low = result["Low"].shift(1)

    # Inside bar and Outside bar flags
    # Shift 1 has NaN for row 0, so these flags should default to False for row 0
    result["Inside_bar"] = (result["High"] <= prev_high) & (result["Low"] >= prev_low)
    result["Outside_bar"] = (result["High"] > prev_high) & (result["Low"] < prev_low)

    # Fill early shifting NaNs as False
    result["Inside_bar"] = result["Inside_bar"].fillna(False)
    result["Outside_bar"] = result["Outside_bar"].fillna(False)

    # Calculate summary for the latest candle (last row)
    latest_row = result.iloc[-1]
    latest_date = result.index[-1]
    str_date = latest_date.isoformat() if hasattr(latest_date, "isoformat") else str(latest_date)

    summary = {
        "date": str_date,
        "open": float(latest_row["Open"]),
        "high": float(latest_row["High"]),
        "low": float(latest_row["Low"]),
        "close": float(latest_row["Close"]),
        "body_pct": float(latest_row["Body_pct"]),
        "upper_wick_pct": float(latest_row["Upper_wick_pct"]),
        "lower_wick_pct": float(latest_row["Lower_wick_pct"]),
        "bullish": bool(latest_row["Bullish"]),
        "bearish": bool(latest_row["Bearish"]),
        "inside_bar": bool(latest_row["Inside_bar"]),
        "outside_bar": bool(latest_row["Outside_bar"])
    }

    return result, summary
