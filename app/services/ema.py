import pandas as pd


def calculate_ema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the 20, 50, and 200-period Exponential Moving Averages (EMA) of
    the 'Close' column and appends them as 'EMA20', 'EMA50', and 'EMA200' columns.

    Does not modify the original DataFrame.

    Raises:
        ValueError: If 'Close' column is missing from the DataFrame.
    """
    if "Close" not in df.columns:
        raise ValueError("DataFrame must contain a 'Close' column to calculate EMA.")

    # Create a copy to prevent modifying the original DataFrame
    result = df.copy()

    # Calculate EMAs
    result["EMA20"] = result["Close"].ewm(span=20, adjust=False).mean()
    result["EMA50"] = result["Close"].ewm(span=50, adjust=False).mean()
    result["EMA200"] = result["Close"].ewm(span=200, adjust=False).mean()

    return result
