import pandas as pd
import numpy as np


def calculate_cpr(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the Central Pivot Range (CPR) indicators:
    - Pivot: (High_prev + Low_prev + Close_prev) / 3
    - BC (Bottom Central): (High_prev + Low_prev) / 2
    - TC (Top Central): (Pivot - BC) + Pivot
    - CPR Width: |TC - BC|
    - Narrow CPR (bool): True if current CPR Width is in the bottom 25th percentile of history.
    - Wide CPR (bool): True if current CPR Width is in the top 25th percentile of history (>= 75th percentile).

    Does not modify the original DataFrame.

    Note:
    - Since CPR is a leading indicator for the current period, it is calculated using
      the PREVIOUS period's High, Low, and Close (shifted by 1).
    - TC and BC are normalized so that TC is always >= BC (i.e. TC = max(TC, BC), BC = min(TC, BC)).

    Raises:
        ValueError: If 'High', 'Low', or 'Close' columns are missing.
    """
    required_cols = ["High", "Low", "Close"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain a '{col}' column to calculate CPR.")

    # Create a copy to prevent modifying the original DataFrame
    result = df.copy()

    if len(result) == 0:
        result["Pivot"] = pd.Series(dtype=float)
        result["TC"] = pd.Series(dtype=float)
        result["BC"] = pd.Series(dtype=float)
        result["CPR_Width"] = pd.Series(dtype=float)
        result["Narrow_CPR"] = pd.Series(dtype=bool)
        result["Wide_CPR"] = pd.Series(dtype=bool)
        return result

    # Shift columns to get previous day's data
    prev_high = result["High"].shift(1)
    prev_low = result["Low"].shift(1)
    prev_close = result["Close"].shift(1)

    # Calculate Pivot, raw BC, raw TC
    pivot = (prev_high + prev_low + prev_close) / 3
    bc_raw = (prev_high + prev_low) / 2
    tc_raw = 2 * pivot - bc_raw

    # Normalize TC and BC so TC is always the upper band and BC is the lower band
    tc = np.maximum(tc_raw, bc_raw)
    bc = np.minimum(tc_raw, bc_raw)

    result["Pivot"] = pivot
    result["TC"] = tc
    result["BC"] = bc

    # Calculate CPR Width (absolute difference)
    result["CPR_Width"] = (result["TC"] - result["BC"]).abs()

    # Calculate CPR Width Percentile Rank over the history of the stock (0 to 100)
    # This automatically normalizes width across different assets and timeframes
    width_percentile = result["CPR_Width"].rank(pct=True) * 100

    # Narrow CPR: Width is <= 25th percentile of historical widths
    result["Narrow_CPR"] = width_percentile <= 25.0

    # Wide CPR: Width is >= 75th percentile of historical widths
    result["Wide_CPR"] = width_percentile >= 75.0

    # Explicitly set NaNs (e.g., first row due to shifting) to False for boolean flags
    result.loc[result["CPR_Width"].isna(), "Narrow_CPR"] = False
    result.loc[result["CPR_Width"].isna(), "Wide_CPR"] = False

    return result
