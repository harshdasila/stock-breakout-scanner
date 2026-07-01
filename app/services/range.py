import pandas as pd
import numpy as np
from app.services.atr import calculate_atr
from app.services.cpr import calculate_cpr


def calculate_range_indicators(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Calculates range consolidation and volatility compression indicators:
    - Highest_high: Rolling maximum of 'High' over the period (default 20).
    - Lowest_low: Rolling minimum of 'Low' over the period (default 20).
    - Range_pct: Width of the channel as a percentage of the channel floor:
      ((Highest_high - Lowest_low) / Lowest_low) * 100
    - Days_inside_range: Number of consecutive days the price has stayed inside a mother bar's range.
    - Compression_score: A multi-factor consolidation score from 0 to 100 based on
      the inverse percentiles of Range %, ATR %, and CPR Width.

    Does not modify the original DataFrame.

    Raises:
        ValueError: If 'High', 'Low', or 'Close' columns are missing.
    """
    required_cols = ["High", "Low", "Close"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain a '{col}' column to calculate range indicators.")

    # Create a copy to prevent modifying the original DataFrame
    result = df.copy()

    if len(result) == 0:
        result["Highest_high"] = pd.Series(dtype=float)
        result["Lowest_low"] = pd.Series(dtype=float)
        result["Range_pct"] = pd.Series(dtype=float)
        result["Days_inside_range"] = pd.Series(dtype=int)
        result["Compression_score"] = pd.Series(dtype=float)
        return result

    # Calculate Highest high and Lowest low
    result["Highest_high"] = result["High"].rolling(window=period, min_periods=1).max()
    result["Lowest_low"] = result["Low"].rolling(window=period, min_periods=1).min()

    # Calculate Range %
    floor = result["Lowest_low"].replace(0, np.nan)
    result["Range_pct"] = ((result["Highest_high"] - floor) / floor) * 100

    # Calculate Days inside range using the mother bar expansion logic
    high_vals = result["High"].values
    low_vals = result["Low"].values
    days_inside = np.zeros(len(result), dtype=int)

    for i in range(len(result)):
        if i == 0:
            continue
        j = i - 1
        while j >= 0:
            # Check if bar j completely contains all subsequent bars up to i
            if all(high_vals[k] <= high_vals[j] and low_vals[k] >= low_vals[j] for k in range(j + 1, i + 1)):
                j -= 1
            else:
                break
        days_inside[i] = i - (j + 1)

    result["Days_inside_range"] = days_inside

    # Calculate Compression Score
    # Fetch or calculate ATR % and CPR Width
    temp_df = result.copy()

    # Add ATR % if not present
    if "ATR%" not in temp_df.columns:
        temp_df = calculate_atr(temp_df)

    # Add CPR Width if not present
    if "CPR_Width" not in temp_df.columns:
        temp_df = calculate_cpr(temp_df)

    # Rank the components (0 to 100 percentile rank)
    # A lower value means tighter range / lower volatility -> higher compression
    range_pct_rank = temp_df["Range_pct"].rank(pct=True) * 100
    atr_pct_rank = temp_df["ATR%"].rank(pct=True) * 100
    cpr_width_rank = temp_df["CPR_Width"].rank(pct=True) * 100

    # Calculate compression score as average of inverse percentiles
    # If a value is NaN (e.g. early CPR Width), rank will be NaN, fill with 50 (neutral rank)
    result["Compression_score"] = (
        (100 - range_pct_rank.fillna(50)) +
        (100 - atr_pct_rank.fillna(50)) +
        (100 - cpr_width_rank.fillna(50))
    ) / 3.0

    return result
