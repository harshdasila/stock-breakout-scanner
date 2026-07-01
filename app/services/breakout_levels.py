import pandas as pd
import numpy as np


def calculate_breakout_levels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates breakout levels and distance from breakouts:
    - High_20: Rolling maximum of 'High' over 20 days.
    - High_50: Rolling maximum of 'High' over 50 days.
    - Breakout_Level_20: Resistance level defined as the 20-day High of the PRECEDING days (shifted by 1).
    - Breakout_Level_50: Resistance level defined as the 50-day High of the PRECEDING days (shifted by 1).
    - Distance_to_Breakout_20: Percentage distance from 'Close' to 'Breakout_Level_20'.
    - Distance_to_Breakout_50: Percentage distance from 'Close' to 'Breakout_Level_50'.
    - Breakout_Level: Default resistance level (alias to Breakout_Level_50).
    - Distance_from_Breakout: Default breakout distance (alias to Distance_to_Breakout_50).

    Does not modify the original DataFrame.

    Note:
    - Shift by 1 is used for breakout levels because if today's price breaks out,
      a non-shifted rolling max would include today's high, masking the breakout level.
    - Distance is positive if current close is below the breakout level, and negative
      if the close has crossed above the breakout level.

    Raises:
        ValueError: If 'High' or 'Close' columns are missing.
    """
    required_cols = ["High", "Close"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain a '{col}' column to calculate breakout levels.")

    # Create a copy to prevent modifying the original DataFrame
    result = df.copy()

    if len(result) == 0:
        result["High_20"] = pd.Series(dtype=float)
        result["High_50"] = pd.Series(dtype=float)
        result["Breakout_Level_20"] = pd.Series(dtype=float)
        result["Breakout_Level_50"] = pd.Series(dtype=float)
        result["Distance_to_Breakout_20"] = pd.Series(dtype=float)
        result["Distance_to_Breakout_50"] = pd.Series(dtype=float)
        result["Breakout_Level"] = pd.Series(dtype=float)
        result["Distance_from_Breakout"] = pd.Series(dtype=float)
        return result

    # Calculate rolling highs (current day included)
    result["High_20"] = result["High"].rolling(window=20, min_periods=1).max()
    result["High_50"] = result["High"].rolling(window=50, min_periods=1).max()

    # Calculate breakout resistance levels (shifted by 1)
    result["Breakout_Level_20"] = result["High_20"].shift(1)
    result["Breakout_Level_50"] = result["High_50"].shift(1)

    # Calculate distances (positive below breakout, negative above breakout)
    close = result["Close"]
    
    # Avoid division by zero
    floor_20 = result["Breakout_Level_20"].replace(0, np.nan)
    floor_50 = result["Breakout_Level_50"].replace(0, np.nan)

    result["Distance_to_Breakout_20"] = ((floor_20 - close) / floor_20) * 100
    result["Distance_to_Breakout_50"] = ((floor_50 - close) / floor_50) * 100

    # Default aliases
    result["Breakout_Level"] = result["Breakout_Level_50"]
    result["Distance_from_Breakout"] = result["Distance_to_Breakout_50"]

    return result
