import pandas as pd
import numpy as np


def calculate_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates volume-based indicators:
    - 20-day Average Volume (Volume_MA20)
    - Volume Ratio (Volume_ratio)
    - Volume Dry-up Score (Volume_dryup_score)
    - Volume Expansion Score (Volume_expansion_score)

    Does not modify the original DataFrame.

    Definitions:
    - Volume_MA20: 20-day simple moving average of 'Volume'.
    - Volume_ratio: Current volume / 20-day average volume.
    - Volume_dryup_score: Scales from 0 to 100. Represents the percentage by which the
      current volume is BELOW the 20-day average. Caps at 100.
      Formula: 100 * max(0, 1 - Volume_ratio)
    - Volume_expansion_score: Scales from 0 upwards. Represents the percentage by which the
      current volume is ABOVE the 20-day average.
      Formula: 100 * max(0, Volume_ratio - 1)

    Raises:
        ValueError: If the 'Volume' column is missing.
    """
    if "Volume" not in df.columns:
        raise ValueError("DataFrame must contain a 'Volume' column to calculate volume indicators.")

    # Create a copy to prevent modifying the original DataFrame
    result = df.copy()

    # Calculate 20-day average volume
    # Use min_periods=1 to calculate averages even for early rows (or we can let them be NaN)
    # Standard practice is to calculate rolling mean, using min_periods=20 if we want strictly 20 days.
    # Let's use min_periods=1 to support early data, but note that it's an average of available days.
    result["Volume_MA20"] = result["Volume"].rolling(window=20, min_periods=1).mean()

    # Calculate Volume Ratio
    # Avoid division by zero by replacing zero average volume with NaN or tiny value
    avg_vol = result["Volume_MA20"].replace(0, np.nan)
    result["Volume_ratio"] = result["Volume"] / avg_vol

    # Calculate Volume Dry-up Score
    result["Volume_dryup_score"] = (1 - result["Volume_ratio"]).clip(lower=0) * 100

    # Calculate Volume Expansion Score
    result["Volume_expansion_score"] = (result["Volume_ratio"] - 1).clip(lower=0) * 100

    # Fill NaNs from division by zero or NaN average volume with 0 for scores
    result["Volume_dryup_score"] = result["Volume_dryup_score"].fillna(0)
    result["Volume_expansion_score"] = result["Volume_expansion_score"].fillna(0)

    return result
