import pandas as pd
import numpy as np
from app.services.ema import calculate_ema
from app.services.atr import calculate_atr
from app.services.breakout_levels import calculate_breakout_levels
from app.services.volume import calculate_volume_indicators
from app.services.relative_strength import calculate_relative_strength


def calculate_breakout_score(
    stock_df: pd.DataFrame,
    index_df: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict]:
    """
    Computes a breakout score (0 to 100) and score breakdown for all stock candles:
    - EMA alignment (10 pts): EMA20 > EMA50 > EMA200
    - ATR squeeze (15 pts): ATR_percentile <= 30.0
    - Near breakout (20 pts): Distance_from_Breakout <= 3.0
    - Volume contraction (15 pts): Volume_ratio <= 0.75 (or Volume_dryup_score >= 25.0)
    - Relative Strength (20 pts): RS_Score > 0 (outperforming Nifty)

    Does not modify the original DataFrame.

    Returns:
        tuple[pd.DataFrame, dict]:
            - Modified stock DataFrame with 'Score', 'Raw_Score' and component score columns.
            - A summary dictionary representing the score breakdown for the LATEST candle.

    Raises:
        ValueError: If 'index_df' is not provided and 'RS_Score' is not present in the DataFrame.
    """
    # Create copy to prevent modifying original
    result = stock_df.copy()

    if len(result) == 0:
        result["Score"] = pd.Series(dtype=float)
        result["Raw_Score"] = pd.Series(dtype=float)
        return result, {
            "score": 0.0,
            "raw_score": 0,
            "max_raw_score": 80,
            "breakdown": {}
        }

    # Ensure all required indicators are computed
    if not {"EMA20", "EMA50", "EMA200"}.issubset(result.columns):
        result = calculate_ema(result)

    if "ATR_percentile" not in result.columns:
        result = calculate_atr(result)

    if "Distance_from_Breakout" not in result.columns:
        result = calculate_breakout_levels(result)

    if "Volume_ratio" not in result.columns:
        result = calculate_volume_indicators(result)

    if "RS_Score" not in result.columns:
        if index_df is None:
            raise ValueError(
                "index_df must be provided to calculate Relative Strength (RS_Score) when it is missing."
            )
        result = calculate_relative_strength(result, index_df)

    # Evaluate conditions (boolean series)
    ema_aligned = (result["EMA20"] > result["EMA50"]) & (result["EMA50"] > result["EMA200"])
    atr_squeezed = result["ATR_percentile"] <= 30.0
    near_breakout = result["Distance_from_Breakout"] <= 3.0
    volume_contracted = result["Volume_ratio"] <= 0.75
    rs_strong = result["RS_Score"] > 0.0

    # Calculate points for each component
    result["Score_EMA_alignment"] = np.where(ema_aligned, 10, 0)
    result["Score_ATR_squeeze"] = np.where(atr_squeezed, 15, 0)
    result["Score_Near_breakout"] = np.where(near_breakout, 20, 0)
    result["Score_Volume_contraction"] = np.where(volume_contracted, 15, 0)
    result["Score_Relative_Strength"] = np.where(rs_strong, 20, 0)

    # Calculate sums
    result["Raw_Score"] = (
        result["Score_EMA_alignment"] +
        result["Score_ATR_squeeze"] +
        result["Score_Near_breakout"] +
        result["Score_Volume_contraction"] +
        result["Score_Relative_Strength"]
    )
    result["Score"] = (result["Raw_Score"] / 80.0) * 100.0

    # Build detailed breakdown for the latest row (last row)
    latest_row = result.iloc[-1]
    latest_date = result.index[-1]
    str_date = latest_date.isoformat() if hasattr(latest_date, "isoformat") else str(latest_date)

    breakdown = {
        "EMA_alignment": {
            "score": int(latest_row["Score_EMA_alignment"]),
            "max": 10,
            "condition_met": bool(latest_row["Score_EMA_alignment"] > 0),
            "detail": f"EMA20={latest_row['EMA20']:.2f}, EMA50={latest_row['EMA50']:.2f}, EMA200={latest_row['EMA200']:.2f}"
        },
        "ATR_squeeze": {
            "score": int(latest_row["Score_ATR_squeeze"]),
            "max": 15,
            "condition_met": bool(latest_row["Score_ATR_squeeze"] > 0),
            "detail": f"ATR Percentile={latest_row['ATR_percentile']:.2f}% (<= 30.0% is squeeze)"
        },
        "Near_breakout": {
            "score": int(latest_row["Score_Near_breakout"]),
            "max": 20,
            "condition_met": bool(latest_row["Score_Near_breakout"] > 0),
            "detail": f"Distance to breakout={latest_row['Distance_from_Breakout']:.2f}% (<= 3.0% is near)"
        },
        "Volume_contraction": {
            "score": int(latest_row["Score_Volume_contraction"]),
            "max": 15,
            "condition_met": bool(latest_row["Score_Volume_contraction"] > 0),
            "detail": f"Volume Ratio={latest_row['Volume_ratio']:.2f} (<= 0.75 is contraction)"
        },
        "Relative_Strength": {
            "score": int(latest_row["Score_Relative_Strength"]),
            "max": 20,
            "condition_met": bool(latest_row["Score_Relative_Strength"] > 0),
            "detail": f"RS Score={latest_row['RS_Score']:.2f}% (> 0.0 is outperformance)"
        }
    }

    summary = {
        "date": str_date,
        "score": float(latest_row["Score"]),
        "raw_score": int(latest_row["Raw_Score"]),
        "max_raw_score": 80,
        "breakdown": breakdown
    }

    return result, summary
