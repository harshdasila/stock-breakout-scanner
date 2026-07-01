import pandas as pd
import numpy as np


def calculate_market_structure(
    df: pd.DataFrame,
    window: int = 2
) -> tuple[pd.DataFrame, dict]:
    """
    Identifies swing highs and swing lows over a local window (default 2 bars on each side)
    and classifies them into:
    - Higher Highs (HH) / Lower Highs (LH)
    - Higher Lows (HL) / Lower Lows (LL)

    Does not modify the original DataFrame.

    Returns:
        tuple[pd.DataFrame, dict]:
            - The modified stock DataFrame with new columns: 'Swing_High', 'Swing_Low',
              'Structure_High', and 'Structure_Low'.
            - A structure summary dictionary indicating the last swing points and the overall trend.

    Raises:
        ValueError: If 'High' or 'Low' columns are missing.
    """
    required_cols = ["High", "Low"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain a '{col}' column to calculate market structure.")

    # Create copy to prevent modifying original
    result = df.copy()

    # Initialize columns
    result["Swing_High"] = np.nan
    result["Swing_Low"] = np.nan
    result["Structure_High"] = None
    result["Structure_Low"] = None

    summary = {
        "last_swing_high_date": None,
        "last_swing_high_price": None,
        "last_swing_high_type": None,
        "last_swing_low_date": None,
        "last_swing_low_price": None,
        "last_swing_low_type": None,
        "market_structure": "Unknown"
    }

    if len(result) < (2 * window + 1):
        return result, summary

    high = result["High"].values
    low = result["Low"].values
    dates = result.index

    # Find swing highs and swing lows
    # Day i is a swing high if it is the maximum high in [i-window, i+window]
    # Day i is a swing low if it is the minimum low in [i-window, i+window]
    swing_highs_indices = []
    swing_lows_indices = []

    for i in range(window, len(result) - window):
        sub_highs = high[i - window : i + window + 1]
        sub_lows = low[i - window : i + window + 1]

        # Use strict inequalities on one side to resolve potential duplicates
        if high[i] == max(sub_highs) and not any(high[k] > high[i] for k in range(i + 1, i + window + 1)):
            swing_highs_indices.append(i)
            result.loc[dates[i], "Swing_High"] = high[i]

        if low[i] == min(sub_lows) and not any(low[k] < low[i] for k in range(i + 1, i + window + 1)):
            swing_lows_indices.append(i)
            result.loc[dates[i], "Swing_Low"] = low[i]

    # Classify Swing Highs (HH vs LH)
    prev_sh_price = None
    for idx in swing_highs_indices:
        current_sh_price = high[idx]
        sh_date = dates[idx]

        if prev_sh_price is None:
            sh_type = "First High"
        elif current_sh_price > prev_sh_price:
            sh_type = "HH"
        elif current_sh_price < prev_sh_price:
            sh_type = "LH"
        else:
            sh_type = "Double High"

        result.loc[sh_date, "Structure_High"] = sh_type
        prev_sh_price = current_sh_price

        # Update last swing high summary
        # Format date key to string
        str_date = sh_date.isoformat() if hasattr(sh_date, "isoformat") else str(sh_date)
        summary["last_swing_high_date"] = str_date
        summary["last_swing_high_price"] = float(current_sh_price)
        summary["last_swing_high_type"] = sh_type

    # Classify Swing Lows (HL vs LL)
    prev_sl_price = None
    for idx in swing_lows_indices:
        current_sl_price = low[idx]
        sl_date = dates[idx]

        if prev_sl_price is None:
            sl_type = "First Low"
        elif current_sl_price > prev_sl_price:
            sl_type = "HL"
        elif current_sl_price < prev_sl_price:
            sl_type = "LL"
        else:
            sl_type = "Double Low"

        result.loc[sl_date, "Structure_Low"] = sl_type
        prev_sl_price = current_sl_price

        # Update last swing low summary
        str_date = sl_date.isoformat() if hasattr(sl_date, "isoformat") else str(sl_date)
        summary["last_swing_low_date"] = str_date
        summary["last_swing_low_price"] = float(current_sl_price)
        summary["last_swing_low_type"] = sl_type

    # Determine overall market structure category
    last_h_type = summary["last_swing_high_type"]
    last_l_type = summary["last_swing_low_type"]

    if last_h_type == "HH" and last_l_type == "HL":
        summary["market_structure"] = "Bullish"
    elif last_h_type == "LH" and last_l_type == "LL":
        summary["market_structure"] = "Bearish"
    elif last_h_type is not None or last_l_type is not None:
        summary["market_structure"] = "Consolidating"

    return result, summary
