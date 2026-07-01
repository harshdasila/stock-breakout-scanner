import pandas as pd
import numpy as np


def calculate_relative_strength(
    stock_df: pd.DataFrame,
    index_df: pd.DataFrame,
    period: int = 126
) -> pd.DataFrame:
    """
    Calculates the rolling Relative Strength (RS) Score of a stock compared to a benchmark index (e.g. Nifty).
    Appends the 'RS_Score' column to the stock DataFrame.

    Does not modify the original DataFrame.

    Formula:
    RS_Score_t = ((Stock_Close_t / Stock_Close_t-N) / (Index_Close_t / Index_Close_t-N) - 1) * 100
    where N is the lookback period (default 126 trading days, approx 6 months).

    Raises:
        ValueError: If 'Close' is missing from stock_df or index_df.
    """
    if "Close" not in stock_df.columns:
        raise ValueError("Stock DataFrame must contain a 'Close' column to calculate Relative Strength.")
    if "Close" not in index_df.columns:
        raise ValueError("Index DataFrame must contain a 'Close' column to calculate Relative Strength.")

    # Create copy to prevent modifying original
    result = stock_df.copy()

    if len(result) == 0:
        result["RS_Score"] = pd.Series(dtype=float)
        return result

    # Align stock Close and index Close by date (index)
    # Reindex index_df Close to match stock_df Close dates
    index_close = index_df["Close"].reindex(result.index, method="ffill")

    # Calculate returns over the lookback period
    stock_return = result["Close"] / result["Close"].shift(period)
    index_return = index_close / index_close.shift(period)

    # Relative Strength Score: Outperformance ratio as a percentage
    result["RS_Score"] = (stock_return / index_return - 1) * 100

    return result


def calculate_universe_ranks(
    stock_dfs: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """
    Calculates the historical daily rank of each stock in the universe based on their 'RS_Score'.
    Appends the 'RS_Rank' column to each stock's DataFrame.

    Does not modify the original DataFrames.

    Rank 1 represents the highest (strongest) RS_Score. Ties are resolved using the 'min' method.
    """
    # Create copies of all stock dataframes to keep them immutable
    result_dfs = {symbol: df.copy() for symbol, df in stock_dfs.items()}

    # Extract all RS_Scores into a single DataFrame
    scores_dict = {}
    for symbol, df in result_dfs.items():
        if "RS_Score" in df.columns:
            scores_dict[symbol] = df["RS_Score"]

    if not scores_dict:
        # No RS_Scores computed yet, return as-is
        for df in result_dfs.values():
            df["RS_Rank"] = pd.Series(dtype=float)
        return result_dfs

    # Combine into a single dataframe where index = Date, columns = Symbols
    scores_df = pd.DataFrame(scores_dict)

    # Rank along columns (axis=1) for each row (Date), descending order (highest score gets rank 1)
    ranks_df = scores_df.rank(axis=1, ascending=False, method="min")

    # Assign back to individual stock DataFrames
    for symbol, df in result_dfs.items():
        if symbol in ranks_df.columns:
            df["RS_Rank"] = ranks_df[symbol]
        else:
            df["RS_Rank"] = pd.Series(dtype=float, index=df.index)

    return result_dfs
