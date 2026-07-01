import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from app.core.config import settings
from app.core.logging import get_logger
from app.services.universe import load_stock_universe
from app.services.market_data import download_and_cache_daily_ohlcv
from app.services.scoring import calculate_breakout_score

logger = get_logger(__name__)


def run_historical_backtest(
    score_threshold: float = 70.0,
    hold_period: int = 20,
    universe_symbols: list[str] = None
) -> dict:
    """
    Runs a historical backtest of the breakout signals across the stock universe.
    
    A signal is triggered when the Breakout Score crosses above the specified threshold:
    Score[t] >= threshold AND Score[t-1] < threshold.
    
    For every signal:
    1. 5-day, 10-day, 20-day forward returns are calculated.
    2. Max Drawdown during the holding period is calculated.
    3. Trade performance is evaluated using a Stop Loss (Entry - 2 * ATR)
       and Take Profit (Entry + 4 * ATR) up to the hold_period.
    4. Realized Risk-Reward (RR) ratio and Win/Loss status are computed.
    """
    if not universe_symbols:
        try:
            universe_symbols = load_stock_universe()
        except Exception as exc:
            logger.error("Failed to load stock universe for backtest: %s", exc)
            return {"status": "error", "message": "Failed to load stock universe"}

    # Download Nifty benchmark for relative calculations
    try:
        index_df = download_and_cache_daily_ohlcv("^NSEI")
    except Exception as exc:
        logger.error("Failed to load benchmark for backtest: %s", exc)
        index_df = None

    signals = []

    for symbol in universe_symbols:
        try:
            df = download_and_cache_daily_ohlcv(symbol)
            if df.empty or len(df) < 50:
                continue

            # Calculate breakout scores
            df, _ = calculate_breakout_score(df, index_df)

            # Ensure we have required columns
            if "Breakout_Score" not in df.columns or "ATR14" not in df.columns:
                # Fallback column name check
                if "score" in df.columns:
                    df["Breakout_Score"] = df["score"]
                else:
                    continue

            # Identify signal crossings: Score >= threshold and previous Score < threshold
            df["Prev_Score"] = df["Breakout_Score"].shift(1).fillna(0)
            signal_mask = (df["Breakout_Score"] >= score_threshold) & (df["Prev_Score"] < score_threshold)
            signal_indices = df.index[signal_mask].tolist()

            for idx in signal_indices:
                loc = df.index.get_loc(idx)
                
                # Check if we have enough forward looking data (at least 1 day)
                if loc >= len(df) - 1:
                    continue

                entry_row = df.iloc[loc]
                entry_price = float(entry_row["Close"])
                entry_date = idx.strftime("%Y-%m-%d") if isinstance(idx, (pd.Timestamp, datetime)) else str(idx)
                atr = float(entry_row["ATR14"])
                if atr <= 0:
                    atr = entry_price * 0.02  # Fallback 2% ATR if not computed

                # Stop Loss and Take Profit
                stop_loss = entry_price - 2.0 * atr
                take_profit = entry_price + 4.0 * atr
                risk = entry_price - stop_loss

                # Look forward up to hold_period
                forward_df = df.iloc[loc + 1 : loc + 1 + hold_period]
                actual_hold = len(forward_df)

                # Initialize metrics
                ret_5 = None
                ret_10 = None
                ret_20 = None
                max_dd = 0.0
                realized_rr = 0.0
                win = False
                exit_price = entry_price
                exit_reason = "Hold Period Expired"

                # Returns calculation
                if actual_hold >= 5:
                    ret_5 = float((forward_df.iloc[4]["Close"] - entry_price) / entry_price)
                if actual_hold >= 10:
                    ret_10 = float((forward_df.iloc[9]["Close"] - entry_price) / entry_price)
                if actual_hold >= 20:
                    ret_20 = float((forward_df.iloc[19]["Close"] - entry_price) / entry_price)

                # Max Drawdown & Trade exit evaluation
                lowest_low = entry_price
                for step, (f_idx, f_row) in enumerate(forward_df.iterrows(), start=1):
                    low_val = float(f_row["Low"])
                    high_val = float(f_row["High"])
                    close_val = float(f_row["Close"])

                    # Drawdown tracking
                    if low_val < lowest_low:
                        lowest_low = low_val

                    # Check Exit conditions
                    # Stop loss hit
                    if low_val <= stop_loss:
                        exit_price = stop_loss
                        realized_rr = -1.0
                        exit_reason = f"Stopped Out (Day {step})"
                        win = False
                        break
                    # Take profit hit
                    elif high_val >= take_profit:
                        exit_price = take_profit
                        realized_rr = 2.0
                        exit_reason = f"Target Hit (Day {step})"
                        win = True
                        break
                else:
                    # Hold period expired without hitting SL or TP
                    if not forward_df.empty:
                        exit_price = float(forward_df.iloc[-1]["Close"])
                        win = (exit_price > entry_price)
                        if risk > 0:
                            realized_rr = (exit_price - entry_price) / risk
                        else:
                            realized_rr = 0.0
                    else:
                        exit_price = entry_price
                        win = False
                        realized_rr = 0.0

                # Max Drawdown % (worst drop relative to entry close)
                max_dd = float((lowest_low - entry_price) / entry_price)
                if max_dd > 0:
                    max_dd = 0.0  # Max drawdown is negative or zero

                signals.append({
                    "symbol": symbol,
                    "entry_date": entry_date,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "exit_reason": exit_reason,
                    "ret_5": ret_5,
                    "ret_10": ret_10,
                    "ret_20": ret_20,
                    "max_dd": max_dd * 100.0,  # Convert to percentage
                    "realized_rr": realized_rr,
                    "win": win
                })

        except Exception as exc:
            logger.error("Error backtesting symbol %s: %s", symbol, exc)
            continue

    if not signals:
        return {
            "status": "success",
            "message": "No signals generated for the specified threshold",
            "summary": {
                "total_signals": 0,
                "win_rate": 0.0,
                "average_rr": 0.0,
                "avg_ret_5": 0.0,
                "avg_ret_10": 0.0,
                "avg_ret_20": 0.0,
                "avg_max_dd": 0.0
            },
            "signals": []
        }

    # Aggregate Statistics
    total_signals = len(signals)
    wins = [s for s in signals if s["win"]]
    win_rate = (len(wins) / total_signals) * 100.0
    avg_rr = float(np.mean([s["realized_rr"] for s in signals]))

    # Filter out None values for return averages
    rets_5 = [s["ret_5"] for s in signals if s["ret_5"] is not None]
    rets_10 = [s["ret_10"] for s in signals if s["ret_10"] is not None]
    rets_20 = [s["ret_20"] for s in signals if s["ret_20"] is not None]

    avg_ret_5 = float(np.mean(rets_5) * 100.0) if rets_5 else 0.0
    avg_ret_10 = float(np.mean(rets_10) * 100.0) if rets_10 else 0.0
    avg_ret_20 = float(np.mean(rets_20) * 100.0) if rets_20 else 0.0
    avg_max_dd = float(np.mean([s["max_dd"] for s in signals]))

    return {
        "status": "success",
        "summary": {
            "total_signals": total_signals,
            "win_rate": round(win_rate, 2),
            "average_rr": round(avg_rr, 2),
            "avg_ret_5": round(avg_ret_5, 2),
            "avg_ret_10": round(avg_ret_10, 2),
            "avg_ret_20": round(avg_ret_20, 2),
            "avg_max_dd": round(avg_max_dd, 2)
        },
        "signals": signals
    }
