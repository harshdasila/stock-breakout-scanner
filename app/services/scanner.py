import os
import json
from pathlib import Path
from app.core.config import settings
from app.core.logging import get_logger
from app.services.universe import load_stock_universe, UniverseValidationError
from app.services.market_data import download_and_cache_daily_ohlcv, MarketDataDownloadError
from app.services.scoring import calculate_breakout_score
from app.services.structure import calculate_market_structure
from app.services.candlestick import calculate_candlestick_patterns
from app.services.groq_analysis import analyze_stock_with_groq, GroqConfigurationError

logger = get_logger(__name__)

DEFAULT_UNIVERSE_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "SBIN.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "KOTAKBANK.NS",
    "AXISBANK.NS", "HINDUNILVR.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "MARUTI.NS",
    "SUNPHARMA.NS", "WIPRO.NS", "POWERGRID.NS", "NTPC.NS", "ONGC.NS"
]


def ensure_default_universe() -> None:
    """
    Ensures that the universe CSV file exists. If not, creates it with a list of default symbols.
    """
    universe_path = Path(settings.universe_file)
    if not universe_path.exists():
        logger.info("Universe file not found at %s. Creating default universe.", universe_path)
        universe_path.parent.mkdir(parents=True, exist_ok=True)
        with open(universe_path, "w", encoding="utf-8") as f:
            f.write("symbol\n")
            for symbol in DEFAULT_UNIVERSE_SYMBOLS:
                f.write(f"{symbol}\n")


def scan_universe(limit: int = 20) -> list[dict]:
    """
    Runs a full breakout scan on the stock universe:
    1. Loads symbols from universe CSV.
    2. Downloads benchmark index data (Nifty 50, ticker ^NSEI).
    3. Downloads and scores historical OHLCV data for all symbols.
    4. Extracts latest candle scores, structures, and breakout metrics.
    5. Sorts the results by score descending and returns the top N stocks.

    Returns:
        list[dict]: A list of scored stock dictionaries sorted by score descending.
    """
    ensure_default_universe()

    try:
        symbols = load_stock_universe()
    except Exception as exc:
        logger.error("Failed to load stock universe: %s", exc)
        return []

    if not symbols:
        logger.warning("Stock universe is empty.")
        return []

    # Download/cache benchmark data (Nifty 50, ticker ^NSEI)
    logger.info("Downloading benchmark data (^NSEI)...")
    try:
        # Benchmark usually uses the same timeframe/lookback configuration
        index_df = download_and_cache_daily_ohlcv("^NSEI")
    except Exception as exc:
        logger.error("Failed to download benchmark index data: %s. Aborting scan.", exc)
        return []

    scored_stocks = []

    for idx, symbol in enumerate(symbols, start=1):
        logger.info("[%s/%s] Scanning symbol: %s", idx, len(symbols), symbol)
        try:
            # Download stock OHLCV data
            stock_df = download_and_cache_daily_ohlcv(symbol)
            if stock_df.empty:
                logger.warning("Empty data returned for %s", symbol)
                continue

            # Calculate scores and metrics
            # This automatically calculates EMA, ATR, Volume, Breakout Levels, and Relative Strength
            stock_df, score_summary = calculate_breakout_score(stock_df, index_df)

            # We can also add market structure and candlestick pattern summaries to the output
            stock_df, structure_summary = calculate_market_structure(stock_df)
            stock_df, candle_summary = calculate_candlestick_patterns(stock_df)

            # Get the latest row values
            latest_row = stock_df.iloc[-1]

            scored_stocks.append({
                "symbol": symbol,
                "score": score_summary["score"],
                "raw_score": score_summary["raw_score"],
                "max_raw_score": score_summary["max_raw_score"],
                "close": float(latest_row["Close"]),
                "distance_to_breakout": float(latest_row["Distance_from_Breakout"]),
                "breakout_level": float(latest_row["Breakout_Level"]),
                "volume_ratio": float(latest_row["Volume_ratio"]),
                "rs_score": float(latest_row["RS_Score"]),
                "atr_percentile": float(latest_row["ATR_percentile"]),
                "market_structure": structure_summary["market_structure"],
                "candle_pattern": {
                    "bullish": candle_summary["bullish"],
                    "bearish": candle_summary["bearish"],
                    "inside_bar": candle_summary["inside_bar"],
                    "outside_bar": candle_summary["outside_bar"]
                },
                "score_breakdown": score_summary["breakdown"]
            })

        except Exception as exc:
            logger.error("Error scanning symbol %s: %s", symbol, exc)
            continue

    # Sort all scored stocks by rule score descending first (to identify top candidates)
    scored_stocks.sort(key=lambda x: (-x["score"], x["distance_to_breakout"]))

    # We will only run AI analysis on the top candidates to respect Groq rate limits
    top_candidates = scored_stocks[:limit]
    remaining_stocks = scored_stocks[limit:]

    # Check if Groq is configured
    groq_configured = bool(settings.groq_api_key.strip())

    for stock in top_candidates:
        if groq_configured:
            try:
                ai_result = analyze_stock_with_groq(stock)
                ai_score = float(ai_result.get("confidence_score", 0))
                stock["ai_score"] = ai_score
                stock["ai_analysis"] = ai_result
                # Merged final score: 50% Rule-based + 50% AI confidence
                stock["final_score"] = 0.5 * stock["score"] + 0.5 * ai_score
            except Exception as exc:
                logger.warning(
                    "AI analysis failed for %s, falling back to rule score. Error: %s",
                    stock["symbol"], exc
                )
                stock["ai_score"] = None
                stock["ai_analysis"] = None
                stock["final_score"] = stock["score"]
        else:
            stock["ai_score"] = None
            stock["ai_analysis"] = None
            stock["final_score"] = stock["score"]

    # Fill default values for remaining stocks that were not analyzed by AI
    for stock in remaining_stocks:
        stock["ai_score"] = None
        stock["ai_analysis"] = None
        stock["final_score"] = stock["score"]

    # Re-combine all stocks
    all_scored_stocks = top_candidates + remaining_stocks

    # Save all successfully scored stocks as individual JSON files to disk (including final and AI scores)
    save_scan_results_to_disk(all_scored_stocks)

    # Sort the top stocks by their final merged score descending
    top_candidates.sort(key=lambda x: (-x["final_score"], x["distance_to_breakout"]))
    logger.info("Scan completed. Found %s ranked stocks.", len(top_candidates))
    return top_candidates



def save_scan_results_to_disk(results: list[dict]) -> None:
    """
    Saves scan results as structured JSON files, one JSON file per stock symbol,
    and a combined 'latest_scan.json' file under DATA_DIRECTORY.
    """
    data_dir = Path(settings.data_directory)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Save individual stock JSONs
    for stock in results:
        symbol = stock["symbol"]
        file_path = data_dir / f"{symbol}.json"
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(stock, f, indent=2)
        except Exception as exc:
            logger.error("Failed to save scan results for %s to JSON: %s", symbol, exc)

    # Save combined latest_scan.json
    combined_file = data_dir / "latest_scan.json"
    try:
        with open(combined_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved combined latest scan results to %s", combined_file)
    except Exception as exc:
        logger.error("Failed to save combined latest scan results to %s: %s", combined_file, exc)


def load_latest_scan() -> list[dict]:
    """
    Loads the latest scan results from DATA_DIRECTORY/latest_scan.json.
    Returns an empty list if the file does not exist or is invalid.
    """
    file_path = Path(settings.data_directory) / "latest_scan.json"
    if not file_path.exists():
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.error("Failed to load latest scan results from %s: %s", file_path, exc)
        return []

