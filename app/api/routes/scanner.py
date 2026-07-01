import json
from pathlib import Path
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, Query
from app.core.config import settings
from app.services.scanner import scan_universe, load_latest_scan
from app.services.market_data import download_and_cache_daily_ohlcv
from app.services.scoring import calculate_breakout_score
from app.services.structure import calculate_market_structure
from app.services.candlestick import calculate_candlestick_patterns
from app.services.groq_analysis import analyze_stock_with_groq

router = APIRouter(tags=["scanner"])


@router.post("/scan")
@router.get("/scan")
async def run_scan(
    limit: int = Query(default=20, ge=1, le=100, description="Limit the number of ranked stocks returned")
) -> dict:
    """
    Triggers a breakout scan across the stock universe and returns the top stocks
    sorted by breakout score.
    """
    try:
        results = scan_universe(limit=limit)
        return {
            "status": "success",
            "count": len(results),
            "results": results
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scanner execution failed: {str(exc)}")


@router.get("/scan/{symbol}")
async def scan_single_stock(symbol: str) -> dict:
    """
    Scans a single stock symbol, returning its breakout score, score breakdown,
    market structure, and candlestick pattern details.
    """
    ticker = symbol.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Stock symbol must not be empty.")

    try:
        # Download index benchmark (Nifty 50) first
        index_df = download_and_cache_daily_ohlcv("^NSEI")
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to download benchmark index data (^NSEI): {str(exc)}"
        )

    try:
        # Download/cache stock data
        stock_df = download_and_cache_daily_ohlcv(ticker)
        if stock_df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for stock: {ticker}")

        # Compute indicators and scores
        stock_df, score_summary = calculate_breakout_score(stock_df, index_df)
        stock_df, structure_summary = calculate_market_structure(stock_df)
        stock_df, candle_summary = calculate_candlestick_patterns(stock_df)

        latest_row = stock_df.iloc[-1]

        # Compile stock data for prompt builder and response
        stock_data = {
            "symbol": ticker,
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
        }

        # Calculate AI analysis and merged score
        if settings.groq_api_key.strip():
            try:
                ai_result = analyze_stock_with_groq(stock_data)
                ai_score = float(ai_result.get("confidence_score", 0))
                final_score = 0.5 * score_summary["score"] + 0.5 * ai_score
                ai_analysis = ai_result
            except Exception as exc:
                ai_score = None
                ai_analysis = None
                final_score = score_summary["score"]
        else:
            ai_score = None
            ai_analysis = None
            final_score = score_summary["score"]

        return {
            "status": "success",
            **stock_data,
            "ai_score": ai_score,
            "final_score": final_score,
            "ai_analysis": ai_analysis
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to scan symbol {ticker}: {str(exc)}"
        )


@router.get("/stocks")
async def get_latest_scan_results() -> dict:
    """
    Returns the results of the latest stock scan.
    If no scan has been run yet, triggers a fresh scan on the fly.
    """
    try:
        results = load_latest_scan()
        if not results:
            logger.info("No latest scan found on disk. Running a fresh scan on the fly...")
            results = scan_universe()
        return {
            "status": "success",
            "count": len(results),
            "results": results
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve latest scan: {str(exc)}")


@router.get("/stocks/{symbol}")
async def get_latest_stock_analysis(symbol: str) -> dict:
    """
    Returns the latest scan analysis for a single stock from the cache directory on disk.
    If no scan exists on disk for this stock, triggers a scan on the fly.
    """
    ticker = symbol.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Stock symbol must not be empty.")

    file_path = Path(settings.data_directory) / f"{ticker}.json"
    if file_path.exists():
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "status": "success",
                "source": "cache",
                **data
            }
        except Exception as exc:
            # Fall back to trigger scanning on the fly if reading fails
            pass

    # If cache not found or failed to read, run scan on the fly
    try:
        data = await scan_single_stock(ticker)
        data["source"] = "on_the_fly"
        
        # Save results to cache
        try:
            save_data = {k: v for k, v in data.items() if k not in ["status", "source"]}
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(save_data, f, indent=2)
        except Exception as exc:
            pass

        return data
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve analysis for symbol {ticker}: {str(exc)}"
        )


class BacktestRequest(BaseModel):
    score_threshold: float = Field(default=70.0, ge=0.0, le=100.0, description="Score threshold to trigger breakout signal")
    hold_period: int = Field(default=20, ge=1, le=100, description="Max hold period in days")


@router.post("/backtest")
async def run_backtest(
    request: BacktestRequest = BacktestRequest()
) -> dict:
    """
    Runs a historical backtest of the breakout signals across the stock universe.
    Calculates returns (5d, 10d, 20d), max drawdown, win rate, and average realized risk-reward (RR).
    """
    try:
        from app.services.backtester import run_historical_backtest
        results = run_historical_backtest(
            score_threshold=request.score_threshold,
            hold_period=request.hold_period
        )
        return results
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Backtester execution failed: {str(exc)}")


