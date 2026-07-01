import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
REQUIRED_OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class MarketDataDownloadError(RuntimeError):
    pass


@dataclass(frozen=True)
class DataValidationReport:
    is_valid: bool
    row_count: int
    columns: list[str]
    missing_columns: list[str] = field(default_factory=list)
    missing_values: dict[str, int] = field(default_factory=dict)
    duplicate_dates: list[str] = field(default_factory=list)
    ascending_dates: bool = True
    invalid_volume_dates: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "is_valid": self.is_valid,
            "row_count": self.row_count,
            "columns": self.columns,
            "missing_columns": self.missing_columns,
            "missing_values": self.missing_values,
            "duplicate_dates": self.duplicate_dates,
            "ascending_dates": self.ascending_dates,
            "invalid_volume_dates": self.invalid_volume_dates,
            "errors": self.errors,
        }


def download_daily_ohlcv(
    symbol: str,
    timeframe: str | None = None,
    lookback_days: int | None = None,
    retries: int | None = None,
    timeout: int | None = None,
) -> pd.DataFrame:
    ticker = _normalize_symbol(symbol)
    interval = timeframe if timeframe is not None else settings.timeframe
    days = lookback_days if lookback_days is not None else settings.lookback_days
    start = datetime.now(timezone.utc).date() - timedelta(days=days)

    return _download_ohlcv_from_yfinance(
        ticker,
        start=start,
        timeframe=interval,
        lookback_days=days,
        retries=retries,
        timeout=timeout,
        allow_empty=False,
    )


def download_and_cache_daily_ohlcv(
    symbol: str,
    timeframe: str | None = None,
    lookback_days: int | None = None,
    retries: int | None = None,
    timeout: int | None = None,
) -> pd.DataFrame:
    ticker = _normalize_symbol(symbol)
    cache_path = parquet_cache_path(ticker)
    cached_data = read_cached_ohlcv(ticker)
    interval = timeframe if timeframe is not None else settings.timeframe
    days = lookback_days if lookback_days is not None else settings.lookback_days

    if cached_data is None:
        start = datetime.now(timezone.utc).date() - timedelta(days=days)
    else:
        start = _next_missing_candle_date(cached_data)
        if start > datetime.now(timezone.utc).date():
            logger.info("Cache for %s is already up to date at %s", ticker, cache_path)
            return cached_data

    missing_data = _download_ohlcv_from_yfinance(
        ticker,
        start=start,
        timeframe=interval,
        lookback_days=days,
        retries=retries,
        timeout=timeout,
        allow_empty=cached_data is not None,
    )

    if cached_data is not None and missing_data.empty:
        logger.info("No missing OHLCV candles found for %s", ticker)
        return cached_data

    merged_data = append_ohlcv(cached_data, missing_data)
    write_ohlcv_to_parquet(ticker, merged_data)
    return merged_data


def read_cached_ohlcv(symbol: str) -> pd.DataFrame | None:
    cache_path = parquet_cache_path(symbol)
    if not cache_path.exists():
        return None

    data = pd.read_parquet(cache_path)
    if data.empty:
        return data

    data.index = pd.to_datetime(data.index)
    return data.sort_index()


def append_ohlcv(
    cached_data: pd.DataFrame | None,
    missing_data: pd.DataFrame,
) -> pd.DataFrame:
    if cached_data is None or cached_data.empty:
        return missing_data.sort_index()
    if missing_data.empty:
        return cached_data.sort_index()

    combined = pd.concat([cached_data, missing_data])
    combined.index = pd.to_datetime(combined.index)
    return combined[~combined.index.duplicated(keep="last")].sort_index()


def _download_ohlcv_from_yfinance(
    ticker: str,
    start: date,
    timeframe: str,
    lookback_days: int,
    retries: int | None,
    timeout: int | None,
    allow_empty: bool,
) -> pd.DataFrame:
    attempts = max(1, retries if retries is not None else settings.yfinance_retries)
    request_timeout = timeout if timeout is not None else settings.yfinance_timeout

    if not timeframe.strip():
        raise ValueError("timeframe must not be empty")
    if lookback_days <= 0:
        raise ValueError("lookback_days must be greater than 0")
    if request_timeout <= 0:
        raise ValueError("timeout must be greater than 0")

    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            data = yf.download(
                tickers=ticker,
                start=start.isoformat(),
                interval=timeframe,
                progress=False,
                auto_adjust=False,
                threads=False,
                timeout=request_timeout,
            )
            frame = _normalize_ohlcv_frame(data, ticker)
            if frame.empty:
                if allow_empty:
                    return frame
                raise MarketDataDownloadError(f"No OHLCV data returned for {ticker}")
            report = validate_ohlcv_data(frame)
            if not report.is_valid:
                raise MarketDataDownloadError(
                    f"Downloaded OHLCV data failed validation for {ticker}: "
                    + "; ".join(report.errors)
                )

            logger.info(
                "Downloaded %s OHLCV rows for %s using interval %s",
                len(frame),
                ticker,
                timeframe,
            )
            return frame
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Failed to download OHLCV for %s on attempt %s/%s: %s",
                ticker,
                attempt,
                attempts,
                exc,
            )
            if attempt < attempts:
                time.sleep(min(2 ** (attempt - 1), 30))

    raise MarketDataDownloadError(
        f"Failed to download OHLCV for {ticker} after {attempts} attempt(s)"
    ) from last_error


def write_ohlcv_to_parquet(symbol: str, data: pd.DataFrame) -> Path:
    ticker = _normalize_symbol(symbol)
    if data.empty:
        raise ValueError("Cannot cache an empty OHLCV DataFrame")
    report = validate_ohlcv_data(data)
    if not report.is_valid:
        raise ValueError(
            f"Cannot cache invalid OHLCV data for {ticker}: " + "; ".join(report.errors)
        )

    cache_path = parquet_cache_path(ticker)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(cache_path, index=True)
    logger.info("Cached %s OHLCV rows for %s at %s", len(data), ticker, cache_path)
    return cache_path


def parquet_cache_path(symbol: str) -> Path:
    ticker = _normalize_symbol(symbol)
    return settings.cache_directory / f"{_cache_file_stem(ticker)}.parquet"


def validate_ohlcv_data(data: pd.DataFrame) -> DataValidationReport:
    errors: list[str] = []
    missing_columns = [
        column for column in REQUIRED_OHLCV_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        errors.append(f"Missing columns: {', '.join(missing_columns)}")

    missing_values = {
        column: int(data[column].isna().sum())
        for column in data.columns
        if int(data[column].isna().sum()) > 0
    }
    if missing_values:
        errors.append(
            "Missing values: "
            + ", ".join(f"{column}={count}" for column, count in missing_values.items())
        )

    index = pd.to_datetime(data.index, errors="coerce")
    invalid_dates = int(index.isna().sum())
    if invalid_dates:
        errors.append(f"Invalid dates: {invalid_dates}")

    duplicate_mask = index.duplicated(keep=False)
    duplicate_dates = _format_dates(index[duplicate_mask])
    if duplicate_dates:
        errors.append(f"Duplicate dates: {', '.join(duplicate_dates)}")

    ascending_dates = bool(index.is_monotonic_increasing)
    if not ascending_dates:
        errors.append("Dates are not in ascending order")

    invalid_volume_dates: list[str] = []
    if "Volume" in data.columns:
        volume = pd.to_numeric(data["Volume"], errors="coerce")
        invalid_volume_mask = volume.isna() | (volume < 0)
        invalid_volume_dates = _format_dates(index[invalid_volume_mask])
        if invalid_volume_dates:
            errors.append(f"Invalid volume dates: {', '.join(invalid_volume_dates)}")

    return DataValidationReport(
        is_valid=not errors,
        row_count=len(data),
        columns=[str(column) for column in data.columns],
        missing_columns=missing_columns,
        missing_values=missing_values,
        duplicate_dates=duplicate_dates,
        ascending_dates=ascending_dates,
        invalid_volume_dates=invalid_volume_dates,
        errors=errors,
    )


def _normalize_symbol(symbol: str) -> str:
    ticker = symbol.strip().upper()
    if not ticker:
        raise ValueError("symbol must not be empty")
    return ticker


def _cache_file_stem(symbol: str) -> str:
    return symbol.split(".", maxsplit=1)[0]


def _format_dates(index: pd.DatetimeIndex) -> list[str]:
    return sorted({timestamp.date().isoformat() for timestamp in index if not pd.isna(timestamp)})


def _next_missing_candle_date(cached_data: pd.DataFrame) -> date:
    if cached_data.empty:
        return datetime.now(timezone.utc).date() - timedelta(days=settings.lookback_days)

    index = pd.to_datetime(cached_data.index)
    last_candle = index.max()
    if pd.isna(last_candle):
        raise ValueError("Cached OHLCV data has no valid candle timestamps")
    return last_candle.date() + timedelta(days=1)


def _normalize_ohlcv_frame(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if data.empty:
        return data

    frame = data.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        try:
            frame = frame.xs(ticker, axis=1, level="Ticker")
        except (KeyError, ValueError):
            frame.columns = frame.columns.get_level_values(0)

    available_columns = [column for column in OHLCV_COLUMNS if column in frame.columns]
    missing_columns = set(REQUIRED_OHLCV_COLUMNS) - set(available_columns)
    if missing_columns:
        raise MarketDataDownloadError(
            f"Missing OHLCV columns for {ticker}: {', '.join(sorted(missing_columns))}"
        )

    return frame.loc[:, available_columns].dropna(how="all")
