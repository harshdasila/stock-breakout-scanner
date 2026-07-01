import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from app.services.market_data import (
    MarketDataDownloadError,
    download_and_cache_daily_ohlcv,
    download_daily_ohlcv,
    parquet_cache_path,
    validate_ohlcv_data,
    write_ohlcv_to_parquet,
)


class DownloadDailyOhlcvTests(unittest.TestCase):
    @patch("app.services.market_data.yf.download")
    def test_downloads_ohlcv_dataframe(self, mock_download) -> None:
        expected = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [110.0],
                "Low": [95.0],
                "Close": [108.0],
                "Adj Close": [108.0],
                "Volume": [1000],
            },
            index=pd.to_datetime(["2026-06-26"]),
        )
        mock_download.return_value = expected

        result = download_daily_ohlcv(
            " reliance.ns ",
            timeframe="1d",
            lookback_days=30,
            retries=1,
            timeout=5,
        )

        pd.testing.assert_frame_equal(result, expected)
        call_kwargs = mock_download.call_args.kwargs
        self.assertEqual(call_kwargs["tickers"], "RELIANCE.NS")
        self.assertEqual(call_kwargs["interval"], "1d")
        self.assertEqual(call_kwargs["timeout"], 5)

    @patch("app.services.market_data.time.sleep")
    @patch("app.services.market_data.yf.download")
    def test_retries_before_success(self, mock_download, mock_sleep) -> None:
        expected = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [110.0],
                "Low": [95.0],
                "Close": [108.0],
                "Volume": [1000],
            }
        )
        mock_download.side_effect = [TimeoutError("slow"), expected]

        result = download_daily_ohlcv(
            "TCS.NS",
            timeframe="1d",
            lookback_days=30,
            retries=2,
            timeout=5,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(mock_download.call_count, 2)
        mock_sleep.assert_called_once_with(1)

    @patch("app.services.market_data.time.sleep")
    @patch("app.services.market_data.yf.download")
    def test_raises_after_exhausting_retries(self, mock_download, mock_sleep) -> None:
        mock_download.side_effect = TimeoutError("slow")

        with self.assertRaises(MarketDataDownloadError):
            download_daily_ohlcv(
                "SBIN.NS",
                timeframe="1d",
                lookback_days=30,
                retries=2,
                timeout=5,
            )

        self.assertEqual(mock_download.call_count, 2)
        mock_sleep.assert_called_once_with(1)

    @patch("app.services.market_data.yf.download")
    def test_rejects_empty_download(self, mock_download) -> None:
        mock_download.return_value = pd.DataFrame()

        with self.assertRaises(MarketDataDownloadError):
            download_daily_ohlcv(
                "SBIN.NS",
                timeframe="1d",
                lookback_days=30,
                retries=1,
                timeout=5,
            )

    def test_rejects_invalid_options(self) -> None:
        with self.assertRaises(ValueError):
            download_daily_ohlcv("", timeframe="1d", lookback_days=30)
        with self.assertRaises(ValueError):
            download_daily_ohlcv("TCS.NS", timeframe="", lookback_days=30)
        with self.assertRaises(ValueError):
            download_daily_ohlcv("TCS.NS", timeframe="1d", lookback_days=0)
        with self.assertRaises(ValueError):
            download_daily_ohlcv("TCS.NS", timeframe="1d", lookback_days=30, timeout=0)

    def test_writes_one_parquet_file_per_stock(self) -> None:
        data = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [110.0],
                "Low": [95.0],
                "Close": [108.0],
                "Volume": [1000],
            },
            index=pd.to_datetime(["2026-06-26"]),
        )

        with TemporaryDirectory() as cache_directory:
            test_settings = SimpleNamespace(cache_directory=Path(cache_directory))
            with patch("app.services.market_data.settings", test_settings):
                cache_path = write_ohlcv_to_parquet("RELIANCE.NS", data)

                self.assertEqual(cache_path.name, "RELIANCE.parquet")
                self.assertTrue(cache_path.exists())
                pd.testing.assert_frame_equal(pd.read_parquet(cache_path), data)

    @patch("app.services.market_data.yf.download")
    def test_download_and_cache_appends_only_missing_candles(self, mock_download) -> None:
        cached_data = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [110.0],
                "Low": [95.0],
                "Close": [108.0],
                "Volume": [1000],
            },
            index=pd.to_datetime(["2026-01-02"]),
        )
        missing_data = pd.DataFrame(
            {
                "Open": [109.0],
                "High": [112.0],
                "Low": [104.0],
                "Close": [111.0],
                "Volume": [1500],
            },
            index=pd.to_datetime(["2026-01-03"]),
        )
        mock_download.return_value = missing_data

        with TemporaryDirectory() as cache_directory:
            test_settings = SimpleNamespace(cache_directory=Path(cache_directory))
            with patch("app.services.market_data.settings", test_settings):
                write_ohlcv_to_parquet("SBIN.NS", cached_data)

                result = download_and_cache_daily_ohlcv(
                    "SBIN.NS",
                    timeframe="1d",
                    lookback_days=30,
                    retries=1,
                    timeout=5,
                )

                expected = pd.concat([cached_data, missing_data])
                cache_path = Path(cache_directory) / "SBIN.parquet"
                pd.testing.assert_frame_equal(result, expected)
                pd.testing.assert_frame_equal(pd.read_parquet(cache_path), expected)
                self.assertEqual(mock_download.call_args.kwargs["start"], "2026-01-03")

    @patch("app.services.market_data.yf.download")
    def test_download_and_cache_returns_cached_data_when_no_missing_candles(
        self, mock_download
    ) -> None:
        cached_data = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [110.0],
                "Low": [95.0],
                "Close": [108.0],
                "Volume": [1000],
            },
            index=pd.to_datetime(["2099-01-01"]),
        )

        with TemporaryDirectory() as cache_directory:
            test_settings = SimpleNamespace(cache_directory=Path(cache_directory))
            with patch("app.services.market_data.settings", test_settings):
                write_ohlcv_to_parquet("SBIN.NS", cached_data)

                result = download_and_cache_daily_ohlcv(
                    "SBIN.NS",
                    timeframe="1d",
                    lookback_days=30,
                    retries=1,
                    timeout=5,
                )

                pd.testing.assert_frame_equal(result, cached_data)
                mock_download.assert_not_called()

    def test_cache_path_uses_cache_directory_and_symbol_stem(self) -> None:
        with TemporaryDirectory() as cache_directory:
            test_settings = SimpleNamespace(cache_directory=Path(cache_directory))
            with patch("app.services.market_data.settings", test_settings):
                self.assertEqual(
                    parquet_cache_path("TCS.NS"),
                    Path(cache_directory) / "TCS.parquet",
                )

    def test_validation_report_accepts_valid_data(self) -> None:
        data = pd.DataFrame(
            {
                "Open": [100.0, 101.0],
                "High": [110.0, 111.0],
                "Low": [95.0, 96.0],
                "Close": [108.0, 109.0],
                "Volume": [1000, 1200],
            },
            index=pd.to_datetime(["2026-01-02", "2026-01-03"]),
        )

        report = validate_ohlcv_data(data)

        self.assertTrue(report.is_valid)
        self.assertEqual(report.row_count, 2)
        self.assertEqual(report.errors, [])
        self.assertTrue(report.to_dict()["is_valid"])

    def test_validation_report_flags_data_quality_issues(self) -> None:
        data = pd.DataFrame(
            {
                "Open": [100.0, None, 101.0],
                "High": [110.0, 111.0, 112.0],
                "Low": [95.0, 96.0, 97.0],
                "Volume": [1000, -1, "bad"],
            },
            index=pd.to_datetime(["2026-01-03", "2026-01-02", "2026-01-02"]),
        )

        report = validate_ohlcv_data(data)

        self.assertFalse(report.is_valid)
        self.assertEqual(report.missing_columns, ["Close"])
        self.assertEqual(report.missing_values, {"Open": 1})
        self.assertEqual(report.duplicate_dates, ["2026-01-02"])
        self.assertFalse(report.ascending_dates)
        self.assertEqual(report.invalid_volume_dates, ["2026-01-02"])

    def test_rejects_invalid_data_before_caching(self) -> None:
        data = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [110.0],
                "Low": [95.0],
                "Close": [108.0],
                "Volume": [-1],
            },
            index=pd.to_datetime(["2026-01-02"]),
        )

        with TemporaryDirectory() as cache_directory:
            test_settings = SimpleNamespace(cache_directory=Path(cache_directory))
            with patch("app.services.market_data.settings", test_settings):
                with self.assertRaises(ValueError):
                    write_ohlcv_to_parquet("SBIN.NS", data)


if __name__ == "__main__":
    unittest.main()
