import unittest
from unittest.mock import patch, MagicMock
import pandas as pd
from app.services.scanner import scan_universe, save_scan_results_to_disk, load_latest_scan


class ScannerTests(unittest.TestCase):
    @patch("app.services.scanner.download_and_cache_daily_ohlcv")
    @patch("app.services.scanner.load_stock_universe")
    @patch("app.services.scanner.ensure_default_universe")
    def test_scan_universe_success(
        self, mock_ensure, mock_load, mock_download
    ) -> None:
        # Mock universe loading
        mock_load.return_value = ["AAPL", "MSFT"]

        # Mock index DataFrame
        index_df = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [105.0] * 5, "Low": [95.0] * 5, "Close": [102.0] * 5, "Volume": [1000] * 5}
        )

        # Mock stock DataFrames
        stock_df_aapl = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [105.0] * 5, "Low": [95.0] * 5, "Close": [102.0] * 5, "Volume": [1000] * 5}
        )
        stock_df_msft = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [110.0] * 5, "Low": [90.0] * 5, "Close": [105.0] * 5, "Volume": [2000] * 5}
        )

        # yfinance mock returns: index_df first, then stock dataframes
        mock_download.side_effect = [index_df, stock_df_aapl, stock_df_msft]

        results = scan_universe(limit=20)

        # Verify results
        self.assertEqual(len(results), 2)
        # Should have correct keys
        for stock in results:
            self.assertIn("symbol", stock)
            self.assertIn("score", stock)
            self.assertIn("raw_score", stock)
            self.assertIn("close", stock)
            self.assertIn("distance_to_breakout", stock)
            self.assertIn("volume_ratio", stock)
            self.assertIn("rs_score", stock)
            self.assertIn("market_structure", stock)
            self.assertIn("candle_pattern", stock)
            self.assertIn("score_breakdown", stock)

        # Ranks must be sorted descending by score
        self.assertTrue(results[0]["score"] >= results[1]["score"])

    @patch("app.services.scanner.download_and_cache_daily_ohlcv")
    @patch("app.services.scanner.load_stock_universe")
    @patch("app.services.scanner.ensure_default_universe")
    def test_scan_universe_handles_failure_gracefully(
        self, mock_ensure, mock_load, mock_download
    ) -> None:
        # Mock universe loading
        mock_load.return_value = ["AAPL", "FAIL_STOCK", "MSFT"]

        index_df = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [105.0] * 5, "Low": [95.0] * 5, "Close": [102.0] * 5, "Volume": [1000] * 5}
        )
        stock_df_aapl = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [105.0] * 5, "Low": [95.0] * 5, "Close": [102.0] * 5, "Volume": [1000] * 5}
        )
        stock_df_msft = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [110.0] * 5, "Low": [90.0] * 5, "Close": [105.0] * 5, "Volume": [2000] * 5}
        )

        # yfinance mock download side_effect:
        # 1. Benchmark index
        # 2. AAPL stock
        # 3. FAIL_STOCK throws error
        # 4. MSFT stock
        mock_download.side_effect = [
            index_df,
            stock_df_aapl,
            Exception("Download error for FAIL_STOCK"),
            stock_df_msft,
        ]

        results = scan_universe(limit=20)

        # Verify that FAIL_STOCK was skipped, and we still got 2 successfully scanned stocks
        self.assertEqual(len(results), 2)
        symbols = [item["symbol"] for item in results]
        self.assertIn("AAPL", symbols)
        self.assertIn("MSFT", symbols)
        self.assertNotIn("FAIL_STOCK", symbols)
    @patch("app.services.scanner.analyze_stock_with_groq")
    @patch("app.services.scanner.settings")
    @patch("app.services.scanner.download_and_cache_daily_ohlcv")
    @patch("app.services.scanner.load_stock_universe")
    @patch("app.services.scanner.ensure_default_universe")
    def test_scan_universe_with_ai_scoring(
        self, mock_ensure, mock_load, mock_download, mock_settings, mock_groq
    ) -> None:
        # Configure Mock key
        mock_settings.groq_api_key = "mock_groq_key"
        mock_settings.data_directory = "data"

        # Mock universe loading
        mock_load.return_value = ["AAPL", "MSFT"]

        # Mock index DataFrame
        index_df = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [105.0] * 5, "Low": [95.0] * 5, "Close": [102.0] * 5, "Volume": [1000] * 5}
        )

        # Mock stock DataFrames
        stock_df_aapl = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [105.0] * 5, "Low": [95.0] * 5, "Close": [102.0] * 5, "Volume": [1000] * 5}
        )
        stock_df_msft = pd.DataFrame(
            {"Open": [100.0] * 5, "High": [110.0] * 5, "Low": [90.0] * 5, "Close": [105.0] * 5, "Volume": [2000] * 5}
        )

        mock_download.side_effect = [index_df, stock_df_aapl, stock_df_msft]

        # Mock Groq returns
        mock_groq.side_effect = [
            {"verdict": "BULLISH", "confidence_score": 90.0, "analysis_summary": "Good"},
            {"verdict": "BEARISH", "confidence_score": 30.0, "analysis_summary": "Bad"},
        ]

        results = scan_universe(limit=20)

        self.assertEqual(len(results), 2)
        
        # Verify merged final score exist and are computed correctly
        aapl_res = next(x for x in results if x["symbol"] == "AAPL")
        msft_res = next(x for x in results if x["symbol"] == "MSFT")

        self.assertEqual(aapl_res["ai_score"], 90.0)
        self.assertEqual(msft_res["ai_score"], 30.0)

        # Final score = 0.5 * rule_score + 0.5 * ai_score
        self.assertAlmostEqual(aapl_res["final_score"], 0.5 * aapl_res["score"] + 0.5 * 90.0)
        self.assertAlmostEqual(msft_res["final_score"], 0.5 * msft_res["score"] + 0.5 * 30.0)

    @patch("app.services.scanner.settings")
    def test_save_and_load_latest_scan(self, mock_settings) -> None:
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as temp_dir:
            mock_settings.data_directory = temp_dir
            
            mock_results = [
                {"symbol": "AAPL", "score": 80.0},
                {"symbol": "MSFT", "score": 90.0}
            ]

            # Save results
            save_scan_results_to_disk(mock_results)

            # Check files created
            self.assertTrue((Path(temp_dir) / "AAPL.json").exists())
            self.assertTrue((Path(temp_dir) / "MSFT.json").exists())
            self.assertTrue((Path(temp_dir) / "latest_scan.json").exists())

            # Load results
            loaded = load_latest_scan()
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]["symbol"], "AAPL")
            self.assertEqual(loaded[1]["symbol"], "MSFT")


if __name__ == "__main__":
    unittest.main()
