import unittest
from unittest.mock import patch, MagicMock
import pandas as pd
from app.services.backtester import run_historical_backtest


class BacktesterTests(unittest.TestCase):
    @patch("app.services.backtester.download_and_cache_daily_ohlcv")
    @patch("app.services.backtester.load_stock_universe")
    def test_run_historical_backtest_success(self, mock_load, mock_download) -> None:
        mock_load.return_value = ["TEST_STOCK"]

        # 50 rows of data to simulate history
        dates = pd.date_range(start="2026-01-01", periods=50)
        
        # We want to trigger a crossing signal:
        # Let's say at row 20, the score crosses above 70.
        # Breakout Score is calculated based on Close, EMA, Volume, ATR, CPR, RS.
        # To make it simple, we mock calculate_breakout_score so it returns a pre-populated DataFrame
        # where we control the Breakout_Score and Close/High/Low/ATR values.
        
        mock_df = pd.DataFrame(
            {
                "Open": [100.0] * 50,
                "High": [105.0] * 50,
                "Low": [95.0] * 50,
                "Close": [100.0] * 50,
                "Volume": [1000] * 50,
                "ATR14": [2.0] * 50,
                "Breakout_Score": [50.0] * 20 + [85.0] * 30  # Crossing at index 20
            },
            index=dates
        )
        
        # At day 20 (crossing day), close is 100.0.
        # ATR14 is 2.0. So SL is 100 - 2 * 2 = 96.0. TP is 100 + 4 * 2 = 108.0.
        # Let's simulate price action in the subsequent days:
        # Day 21 (first forward day): High=103.0, Low=99.0, Close=102.0
        # Day 22: High=105.0, Low=99.0, Close=104.0
        # Day 23: High=109.0 (TP hit!), Low=98.0, Close=108.0
        mock_df.loc[dates[21], "High"] = 103.0
        mock_df.loc[dates[21], "Low"] = 99.0
        mock_df.loc[dates[21], "Close"] = 102.0
        
        mock_df.loc[dates[22], "High"] = 105.0
        mock_df.loc[dates[22], "Low"] = 99.0
        mock_df.loc[dates[22], "Close"] = 104.0
        
        mock_df.loc[dates[23], "High"] = 109.0
        mock_df.loc[dates[23], "Low"] = 98.0
        mock_df.loc[dates[23], "Close"] = 108.0

        # yfinance mock returns: index_df first, then mock_df
        index_df = pd.DataFrame(
            {"Open": [100.0] * 50, "High": [105.0] * 50, "Low": [95.0] * 50, "Close": [100.0] * 50, "Volume": [1000] * 50},
            index=dates
        )
        mock_download.side_effect = [index_df, mock_df]

        # Patch calculate_breakout_score to just return the df unchanged
        with patch("app.services.backtester.calculate_breakout_score", return_value=(mock_df, {})):
            results = run_historical_backtest(score_threshold=70.0, hold_period=20)

        # Assertions
        self.assertEqual(results["status"], "success")
        self.assertEqual(results["summary"]["total_signals"], 1)
        self.assertEqual(results["summary"]["win_rate"], 100.0)
        self.assertEqual(results["summary"]["average_rr"], 2.0)  # TP target hit!
        
        # Verify individual signal details
        sig = results["signals"][0]
        self.assertEqual(sig["symbol"], "TEST_STOCK")
        self.assertEqual(sig["entry_price"], 100.0)
        self.assertEqual(sig["exit_price"], 108.0)
        self.assertTrue(sig["win"])
        self.assertEqual(sig["exit_reason"], "Target Hit (Day 3)")
        self.assertAlmostEqual(sig["max_dd"], -2.0)  # Low on day 23 was 98.0, so drop of 2%


if __name__ == "__main__":
    unittest.main()
