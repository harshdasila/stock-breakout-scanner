import unittest
import pandas as pd
import numpy as np
from app.services.candlestick import calculate_candlestick_patterns


class CandlestickPatternsTests(unittest.TestCase):
    def test_adds_candlestick_columns(self) -> None:
        df = pd.DataFrame(
            {
                "Open": [100.0] * 5,
                "High": [105.0] * 5,
                "Low": [95.0] * 5,
                "Close": [102.0] * 5,
            }
        )
        result, summary = calculate_candlestick_patterns(df)

        self.assertIn("Body_pct", result.columns)
        self.assertIn("Upper_wick_pct", result.columns)
        self.assertIn("Lower_wick_pct", result.columns)
        self.assertIn("Bullish", result.columns)
        self.assertIn("Bearish", result.columns)
        self.assertIn("Inside_bar", result.columns)
        self.assertIn("Outside_bar", result.columns)
        self.assertIsInstance(summary, dict)

    def test_does_not_modify_original_dataframe(self) -> None:
        df = pd.DataFrame(
            {
                "Open": [10.0] * 5,
                "High": [11.0] * 5,
                "Low": [9.0] * 5,
                "Close": [10.5] * 5,
            }
        )
        original_columns = list(df.columns)

        calculate_candlestick_patterns(df)

        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("Body_pct", df.columns)

    def test_raises_value_error_if_columns_missing(self) -> None:
        # Missing Open
        df1 = pd.DataFrame({"High": [10.0], "Low": [9.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_candlestick_patterns(df1)

        # Missing High
        df2 = pd.DataFrame({"Open": [10.0], "Low": [9.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_candlestick_patterns(df2)

        # Missing Low
        df3 = pd.DataFrame({"Open": [10.0], "High": [11.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_candlestick_patterns(df3)

        # Missing Close
        df4 = pd.DataFrame({"Open": [10.0], "High": [11.0], "Low": [9.0]})
        with self.assertRaises(ValueError):
            calculate_candlestick_patterns(df4)

    def test_candlestick_math_correctness(self) -> None:
        # Day 0: Open=100, High=105, Low=95, Close=102
        # - Range = 10.0
        # - Body = |102 - 100| = 2.0 (20%)
        # - Body top = 102
        # - Body bottom = 100
        # - Upper wick = 105 - 102 = 3.0 (30%)
        # - Lower wick = 100 - 95 = 5.0 (50%)
        # - Bullish = True, Bearish = False
        # - Inside_bar = False, Outside_bar = False
        #
        # Day 1: Open=101, High=103, Low=98, Close=99
        # - Range = 5.0
        # - Body = |99 - 101| = 2.0 (40%)
        # - Body top = 101
        # - Body bottom = 99
        # - Upper wick = 103 - 101 = 2.0 (40%)
        # - Lower wick = 99 - 98 = 1.0 (20%)
        # - Bullish = False, Bearish = True
        # - Inside_bar = True (103 <= 105 and 98 >= 95)
        # - Outside_bar = False

        df = pd.DataFrame(
            {
                "Open": [100.0, 101.0],
                "High": [105.0, 103.0],
                "Low": [95.0, 98.0],
                "Close": [102.0, 99.0],
            }
        )
        result, summary = calculate_candlestick_patterns(df)

        # Day 0
        self.assertAlmostEqual(result["Body_pct"].iloc[0], 20.0)
        self.assertAlmostEqual(result["Upper_wick_pct"].iloc[0], 30.0)
        self.assertAlmostEqual(result["Lower_wick_pct"].iloc[0], 50.0)
        self.assertTrue(result["Bullish"].iloc[0])
        self.assertFalse(result["Bearish"].iloc[0])
        self.assertFalse(result["Inside_bar"].iloc[0])
        self.assertFalse(result["Outside_bar"].iloc[0])

        # Day 1 (Latest Candle)
        self.assertAlmostEqual(result["Body_pct"].iloc[1], 40.0)
        self.assertAlmostEqual(result["Upper_wick_pct"].iloc[1], 40.0)
        self.assertAlmostEqual(result["Lower_wick_pct"].iloc[1], 20.0)
        self.assertFalse(result["Bullish"].iloc[1])
        self.assertTrue(result["Bearish"].iloc[1])
        self.assertTrue(result["Inside_bar"].iloc[1])
        self.assertFalse(result["Outside_bar"].iloc[1])

        # Verify Summary (representing latest candle)
        self.assertAlmostEqual(summary["body_pct"], 40.0)
        self.assertAlmostEqual(summary["upper_wick_pct"], 40.0)
        self.assertAlmostEqual(summary["lower_wick_pct"], 20.0)
        self.assertFalse(summary["bullish"])
        self.assertTrue(summary["bearish"])
        self.assertTrue(summary["inside_bar"])
        self.assertFalse(summary["outside_bar"])


if __name__ == "__main__":
    unittest.main()
