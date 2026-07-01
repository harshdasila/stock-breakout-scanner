import unittest
import pandas as pd
import numpy as np
from app.services.ema import calculate_ema


class EmaCalculationsTests(unittest.TestCase):
    def test_adds_ema_columns(self) -> None:
        # Create a mock dataframe with Close prices
        dates = pd.date_range(start="2026-01-01", periods=10)
        df = pd.DataFrame(
            {"Open": [10.0] * 10, "Close": [10.0, 11.0, 12.0, 11.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]},
            index=dates
        )

        result = calculate_ema(df)

        # Check new columns exist
        self.assertIn("EMA20", result.columns)
        self.assertIn("EMA50", result.columns)
        self.assertIn("EMA200", result.columns)

        # Check existing columns are preserved
        self.assertIn("Open", result.columns)
        self.assertIn("Close", result.columns)

    def test_does_not_modify_original_dataframe(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=5)
        df = pd.DataFrame(
            {"Close": [10.0, 11.0, 12.0, 13.0, 14.0]},
            index=dates
        )
        original_columns = list(df.columns)

        calculate_ema(df)

        # Ensure original dataframe is untouched
        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("EMA20", df.columns)

    def test_raises_value_error_if_close_missing(self) -> None:
        df = pd.DataFrame({"Open": [10.0, 11.0]})
        with self.assertRaises(ValueError) as context:
            calculate_ema(df)
        self.assertIn("must contain a 'Close' column", str(context.exception))

    def test_ema_math_correctness(self) -> None:
        # For a constant series, EMA should eventually converge to that value
        # Or we can verify with manual formula calculation
        # EMA_today = Close_today * multiplier + EMA_yesterday * (1 - multiplier)
        # where multiplier = 2 / (span + 1)
        close_prices = [10.0, 20.0, 30.0]
        df = pd.DataFrame({"Close": close_prices})

        result = calculate_ema(df)

        # Verify EMA20 math
        # Span = 20 => multiplier = 2 / 21
        # Row 0: EMA is initialized to the first value in pandas' default ewm(adjust=False)
        # i.e. EMA20_0 = 10.0
        # Row 1: EMA20_1 = 20.0 * (2/21) + 10.0 * (1 - 2/21) = 20 * (2/21) + 10 * (19/21) = 40/21 + 190/21 = 230/21 ≈ 10.95238
        # Row 2: EMA20_2 = 30.0 * (2/21) + (230/21) * (19/21) = 60/21 + 4370/441 = 1260/441 + 4370/441 = 5630/441 ≈ 12.7664397

        expected_ema20_0 = 10.0
        expected_ema20_1 = 20.0 * (2/21) + 10.0 * (1 - 2/21)
        expected_ema20_2 = 30.0 * (2/21) + expected_ema20_1 * (1 - 2/21)

        self.assertAlmostEqual(result["EMA20"].iloc[0], expected_ema20_0)
        self.assertAlmostEqual(result["EMA20"].iloc[1], expected_ema20_1)
        self.assertAlmostEqual(result["EMA20"].iloc[2], expected_ema20_2)


if __name__ == "__main__":
    unittest.main()
