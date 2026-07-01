import unittest
import pandas as pd
import numpy as np
from app.services.structure import calculate_market_structure


class MarketStructureTests(unittest.TestCase):
    def test_adds_structure_columns(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=10)
        df = pd.DataFrame(
            {
                "High": [100.0] * 10,
                "Low": [90.0] * 10,
            },
            index=dates
        )
        result, summary = calculate_market_structure(df, window=2)

        self.assertIn("Swing_High", result.columns)
        self.assertIn("Swing_Low", result.columns)
        self.assertIn("Structure_High", result.columns)
        self.assertIn("Structure_Low", result.columns)
        self.assertIsInstance(summary, dict)

    def test_does_not_modify_original_dataframe(self) -> None:
        df = pd.DataFrame(
            {
                "High": [10.0] * 5,
                "Low": [9.0] * 5,
            }
        )
        original_columns = list(df.columns)

        calculate_market_structure(df, window=1)

        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("Swing_High", df.columns)

    def test_raises_value_error_if_columns_missing(self) -> None:
        # Missing High
        df1 = pd.DataFrame({"Low": [9.0]})
        with self.assertRaises(ValueError):
            calculate_market_structure(df1)

        # Missing Low
        df2 = pd.DataFrame({"High": [10.0]})
        with self.assertRaises(ValueError):
            calculate_market_structure(df2)

    def test_structure_math_correctness(self) -> None:
        # Highs: [100.0, 105.0, 100.0, 90.0, 95.0, 90.0, 85.0, 110.0, 85.0]
        # Lows:  [95.0,  98.0,  95.0,  85.0, 88.0, 85.0, 80.0, 100.0, 80.0]
        # Window = 1
        # Peaks (Swing Highs):
        # Index 1 (105.0) - First High
        # Index 4 (95.0)  - LH (since 95.0 < 105.0)
        # Index 7 (110.0) - HH (since 110.0 > 95.0)
        #
        # Troughs (Swing Lows):
        # Index 3 (85.0)  - First Low (since it's lower than 95.0 and 88.0)
        # Index 6 (80.0)  - LL (since 80.0 < 85.0)

        highs = [100.0, 105.0, 100.0, 90.0, 95.0, 90.0, 85.0, 110.0, 85.0]
        lows = [95.0, 98.0, 95.0, 85.0, 88.0, 85.0, 80.0, 100.0, 80.0]

        df = pd.DataFrame({"High": highs, "Low": lows})
        result, summary = calculate_market_structure(df, window=1)

        # Verify Swing Highs
        self.assertAlmostEqual(result["Swing_High"].iloc[1], 105.0)
        self.assertEqual(result["Structure_High"].iloc[1], "First High")

        self.assertAlmostEqual(result["Swing_High"].iloc[4], 95.0)
        self.assertEqual(result["Structure_High"].iloc[4], "LH")

        self.assertAlmostEqual(result["Swing_High"].iloc[7], 110.0)
        self.assertEqual(result["Structure_High"].iloc[7], "HH")

        # Verify Swing Lows
        self.assertAlmostEqual(result["Swing_Low"].iloc[3], 85.0)
        self.assertEqual(result["Structure_Low"].iloc[3], "First Low")

        self.assertAlmostEqual(result["Swing_Low"].iloc[6], 80.0)
        self.assertEqual(result["Structure_Low"].iloc[6], "LL")

        # Verify Summary Output
        self.assertEqual(summary["last_swing_high_price"], 110.0)
        self.assertEqual(summary["last_swing_high_type"], "HH")
        self.assertEqual(summary["last_swing_low_price"], 80.0)
        self.assertEqual(summary["last_swing_low_type"], "LL")
        # mixed structures (HH and LL) -> Consolidating
        self.assertEqual(summary["market_structure"], "Consolidating")


if __name__ == "__main__":
    unittest.main()
