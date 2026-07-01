import unittest
import pandas as pd
import numpy as np
from app.services.breakout_levels import calculate_breakout_levels


class BreakoutLevelsTests(unittest.TestCase):
    def test_adds_breakout_columns(self) -> None:
        df = pd.DataFrame(
            {
                "High": [100.0] * 5,
                "Close": [95.0] * 5,
            }
        )
        result = calculate_breakout_levels(df)

        self.assertIn("High_20", result.columns)
        self.assertIn("High_50", result.columns)
        self.assertIn("Breakout_Level_20", result.columns)
        self.assertIn("Breakout_Level_50", result.columns)
        self.assertIn("Distance_to_Breakout_20", result.columns)
        self.assertIn("Distance_to_Breakout_50", result.columns)
        self.assertIn("Breakout_Level", result.columns)
        self.assertIn("Distance_from_Breakout", result.columns)

        # First row Breakout_Level should be NaN due to shifting
        self.assertTrue(pd.isna(result["Breakout_Level_20"].iloc[0]))
        self.assertTrue(pd.isna(result["Distance_to_Breakout_20"].iloc[0]))

    def test_does_not_modify_original_dataframe(self) -> None:
        df = pd.DataFrame(
            {
                "High": [10.0] * 5,
                "Close": [9.5] * 5,
            }
        )
        original_columns = list(df.columns)

        calculate_breakout_levels(df)

        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("High_20", df.columns)

    def test_raises_value_error_if_columns_missing(self) -> None:
        # Missing High
        df1 = pd.DataFrame({"Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_breakout_levels(df1)

        # Missing Close
        df2 = pd.DataFrame({"High": [10.0]})
        with self.assertRaises(ValueError):
            calculate_breakout_levels(df2)

    def test_breakout_math_correctness(self) -> None:
        highs = [100.0, 110.0, 105.0, 108.0, 115.0]
        closes = [95.0, 105.0, 100.0, 107.0, 112.0]

        df = pd.DataFrame({"High": highs, "Close": closes})
        result = calculate_breakout_levels(df)

        # Since len(df) < 20, High_20 is the cumulative max (min_periods=1)
        # Highs:    100, 110, 105, 108, 115
        # High_20:  100, 110, 110, 110, 115
        # Breakout_Level_20 (shifted 1): NaN, 100, 110, 110, 110

        self.assertAlmostEqual(result["High_20"].iloc[0], 100.0)
        self.assertAlmostEqual(result["High_20"].iloc[1], 110.0)
        self.assertAlmostEqual(result["High_20"].iloc[4], 115.0)

        self.assertTrue(pd.isna(result["Breakout_Level_20"].iloc[0]))
        self.assertAlmostEqual(result["Breakout_Level_20"].iloc[1], 100.0)
        self.assertAlmostEqual(result["Breakout_Level_20"].iloc[4], 110.0)

        # Distance_to_Breakout_20:
        # Row 1: Breakout_Level_20 = 100.0, Close = 105.0
        # Distance = ((100.0 - 105.0) / 100.0) * 100 = -5.0% (Breakout!)
        self.assertAlmostEqual(result["Distance_to_Breakout_20"].iloc[1], -5.0)

        # Row 4: Breakout_Level_20 = 110.0, Close = 112.0
        # Distance = ((110.0 - 112.0) / 110.0) * 100 = -2.0 / 110.0 * 100 ≈ -1.81818%
        self.assertAlmostEqual(result["Distance_to_Breakout_20"].iloc[4], (-2.0 / 110.0) * 100)


if __name__ == "__main__":
    unittest.main()
