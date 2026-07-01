import unittest
import pandas as pd
import numpy as np
from app.services.cpr import calculate_cpr


class CprCalculationsTests(unittest.TestCase):
    def test_adds_cpr_columns(self) -> None:
        df = pd.DataFrame(
            {
                "High": [100.0] * 10,
                "Low": [90.0] * 10,
                "Close": [95.0] * 10,
            }
        )
        result = calculate_cpr(df)

        self.assertIn("Pivot", result.columns)
        self.assertIn("TC", result.columns)
        self.assertIn("BC", result.columns)
        self.assertIn("CPR_Width", result.columns)
        self.assertIn("Narrow_CPR", result.columns)
        self.assertIn("Wide_CPR", result.columns)

        # The first row should have NaN for numerical CPR columns because there is no previous day
        self.assertTrue(pd.isna(result["Pivot"].iloc[0]))
        self.assertTrue(pd.isna(result["TC"].iloc[0]))
        self.assertTrue(pd.isna(result["BC"].iloc[0]))
        self.assertTrue(pd.isna(result["CPR_Width"].iloc[0]))
        self.assertFalse(result["Narrow_CPR"].iloc[0])
        self.assertFalse(result["Wide_CPR"].iloc[0])

    def test_does_not_modify_original_dataframe(self) -> None:
        df = pd.DataFrame(
            {
                "High": [10.0] * 5,
                "Low": [9.0] * 5,
                "Close": [9.5] * 5,
            }
        )
        original_columns = list(df.columns)

        calculate_cpr(df)

        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("Pivot", df.columns)

    def test_raises_value_error_if_columns_missing(self) -> None:
        # Missing High
        df1 = pd.DataFrame({"Low": [9.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_cpr(df1)

        # Missing Low
        df2 = pd.DataFrame({"High": [10.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_cpr(df2)

        # Missing Close
        df3 = pd.DataFrame({"High": [10.0], "Low": [9.0]})
        with self.assertRaises(ValueError):
            calculate_cpr(df3)

    def test_cpr_math_correctness(self) -> None:
        # Day 0: High=120, Low=100, Close=116
        # Day 1: High=130, Low=110, Close=120
        df = pd.DataFrame(
            {
                "High": [120.0, 130.0],
                "Low": [100.0, 110.0],
                "Close": [116.0, 120.0],
            }
        )
        result = calculate_cpr(df)

        # Day 1's CPR (index 1) should be based on Day 0's OHLC
        # Pivot = (120 + 100 + 116) / 3 = 112
        # BC_raw = (120 + 100) / 2 = 110
        # TC_raw = 2 * Pivot - BC_raw = 224 - 110 = 114
        # TC = max(114, 110) = 114
        # BC = min(114, 110) = 110
        # CPR_Width = 114 - 110 = 4

        self.assertAlmostEqual(result["Pivot"].iloc[1], 112.0)
        self.assertAlmostEqual(result["TC"].iloc[1], 114.0)
        self.assertAlmostEqual(result["BC"].iloc[1], 110.0)
        self.assertAlmostEqual(result["CPR_Width"].iloc[1], 4.0)

    def test_narrow_and_wide_cpr_logic(self) -> None:
        # Create a series of different CPR widths (e.g. 1 to 8)
        # To do this, let's create a DataFrame with 9 rows.
        # Row 0 values won't calculate a CPR.
        # Shifted values will determine the widths.
        # Widths: [1, 2, 3, 4, 5, 6, 7, 8]
        # Previous High - Previous Low will determine widths.
        # Let's verify by setting custom previous values.
        # To keep it simple:
        # Prev High = [100, 100.5, 101, 101.5, 102, 102.5, 103, 103.5, 104]
        # Prev Low  = [100,  99.5,  99,  98.5,  98,  97.5,  97,  96.5,  96]
        # Prev Close = [100] * 9
        # This gives raw BC = 100 for all.
        # Prev High + Prev Low is always 200, so BC = 100.
        # Prev High + Prev Low + Prev Close increases:
        # Row 0: 100 + 100 + 100 = 300 => Pivot = 100
        # Row 1: 100.5 + 99.5 + 100 = 300 => Pivot = 100
        # Wait, if Pivot = 100 and BC = 100, then TC = 100. Width is 0.
        # Let's adjust Close to make Pivot different and width change.
        # Let's make:
        # High = [110, 111, 112, 113, 114, 115, 116, 117, 118]
        # Low  = [90,  90,  90,  90,  90,  90,  90,  90,  90]
        # Close = [103, 106, 109, 112, 115, 118, 121, 124, 127]
        # Let's calculate:
        # Pivot = (High + Low + Close) / 3 = (200 + Close) / 3
        # BC_raw = (High + 90) / 2
        # TC_raw = 2 * Pivot - BC_raw
        # Let's verify that this creates increasing widths and tests Narrow/Wide boundaries.
        highs = [110.0, 111.0, 112.0, 113.0, 114.0, 115.0, 116.0, 117.0, 118.0]
        lows = [90.0] * 9
        closes = [103.0, 106.0, 109.0, 112.0, 115.0, 118.0, 121.0, 124.0, 127.0]

        df = pd.DataFrame({"High": highs, "Low": lows, "Close": closes})
        result = calculate_cpr(df)

        # There are 8 valid CPR widths (indices 1 to 8).
        # Since widths are distinct and sorted, the ranks will map linearly to percentiles.
        # bottom 25% (2 out of 8 values) will be Narrow_CPR.
        # top 25% (2 out of 8 values) will be Wide_CPR.
        narrow_count = result["Narrow_CPR"].sum()
        wide_count = result["Wide_CPR"].sum()

        self.assertEqual(narrow_count, 2)  # 12.5% and 25.0%
        self.assertEqual(wide_count, 3)    # 75.0%, 87.5%, and 100.0%


if __name__ == "__main__":
    unittest.main()
