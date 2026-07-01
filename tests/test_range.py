import unittest
import pandas as pd
import numpy as np
from app.services.range import calculate_range_indicators


class RangeIndicatorsTests(unittest.TestCase):
    def test_adds_range_columns(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=10)
        df = pd.DataFrame(
            {
                "High": [100.0] * 10,
                "Low": [90.0] * 10,
                "Close": [95.0] * 10,
            },
            index=dates
        )
        result = calculate_range_indicators(df)

        self.assertIn("Highest_high", result.columns)
        self.assertIn("Lowest_low", result.columns)
        self.assertIn("Range_pct", result.columns)
        self.assertIn("Days_inside_range", result.columns)
        self.assertIn("Compression_score", result.columns)

    def test_does_not_modify_original_dataframe(self) -> None:
        df = pd.DataFrame(
            {
                "High": [10.0] * 5,
                "Low": [9.0] * 5,
                "Close": [9.5] * 5,
            }
        )
        original_columns = list(df.columns)

        calculate_range_indicators(df)

        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("Highest_high", df.columns)

    def test_raises_value_error_if_columns_missing(self) -> None:
        # Missing High
        df1 = pd.DataFrame({"Low": [9.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_range_indicators(df1)

        # Missing Low
        df2 = pd.DataFrame({"High": [10.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_range_indicators(df2)

        # Missing Close
        df3 = pd.DataFrame({"High": [10.0], "Low": [9.0]})
        with self.assertRaises(ValueError):
            calculate_range_indicators(df3)

    def test_range_math_correctness(self) -> None:
        # Highs: 10, 12, 11, 15
        # Lows: 9, 8, 9, 7
        df = pd.DataFrame(
            {
                "High": [10.0, 12.0, 11.0, 15.0],
                "Low": [9.0, 8.0, 9.0, 7.0],
                "Close": [9.5, 10.0, 10.0, 11.0],
            }
        )
        result = calculate_range_indicators(df, period=3)

        # Highest_high (period 3):
        # Row 0: max(10) = 10
        # Row 1: max(10, 12) = 12
        # Row 2: max(10, 12, 11) = 12
        # Row 3: max(12, 11, 15) = 15
        self.assertAlmostEqual(result["Highest_high"].iloc[0], 10.0)
        self.assertAlmostEqual(result["Highest_high"].iloc[1], 12.0)
        self.assertAlmostEqual(result["Highest_high"].iloc[2], 12.0)
        self.assertAlmostEqual(result["Highest_high"].iloc[3], 15.0)

        # Lowest_low (period 3):
        # Row 0: min(9) = 9
        # Row 1: min(9, 8) = 8
        # Row 2: min(9, 8, 9) = 8
        # Row 3: min(8, 9, 7) = 7
        self.assertAlmostEqual(result["Lowest_low"].iloc[0], 9.0)
        self.assertAlmostEqual(result["Lowest_low"].iloc[1], 8.0)
        self.assertAlmostEqual(result["Lowest_low"].iloc[2], 8.0)
        self.assertAlmostEqual(result["Lowest_low"].iloc[3], 7.0)

        # Range_pct = ((Highest_high - Lowest_low) / Lowest_low) * 100
        # Row 2: ((12 - 8) / 8) * 100 = 50.0%
        # Row 3: ((15 - 7) / 7) * 100 = 114.2857%
        self.assertAlmostEqual(result["Range_pct"].iloc[2], 50.0)
        self.assertAlmostEqual(result["Range_pct"].iloc[3], (8.0 / 7.0) * 100)

    def test_days_inside_range_logic(self) -> None:
        # Day 0: High=100, Low=90 (Mother Bar 0)
        # Day 1: High=95, Low=92 (Inside bar: inside Day 0) -> days_inside = 1
        # Day 2: High=93, Low=93 (Inside bar: inside Day 1 and Day 0) -> days_inside = 2
        # Day 3: High=105, Low=91 (Breaks out of Day 0 High: Mother Bar 1) -> days_inside = 0
        # Day 4: High=102, Low=95 (Inside bar: inside Day 3) -> days_inside = 1
        df = pd.DataFrame(
            {
                "High": [100.0, 95.0, 93.0, 105.0, 102.0],
                "Low": [90.0, 92.0, 93.0, 91.0, 95.0],
                "Close": [95.0, 94.0, 93.0, 100.0, 99.0],
            }
        )
        result = calculate_range_indicators(df)

        self.assertEqual(result["Days_inside_range"].iloc[0], 0)
        self.assertEqual(result["Days_inside_range"].iloc[1], 1)
        self.assertEqual(result["Days_inside_range"].iloc[2], 2)
        self.assertEqual(result["Days_inside_range"].iloc[3], 0)
        self.assertEqual(result["Days_inside_range"].iloc[4], 1)


if __name__ == "__main__":
    unittest.main()
