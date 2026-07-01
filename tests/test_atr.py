import unittest
import pandas as pd
import numpy as np
from app.services.atr import calculate_atr


class AtrCalculationsTests(unittest.TestCase):
    def test_adds_atr_columns(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=20)
        df = pd.DataFrame(
            {
                "High": [105.0] * 20,
                "Low": [95.0] * 20,
                "Close": [100.0] * 20,
            },
            index=dates
        )

        result = calculate_atr(df)

        self.assertIn("ATR14", result.columns)
        self.assertIn("ATR%", result.columns)
        self.assertIn("ATR_percentile", result.columns)

        # First 13 elements should be NaN (since period is 14)
        self.assertTrue(result["ATR14"].iloc[0:13].isna().all())
        self.assertFalse(result["ATR14"].iloc[13:].isna().any())

    def test_does_not_modify_original_dataframe(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=5)
        df = pd.DataFrame(
            {
                "High": [10.0] * 5,
                "Low": [9.0] * 5,
                "Close": [9.5] * 5,
            },
            index=dates
        )
        original_columns = list(df.columns)

        calculate_atr(df)

        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("ATR14", df.columns)

    def test_raises_value_error_if_columns_missing(self) -> None:
        # Missing High
        df1 = pd.DataFrame({"Low": [9.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_atr(df1)

        # Missing Low
        df2 = pd.DataFrame({"High": [10.0], "Close": [9.5]})
        with self.assertRaises(ValueError):
            calculate_atr(df2)

        # Missing Close
        df3 = pd.DataFrame({"High": [10.0], "Low": [9.0]})
        with self.assertRaises(ValueError):
            calculate_atr(df3)

    def test_atr_math_correctness(self) -> None:
        # Create a series with a constant range of 10.0 and no price gaps (Close_t-1 matches High/Low boundaries)
        # So TR should be exactly 10.0 for all days.
        # Thus ATR14 should be exactly 10.0 for all valid days.
        dates = pd.date_range(start="2026-01-01", periods=16)
        df = pd.DataFrame(
            {
                "High": [110.0] * 16,
                "Low": [100.0] * 16,
                "Close": [105.0] * 16,
            },
            index=dates
        )

        result = calculate_atr(df)

        # ATR14 should be 10.0
        self.assertAlmostEqual(result["ATR14"].iloc[13], 10.0)
        self.assertAlmostEqual(result["ATR14"].iloc[14], 10.0)
        self.assertAlmostEqual(result["ATR14"].iloc[15], 10.0)

        # ATR% should be (ATR14 / Close) * 100 = (10 / 105) * 100 ≈ 9.5238
        self.assertAlmostEqual(result["ATR%"].iloc[13], (10.0 / 105.0) * 100)

        # Test percentile calculation. Since all valid ATRs are 10.0, they should be ranked relative to each other.
        # With pandas default rank(pct=True, method='average'), 3 identical values will each receive the average rank of 2/3 (66.67%).
        self.assertAlmostEqual(result["ATR_percentile"].iloc[13], (2.0 / 3.0) * 100)

    def test_atr_percentile_ranking(self) -> None:
        # Create a series where ATR is increasing.
        # To do this, let's increase the range (High - Low) gradually.
        # This will make the TR and ATR grow.
        dates = pd.date_range(start="2026-01-01", periods=17)
        highs = [100.0 + i for i in range(17)]
        lows = [100.0] * 17
        closes = [100.0] * 17  # Keep close constant for simplicity

        df = pd.DataFrame({"High": highs, "Low": lows, "Close": closes}, index=dates)
        result = calculate_atr(df)

        # The non-nan elements of ATR14 are at index 13, 14, 15, 16.
        # Since High-Low is increasing, the TR values are increasing, so the ATR values must be increasing.
        # Therefore, the ranks should be increasing.
        valid_percentiles = result["ATR_percentile"].iloc[13:].tolist()
        self.assertTrue(valid_percentiles[0] < valid_percentiles[1] < valid_percentiles[2] < valid_percentiles[3])
        self.assertAlmostEqual(valid_percentiles[-1], 100.0)  # The highest one should be the 100th percentile


if __name__ == "__main__":
    unittest.main()
