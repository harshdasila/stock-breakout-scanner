import unittest
import pandas as pd
import numpy as np
from app.services.volume import calculate_volume_indicators


class VolumeIndicatorsTests(unittest.TestCase):
    def test_adds_volume_indicator_columns(self) -> None:
        df = pd.DataFrame({"Volume": [1000] * 25})
        result = calculate_volume_indicators(df)

        self.assertIn("Volume_MA20", result.columns)
        self.assertIn("Volume_ratio", result.columns)
        self.assertIn("Volume_dryup_score", result.columns)
        self.assertIn("Volume_expansion_score", result.columns)

    def test_does_not_modify_original_dataframe(self) -> None:
        df = pd.DataFrame({"Volume": [1000] * 5})
        original_columns = list(df.columns)

        calculate_volume_indicators(df)

        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("Volume_MA20", df.columns)

    def test_raises_value_error_if_volume_column_missing(self) -> None:
        df = pd.DataFrame({"Close": [10.0, 11.0]})
        with self.assertRaises(ValueError):
            calculate_volume_indicators(df)

    def test_indicator_math_correctness(self) -> None:
        # Create a series where we have exactly 20 days of volume = 1000
        # Then Day 21 (index 20) is:
        # Case A: Volume = 500 (dry-up)
        # Case B: Volume = 2500 (expansion)
        volumes = [1000] * 20
        df_base = pd.DataFrame({"Volume": volumes})

        # Test Case A: Dry-up
        df_dryup = pd.concat([df_base, pd.DataFrame({"Volume": [500]})], ignore_index=True)
        res_dryup = calculate_volume_indicators(df_dryup)

        # Index 20 (Day 21)
        # MA20 is average of indices 1 to 20: (19 * 1000 + 500) / 20 = 19500 / 20 = 975
        self.assertAlmostEqual(res_dryup["Volume_MA20"].iloc[20], 975.0)
        # Volume Ratio = 500 / 975 ≈ 0.51282
        self.assertAlmostEqual(res_dryup["Volume_ratio"].iloc[20], 500.0 / 975.0)
        # Dry-up score = (1 - 500/975) * 100 = (475/975) * 100 ≈ 48.7179
        self.assertAlmostEqual(res_dryup["Volume_dryup_score"].iloc[20], (475.0 / 975.0) * 100)
        # Expansion score should be 0
        self.assertAlmostEqual(res_dryup["Volume_expansion_score"].iloc[20], 0.0)

        # Test Case B: Expansion
        df_expansion = pd.concat([df_base, pd.DataFrame({"Volume": [2500]})], ignore_index=True)
        res_expansion = calculate_volume_indicators(df_expansion)

        # Index 20 (Day 21)
        # MA20 is average of indices 1 to 20: (19 * 1000 + 2500) / 20 = 21500 / 20 = 1075
        self.assertAlmostEqual(res_expansion["Volume_MA20"].iloc[20], 1075.0)
        # Volume Ratio = 2500 / 1075 ≈ 2.32558
        self.assertAlmostEqual(res_expansion["Volume_ratio"].iloc[20], 2500.0 / 1075.0)
        # Dry-up score should be 0
        self.assertAlmostEqual(res_expansion["Volume_dryup_score"].iloc[20], 0.0)
        # Expansion score = (2500/1075 - 1) * 100 = (1425/1075) * 100 ≈ 132.558
        self.assertAlmostEqual(res_expansion["Volume_expansion_score"].iloc[20], (1425.0 / 1075.0) * 100)


if __name__ == "__main__":
    unittest.main()
