import unittest
import pandas as pd
import numpy as np
from app.services.relative_strength import calculate_relative_strength, calculate_universe_ranks


class RelativeStrengthTests(unittest.TestCase):
    def test_adds_rs_score_column(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=10)
        stock_df = pd.DataFrame({"Close": [100.0 + i for i in range(10)]}, index=dates)
        index_df = pd.DataFrame({"Close": [100.0] * 10}, index=dates)

        result = calculate_relative_strength(stock_df, index_df, period=2)

        self.assertIn("RS_Score", result.columns)
        self.assertTrue(result["RS_Score"].iloc[0:2].isna().all())
        self.assertFalse(result["RS_Score"].iloc[2:].isna().any())

    def test_does_not_modify_original_dataframe(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=5)
        stock_df = pd.DataFrame({"Close": [10.0] * 5}, index=dates)
        index_df = pd.DataFrame({"Close": [10.0] * 5}, index=dates)
        original_columns = list(stock_df.columns)

        calculate_relative_strength(stock_df, index_df, period=2)

        self.assertEqual(list(stock_df.columns), original_columns)
        self.assertNotIn("RS_Score", stock_df.columns)

    def test_raises_value_error_if_close_missing(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=2)
        df_valid = pd.DataFrame({"Close": [10.0, 11.0]}, index=dates)
        df_invalid = pd.DataFrame({"Volume": [1000, 1100]}, index=dates)

        # Missing close in stock
        with self.assertRaises(ValueError):
            calculate_relative_strength(df_invalid, df_valid)

        # Missing close in index
        with self.assertRaises(ValueError):
            calculate_relative_strength(df_valid, df_invalid)

    def test_rs_score_math_correctness(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=2)
        stock_df = pd.DataFrame({"Close": [100.0, 110.0]}, index=dates)  # +10% return
        index_df = pd.DataFrame({"Close": [100.0, 105.0]}, index=dates)  # +5% return

        result = calculate_relative_strength(stock_df, index_df, period=1)

        # return_stock = 110/100 = 1.1
        # return_index = 105/100 = 1.05
        # RS_Score = (1.1 / 1.05 - 1) * 100 = (1.1 - 1.05)/1.05 * 100 = 5 / 1.05 ≈ 4.76190476
        self.assertAlmostEqual(result["RS_Score"].iloc[1], (1.1 / 1.05 - 1) * 100)

    def test_calculate_universe_ranks(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=3)

        # Create 3 stocks
        df_a = pd.DataFrame({"Close": [100.0, 100.0, 100.0], "RS_Score": [10.0, 5.0, 15.0]}, index=dates)
        df_b = pd.DataFrame({"Close": [100.0, 100.0, 100.0], "RS_Score": [20.0, 2.0, 10.0]}, index=dates)
        df_c = pd.DataFrame({"Close": [100.0, 100.0, 100.0], "RS_Score": [5.0, 10.0, 20.0]}, index=dates)

        universe = {"A": df_a, "B": df_b, "C": df_c}
        ranked_universe = calculate_universe_ranks(universe)

        # Assert rank column added
        for df in ranked_universe.values():
            self.assertIn("RS_Rank", df.columns)

        # Ranks at index 0 (Day 1): RS_Scores: A=10 (rank 2), B=20 (rank 1), C=5 (rank 3)
        self.assertEqual(ranked_universe["B"]["RS_Rank"].iloc[0], 1)
        self.assertEqual(ranked_universe["A"]["RS_Rank"].iloc[0], 2)
        self.assertEqual(ranked_universe["C"]["RS_Rank"].iloc[0], 3)

        # Ranks at index 1 (Day 2): RS_Scores: A=5 (rank 2), B=2 (rank 3), C=10 (rank 1)
        self.assertEqual(ranked_universe["C"]["RS_Rank"].iloc[1], 1)
        self.assertEqual(ranked_universe["A"]["RS_Rank"].iloc[1], 2)
        self.assertEqual(ranked_universe["B"]["RS_Rank"].iloc[1], 3)

        # Ranks at index 2 (Day 3): RS_Scores: A=15 (rank 2), B=10 (rank 3), C=20 (rank 1)
        self.assertEqual(ranked_universe["C"]["RS_Rank"].iloc[2], 1)
        self.assertEqual(ranked_universe["A"]["RS_Rank"].iloc[2], 2)
        self.assertEqual(ranked_universe["B"]["RS_Rank"].iloc[2], 3)

        # Ensure original DataFrames in 'universe' were not modified
        self.assertNotIn("RS_Rank", df_a.columns)
        self.assertNotIn("RS_Rank", df_b.columns)
        self.assertNotIn("RS_Rank", df_c.columns)


if __name__ == "__main__":
    unittest.main()
