import unittest
import pandas as pd
import numpy as np
from app.services.scoring import calculate_breakout_score


class BreakoutScoringTests(unittest.TestCase):
    def test_adds_scoring_columns_and_returns_summary(self) -> None:
        # Pre-populate required columns to avoid executing full indicator services in this test
        dates = pd.date_range(start="2026-01-01", periods=5)
        df = pd.DataFrame(
            {
                "EMA20": [105.0] * 5,
                "EMA50": [102.0] * 5,
                "EMA200": [100.0] * 5,
                "ATR_percentile": [25.0] * 5,
                "Distance_from_Breakout": [2.0] * 5,
                "Volume_ratio": [0.5] * 5,
                "RS_Score": [5.0] * 5,
                "Close": [100.0] * 5,  # just in case
            },
            index=dates
        )

        result, summary = calculate_breakout_score(df)

        self.assertIn("Score", result.columns)
        self.assertIn("Raw_Score", result.columns)
        self.assertIn("Score_EMA_alignment", result.columns)
        self.assertIn("Score_ATR_squeeze", result.columns)
        self.assertIn("Score_Near_breakout", result.columns)
        self.assertIn("Score_Volume_contraction", result.columns)
        self.assertIn("Score_Relative_Strength", result.columns)

        self.assertEqual(summary["raw_score"], 80)
        self.assertEqual(summary["score"], 100.0)

    def test_does_not_modify_original_dataframe(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=2)
        df = pd.DataFrame(
            {
                "EMA20": [10.0, 10.0],
                "EMA50": [10.0, 10.0],
                "EMA200": [10.0, 10.0],
                "ATR_percentile": [50.0, 50.0],
                "Distance_from_Breakout": [10.0, 10.0],
                "Volume_ratio": [1.0, 1.0],
                "RS_Score": [-5.0, -5.0],
            },
            index=dates
        )
        original_columns = list(df.columns)

        calculate_breakout_score(df)

        self.assertEqual(list(df.columns), original_columns)
        self.assertNotIn("Score", df.columns)

    def test_raises_value_error_if_index_df_missing_and_rs_score_not_present(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=2)
        df = pd.DataFrame(
            {
                "EMA20": [10.0, 10.0],
                "EMA50": [10.0, 10.0],
                "EMA200": [10.0, 10.0],
                "ATR_percentile": [50.0, 50.0],
                "Distance_from_Breakout": [10.0, 10.0],
                "Volume_ratio": [1.0, 1.0],
                # No RS_Score
            },
            index=dates
        )

        with self.assertRaises(ValueError):
            calculate_breakout_score(df, index_df=None)

    def test_scoring_math_correctness(self) -> None:
        dates = pd.date_range(start="2026-01-01", periods=2)
        
        # Row 0: All conditions met (10 + 15 + 20 + 15 + 20 = 80 pts / 100%)
        # Row 1: No conditions met (0 pts / 0%)
        df = pd.DataFrame(
            {
                "EMA20": [105.0, 100.0],
                "EMA50": [102.0, 102.0],
                "EMA200": [100.0, 105.0],
                "ATR_percentile": [25.0, 50.0],
                "Distance_from_Breakout": [2.0, 5.0],
                "Volume_ratio": [0.5, 1.2],
                "RS_Score": [5.0, -2.0],
            },
            index=dates
        )

        result, summary = calculate_breakout_score(df)

        # Row 0 values
        self.assertEqual(result["Raw_Score"].iloc[0], 80)
        self.assertEqual(result["Score"].iloc[0], 100.0)

        # Row 1 values (Latest Row)
        self.assertEqual(result["Raw_Score"].iloc[1], 0)
        self.assertEqual(result["Score"].iloc[1], 0.0)

        # Summary values (for latest row)
        self.assertEqual(summary["raw_score"], 0)
        self.assertEqual(summary["score"], 0.0)
        self.assertFalse(summary["breakdown"]["EMA_alignment"]["condition_met"])
        self.assertFalse(summary["breakdown"]["ATR_squeeze"]["condition_met"])
        self.assertFalse(summary["breakdown"]["Near_breakout"]["condition_met"])
        self.assertFalse(summary["breakdown"]["Volume_contraction"]["condition_met"])
        self.assertFalse(summary["breakdown"]["Relative_Strength"]["condition_met"])


if __name__ == "__main__":
    unittest.main()
