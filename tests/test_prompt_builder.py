import unittest
from app.services.prompt_builder import build_analysis_prompt


class PromptBuilderTests(unittest.TestCase):
    def test_build_analysis_prompt_structure(self) -> None:
        # Construct mock stock scan data
        mock_stock_data = {
            "symbol": "RELIANCE.NS",
            "close": 2450.0,
            "score": 75.0,
            "raw_score": 60,
            "max_raw_score": 80,
            "breakout_level": 2500.0,
            "distance_to_breakout": 2.0,
            "volume_ratio": 0.5,
            "rs_score": 4.5,
            "atr_percentile": 20.0,
            "market_structure": "Bullish",
            "candle_pattern": {
                "bullish": True,
                "bearish": False,
                "inside_bar": True,
                "outside_bar": False
            },
            "score_breakdown": {
                "EMA_alignment": {"score": 10, "detail": "EMA20 > EMA50 > EMA200"},
                "ATR_squeeze": {"score": 15, "detail": "ATR percentile is 20.0%"},
                "Near_breakout": {"score": 20, "detail": "Distance is 2.0%"},
                "Volume_contraction": {"score": 15, "detail": "Volume ratio is 0.5"},
                "Relative_Strength": {"score": 0, "detail": "RS Score is 4.5%"}
            }
        }

        prompt = build_analysis_prompt(mock_stock_data)

        # Assert prompt is not empty and has correct substrings
        self.assertIsNotNone(prompt)
        self.assertIn("RELIANCE.NS", prompt)
        self.assertIn("2450.0", prompt)
        self.assertIn("2500.0", prompt)
        self.assertIn("2.00%", prompt)
        self.assertIn("75.0%", prompt)
        self.assertIn("60/80", prompt)
        
        # Check that sections exist
        self.assertIn("### Stock Summary", prompt)
        self.assertIn("### Technical Feature Summary", prompt)
        self.assertIn("### Instructions for Analysis", prompt)
        self.assertIn("### Expected JSON Response Format", prompt)

        # Check subcomponents/rules details are outputted correctly
        self.assertIn("EMA20 > EMA50 > EMA200", prompt)
        self.assertIn("ATR percentile is 20.0%", prompt)
        self.assertIn("Volume ratio is 0.5", prompt)
        self.assertIn("Bullish: True", prompt)
        self.assertIn("Inside Bar: True", prompt)
        self.assertIn("verdict", prompt)
        self.assertIn("breakout_probability", prompt)
        self.assertIn("confidence_score", prompt)


if __name__ == "__main__":
    unittest.main()
