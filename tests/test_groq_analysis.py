import unittest
from unittest.mock import patch, MagicMock
import httpx
from app.services.groq_analysis import (
    analyze_stock_with_groq,
    GroqConfigurationError,
    GroqAnalysisError
)


class GroqAnalysisTests(unittest.TestCase):
    @patch("app.services.groq_analysis.settings")
    def test_raises_config_error_if_key_missing(self, mock_settings) -> None:
        mock_settings.groq_api_key = ""
        mock_settings.groq_model = "llama3-8b-8192"

        with self.assertRaises(GroqConfigurationError):
            analyze_stock_with_groq({"symbol": "AAPL"})

    @patch("app.services.groq_analysis.settings")
    @patch("app.services.groq_analysis.httpx.Client")
    def test_successful_analysis(self, mock_client_cls, mock_settings) -> None:
        mock_settings.groq_api_key = "test_key"
        mock_settings.groq_model = "llama-3.3-70b-versatile"

        # Mock the client post response
        mock_response = MagicMock()
        mock_response.status_code = 200
        
        # Valid expected response JSON format in choice message content
        choices_content = {
            "verdict": "BULLISH",
            "breakout_probability": "HIGH",
            "confidence_score": 90,
            "analysis_summary": "Solid double bottom with volume expansion.",
            "key_catalysts": ["EMA alignment", "Volume ratio at 2.5"],
            "risk_factors": ["Market macro downturn"]
        }
        
        import json
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(choices_content)
                    }
                }
            ]
        }
        
        mock_client = MagicMock()
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value.__enter__.return_value = mock_client

        stock_data = {
            "symbol": "AAPL",
            "close": 150.0,
            "score": 80.0,
            "raw_score": 64,
            "max_raw_score": 80,
            "breakout_level": 148.0,
            "distance_to_breakout": -1.35,
            "volume_ratio": 2.5,
            "rs_score": 5.0,
            "atr_percentile": 20.0,
            "market_structure": "Bullish",
            "candle_pattern": {"bullish": True, "bearish": False, "inside_bar": False, "outside_bar": False},
            "score_breakdown": {}
        }

        result = analyze_stock_with_groq(stock_data)

        self.assertEqual(result["verdict"], "BULLISH")
        self.assertEqual(result["confidence_score"], 90)
        self.assertEqual(result["breakout_probability"], "HIGH")
        mock_client.post.assert_called_once()

    @patch("app.services.groq_analysis.time.sleep")
    @patch("app.services.groq_analysis.settings")
    @patch("app.services.groq_analysis.httpx.Client")
    def test_retries_on_rate_limit_and_succeeds(
        self, mock_client_cls, mock_settings, mock_sleep
    ) -> None:
        mock_settings.groq_api_key = "test_key"
        mock_settings.groq_model = "llama-3.3-70b-versatile"

        # Mock rate limit response first, then successful response
        mock_response_limit = MagicMock()
        mock_response_limit.status_code = 429
        mock_response_limit.headers = {"retry-after": "5"}

        mock_response_ok = MagicMock()
        mock_response_ok.status_code = 200
        choices_content = {
            "verdict": "NEUTRAL",
            "breakout_probability": "LOW",
            "confidence_score": 40,
            "analysis_summary": "Range bound.",
            "key_catalysts": ["Consolidation"],
            "risk_factors": ["None"]
        }
        import json
        mock_response_ok.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(choices_content)
                    }
                }
            ]
        }

        mock_client = MagicMock()
        mock_client.post.side_effect = [mock_response_limit, mock_response_ok]
        mock_client_cls.return_value.__enter__.return_value = mock_client

        stock_data = {"symbol": "AAPL", "close": 150.0}

        result = analyze_stock_with_groq(stock_data, retries=2)

        self.assertEqual(result["verdict"], "NEUTRAL")
        self.assertEqual(mock_client.post.call_count, 2)
        mock_sleep.assert_called_once_with(5)

    @patch("app.services.groq_analysis.time.sleep")
    @patch("app.services.groq_analysis.settings")
    @patch("app.services.groq_analysis.httpx.Client")
    def test_raises_error_after_exhausting_retries(
        self, mock_client_cls, mock_settings, mock_sleep
    ) -> None:
        mock_settings.groq_api_key = "test_key"
        mock_settings.groq_model = "llama-3.3-70b-versatile"

        # Mock client to throw Status Error
        mock_client = MagicMock()
        mock_client.post.side_effect = httpx.HTTPStatusError(
            "Server Error", 
            request=MagicMock(), 
            response=MagicMock(status_code=500, text="Internal Server Error")
        )
        mock_client_cls.return_value.__enter__.return_value = mock_client

        stock_data = {"symbol": "AAPL"}

        with self.assertRaises(GroqAnalysisError):
            analyze_stock_with_groq(stock_data, retries=3)

        self.assertEqual(mock_client.post.call_count, 3)

    @patch("app.services.groq_analysis.time.sleep")
    @patch("app.services.groq_analysis.settings")
    @patch("app.services.groq_analysis.httpx.Client")
    def test_retries_on_invalid_json(
        self, mock_client_cls, mock_settings, mock_sleep
    ) -> None:
        mock_settings.groq_api_key = "test_key"
        mock_settings.groq_model = "llama-3.3-70b-versatile"

        # First response returns malformed JSON choices content
        mock_response_bad = MagicMock()
        mock_response_bad.status_code = 200
        mock_response_bad.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "{bad_json: missing_quotes}"
                    }
                }
            ]
        }

        # Second response returns valid JSON choices content
        mock_response_ok = MagicMock()
        mock_response_ok.status_code = 200
        choices_content = {
            "verdict": "BULLISH",
            "breakout_probability": "HIGH",
            "confidence_score": 85,
            "analysis_summary": "Valid setup.",
            "key_catalysts": ["Consolidation"],
            "risk_factors": ["None"]
        }
        import json
        mock_response_ok.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(choices_content)
                    }
                }
            ]
        }

        mock_client = MagicMock()
        mock_client.post.side_effect = [mock_response_bad, mock_response_ok]
        mock_client_cls.return_value.__enter__.return_value = mock_client

        stock_data = {"symbol": "AAPL"}

        result = analyze_stock_with_groq(stock_data, retries=2)

        self.assertEqual(result["verdict"], "BULLISH")
        self.assertEqual(mock_client.post.call_count, 2)


if __name__ == "__main__":
    unittest.main()
