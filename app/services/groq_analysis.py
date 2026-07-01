import json
import time
import httpx
from app.core.config import settings
from app.core.logging import get_logger
from app.services.prompt_builder import build_analysis_prompt

logger = get_logger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqConfigurationError(ValueError):
    """Raised when Groq API configuration is missing or invalid."""
    pass


class GroqAnalysisError(RuntimeError):
    """Raised when Groq analysis API fails after exhausting retries."""
    pass


def analyze_stock_with_groq(stock_data: dict, retries: int = 3) -> dict:
    """
    Sends the stock technical data to Groq to obtain a structured second opinion.
    Handles retries, exponential backoff, rate limits (HTTP 429), and JSON response parsing/validation.

    Args:
        stock_data (dict): The scanned and scored stock dictionary.
        retries (int): Maximum number of retry attempts for API or parsing failures.

    Returns:
        dict: The structured analysis response from Groq.

    Raises:
        GroqConfigurationError: If the Groq API key is not configured.
        GroqAnalysisError: If the API call fails or fails to return valid structured JSON after retries.
    """
    api_key = settings.groq_api_key.strip()
    if not api_key:
        raise GroqConfigurationError(
            "GROQ_API_KEY environment variable is not configured. Please set it in your .env file."
        )

    # Build prompt
    prompt = build_analysis_prompt(stock_data)
    symbol = stock_data.get("symbol", "UNKNOWN")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Setup model and JSON output formatting requirement
    payload = {
        "model": settings.groq_model,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.2,
        "response_format": {"type": "json_object"}
    }

    last_error_msg = ""
    
    for attempt in range(1, retries + 1):
        try:
            logger.info("Sending %s data to Groq API (attempt %s/%s)...", symbol, attempt, retries)
            
            with httpx.Client(timeout=30.0) as client:
                response = client.post(GROQ_API_URL, headers=headers, json=payload)
                
            # Handle rate limit (429)
            if response.status_code == 429:
                # Check for Retry-After header, otherwise use exponential backoff
                retry_after_str = response.headers.get("retry-after")
                sleep_seconds = int(retry_after_str) if retry_after_str and retry_after_str.isdigit() else (2 ** attempt)
                logger.warning(
                    "Groq API rate limit hit (429) for %s. Retrying after %s seconds...",
                    symbol, sleep_seconds
                )
                time.sleep(sleep_seconds)
                continue
                
            response.raise_for_status()
            
            response_json = response.json()
            choices = response_json.get("choices", [])
            if not choices:
                raise ValueError("Empty choices list returned from Groq API response.")
                
            content = choices[0].get("message", {}).get("content", "")
            if not content:
                raise ValueError("Empty content string returned in Groq message choice.")
                
            # Parse the content as JSON
            analysis_dict = json.loads(content)
            
            # Validate JSON schema matches our requirements
            required_keys = ["verdict", "breakout_probability", "confidence_score", "analysis_summary", "key_catalysts", "risk_factors"]
            missing_keys = [key for key in required_keys if key not in analysis_dict]
            if missing_keys:
                raise ValueError(f"JSON response is missing required keys: {', '.join(missing_keys)}")
                
            logger.info("Successfully analyzed and parsed Groq second opinion for %s", symbol)
            return analysis_dict
            
        except httpx.HTTPStatusError as exc:
            last_error_msg = f"HTTP Error status {exc.response.status_code}: {exc.response.text}"
            logger.warning("Groq API HTTP error for %s on attempt %s: %s", symbol, attempt, last_error_msg)
        except json.JSONDecodeError as exc:
            last_error_msg = f"JSON Decode Error: failed to parse response content as JSON. Content: {content[:200]}..."
            logger.warning("Groq response parsing failed for %s on attempt %s: %s", symbol, attempt, last_error_msg)
        except Exception as exc:
            last_error_msg = f"Unexpected Error: {str(exc)}"
            logger.warning("Error calling/parsing Groq analysis for %s on attempt %s: %s", symbol, attempt, last_error_msg)
            
        if attempt < retries:
            # Exponential backoff sleep for other errors
            sleep_time = 2 ** attempt
            logger.info("Sleeping for %s seconds before retry...", sleep_time)
            time.sleep(sleep_time)

    raise GroqAnalysisError(
        f"Failed to get and parse Groq second opinion for {symbol} after {retries} attempts. Last error: {last_error_msg}"
    )
