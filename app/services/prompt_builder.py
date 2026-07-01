import json

def build_analysis_prompt(stock_data: dict) -> str:
    """
    Builds a structured prompt for the LLM to get a second opinion on a stock's breakout potential.

    The prompt contains:
    1. Stock Summary
    2. Technical Feature Summary
    3. Rules / Instructions for Analysis
    4. Expected JSON Response Format

    Args:
        stock_data (dict): The scanned/scored dictionary for a single stock.

    Returns:
        str: The fully formatted LLM prompt.
    """
    symbol = stock_data.get("symbol", "UNKNOWN")
    close = stock_data.get("close", 0.0)
    score = stock_data.get("score", 0.0)
    raw_score = stock_data.get("raw_score", 0)
    max_raw_score = stock_data.get("max_raw_score", 80)
    breakout_level = stock_data.get("breakout_level", 0.0)
    distance = stock_data.get("distance_to_breakout", 0.0)
    volume_ratio = stock_data.get("volume_ratio", 0.0)
    rs_score = stock_data.get("rs_score", 0.0)
    atr_percentile = stock_data.get("atr_percentile", 0.0)
    structure = stock_data.get("market_structure", "Unknown")
    
    candle = stock_data.get("candle_pattern", {})
    bullish_candle = candle.get("bullish", False)
    bearish_candle = candle.get("bearish", False)
    inside_bar = candle.get("inside_bar", False)
    outside_bar = candle.get("outside_bar", False)
    
    breakdown = stock_data.get("score_breakdown", {})
    ema_detail = breakdown.get("EMA_alignment", {}).get("detail", "N/A")
    atr_detail = breakdown.get("ATR_squeeze", {}).get("detail", "N/A")
    breakout_detail = breakdown.get("Near_breakout", {}).get("detail", "N/A")
    volume_detail = breakdown.get("Volume_contraction", {}).get("detail", "N/A")
    rs_detail = breakdown.get("Relative_Strength", {}).get("detail", "N/A")

    # 1. Stock Summary Section
    stock_summary = f"""### Stock Summary
- **Symbol**: {symbol}
- **Current Close Price**: {close}
- **Breakout Level (50-Day High)**: {breakout_level}
- **Distance to Breakout**: {distance:.2f}%
- **Breakout Score**: {score:.1f}% ({raw_score}/{max_raw_score} points)"""

    # 2. Technical Features Section
    feature_summary = f"""### Technical Feature Summary
- **Trend & EMA Alignment**: {ema_detail} (Score: {breakdown.get('EMA_alignment', {}).get('score', 0)}/10)
- **Volatility & ATR Squeeze**: {atr_detail} (Score: {breakdown.get('ATR_squeeze', {}).get('score', 0)}/15)
- **Breakout Distance Detail**: {breakout_detail} (Score: {breakdown.get('Near_breakout', {}).get('score', 0)}/20)
- **Volume Contraction Detail**: {volume_detail} (Score: {breakdown.get('Volume_contraction', {}).get('score', 0)}/15)
- **Relative Strength vs Nifty**: {rs_detail} (Score: {breakdown.get('Relative_Strength', {}).get('score', 0)}/20)
- **Market Structure Trend**: {structure}
- **Latest Candle Pattern**:
  - Bullish: {bullish_candle}
  - Bearish: {bearish_candle}
  - Inside Bar: {inside_bar}
  - Outside Bar: {outside_bar}"""

    # 3. Rules / Analysis Instructions
    rules = """### Instructions for Analysis
You are an expert technical analysis assistant. Analyze the stock breakout setup based on the provided technical data and apply the following guidelines:
1. **Volality Contraction**: Assess if the stock is in an ATR squeeze (low volatility percentile). Squeezes followed by volume dry-ups often precede explosive breakouts.
2. **Breakout Distance**: Determine how close the stock is to its breakout level. If the distance is small (<= 3.0%) or negative (already breaking out), check if there is volume expansion confirming the move.
3. **Trend Alignment**: Verify if the stock exhibits bullish EMA alignment (EMA20 > EMA50 > EMA200) and if the market structure indicates Higher Highs and Higher Lows (Bullish).
4. **Volume Confirmation**: Check the Volume Ratio. A high volume ratio during a breakout indicates institutional buying. A low volume ratio during consolidation confirms a valid contraction.
5. **Relative Strength**: Evaluate if the stock is outperforming the benchmark index (Nifty 50). Outperformance indicates sector/stock leadership.
6. Provide an objective, unbiased opinion without making generic disclaimers. Focus purely on technical probability."""

    # 4. Expected JSON Response format
    expected_json = """### Expected JSON Response Format
Return your response in a single, valid JSON block. Do not wrap the JSON in markdown blocks other than standard JSON formatting, and make sure it has the following keys:
{
  "verdict": "BULLISH" | "BEARISH" | "NEUTRAL",
  "breakout_probability": "HIGH" | "MEDIUM" | "LOW",
  "confidence_score": 85, // Integer from 0 to 100
  "analysis_summary": "Provide a concise summary explaining your technical reasoning.",
  "key_catalysts": [
    "List of 2-3 key technical factors supporting your verdict."
  ],
  "risk_factors": [
    "List of 1-2 invalidation levels or negative factors (e.g. volume mismatch, trend divergence)."
  ]
}"""

    prompt = f"""You are a professional financial trading analyst. Below is the technical breakdown of {symbol} for a potential stock price breakout. Review the data and provide your second opinion.

{stock_summary}

{feature_summary}

{rules}

{expected_json}"""

    return prompt
