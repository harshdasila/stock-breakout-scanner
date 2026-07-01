# Stock Breakout Scanner & Backtester API

This project is a high-performance, institutional-grade stock breakout scanner and backtesting suite built with FastAPI, Streamlit, Pandas, yfinance, and Groq LLM integration.

It detects volatility compression (ATR squeezes), 중앙 피벗 범위 (CPR) narrowness, trend structures (HH/HL/LH/LL), volume dry-ups/expansions, and candlestick patterns, then merges rules-based technical scores with LLM analysis.

---

## 1. Installation & Setup

### Activate Virtual Environment
```bash
source .venv/bin/activate
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Configure Environment Variables
Copy `.env.example` to `.env` and fill in your variables:
```bash
cp .env.example .env
```

Ensure your `.env` contains:
```env
TIMEFRAME="1d"
LOOKBACK_DAYS="365"
YFINANCE_RETRIES="3"
YFINANCE_TIMEOUT="30"
CACHE_DIRECTORY=".cache"
DATA_DIRECTORY="data"
UNIVERSE_FILE="data/universe.csv"
GROQ_API_KEY="your_groq_api_key_here"  # Optional, but required for AI second opinions
GROQ_MODEL="llama-3.3-70b-versatile"
```

---

## 2. Launching the Services

### Run the FastAPI backend server:
```bash
uvicorn app.main:app --reload
```
The server will start at `http://127.0.0.1:8000`. API docs can be viewed at `http://127.0.0.1:8000/docs`.

### Run the Streamlit interactive dashboard:
In a separate terminal window (with the `.venv` activated):
```bash
streamlit run dashboard.py
```
This opens the browser dashboard, normally available at `http://localhost:8501`.

---

## 3. Using the API Endpoints

### 📈 Run Universe Scanner
* **Endpoint**: `POST /scan` (or `GET /scan`)
* **Description**: Runs a full technical breakout scan across all symbols in your universe.
* **Parameters**: `limit` (Query parameter, default 20)
* **Response**: Top ranked stocks based on the merged score (50% rule score + 50% AI confidence score).

### 📋 Retrieve Scans List
* **Endpoint**: `GET /stocks`
* **Description**: Returns the latest scan results stored in `data/latest_scan.json`. If no scan exists, it triggers a scan on the fly.

### 🔍 Retrieve Stock Analysis
* **Endpoint**: `GET /stocks/{symbol}`
* **Description**: Returns the latest technical parameters, rules breakdown, and AI second opinion for a single stock (e.g. `/stocks/RELIANCE.NS`). If not cached, it runs it on the fly.

### ⚙️ Backtest Breakout Signals
* **Endpoint**: `POST /backtest`
* **Payload**:
  ```json
  {
    "score_threshold": 70.0,
    "hold_period": 20
  }
  ```
* **Description**: Runs a backtest traversing historical prices. Trigger condition: Breakout Score crosses above `score_threshold`. Target parameters: Stop Loss at `Entry - 2 * ATR` and Take Profit at `Entry + 4 * ATR`. Returns win rate, average realized risk-reward (RR) ratio, max drawdown, and forward returns.

---

## 4. Running Unit Tests
Run the test suite covering 72 test cases for all indicators, scanner, prompt builders, backtesting logic, and rate-limit handlers:
```bash
.venv/bin/python -m unittest discover -s tests
```
