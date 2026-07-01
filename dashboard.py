import os
import json
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st

# Configure settings and load services
from app.core.config import settings
from app.services.scanner import scan_universe, load_latest_scan

# Set page configuration
st.set_page_config(
    page_title="Stock Breakout Scanner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium dark theme styling injection
st.markdown("""
<style>
    /* Custom font import */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    /* Background and containers */
    .stApp {
        background-color: #0B0F19;
        color: #F8FAFC;
    }
    
    /* Metrics panel styling */
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #38BDF8;
    }
    
    div[data-testid="stMetricLabel"] {
        font-size: 0.9rem;
        font-weight: 500;
        color: #94A3B8;
    }
    
    /* Premium card container styling */
    .premium-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid #1E293B;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.5);
    }
    
    .verdict-bullish {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(4, 120, 87, 0.25) 100%);
        border: 1px solid #10B981;
        color: #34D399;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        font-weight: bold;
    }
    
    .verdict-bearish {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(185, 28, 28, 0.25) 100%);
        border: 1px solid #EF4444;
        color: #F87171;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        font-weight: bold;
    }
    
    .verdict-neutral {
        background: linear-gradient(135deg, rgba(148, 163, 184, 0.15) 0%, rgba(71, 85, 105, 0.25) 100%);
        border: 1px solid #94A3B8;
        color: #CBD5E1;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        font-weight: bold;
    }
    
    /* Custom button styling */
    .stButton>button {
        background: linear-gradient(90deg, #0ea5e9 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(90deg, #38bdf8 0%, #3b82f6 100%);
        box-shadow: 0px 0px 15px rgba(56, 189, 248, 0.4);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)


# Load latest scan date
def get_last_scan_time() -> str:
    scan_file = Path(settings.data_directory) / "latest_scan.json"
    if scan_file.exists():
        mtime = os.path.getmtime(scan_file)
        return datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
    return "Never"


# Fetch scans
def fetch_stocks_data(force_scan: bool = False) -> list[dict]:
    if force_scan:
        with st.spinner("Executing full breakout scanner across the universe..."):
            return scan_universe()
    data = load_latest_scan()
    if not data:
        with st.spinner("No scan results found on disk. Initializing scan..."):
            return scan_universe()
    return data


# Main title banner
st.markdown("""
<div style="background: linear-gradient(90deg, rgba(14, 165, 233, 0.1) 0%, rgba(37, 99, 234, 0.1) 100%); 
            padding: 30px; border-radius: 16px; border-left: 5px solid #0EA5E9; margin-bottom: 25px;">
    <h1 style="margin: 0; color: #F8FAFC; font-weight: 700; font-size: 2.5rem;">📈 Stock Breakout Scanner</h1>
    <p style="margin: 5px 0 0 0; color: #94A3B8; font-size: 1.1rem;">
        Consolidation, Squeeze, and Volume Contraction analysis with automated LLM second opinions.
    </p>
</div>
""", unsafe_allow_html=True)

# Fetch latest scan list
stocks = fetch_stocks_data(st.session_state.get("trigger_scan", False))
if "trigger_scan" in st.session_state:
    st.session_state["trigger_scan"] = False

# Sidebar Configuration
st.sidebar.markdown("### ⚙️ Scanner Actions")
if st.sidebar.button("🔄 Trigger Full Scan Now"):
    st.session_state["trigger_scan"] = True
    st.rerun()

st.sidebar.markdown(f"**Last Scanned**: `{get_last_scan_time()}`")
st.sidebar.divider()

# Sidebar Filters
st.sidebar.markdown("### 🔍 Filters")
search_query = st.sidebar.text_input("Search Symbol:", "").strip().upper()

min_score = st.sidebar.slider("Min Final Score (%):", 0, 100, 0)
max_dist = st.sidebar.slider("Max Distance to Breakout (%):", -10.0, 20.0, 15.0)

trend_options = ["All", "Bullish", "Bearish", "Consolidating", "Unknown"]
selected_trend = st.sidebar.selectbox("Market Structure Trend:", trend_options)

st.sidebar.divider()

# Sidebar Sorting
st.sidebar.markdown("### ⇅ Sorting")
sort_by = st.sidebar.selectbox(
    "Sort By:",
    ["Final Score", "Rule Score", "AI Score", "Distance to Breakout", "Volume Ratio"]
)
sort_order = st.sidebar.radio("Order:", ["Descending", "Ascending"])

# Transform list to Pandas DataFrame for filtering
if stocks:
    df = pd.DataFrame(stocks)
    
    # Process column structures
    # Ensure nested objects are filled
    df["ai_score_val"] = df["ai_score"].apply(lambda x: float(x) if x is not None else 0.0)
    df["final_score_val"] = df["final_score"].apply(lambda x: float(x) if x is not None else 0.0)
    df["ai_verdict"] = df["ai_analysis"].apply(
        lambda x: x.get("verdict", "N/A") if isinstance(x, dict) else "N/A"
    )
    df["ai_prob"] = df["ai_analysis"].apply(
        lambda x: x.get("breakout_probability", "N/A") if isinstance(x, dict) else "N/A"
    )
    df["ai_expl"] = df["ai_analysis"].apply(
        lambda x: x.get("analysis_summary", "") if isinstance(x, dict) else ""
    )

    # Apply Filters
    if search_query:
        df = df[df["symbol"].str.contains(search_query)]
        
    df = df[df["final_score_val"] >= min_score]
    df = df[df["distance_to_breakout"] <= max_dist]
    
    if selected_trend != "All":
        df = df[df["market_structure"].str.lower() == selected_trend.lower()]

    # Apply Sorting
    sort_key_map = {
        "Final Score": "final_score_val",
        "Rule Score": "score",
        "AI Score": "ai_score_val",
        "Distance to Breakout": "distance_to_breakout",
        "Volume Ratio": "volume_ratio"
    }
    ascending = (sort_order == "Ascending")
    df = df.sort_values(by=sort_key_map[sort_by], ascending=ascending)

    # Render Tabs
    tab1, tab2 = st.tabs(["📊 Market Overview", "🔍 Stock Deep Dive"])

    with tab1:
        st.subheader("Ranked Candidates")
        
        # Display Top 3 Cards
        top_candidates = df.head(3)
        if not top_candidates.empty:
            cols = st.columns(min(len(top_candidates), 3))
            for i, (_, row) in enumerate(top_candidates.iterrows()):
                with cols[i]:
                    st.markdown(f"""
                    <div class="premium-card">
                        <span style="font-size:0.8rem; font-weight:600; background-color:#2563EB; 
                                     padding:4px 8px; border-radius:4px; color:white;">RANK #{i+1}</span>
                        <h3 style="margin-top:10px; margin-bottom:5px; font-size:1.6rem; color:#F8FAFC;">{row['symbol']}</h3>
                        <p style="margin: 0; color: #94A3B8;">Close Price: <span style="color:#38BDF8; font-weight:600;">{row['close']:.2f}</span></p>
                        <p style="margin: 0; color: #94A3B8;">Final Score: <span style="color:#10B981; font-weight:600;">{row['final_score_val']:.1f}%</span></p>
                        <p style="margin: 0; color: #94A3B8;">Distance: <span style="color:#F59E0B; font-weight:600;">{row['distance_to_breakout']:.2f}%</span></p>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown("### Scanned Constituent Table")
        display_columns = {
            "symbol": "Symbol",
            "final_score_val": "Final Score %",
            "score": "Rule Score %",
            "ai_score_val": "AI Score %",
            "close": "Close Price",
            "breakout_level": "Breakout Level",
            "distance_to_breakout": "Distance %",
            "volume_ratio": "Volume Ratio",
            "rs_score": "RS Score",
            "market_structure": "Structure",
            "ai_verdict": "AI Verdict"
        }
        
        st.dataframe(
            df[list(display_columns.keys())].rename(columns=display_columns),
            use_container_width=True,
            hide_index=True
        )

    with tab2:
        st.subheader("Technical & AI Explanation Deep-Dive")
        
        symbol_list = df["symbol"].tolist()
        if symbol_list:
            selected_symbol = st.selectbox("Select stock symbol for deep-dive:", symbol_list)
            selected_row = df[df["symbol"] == selected_symbol].iloc[0]
            
            # Scores side by side
            s_col1, s_col2, s_col3 = st.columns(3)
            with s_col1:
                st.metric("Final Score (Merged)", f"{selected_row['final_score_val']:.1f}%")
            with s_col2:
                st.metric("Rule Score", f"{selected_row['score']:.1f}%")
            with s_col3:
                ai_score_disp = f"{selected_row['ai_score_val']:.1f}%" if selected_row['ai_score'] is not None else "N/A"
                st.metric("AI Confidence Score", ai_score_disp)
                
            st.divider()

            # AI Analysis Section
            st.markdown("### 🤖 LLM Second Opinion Analysis")
            ai_data = selected_row["ai_analysis"]
            
            if isinstance(ai_data, dict):
                verdict = ai_data.get("verdict", "NEUTRAL").upper()
                
                # Verdict Card Styling
                if verdict == "BULLISH":
                    st.markdown(f'<div class="verdict-bullish">VERDICT: BULLISH (Breakout Probability: {ai_data.get("breakout_probability")})</div>', unsafe_allow_html=True)
                elif verdict == "BEARISH":
                    st.markdown(f'<div class="verdict-bearish">VERDICT: BEARISH (Breakout Probability: {ai_data.get("breakout_probability")})</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="verdict-neutral">VERDICT: NEUTRAL (Breakout Probability: {ai_data.get("breakout_probability")})</div>', unsafe_allow_html=True)
                
                st.write("")
                st.markdown(f"**Analysis Summary**: {ai_data.get('analysis_summary')}")
                
                col_cat, col_risk = st.columns(2)
                with col_cat:
                    st.markdown("##### ✨ Key Catalysts")
                    for catalyst in ai_data.get("key_catalysts", []):
                        st.markdown(f"- {catalyst}")
                with col_risk:
                    st.markdown("##### ⚠️ Risk Factors & Invalidation")
                    for risk in ai_data.get("risk_factors", []):
                        st.markdown(f"- {risk}")
            else:
                st.info("AI Analysis second opinion is not available for this stock. Make sure your GROQ_API_KEY is configured in your .env file.")

            st.divider()

            # Detailed Feature Table
            st.markdown("### 📊 Complete Technical Features Summary")
            
            # Grouping parameters
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                st.markdown("##### Trend, Volatility, & Channel Values")
                features_left = {
                    "Parameter": [
                        "Close Price", "Breakout Level (50-Day High)", "Distance to Breakout", 
                        "Volume Ratio", "RS Score (vs Nifty)", "ATR Percentile", "Market Structure"
                    ],
                    "Value": [
                        f"{selected_row['close']:.2f}",
                        f"{selected_row['breakout_level']:.2f}",
                        f"{selected_row['distance_to_breakout']:.2f}%",
                        f"{selected_row['volume_ratio']:.2f}x",
                        f"{selected_row['rs_score']:.2f}%",
                        f"{selected_row['atr_percentile']:.1f}%",
                        selected_row['market_structure']
                    ]
                }
                st.table(pd.DataFrame(features_left))
            with f_col2:
                st.markdown("##### Rule Breakdown & Point Allotments")
                score_breakdown = selected_row["score_breakdown"]
                breakdown_list = []
                if isinstance(score_breakdown, dict):
                    for k, v in score_breakdown.items():
                        breakdown_list.append({
                            "Metric": k.replace("_", " "),
                            "Score Received": f"{v.get('score', 0)} pts",
                            "Condition": v.get('detail', 'N/A')
                        })
                st.table(pd.DataFrame(breakdown_list))
        else:
            st.info("No stocks match the selected search/filter criteria.")
else:
    st.info("No scanned stock results available. Please click 'Trigger Full Scan Now' in the sidebar.")
