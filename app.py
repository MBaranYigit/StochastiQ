import gc
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import threading

from engine.data_loader import fetch_equity_data
from engine.monte_carlo import run_gbm_simulation
from engine.risk_metrics import compute_risk_metrics
from engine.llm_analyst import generate_risk_memo
from engine.stress_scenarios import (
    AI_BUBBLE_SEVERITY_LEVELS,
    STRESS_SCENARIOS,
    apply_stress_scenario,
)

# 1. Page Configuration
st.set_page_config(
    page_title="StochastiQ | Quantitative Risk Engine",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="auto"
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap');

    /* Hide Streamlit default top gradient bar */
    [data-testid="stDecoration"] {
        display: none !important;
    }

    /* Matte Slate / Anthracite Surfaces */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stHeader"] {
        background-color: #0F1115 !important;
        color: #E6E8EC;
    }
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background-color: #161920 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    [data-testid="stSidebarHeader"] {
        height: 2.25rem !important;
        padding: 0.5rem 1rem 0 !important;
    }
    [data-testid="stSidebarUserContent"] {
        padding-top: 0.25rem !important;
    }
    [data-testid="stSidebar"] h1 {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* Editorial Typography Hierarchy */
    html, body, [data-testid="stAppViewContainer"], p, label, li, button, input, textarea, [data-testid="stSidebar"] {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    [data-testid="stIconMaterial"],
    .material-symbols-rounded {
        font-family: "Material Symbols Rounded" !important;
    }
    h1, h2, h3,
    [data-testid="stHeading"] h1,
    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3 {
        font-family: 'Newsreader', Georgia, serif !important;
        letter-spacing: -0.02em !important;
        font-weight: 500 !important;
        color: #E6E8EC !important;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stMetricLabel"],
    [data-testid="stWidgetLabel"] p {
        color: #8B929E !important;
    }

    /* Tabular Monospace Quantitative Outputs */
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"],
    [data-testid="stDataFrame"],
    [data-testid="stTable"],
    table,
    code {
        font-family: 'IBM Plex Mono', monospace !important;
        font-variant-numeric: tabular-nums !important;
    }

    /* Matte Flat 4px Borders (Zero Shadows, Zero Glows) */
    [data-testid="stMetric"] {
        background-color: #161920 !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 4px !important;
        padding: 1rem 1.15rem !important;
        box-shadow: none !important;
    }
    [data-testid="stMetricValue"] {
        color: #E6E8EC !important;
        font-weight: 500 !important;
    }
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] > div {
        background-color: transparent !important;
        padding: 0 !important;
        border-radius: 0 !important;
        font-size: 0.78rem !important;
        margin-top: 0.25rem !important;
    }
    [data-testid="stMetricDelta"] svg {
        display: none !important;
    }

    /* Controls, Inputs, Expanders, Tabs & Containers */
    .stButton > button,
    .stLinkButton > a,
    [data-testid="stTextInputRootElement"] > div,
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stExpander"],
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stAlert"],
    [data-testid="stDataFrame"] {
        border-radius: 4px !important;
        box-shadow: none !important;
        backdrop-filter: none !important;
    }
    .stButton > button[kind="primary"] {
        position: relative !important;
        overflow: hidden !important;
        background-color: #C89B54 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        color: #0F1115 !important;
        font-weight: 600 !important;
        transition: background-color 180ms ease, border-color 180ms ease, transform 100ms ease !important;
    }
    .stButton > button[kind="primary"]::after {
        content: "";
        position: absolute;
        top: 0;
        left: -130%;
        width: 55%;
        height: 100%;
        background: linear-gradient(
            115deg,
            rgba(255, 255, 255, 0) 0%,
            rgba(255, 248, 232, 0.28) 50%,
            rgba(255, 255, 255, 0) 100%
        );
        transform: skewX(-18deg);
        animation: brushedGoldSheen 5.5s cubic-bezier(0.4, 0, 0.2, 1) infinite;
        pointer-events: none;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #D6AC69 !important;
        border-color: rgba(255, 255, 255, 0.22) !important;
        color: #0F1115 !important;
    }
    .stButton > button[kind="primary"]:active {
        transform: translateY(1px) !important;
    }
    @keyframes brushedGoldSheen {
        0%, 72% {
            left: -130%;
        }
        100% {
            left: 165%;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        .stButton > button[kind="primary"]::after {
            animation: none !important;
            display: none !important;
        }
    }
    .stButton > button[kind="secondary"],
    .stLinkButton > a {
        background-color: #161920 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        color: #E6E8EC !important;
    }
    .stButton > button[kind="secondary"]:hover,
    .stLinkButton > a:hover {
        border-color: #C89B54 !important;
        color: #E6E8EC !important;
    }
    [data-testid="stExpander"],
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stDataFrame"] {
        background-color: #161920 !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #181C24 !important;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-left: 2px solid #C89B54 !important;
        padding: 0.35rem 0.5rem !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] h3 {
        color: #C89B54 !important;
        font-size: 1.25rem !important;
        letter-spacing: -0.01em !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] p,
    [data-testid="stVerticalBlockBorderWrapper"] li {
        color: #C5CBD3 !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] code {
        color: #E6E8EC !important;
        background-color: #0F1115 !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 3px !important;
        padding: 0.10rem 0.38rem !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] em {
        color: #8B929E !important;
        font-size: 0.86rem !important;
    }
    [data-testid="stTextInputRootElement"] > div,
    [data-testid="stSelectbox"] > div > div {
        background-color: #0F1115 !important;
        border: 1px solid rgba(255, 255, 255, 0.10) !important;
    }
    [data-testid="stAlert"] {
        background-color: #161920 !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 0.55rem !important;
    }
    [data-testid="stRadio"] label {
        line-height: 1.35 !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"]:has(.stLinkButton) {
        border-color: rgba(200, 155, 84, 0.28) !important;
        transition: border-color 180ms ease !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"]:has(.stLinkButton):hover {
        border-color: rgba(200, 155, 84, 0.72) !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"]:has(.stLinkButton) summary svg {
        color: #C89B54 !important;
        fill: #C89B54 !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"]:has(.stLinkButton) summary p {
        color: #C89B54 !important;
        font-weight: 600 !important;
    }
    /* One-Time Opening Brand Reveal (StochastiQ -> Stochastic Quant Engine -> StochastiQ) */
    .brand-title {
        font-family: 'Newsreader', Georgia, serif !important;
        font-size: 2.55rem !important;
        font-weight: 500 !important;
        letter-spacing: -0.02em !important;
        line-height: 1.24 !important;
        color: #E6E8EC !important;
        margin: 0 0 0.45rem 0 !important;
        padding: 0.45rem 0 0 0 !important;
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
    }
    .bt-word {
        display: inline-flex;
        align-items: baseline;
        white-space: nowrap;
    }
    .bt-q {
        display: inline-block;
        color: #C89B54;
        font-weight: 600;
        transform-origin: center 65%;
    }
    .bt-reveal {
        display: inline-grid;
        grid-template-columns: 0fr;
        align-items: baseline;
        vertical-align: baseline;
    }
    .bt-reveal-inner {
        min-width: 0;
        overflow: clip;
        white-space: nowrap;
        padding-bottom: 0.14em;
        margin-bottom: -0.14em;
    }
    .bt-rest-reveal .bt-reveal-inner {
        color: #C89B54;
        font-weight: 500;
    }
    .brand-title--settled .bt-reveal {
        display: none !important;
    }
    .brand-title--animate .bt-c-reveal {
        animation: btCTrack 5.8s cubic-bezier(0.4, 0, 0.2, 1) forwards;
    }
    .brand-title--animate .bt-c-reveal .bt-reveal-inner {
        opacity: 0;
        animation: btCOpacity 5.8s ease forwards;
    }
    .brand-title--animate .bt-q {
        animation: btQBreath 5.8s cubic-bezier(0.4, 0, 0.2, 1) forwards;
    }
    .brand-title--animate .bt-rest-reveal {
        animation: btRestTrack 5.8s cubic-bezier(0.4, 0, 0.2, 1) forwards;
    }
    .brand-title--animate .bt-rest-reveal .bt-reveal-inner {
        opacity: 0;
        padding-right: 0.08em;
        border-right: 2px solid transparent;
        animation:
            btRestOpacity 5.8s ease forwards,
            btGoldCaret 5.8s ease forwards;
    }
    @keyframes btCTrack {
        0%, 15% { grid-template-columns: 0fr; }
        29%, 84% { grid-template-columns: 1fr; }
        96%, 100% { grid-template-columns: 0fr; }
    }
    @keyframes btCOpacity {
        0%, 16% { opacity: 0; }
        25%, 84% { opacity: 1; }
        93%, 100% { opacity: 0; }
    }
    @keyframes btRestTrack {
        0%, 20% { grid-template-columns: 0fr; }
        45%, 69% { grid-template-columns: 1fr; }
        89%, 100% { grid-template-columns: 0fr; }
    }
    @keyframes btRestOpacity {
        0%, 21% { opacity: 0; }
        29%, 80% { opacity: 1; }
        89%, 100% { opacity: 0; }
    }
    @keyframes btQBreath {
        0%, 16% {
            transform: scale(1);
            color: #C89B54;
        }
        24% {
            transform: scale(1.08);
            color: #E5C282;
        }
        33%, 88% {
            transform: scale(1);
            color: #C89B54;
        }
        94% {
            transform: scale(1.05);
            color: #E0BC7A;
        }
        100% {
            transform: scale(1);
            color: #C89B54;
        }
    }
    @keyframes btGoldCaret {
        0%, 19% { border-right-color: rgba(200, 155, 84, 0); }
        22%, 46% { border-right-color: rgba(200, 155, 84, 0.90); }
        51%, 67% { border-right-color: rgba(200, 155, 84, 0); }
        70%, 88% { border-right-color: rgba(200, 155, 84, 0.85); }
        92%, 100% { border-right-color: rgba(200, 155, 84, 0); }
    }
    @media (prefers-reduced-motion: reduce) {
        .brand-title--animate .bt-reveal {
            display: none !important;
        }
        .brand-title--animate .bt-q {
            animation: none !important;
        }
    }
    .editorial-header-rule {
        border: none;
        height: 1px;
        background: rgba(255, 255, 255, 0.10);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.55);
        margin: 0.25rem 0 0.90rem 0;
    }
    .chart-title {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.12rem;
        font-weight: 500;
        color: #E6E8EC;
        line-height: 1.3;
        margin: 0.20rem 0 0.10rem 0;
        word-wrap: break-word;
    }
    .chart-subtitle {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        font-weight: 400;
        color: #8B929E;
        margin-left: 0.35rem;
        white-space: nowrap;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-family: 'IBM Plex Sans', sans-serif !important;
        color: #8B929E !important;
        border-radius: 4px 4px 0 0 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #E6E8EC !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #C89B54 !important;
    }

    /* Responsive Breakpoints */
    @media (max-width: 1100px) {
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.75rem !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 260px !important;
            min-width: 240px !important;
        }
        [data-testid="stHorizontalBlock"]:has(.js-plotly-plot) > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:not(:has([data-testid="stElementContainer"])) {
            display: none !important;
        }
    }
    @media (max-width: 640px) {
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        h1 {
            font-size: 1.65rem !important;
            line-height: 1.2 !important;
        }
        .brand-title {
            font-size: 1.72rem !important;
            line-height: 1.22 !important;
        }
        h2, h3 {
            font-size: 1.28rem !important;
            line-height: 1.25 !important;
        }
        .chart-title {
            font-size: 1.02rem !important;
        }
        .chart-subtitle {
            display: inline-block;
            margin-left: 0;
            margin-top: 0.1rem;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.55rem !important;
        }
        button[data-baseweb="tab"] {
            font-size: 0.86rem !important;
            padding-left: 0.55rem !important;
            padding-right: 0.55rem !important;
        }
    }
    [data-testid="stPlotlyChart"] [data-testid="stElementToolbar"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 2. Initialize Lightweight Session State
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "sim_data" not in st.session_state:
    st.session_state.sim_data = None
if "ai_memo" not in st.session_state:
    st.session_state.ai_memo = None

@st.cache_resource
def get_locks() -> dict:
    return {"sim": threading.Semaphore(2), "ai": threading.Semaphore(2)}


@st.cache_data(ttl=900, max_entries=8, show_spinner=False)
def compute_bundle(
    ticker_input: str,
    sim_days: int,
    num_simulations: int,
    stress_scenario: str = "none",
    vol_model: str = "standard",
    stress_severity: str | None = None,
) -> dict:
    """Fetch data, simulate, and return ONLY lightweight results (cached, no big matrices)."""
    with get_locks()["sim"]:
        data = fetch_equity_data(ticker_input, period="2y", vol_model=vol_model)

        stress_info = apply_stress_scenario(
            base_drift=data["annualized_drift"],
            base_vol=data["annualized_volatility"],
            beta=data["beta"],
            scenario_key=stress_scenario,
            severity=stress_severity,
        )
        effective_drift = stress_info["effective_drift"]
        effective_vol = stress_info["effective_vol"]

        sim_raw = run_gbm_simulation(
            current_price=data["current_price"],
            drift=effective_drift,
            volatility=effective_vol,
            days=sim_days,
            simulations=num_simulations
        )

        risk_results = compute_risk_metrics(data["simple_returns"], data["history"])

        paths = sim_raw["price_paths"]
        # One percentile pass instead of five separate ones
        p5, p25, p50, p75, p95 = np.percentile(paths, [5, 25, 50, 75, 95], axis=1).astype(float)
        bands = {
            "days_axis": np.arange(paths.shape[0]),
            "p5": p5, "p25": p25, "p50": p50, "p75": p75, "p95": p95,
            "mean": paths.mean(axis=1, dtype=np.float64)
        }

        counts, bin_edges = np.histogram(sim_raw["terminal_prices"], bins=50)
        hist_data = {"counts": counts, "bin_centers": 0.5 * (bin_edges[:-1] + bin_edges[1:])}

        sim_summary = {k: sim_raw[k] for k in (
            "mean_target", "median_target", "percentile_5",
            "percentile_25", "percentile_75", "percentile_95"
        )}

        del paths, sim_raw
        gc.collect()

        return {
            "ticker": data["ticker"],
            "current_price": data["current_price"],
            "currency": data["currency"],
            "base_drift": data["annualized_drift"],
            "base_vol": data["annualized_volatility"],
            "vol_standard": data["vol_standard"],
            "vol_ewma": data["vol_ewma"],
            "vol_model": data["vol_model"],
            "beta": data["beta"],
            "benchmark_ticker": data["benchmark_ticker"],
            "beta_is_fallback": data["beta_is_fallback"],
            "effective_drift": effective_drift,
            "effective_vol": effective_vol,
            "bands": bands,
            "hist_data": hist_data,
            "sim_summary": sim_summary,
            "risk_results": risk_results,
            "sim_days": sim_days,
            "num_simulations": num_simulations,
            "stress_scenario": stress_scenario,
            "stress_severity": stress_severity,
            "stress_info": stress_info,
            "stress_mode": stress_info["is_stress"],
        }
# 3. Memory-Safe Plotly Chart Builders (Uses pre-aggregated arrays only)
PLOTLY_CONFIG = {
    "responsive": True,
    "displayModeBar": False,
    "displaylogo": False,
    "scrollZoom": False,
}


def apply_chart_theme(fig: go.Figure) -> go.Figure:
    """Apply restrained matte editorial styling and IBM Plex typography to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color="#E6E8EC", size=12),
        title_font=dict(family="Newsreader, Georgia, serif", color="#E6E8EC", size=17),
        hoverlabel=dict(
            bgcolor="#161920",
            bordercolor="rgba(255, 255, 255, 0.14)",
            font=dict(family="IBM Plex Mono, monospace", size=12, color="#E6E8EC"),
        ),
        xaxis=dict(
            automargin=True,
            tickfont=dict(family="IBM Plex Mono, monospace", color="#8B929E", size=11),
            title_font=dict(family="IBM Plex Sans, sans-serif", color="#8B929E", size=12),
            gridcolor="rgba(255, 255, 255, 0.06)",
            zerolinecolor="rgba(255, 255, 255, 0.12)",
            linecolor="rgba(255, 255, 255, 0.10)",
        ),
        yaxis=dict(
            automargin=True,
            tickfont=dict(family="IBM Plex Mono, monospace", color="#8B929E", size=11),
            title_font=dict(family="IBM Plex Sans, sans-serif", color="#8B929E", size=12),
            gridcolor="rgba(255, 255, 255, 0.06)",
            zerolinecolor="rgba(255, 255, 255, 0.12)",
            linecolor="rgba(255, 255, 255, 0.10)",
        ),
        legend_font=dict(family="IBM Plex Sans, sans-serif", size=11, color="#8B929E"),
    )
    return fig


def build_fan_chart(bands: dict, ticker: str, currency: str, num_simulations: int) -> go.Figure:
    days_axis = bands["days_axis"]

    fig = go.Figure()

    # 5th - 95th Percentile Outer Confidence Band
    fig.add_trace(go.Scatter(
        x=days_axis, y=bands["p95"],
        mode="lines", line=dict(width=0),
        legendgroup="outer_band",
        showlegend=False, hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=days_axis, y=bands["p5"],
        mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(200, 155, 84, 0.12)",
        legendgroup="outer_band",
        name="5%–95% Band"
    ))

    # 25th - 75th Percentile Interquartile Band
    fig.add_trace(go.Scatter(
        x=days_axis, y=bands["p75"],
        mode="lines", line=dict(width=0),
        legendgroup="iqr_band",
        showlegend=False, hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=days_axis, y=bands["p25"],
        mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(200, 155, 84, 0.25)",
        legendgroup="iqr_band",
        name="25%–75% Range"
    ))

    # Median (P50) & Expected Mean Trajectories
    fig.add_trace(go.Scatter(
        x=days_axis, y=bands["p50"],
        mode="lines",
        line=dict(color="#C89B54", width=2.5),
        name="Median (P50)"
    ))
    fig.add_trace(go.Scatter(
        x=days_axis, y=bands["mean"],
        mode="lines",
        line=dict(color="#E6E8EC", width=2, dash="dash"),
        name="Expected Mean"
    ))

    fig.update_layout(
        autosize=True,
        xaxis_title="Trading Days Forward",
        yaxis_title=f"Projected Price ({currency})",
        hovermode="x unified",
        height=410,
        # Move legend below the chart so it never collides with the title
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        margin=dict(l=8, r=8, t=16, b=88),
    )
    return apply_chart_theme(fig)


def build_terminal_histogram(hist_data: dict, sim_summary: dict, current_price: float, currency: str) -> go.Figure:
    max_count = max(hist_data["counts"]) if len(hist_data["counts"]) > 0 else 100

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=hist_data["bin_centers"],
        y=hist_data["counts"],
        marker_color="rgba(200, 155, 84, 0.55)",
        marker_line=dict(color="rgba(255, 255, 255, 0.10)", width=1),
        name="Frequency",
        showlegend=False
    ))

    # Draw vertical reference lines without overlapping top text; display values cleanly in bottom legend
    fig.add_vline(x=sim_summary["percentile_5"], line_dash="dash", line_color="#D1495B", line_width=2)
    fig.add_vline(x=current_price, line_dash="dot", line_color="#8B929E", line_width=2)
    fig.add_vline(x=sim_summary["median_target"], line_dash="solid", line_color="#C89B54", line_width=2.5)

    # Dummy traces strictly for a clean, collision-free bottom legend
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines",
        line=dict(color="#D1495B", width=2, dash="dash"),
        name=f"P5 Tail: {sim_summary['percentile_5']:.1f}{currency}"
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines",
        line=dict(color="#8B929E", width=2, dash="dot"),
        name=f"Spot: {current_price:.1f}{currency}"
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines",
        line=dict(color="#C89B54", width=2.5, dash="solid"),
        name=f"Median: {sim_summary['median_target']:.1f}{currency}"
    ))

    fig.update_layout(
        autosize=True,
        hovermode="x unified",
        xaxis_title=f"Terminal Price ({currency})",
        yaxis_title="Simulation Frequency",
        height=410,
        bargap=0.05,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        margin=dict(l=8, r=8, t=16, b=88),
    )
    return apply_chart_theme(fig)


# 4. Isolated AI Report Fragment (Prevents full-page chart re-rendering when clicked)
@st.fragment
@st.fragment
def render_ai_report_section(bundle: dict):
    st.subheader("AI Executive Quantitative Risk Memo")
    st.caption(
        "Turn complex simulation outputs and risk metrics into a clear risk brief "
        "that highlights volatility, downside risk, and key insights."
    )

    if st.button("Generate AI Quantitative Risk Report", type="primary"):
        used = st.session_state.get("ai_calls", 0)
        if used >= 5:
            st.warning("Demo limit reached for this session (5 reports).")
        else:
            st.session_state["ai_calls"] = used + 1
        ai_lock = get_locks()["ai"]
        if ai_lock.acquire(blocking=False):
            try:
                with st.spinner(
                    "Generating your risk report… This usually takes 10–20 seconds. "
                    "Take a look at the data above while your report is being prepared."
                ):
                    report_data = {
                        "current_price": bundle["current_price"],
                        "currency": bundle["currency"],
                        "annualized_drift": bundle["effective_drift"],
                        "annualized_volatility": bundle["effective_vol"]
                    }
                    st.session_state.ai_memo = generate_risk_memo(
                        ticker=bundle["ticker"],
                        data=report_data,
                        sim_results=bundle["sim_summary"],
                        risk_results=bundle["risk_results"],
                        sim_days=bundle["sim_days"],
                        stress_mode=bundle["stress_mode"],
                        stress_info=bundle.get("stress_info"),
                    )
            finally:
                ai_lock.release()
        else:
            st.info("A report is already being generated. Please wait a moment.")

    if st.session_state.ai_memo:
        with st.container(border=True):
            st.markdown(st.session_state.ai_memo)


# 5. Sidebar Controls & Macro Stress Test Module
with st.sidebar:
    st.title(":primary[◆] StochastiQ")
    st.caption("Equity Risk & Simulation Engine")
    st.divider()

    ticker_input = st.text_input(
        "Equity Ticker Symbol",
        value="NVDA",
        help="Examples: NVDA, LLY, AAPL, MSFT, THYAO.IS, GARAN.IS"
    )

    st.subheader("Market Crash Stress Tests")
    stress_scenario = st.selectbox(
        "Stress Scenario",
        options=list(STRESS_SCENARIOS.keys()),
        format_func=lambda k: STRESS_SCENARIOS[k]["label"],
        index=0,
        help=(
            "Tests how the stock reacts under historical market crashes or a hypothetical AI downturn, "
            "scaled by the stock's sensitivity (CAPM Beta) to the market."
        ),
    )
    if STRESS_SCENARIOS[stress_scenario].get("has_severity"):
        stress_severity = st.select_slider(
            "AI Bubble Severity",
            options=list(AI_BUBBLE_SEVERITY_LEVELS.keys()),
            value="moderate",
            format_func=lambda k: AI_BUBBLE_SEVERITY_LEVELS[k]["label"],
            help="Choose how severe your predicted 2027–2028 AI sell-off would be.",
        )
        st.caption(AI_BUBBLE_SEVERITY_LEVELS[stress_severity]["description"])
    else:
        stress_severity = None
        if stress_scenario != "none":
            st.caption(STRESS_SCENARIOS[stress_scenario]["description"])

    selected_meta = STRESS_SCENARIOS[stress_scenario]
    if selected_meta.get("learn_more_url"):
        with st.expander("For the curious", expanded=False):
            if selected_meta.get("learn_more_blurb"):
                st.caption(selected_meta["learn_more_blurb"])
            st.link_button(
                selected_meta.get("learn_more_label", "Read Historical Essay ↗"),
                url=selected_meta["learn_more_url"],
                use_container_width=True,
            )

    with st.expander("Model Parameters", expanded=False):
        sim_days = st.slider(
            "Simulation Horizon (Trading Days)",
            min_value=30,
            max_value=252,
            value=252,
            step=10,
            help="252 trading days = 1 full market year"
        )

        num_simulations = st.selectbox(
            "Monte Carlo Paths",
            options=[1000, 5000, 10000],
            index=2
        )

        vol_model_choice = st.radio(
            "Volatility Estimation Model",
            options=["Standard (Equal-Weighted)", "EWMA (RiskMetrics λ=0.94) — Recommended"],
            index=1,
            help="Standard weights all 2-year historical days equally. EWMA applies exponential decay (λ=0.94) to weight recent market volatility more heavily."
        )
        vol_model_key = "ewma" if "EWMA" in vol_model_choice else "standard"

    run_btn = st.button("▶ Run Quantitative Engine", type="primary", use_container_width=True)


# 6. Main Header
play_title_intro = not st.session_state.get("title_intro_played", False)
st.session_state.title_intro_played = True
title_state_class = "brand-title--animate" if play_title_intro else "brand-title--settled"
st.markdown(
    f'<h1 class="brand-title {title_state_class}" aria-label="StochastiQ">'
    f'<span class="bt-word">Stochasti<span class="bt-reveal bt-c-reveal">'
    f'<span class="bt-reveal-inner">c&nbsp;</span></span></span>'
    f'<span class="bt-word"><span class="bt-q">Q</span><span class="bt-reveal bt-rest-reveal">'
    f'<span class="bt-reveal-inner">uant Engine</span></span></span>'
    f'</h1>',
    unsafe_allow_html=True,
)
st.markdown('<hr class="editorial-header-rule">', unsafe_allow_html=True)
st.markdown(
    "Interactive equity risk & simulation engine combining **vectorized Monte Carlo modeling**, "
    "**historical & AI crash stress testing**, and **Gemini AI** executive briefs."
)

# 7. Execution Pipeline (Pre-computes chart vectors and frees heavy matrices from RAM)
# 7. Execution Pipeline (cached + serialized; only lightweight results are kept)
if run_btn:
    with st.spinner(f"Calibrating stochastic parameters and simulating {num_simulations:,} paths for {ticker_input.strip().upper()}..."):
        try:
            st.session_state.sim_data = compute_bundle(
                ticker_input.strip().upper(),
                sim_days,
                num_simulations,
                stress_scenario,
                vol_model_key,
                stress_severity,
            )
            st.session_state.analysis_done = True
            st.session_state.ai_memo = None
        except Exception as e:
            st.error(f"Execution Error: {str(e)}")
            st.session_state.analysis_done = False


# 8. Render Dashboard

if st.session_state.analysis_done and st.session_state.sim_data:
    bundle = st.session_state.sim_data
    sim = bundle["sim_summary"]
    risk = bundle["risk_results"]
    cur = bundle["currency"]
    spot = bundle["current_price"]

    if bundle.get("vol_model") == "ewma":
        st.info(
            f"**Volatility Regime: EWMA (Recent-Weighted)**  \n"
            f"**{bundle['vol_standard']*100:.2f}%** (2Y Avg) → **{bundle['vol_ewma']*100:.2f}%** (EWMA λ=0.94)  \n"
            f"Recent market turbulence carries higher weight in current risk projections. "
            f"Adjustable in Model Parameters."
        )

    if bundle["stress_mode"]:
        s_info = bundle.get("stress_info") or {}
        bench = bundle.get("benchmark_ticker", "^GSPC")
        eff_beta = s_info.get("effective_beta", bundle.get("beta", 1.0))
        raw_beta = s_info.get("raw_beta", eff_beta)
        beta_notes = []
        if bundle.get("beta_is_fallback"):
            beta_notes.append("fallback")
        if s_info.get("beta_was_clamped"):
            beta_notes.append(f"raw {raw_beta:.2f} capped")
        beta_detail = f" ({', '.join(beta_notes)})" if beta_notes else ""

        hypothetical_tag = " (Hypothetical Forecast)" if s_info.get("is_hypothetical") else ""

        st.warning(
            f"**STRESS SCENARIO ACTIVE — {s_info.get('label', 'Crisis Regime')}{hypothetical_tag}:** "
            f"Market Sensitivity (β vs. {bench}): **{eff_beta:.2f}**{beta_detail} | "
            f"Annualized Volatility: **{bundle['base_vol']*100:.1f}% → {bundle['effective_vol']*100:.1f}%** | "
            f"Annualized Drift: **{bundle['base_drift']*100:.1f}% → {bundle['effective_drift']*100:.1f}%**"
        )

    # --- Section A: Top KPI Cards (3+2 Responsive Layout) ---
    st.subheader(f"Key Quantitative Metrics — {bundle['ticker']}")

    expected_return_pct = ((sim["median_target"] - spot) / spot) * 100
    is_ewma = bundle.get("vol_model") == "ewma"
    if bundle["stress_mode"]:
        short_label = (bundle.get("stress_info") or {}).get("short_label", "Crisis Stress")
        vol_badge = f"Stressed · {short_label} (EWMA)" if is_ewma else f"Stressed · {short_label}"
    else:
        vol_badge = "EWMA (λ=0.94)" if is_ewma else "2Y Equal-Weighted"

    row1 = st.columns(3)
    row1[0].metric(
        label="Current Spot Price",
        value=f"{spot:.2f} {cur}",
        delta=f"Annualized drift: {bundle['effective_drift']*100:+.1f}%",
        delta_color="normal" if bundle["effective_drift"] >= 0 else "inverse",
    )
    row1[1].metric(
        label=f"Median Target ({bundle['sim_days']}d)",
        value=f"{sim['median_target']:.2f} {cur}",
        delta=f"{expected_return_pct:+.1f}% vs spot",
    )
    row1[2].metric(
        label="Annualized Volatility (σ)",
        value=f"{bundle['effective_vol']*100:.2f}%",
        delta=vol_badge,
        delta_color="inverse" if bundle["stress_mode"] else "off",
    )

    row2 = st.columns([1, 2, 2, 1])
    row2[1].metric(
        label="95% Daily CVaR (Tail Loss)",
        value=f"-{risk['cvar_95']*100:.2f}%",
        delta=f"Avg. worst 5% day · VaR -{risk['var_hist_95']*100:.2f}%",
        delta_color="inverse",
    )
    row2[2].metric(
        label="Max Historical Drawdown",
        value=f"{risk['max_drawdown']*100:.2f}%",
        delta="Worst 2Y peak-to-trough drop",
        delta_color="inverse",
    )

    st.divider()

    # --- Section B: Interactive Stochastic Charts ---
    st.subheader("Stochastic Price Projection & Terminal Distribution")
    chart_col1, chart_col2 = st.columns([3, 2])

    with chart_col1:
        st.markdown(
            f'<div class="chart-title">{bundle["ticker"]} — Monte Carlo GBM Price Cone '
            f'<span class="chart-subtitle">({bundle["num_simulations"]:,} paths)</span></div>',
            unsafe_allow_html=True,
        )
        fan_fig = build_fan_chart(bundle["bands"], bundle["ticker"], cur, bundle["num_simulations"])
        st.plotly_chart(fan_fig, use_container_width=True, config=PLOTLY_CONFIG)

    with chart_col2:
        st.markdown(
            '<div class="chart-title">Terminal Price Distribution</div>',
            unsafe_allow_html=True,
        )
        hist_fig = build_terminal_histogram(bundle["hist_data"], sim, spot, cur)
        st.plotly_chart(hist_fig, use_container_width=True, config=PLOTLY_CONFIG)

    # --- Section C: Scenario & Tail-Risk Breakdown Tables ---
    tab1, tab2 = st.tabs(["Price Percentiles", "Tail Risk (VaR & CVaR)"])

    with tab1:
        perc_df = pd.DataFrame({
            "Scenario": [
                "Bearish Tail (P5)",
                "Lower Quartile (P25)",
                "Median (P50)",
                "Expected Mean",
                "Upper Quartile (P75)",
                "Bullish Tail (P95)"
            ],
            f"Target ({cur})": [
                f"{sim['percentile_5']:.2f} {cur}",
                f"{sim['percentile_25']:.2f} {cur}",
                f"{sim['median_target']:.2f} {cur}",
                f"{sim['mean_target']:.2f} {cur}",
                f"{sim['percentile_75']:.2f} {cur}",
                f"{sim['percentile_95']:.2f} {cur}"
            ],
            "Return (%)": [
                f"{((sim['percentile_5'] - spot) / spot) * 100:+.2f}%",
                f"{((sim['percentile_25'] - spot) / spot) * 100:+.2f}%",
                f"{((sim['median_target'] - spot) / spot) * 100:+.2f}%",
                f"{((sim['mean_target'] - spot) / spot) * 100:+.2f}%",
                f"{((sim['percentile_75'] - spot) / spot) * 100:+.2f}%",
                f"{((sim['percentile_95'] - spot) / spot) * 100:+.2f}%"
            ]
        })
        st.dataframe(perc_df, use_container_width=True, hide_index=True)

    with tab2:
        risk_df = pd.DataFrame({
            "Confidence": ["95% (α = 0.05)", "99% (α = 0.01)"],
            "Param. VaR": [
                f"-{risk['var_param_95']*100:.2f}%",
                f"-{risk['var_param_99']*100:.2f}%"
            ],
            "Hist. VaR": [
                f"-{risk['var_hist_95']*100:.2f}%",
                f"-{risk['var_hist_99']*100:.2f}%"
            ],
            "CVaR (ES)": [
                f"-{risk['cvar_95']*100:.2f}%",
                f"-{risk['cvar_99']*100:.2f}%"
            ]
        })
        st.dataframe(risk_df, use_container_width=True, hide_index=True)
        st.caption(
            "Parametric (Gaussian) VaR vs. Historical (Empirical) daily VaR, "
            "and Conditional VaR / Expected Shortfall (average loss on the worst 5% or 1% of trading days)."
        )

    st.divider()

    # --- Section D: Isolated Gemini AI Report Fragment ---
    render_ai_report_section(bundle)

else:
    with st.container(border=True):
        st.markdown(
            """### How to Start

Configure an equity symbol and optional market crash scenario in the left control panel (top-left `»` icon), then click **▶ Run Quantitative Engine** to generate forward price distributions, historical tail-risk metrics, and an executive risk brief.

**Some Suggested Tickers** *(supports any global equity symbol listed on Yahoo Finance)*
* **U.S. Equities:** `NVDA` · `AAPL` · `MSFT` · `GOOGL` · `KO` · `JPM`
* **Borsa İstanbul (BIST):** `THYAO.IS` · `GARAN.IS` · `AKBNK.IS` · `ASELS.IS` · `KCHOL.IS`

---
*Disclaimer: All simulations, stress scenarios, and risk figures are mathematical outputs based on historical data and model assumptions. They are intended strictly for educational and analytical purposes and do not constitute financial advice.*"""
        )