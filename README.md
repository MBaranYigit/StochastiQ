# StochastiQ: Equity Risk & Simulation Engine

**Live Demo:** https://stochastiqv1.streamlit.app

**StochastiQ** is an interactive equity risk and simulation engine built with Python, NumPy, Pandas, Plotly, and Streamlit. It combines vectorized Geometric Brownian Motion (GBM) Monte Carlo modeling, CAPM Beta-scaled market crash stress tests, and historical/parametric tail-risk metrics (VaR, CVaR, and Maximum Drawdown) with resilient Gemini AI executive reporting.

---

## 🎯 Features

* **Vectorized Monte Carlo Simulation:** Generates up to 10,000 forward price paths using Itô-adjusted Geometric Brownian Motion calibrated from 2-year historical daily returns.
* **Interactive Probability Fan Charts:** Displays aggregated 5th–95th percentile bands, 25th–75th interquartile ranges, and mean versus median trajectories—optimized for smooth rendering across desktop, tablet, and mobile screens.
* **Dual Volatility Regimes:** Switch between 2-year Equal-Weighted historical volatility (`ddof=1`) and RiskMetrics EWMA ($\lambda = 0.94$) to capture recent volatility clustering without distorting long-term drift.
* **Market Crash Stress Tests (`v1.3.0`):** Stress-tests any stock using CAPM Beta scaling against real historical crises (**The Great Depression: 1929–1939** and **Financial Crisis: 2008**, paired with *"For the curious"* Federal Reserve History essays) plus a hypothetical **The AI Bubble: 2027–2028** scenario with a 3-step severity slider (*Mild*, *Moderate*, *Severe*).
* **Tail-Risk Metrics:** Calculates daily Parametric VaR, Historical VaR, Conditional VaR (Expected Shortfall) at 95% and 99% confidence levels, and 2-year Maximum Drawdown.
* **AI & Deterministic Risk Summary:** Uses the Google Gemini REST API with a zero-downtime deterministic mathematical fallback to produce a structured, plain-English executive summary.

---

## 🧮 Methodology

### 1. Geometric Brownian Motion (Exact Discretization)
Asset prices are modeled under the stochastic differential equation:

$$dS_t = \mu S_t dt + \sigma S_t dW_t$$

Applying **Itô's Lemma** to $\ln(S_t)$ yields the exact discrete-time evolution step over $\Delta t = \frac{1}{252}$:

$$S_{t+\Delta t} = S_t \exp\left( \left(\mu - \frac{1}{2}\sigma^2\right)\Delta t + \sigma \sqrt{\Delta t} Z_t \right), \quad Z_t \sim \mathcal{N}(0, 1)$$

Annualized drift ($\mu = \bar{r}_{log} \times 252 + 0.5\sigma_{sample}^2$) is estimated from a 2-year historical lookback window.

### 2. Volatility Regimes: Equal-Weighted vs. RiskMetrics EWMA ($\lambda = 0.94$)
Users can dynamically switch between two volatility estimation models in the sidebar:
- **Standard Historical Volatility:** Weights all daily log-returns equally over the 2-year sample window (`ddof=1`).
- **EWMA Volatility ($\lambda = 0.94$):** Applies an Exponentially Weighted Moving Average with a decay factor of $\lambda = 0.94$ ($\alpha = 1 - \lambda = 0.06$), assigning greater weight to recent trading days to capture current market regimes:

$$\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1 - \lambda) r_{t-1}^2$$

*(Note: Long-term drift calibration preserves the 2-year sample variance so short-term volatility spikes do not artificially distort the stock's underlying trend).*

### 3. Value at Risk (VaR), CVaR & CAPM Beta Stress Testing
- **VaR & CVaR Calculation:** Compares Gaussian Parametric VaR against non-parametric Historical VaR and Expected Shortfall (CVaR) at $\alpha = 0.05$ and $\alpha = 0.01$, computed from actual 2-year historical simple returns.
- **Market Crash Stress Testing (`v1.3.0`):** Estimates each stock's 2-year CAPM Beta ($\beta$) against `^GSPC` (S&P 500) or `XU100.IS` (BIST 100 for `.IS` tickers). When a crisis scenario is selected, the model applies **regime replacement** to expected drift ($\mu_{\text{stress}} = \beta \cdot \mu_{\text{mkt,crisis}}$) and **CAPM variance decomposition** to expand systematic market volatility while preserving company-specific volatility:
  - **The Great Depression: 1929–1939** *(Acute 1929–1932 regime: −51.8%/yr market return, 45% market volatility)*
  - **Financial Crisis: 2008** *(2008 regime: −38.5% market return, 41% market volatility)*
  - **The AI Bubble: 2027–2028** *(Hypothetical forecast with Mild / Moderate / Severe tiers)*

---

## ⚠️ Model Limitations

- **Constant Forward Volatility & Volatility Clustering:** Standard GBM weights all historical days equally and keeps $\sigma$ constant across the simulation horizon. ✅ *(**Addressed in v1.2.0:** RiskMetrics EWMA ($\lambda = 0.94$) now captures recent volatility clustering for the starting estimate, though volatility remains constant along forward paths).*
- **Stress Test Scope:** Historical and hypothetical stress scenarios apply static crisis-regime parameters calibrated to market benchmarks and 2-year Beta; they do not model dynamic regime switching or changing correlations mid-simulation.
- **Fat Tails vs. Log-Normal Simulation:** Since simulated GBM log-returns are normally distributed (producing a log-normal terminal price distribution), the Monte Carlo paths themselves do not generate fat tails. Fat-tail behavior is captured when evaluating empirical historical returns rather than simulated GBM returns.
- **Interpretation of Outputs:** VaR figures, stress cones, and the 5th–95th percentile range are mathematical model outputs, not predictions.

---

## 🗺️ Roadmap

- **Volatility Modeling:** Implement RiskMetrics EWMA ($\lambda = 0.94$) to update the starting volatility and capture recent market regimes. ✅ *(**Completed in v1.2.0**)*
- **Historical & Hypothetical Crisis Stress Scenarios:** CAPM Beta-scaled stress testing for 1929–1939, 2008, and a selectable 3-tier 2027–2028 AI Bubble scenario, plus responsive layout polish. ✅ *(**Completed in v1.3.0**)*
- **Interactive Price & Technical Analytics (`v2.0`):** Add historical candlestick charts, moving averages, Bollinger Bands, RSI, and underwater drawdown visualizations.
- **Out-of-Sample Backtesting (`v2.0`):** Evaluate historical cone coverage and VaR breach frequency using the Kupiec POF (Proportion of Failures) test.

---

## 🛠️ Tech Stack

* **Core & Math:** Python, NumPy, Pandas, SciPy
* **Market Data:** Historical daily equity & benchmark price feeds (`yfinance`)
* **Frontend & Visualization:** Streamlit, Plotly
* **Reporting:** Google Gemini REST API with a deterministic Python fallback formatter

---

## 📌 Disclaimer

This is an educational project, not financial advice.
