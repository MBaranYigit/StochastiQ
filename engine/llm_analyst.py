import os
import re
import ssl
import json
import time
import math
import urllib.request
import urllib.error
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Settings ----------------------------------------------------------------
TOTAL_TIME_BUDGET = 45      # total time budget across all model attempts (seconds)
PER_CALL_TIMEOUT = 25       # upper limit for a single API call (seconds)
MAX_MODELS_TO_TRY = 4       # maximum number of models to try
MAX_OUTPUT_TOKENS = 8192    # kept high so thinking models don't return empty text

_EXCLUDE = ("tts", "image", "live", "audio", "embedding", "robotics",
            "computer-use", "learnlm", "gemma")


def _format_currency(amount: float, currency: str) -> str:
    """Formats currency safely so Streamlit Markdown never confuses '$' with LaTeX math."""
    if currency == "$":
        return f"USD {amount:.2f}"
    return f"{amount:.2f} {currency}"


def _rank(name: str) -> int:
    """Lower score = tried first. Lite models have the most generous free quotas."""
    score = 0
    if "flash" not in name:
        score += 10
    if "lite" not in name:
        score += 2
    if "preview" in name or "exp" in name:
        score += 3
    return score


def _get_available_gemini_models(api_key: str, ssl_ctx: ssl.SSLContext) -> list:
    """
    Queries the Google API dynamically to discover which Gemini models are active
    for this user's API key, prioritizing stable Flash models for speed and availability.
    """
    url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"
    try:
        req = urllib.request.Request(url, headers={"x-goog-api-key": api_key})
        with urllib.request.urlopen(req, timeout=10, context=ssl_ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        models = []
        for m in data.get("models", []):
            name = m.get("name", "").replace("models/", "")
            if ("generateContent" in m.get("supportedGenerationMethods", [])
                    and name.startswith("gemini")
                    and not any(x in name for x in _EXCLUDE)):
                models.append(name)

        # Newer versions first (reverse alphabetical), then a stable sort by reliability rank
        return sorted(sorted(models, reverse=True), key=_rank)
    except Exception:
        # Safe fallback list if the model listing call fails
        return ["gemini-flash-latest", "gemini-flash-lite-latest"]


def _call_gemini(model: str, key: str, prompt: str, ctx, timeout: int = PER_CALL_TIMEOUT) -> str:
    """Sends a request to a single Gemini model. Raises an exception on failure."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.55, "maxOutputTokens": MAX_OUTPUT_TOKENS},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    candidates = result.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"no candidates ({result.get('promptFeedback')})")

    cand = candidates[0]
    parts = cand.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise RuntimeError(f"empty text (finishReason={cand.get('finishReason')})")
    return text


def _format_stress_note(stress_mode: bool, stress_info: dict | None = None) -> str:
    """Build a plain-English stress scenario note without hardcoded multiplier assumptions."""
    if stress_info and stress_info.get("is_stress"):
        scenario_type = (
            "hypothetical forecast scenario"
            if stress_info.get("is_hypothetical")
            else "historical stress scenario"
        )
        return (
            f" (with the {stress_info['label']} {scenario_type} applied "
            f"using a market sensitivity Beta of {stress_info.get('effective_beta', 1.0):.2f})"
        )
    if stress_mode:
        return " (with a macro stress scenario applied)"
    return ""


def _build_deterministic_quant_report(
    ticker: str,
    data: dict,
    sim_results: dict,
    risk_results: dict,
    sim_days: int,
    stress_mode: bool = False,
    fallback_reason: str = "High Server Demand",
    stress_info: dict | None = None,
) -> str:
    """
    Dynamic Rule-Based Quant Reporting Engine (Zero-Downtime Fallback) — Draft 1 Style.
    """
    cur = data.get("currency", "$")
    spot_str = _format_currency(data["current_price"], cur)
    mean_str = _format_currency(sim_results["mean_target"], cur)
    med_str = _format_currency(sim_results["median_target"], cur)
    p5_str = _format_currency(sim_results["percentile_5"], cur)
    p95_str = _format_currency(sim_results["percentile_95"], cur)

    t = sim_days / 252.0
    sigma = data["annualized_volatility"]
    mu = data["annualized_drift"]
    d2 = ((mu - 0.5 * (sigma ** 2)) * t) / (sigma * math.sqrt(t)) if (sigma > 0 and t > 0) else 0.0
    prob_above = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0))) * 100.0
    paths_out_of_10 = round(prob_above / 10.0)

    vh95 = risk_results["var_hist_95"] * 100
    cvar95 = risk_results["cvar_95"] * 100
    mdd = risk_results["max_drawdown"] * 100

    stress_note = _format_stress_note(stress_mode, stress_info)

    if prob_above >= 55:
        momentum_comment = (
            f"its historical upward trend is strong enough that roughly **{paths_out_of_10} out of 10** "
            f"simulated paths (**{prob_above:.1f}%**) still finish in profit."
        )
    elif prob_above >= 45:
        momentum_comment = (
            f"its historical trend and daily volatility largely balance out, leaving roughly **{paths_out_of_10} out of 10** "
            f"simulated paths (**{prob_above:.1f}%**) above the starting price."
        )
    else:
        momentum_comment = (
            f"high volatility and weak historical trend pull the majority of paths downward, with only about "
            f"**{paths_out_of_10} out of 10** simulated paths (**{prob_above:.1f}%**) finishing above today's price."
        )

    return f"""Under the selected model assumptions{stress_note} over a **{sim_days}-trading-day** horizon, the median simulated price for **{ticker}** is **{med_str}** (compared to the current price of **{spot_str}**), with approximately **{prob_above:.1f}%** of simulated outcomes ending above today's price.

* **Upward Momentum vs. Daily Swings:** Even though the stock experiences wide price swings—creating a broad 90% range between **{p5_str}** (5th percentile) and **{p95_str}** (95th percentile)—{momentum_comment}
* **Why the Average is Higher than the Median:** The average simulated price (**{mean_str}**) sits noticeably higher than the typical middle outcome (**{med_str}**). This happens because a small number of strong rally scenarios pull the average up; therefore, the **median ({med_str})** is a more realistic benchmark for a typical scenario than the overall average.
* **What Happens on the Worst Days:** On 95% of historical trading days, single-day drops stayed milder than **-{vh95:.2f}%** (VaR). However, during the worst 5% of market sell-offs, losses did not just stop there—they deepened to an average drop of **-{cvar95:.2f}%** (CVaR), with a worst two-year peak-to-bottom decline of **{mdd:.2f}%**.

*Note: These figures and insights are based strictly on historical data and model assumptions. They represent mathematical model outputs rather than predictions and are not financial advice.*"""


def generate_risk_memo(
    ticker: str,
    data: dict,
    sim_results: dict,
    risk_results: dict,
    sim_days: int,
    stress_mode: bool = False,
    stress_info: dict | None = None,
) -> str:
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return _build_deterministic_quant_report(
            ticker, data, sim_results, risk_results, sim_days, stress_mode,
            fallback_reason="Missing GEMINI_API_KEY in .env",
            stress_info=stress_info,
        )

    clean_key = api_key.strip()
    cur = data.get("currency", "$")
    cur_code = "USD" if cur == "$" else "TRY"

    t = sim_days / 252.0
    sigma = data["annualized_volatility"]
    mu = data["annualized_drift"]
    d2 = ((mu - 0.5 * (sigma ** 2)) * t) / (sigma * math.sqrt(t)) if (sigma > 0 and t > 0) else 0.0
    prob_above = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0))) * 100.0
    paths_out_of_10 = round(prob_above / 10.0)

    stress_context = _format_stress_note(stress_mode, stress_info)
    median_ret_pct = (
        ((sim_results["median_target"] - data["current_price"]) / data["current_price"]) * 100.0
        if data["current_price"] > 0
        else 0.0
    )

    prompt_text = (
        f"You are an equity risk analyst writing a concise, plain-English risk brief for {ticker}.\n"
        f"Tone & Style Rules:\n"
        f"- Keep a calm, clear, institutional-yet-accessible tone with ZERO academic jargon "
        f"(never use words like leptokurtic, Gaussian, stochastic, heteroskedasticity, or variance drag).\n"
        f"- Never use the '$' symbol; always write '{cur_code}' before prices (e.g., '{cur_code} 216.00').\n"
        f"- Use ONLY the exact numbers provided below—never invent or round them inconsistently.\n"
        f"- Use Markdown bolding (**...**) on key figures and short scannable takeaways.\n"
        f"- Write fresh, original phrasing tailored specifically to what stands out in THIS stock's numbers "
        f"and regime. Do NOT open with a generic boilerplate sentence like 'Under the selected model assumptions...'.\n\n"
        f"Model Data Snapshot:\n"
        f"- Ticker: {ticker}\n"
        f"- Horizon: {sim_days} trading days\n"
        f"- Regime: {stress_context.strip(' ()') if stress_context else 'Baseline (2-year historical calibration)'}\n"
        f"- Current Spot Price: {cur_code} {data['current_price']:.2f}\n"
        f"- Annualized Volatility: {sigma * 100:.1f}%\n"
        f"- Annualized Drift: {mu * 100:+.1f}%\n"
        f"- Median Target (P50): {cur_code} {sim_results['median_target']:.2f} ({median_ret_pct:+.1f}% vs. spot)\n"
        f"- Expected Mean Target: {cur_code} {sim_results['mean_target']:.2f}\n"
        f"- 90% Simulated Range (P5 to P95): {cur_code} {sim_results['percentile_5']:.2f} to {cur_code} {sim_results['percentile_95']:.2f}\n"
        f"- Simulated Paths Finishing Above Spot: {prob_above:.1f}% (~{paths_out_of_10} out of 10 paths)\n"
        f"- 95% Daily Historical VaR (actual worst-5% threshold): -{risk_results['var_hist_95'] * 100:.2f}%\n"
        f"- 95% Daily CVaR / Average Loss on Worst 5% of Days: -{risk_results['cvar_95'] * 100:.2f}%\n"
        f"- Worst 2-Year Peak-to-Bottom Drawdown: {risk_results['max_drawdown'] * 100:.2f}%\n\n"
        f"Required Structure:\n"
        f"1. **Opening Paragraph (2–3 sentences):** Lead directly with the most interesting insight for {ticker} "
        f"(for example, whether heavy volatility is dragging the median below spot, whether strong trend carries most "
        f"paths higher, or how the active stress scenario reshapes risk), naturally weaving in the horizon, spot price, "
        f"median target, and probability of finishing above spot.\n"
        f"2. **Exactly 3 Bullet Points** (each starting with a concise bold thematic title tailored to the data, ~2 sentences each):\n"
        f"   - Bullet 1: Trend vs. Daily Swings — interpret the 90% range (P5 to P95), annualized volatility, and what "
        f"~{paths_out_of_10} out of 10 paths ({prob_above:.1f}%) finishing above spot implies.\n"
        f"   - Bullet 2: Mean vs. Median Gap — explain in plain English why the average target ({cur_code} {sim_results['mean_target']:.2f}) "
        f"sits above the median ({cur_code} {sim_results['median_target']:.2f}) due to upside outliers, making the median "
        f"the more grounded benchmark for a typical outcome.\n"
        f"   - Bullet 3: Worst-Day Tail Risk — put the daily VaR (-{risk_results['var_hist_95'] * 100:.2f}%), average worst-5% day "
        f"loss CVaR (-{risk_results['cvar_95'] * 100:.2f}%), and 2-year max drawdown ({risk_results['max_drawdown'] * 100:.2f}%) "
        f"into plain, practical perspective.\n"
        f"3. **Final Italic Disclaimer (exact text):**\n"
        f"*Note: These figures and insights are based strictly on historical data and model assumptions. They represent mathematical model outputs rather than predictions and are not financial advice.*"
    )

    ssl_ctx = ssl.create_default_context()
    available_models = _get_available_gemini_models(clean_key, ssl_ctx)[:MAX_MODELS_TO_TRY]
    diagnostics = []
    deadline = time.time() + TOTAL_TIME_BUDGET

    for model_name in available_models:
        if time.time() > deadline:
            diagnostics.append("time budget exceeded")
            break

        for attempt in range(2):  # retry once on 429/503
            try:
                remaining = max(5, int(deadline - time.time()))
                text = _call_gemini(
                    model_name, clean_key, prompt_text, ssl_ctx,
                    timeout=min(PER_CALL_TIMEOUT, remaining)
                )
                clean_text = text.replace("$", "USD ")
                return f"{clean_text}\n\n---\n*🟢 Generated live via **Google Gemini (`{model_name}`)** API*"

            except urllib.error.HTTPError as e:
                raw = ""
                msg = ""
                try:
                    raw = e.read().decode("utf-8")
                    msg = json.loads(raw).get("error", {}).get("message", "")
                except Exception:
                    pass
                diagnostics.append(f"{model_name}: HTTP {e.code} {msg[:100]}")

                # 429/503: if Google's suggested delay is short, wait and retry the same model
                if e.code in (429, 503) and attempt == 0:
                    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', raw)
                    wait = float(m.group(1)) + 1 if m else 5
                    if wait <= 25 and time.time() + wait < deadline:
                        time.sleep(wait)
                        continue
                break  # 404, 400, 403 or a long wait: move on to the next model

            except Exception as e:
                diagnostics.append(f"{model_name}: {type(e).__name__} {str(e)[:100]}")
                break

    diag_str = " | ".join(diagnostics) if diagnostics else "No active models responded"
    return _build_deterministic_quant_report(
        ticker,
        data,
        sim_results,
        risk_results,
        sim_days,
        stress_mode,
        fallback_reason=diag_str,
        stress_info=stress_info,
    )