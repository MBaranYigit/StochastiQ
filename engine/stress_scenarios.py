import math

# Normal post-war U.S. large-cap (S&P 500) baseline annualized volatility (~15.5%)
BASELINE_MARKET_VOL = 0.155

# Safety bounds on CAPM Beta during crisis scaling to prevent noisy outliers from exploding
BETA_MIN = 0.20
BETA_MAX = 3.00

AI_BUBBLE_SEVERITY_LEVELS = {
    "mild": {
        "label": "Mild",
        "market_crisis_return": -0.20,
        "market_crisis_vol": 0.28,
        "market_crisis_drift": float(math.log(1.0 - 0.20) + 0.5 * (0.28 ** 2)),
        "description": (
            "AI Reality Check (Hypothetical): -20% market drop with 28% market swings as AI hype cools."
        ),
    },
    "moderate": {
        "label": "Moderate",
        "market_crisis_return": -0.30,
        "market_crisis_vol": 0.35,
        "market_crisis_drift": float(math.log(1.0 - 0.30) + 0.5 * (0.35 ** 2)),
        "description": (
            "Dot-Com 2.0 Spending Bust (Hypothetical): -30% market drop with 35% market swings."
        ),
    },
    "severe": {
        "label": "Severe",
        "market_crisis_return": -0.42,
        "market_crisis_vol": 0.43,
        "market_crisis_drift": float(math.log(1.0 - 0.42) + 0.5 * (0.43 ** 2)),
        "description": (
            "Systemic AI Shock (Hypothetical): -42% market drop with 43% market swings spilling into credit & jobs."
        ),
    },
}

STRESS_SCENARIOS = {
    "none": {
        "label": "None (Baseline)",
        "short_label": "Baseline",
        "is_stress": False,
        "period_window": None,
        "historical_drawdown": None,
        "market_crisis_return": None,
        "market_crisis_vol": None,
        "market_crisis_drift": None,
        "description": "Normal mode using the stock's own 2-year historical trend and volatility.",
    },
    "great_depression": {
        "label": "The Great Depression: 1929–1939",
        "short_label": "Great Depression (1929)",
        "is_stress": True,
        "period_window": "Sep 1929 – Jun 1932 (Acute Crash Phase)",
        "historical_drawdown": -0.862,
        "market_crisis_return": -0.518,
        "market_crisis_vol": 0.450,
        # Itô-consistent arithmetic market drift: ln(1 + R) + 0.5 * sigma^2
        "market_crisis_drift": float(math.log(1.0 - 0.518) + 0.5 * (0.450 ** 2)),
        "description": (
            "Historic structural collapse: S&P 500 fell -86.2% peak-to-trough "
            "(-51.8%/yr during 1929–1932) with ~45% market volatility."
        ),
        "learn_more_blurb": (
            "Explore how the 1929 stock crash, waves of bank failures, and tight monetary policy "
            "turned a market drop into a decade-long global depression."
        ),
        "learn_more_label": "Read on Federal Reserve History ↗",
        "learn_more_url": "https://www.federalreservehistory.org/essays/great-depression",
    },
    "gfc_2008": {
        "label": "Financial Crisis: 2008",
        "short_label": "Financial Crisis (2008)",
        "is_stress": True,
        "period_window": "Oct 2007 – Mar 2009 (Calendar 2008 Acute Regime)",
        "historical_drawdown": -0.568,
        "market_crisis_return": -0.385,
        "market_crisis_vol": 0.410,
        # Itô-consistent arithmetic market drift: ln(1 + R) + 0.5 * sigma^2
        "market_crisis_drift": float(math.log(1.0 - 0.385) + 0.5 * (0.410 ** 2)),
        "description": (
            "Global banking & credit freeze: S&P 500 fell -38.5% in 2008 "
            "(-56.8% peak-to-trough) with ~41% market volatility."
        ),
        "learn_more_blurb": (
            "Explore how the U.S. housing bubble and subprime mortgage losses froze global banking—"
            "and how emergency Fed intervention prevented another 1929."
        ),
        "learn_more_label": "Read on Federal Reserve History ↗",
        "learn_more_url": "https://www.federalreservehistory.org/essays/great-recession-of-200709",
    },
    "ai_bubble_2027": {
        "label": "The AI Bubble: 2027–2028",
        "short_label": "AI Bubble (2027–28)",
        "is_stress": True,
        "is_hypothetical": True,
        "has_severity": True,
        "default_severity": "moderate",
        "period_window": "2027–2028 Hypothetical Forecast",
        "historical_drawdown": None,
        "market_crisis_return": AI_BUBBLE_SEVERITY_LEVELS["moderate"]["market_crisis_return"],
        "market_crisis_vol": AI_BUBBLE_SEVERITY_LEVELS["moderate"]["market_crisis_vol"],
        "market_crisis_drift": AI_BUBBLE_SEVERITY_LEVELS["moderate"]["market_crisis_drift"],
        "description": AI_BUBBLE_SEVERITY_LEVELS["moderate"]["description"],
    },
}


def apply_stress_scenario(
    base_drift: float,
    base_vol: float,
    beta: float,
    scenario_key: str = "none",
    severity: str | None = None,
) -> dict:
    """Apply a baseline or CAPM Beta-scaled crisis regime to drift and volatility."""
    if scenario_key not in STRESS_SCENARIOS:
        raise ValueError(f"Unknown stress scenario key: '{scenario_key}'")

    scenario = STRESS_SCENARIOS[scenario_key]
    raw_beta = float(beta) if math.isfinite(beta) else 1.0

    if not scenario["is_stress"]:
        return {
            "scenario_key": scenario_key,
            "label": scenario["label"],
            "short_label": scenario["short_label"],
            "is_stress": False,
            "is_hypothetical": False,
            "severity": None,
            "severity_label": None,
            "effective_drift": float(base_drift),
            "effective_vol": float(base_vol),
            "raw_beta": raw_beta,
            "effective_beta": raw_beta,
            "beta_was_clamped": False,
            "market_crisis_vol": None,
            "market_crisis_return": None,
            "historical_drawdown": None,
            "description": scenario["description"],
        }

    is_hypothetical = bool(scenario.get("is_hypothetical", False))
    if scenario.get("has_severity"):
        sev_key = (severity or scenario.get("default_severity", "moderate")).lower()
        if sev_key not in AI_BUBBLE_SEVERITY_LEVELS:
            raise ValueError(f"Unknown AI Bubble severity level: '{sev_key}'")
        sev = AI_BUBBLE_SEVERITY_LEVELS[sev_key]
        crisis_drift = sev["market_crisis_drift"]
        crisis_vol = sev["market_crisis_vol"]
        crisis_return = sev["market_crisis_return"]
        label = f"{scenario['label']} ({sev['label']})"
        short_label = f"AI Bubble · {sev['label']}"
        severity_out = sev_key
        severity_label = sev["label"]
        description = sev["description"]
    else:
        crisis_drift = scenario["market_crisis_drift"]
        crisis_vol = scenario["market_crisis_vol"]
        crisis_return = scenario["market_crisis_return"]
        label = scenario["label"]
        short_label = scenario["short_label"]
        severity_out = None
        severity_label = None
        description = scenario["description"]

    effective_beta = max(BETA_MIN, min(BETA_MAX, raw_beta))
    beta_was_clamped = not math.isclose(raw_beta, effective_beta, abs_tol=1e-9)

    # Regime Replacement Drift: crisis market drift scaled by CAPM Beta
    effective_drift = float(effective_beta * crisis_drift)

    # CAPM Variance Decomposition: expand systematic market risk while preserving idiosyncratic risk
    systematic_normal_var = (effective_beta * BASELINE_MARKET_VOL) ** 2
    idiosyncratic_var = max(0.0, (float(base_vol) ** 2) - systematic_normal_var)
    systematic_crisis_var = (effective_beta * crisis_vol) ** 2
    effective_vol = float(math.sqrt(systematic_crisis_var + idiosyncratic_var))

    return {
        "scenario_key": scenario_key,
        "label": label,
        "short_label": short_label,
        "is_stress": True,
        "is_hypothetical": is_hypothetical,
        "severity": severity_out,
        "severity_label": severity_label,
        "effective_drift": effective_drift,
        "effective_vol": effective_vol,
        "raw_beta": raw_beta,
        "effective_beta": effective_beta,
        "beta_was_clamped": beta_was_clamped,
        "market_crisis_vol": crisis_vol,
        "market_crisis_return": crisis_return,
        "historical_drawdown": scenario["historical_drawdown"],
        "description": description,
    }


if __name__ == "__main__":
    print("=== STRESS SCENARIOS SANITY CHECK ===")
    none_res = apply_stress_scenario(base_drift=0.22, base_vol=0.35, beta=1.3, scenario_key="none")
    assert none_res["effective_drift"] == 0.22 and none_res["effective_vol"] == 0.35
    print(f"Baseline Check : drift={none_res['effective_drift']:.4f}, vol={none_res['effective_vol']:.4f}")

    for key in ("gfc_2008", "great_depression"):
        spy = apply_stress_scenario(base_drift=0.10, base_vol=0.155, beta=1.0, scenario_key=key)
        spy_1y_median_ret = math.exp(spy["effective_drift"] - 0.5 * (spy["effective_vol"] ** 2)) - 1.0
        print(
            f"[{key}] SPY (beta=1.0): vol={spy['effective_vol']*100:.2f}%, "
            f"1Y median return={spy_1y_median_ret*100:.2f}%"
        )

    for sev in ("mild", "moderate", "severe"):
        spy_ai = apply_stress_scenario(
            base_drift=0.10, base_vol=0.155, beta=1.0, scenario_key="ai_bubble_2027", severity=sev
        )
        spy_ai_1y = math.exp(spy_ai["effective_drift"] - 0.5 * (spy_ai["effective_vol"] ** 2)) - 1.0
        print(
            f"[ai_bubble_2027:{sev}] SPY (beta=1.0): vol={spy_ai['effective_vol']*100:.2f}%, "
            f"1Y median return={spy_ai_1y*100:.2f}%"
        )

    ko = apply_stress_scenario(base_drift=0.08, base_vol=0.16, beta=0.6, scenario_key="gfc_2008")
    nvda = apply_stress_scenario(base_drift=0.45, base_vol=0.48, beta=1.7, scenario_key="gfc_2008")
    print(f"[gfc_2008] KO (beta=0.6): vol={ko['effective_vol']*100:.2f}%, drift={ko['effective_drift']*100:.2f}%")
    print(f"[gfc_2008] NVDA (beta=1.7): vol={nvda['effective_vol']*100:.2f}%, drift={nvda['effective_drift']*100:.2f}%")

    low_clamp = apply_stress_scenario(0.10, 0.20, beta=-0.5, scenario_key="gfc_2008")
    high_clamp = apply_stress_scenario(0.10, 0.20, beta=4.5, scenario_key="gfc_2008")
    assert low_clamp["beta_was_clamped"] and low_clamp["effective_beta"] == BETA_MIN
    assert high_clamp["beta_was_clamped"] and high_clamp["effective_beta"] == BETA_MAX
    print(f"Clamp Check    : -0.5 -> {low_clamp['effective_beta']:.2f}, 4.5 -> {high_clamp['effective_beta']:.2f}")
