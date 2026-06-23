"""
Forecast Policy Configurations.

Each policy is a dict of parameters that drives the unified inference pipeline.
Manager users see only the business labels (Conservative, Growth, etc.).
The internal "engine" key maps to the ML model used in background.

Parameters reference:
  engine:                ML model key (or None for non-ML policies)
  continuity_weight:     0.0-1.0 — how much the seasonal index blends toward
                         the baseline RF pattern (0=pure ACT seasonality,
                         1=pure baseline RF seasonality)
  growth_bias:           multiplier applied to PL predictions at the end
                         (<1 dampens, >1 amplifies)
  smooth_window:         rolling mean window for output smoothing (0=none)
  apply_business_rules:  apply BS carry-forward, CAPEX zero-inflated,
                         seasonality overlays
  confidence_band_pct:   ± percentage band around the prediction for
                         confidence intervals (low/high)
"""

POLICY_CONFIGS: dict[str, dict] = {
    "conservative": {
        "label":                "Conservative",
        "engine":               "random_forest",
        "continuity_weight":    0.70,
        "growth_bias":          0.95,
        "smooth_window":        3,
        "apply_business_rules": True,
        "confidence_band_pct":  5.0,
    },
    "growth_strategy": {
        "label":                "Growth Strategy",
        "engine":               "gradient_boosting",
        "continuity_weight":    0.30,
        "growth_bias":          1.05,
        "smooth_window":        0,
        "apply_business_rules": True,
        "confidence_band_pct":  15.0,
    },
    "statistical_trend": {
        "label":                "Statistical Trend",
        "engine":               "linear_regression",
        "continuity_weight":    0.00,
        "growth_bias":          1.00,
        "smooth_window":        0,
        "apply_business_rules": False,
        "confidence_band_pct":  10.0,
    },
    "hybrid_fpa": {
        "label":                "Hybrid FP&A",
        "engine":               "gradient_boosting",
        "continuity_weight":    0.75,
        "growth_bias":          1.00,
        "smooth_window":        2,
        "apply_business_rules": True,
        "confidence_band_pct":  8.0,
    },
    "reference_scenario": {
        "label":                "Reference Scenario",
        "engine":               None,
        "continuity_weight":    1.00,
        "growth_bias":          1.00,
        "smooth_window":        0,
        "apply_business_rules": False,
        "confidence_band_pct":  3.0,
    },
    "manual_only": {
        "label":                "Manual Only",
        "engine":               None,
        "continuity_weight":    None,
        "growth_bias":          None,
        "smooth_window":        0,
        "apply_business_rules": False,
        "confidence_band_pct":  None,
    },
}


def get_policy(key: str) -> dict:
    """Returns a policy config by key. Raises KeyError if unknown."""
    if key not in POLICY_CONFIGS:
        raise KeyError(f"Unknown forecast policy: '{key}'. "
                       f"Valid keys: {list(POLICY_CONFIGS.keys())}")
    return POLICY_CONFIGS[key]


def list_policies() -> list[str]:
    """Returns all policy keys in Manager-facing order."""
    return list(POLICY_CONFIGS.keys())


def is_ml_policy(key: str) -> bool:
    """True if the policy uses an ML engine (not reference_scenario or manual_only)."""
    return get_policy(key).get("engine") is not None


def is_manual_only(key: str) -> bool:
    return key == "manual_only"


def is_reference_scenario(key: str) -> bool:
    return key == "reference_scenario"
