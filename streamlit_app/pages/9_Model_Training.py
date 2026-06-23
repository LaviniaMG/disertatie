"""
Forecast Operating System — Enterprise FP&A planning, continuity, governance & execution.

Manager view focuses on the financial planning workflow:
  Forecast Run Center · Continuity Engine · Governance & Approval · Output Summary

Technical view exposes the underlying ML engines, calibration, and diagnostics.
"""
import sys, os, glob, re, threading
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from datetime import datetime

import streamlit as st
import pandas as pd

_BG_RESULTS: dict[str, dict] = {}
_BG_LOCK = threading.Lock()


def _run_forecast_background(bg_key: str, **kwargs):
    """
    Rulează run_forecast() într-un thread daemon — fără apeluri st.*.
    Rezultatul e stocat în _BG_RESULTS[bg_key] după finalizare.
    Prinde ForecastCancelled și marchează run-ul ca 'failed' cu mesaj clar.
    """
    try:
        from ml.policy_executor import run_forecast
        result = run_forecast(**kwargs)
    except Exception as exc:
        import traceback
        from database.forecast_runs import ForecastCancelled
        _is_cancel = isinstance(exc, ForecastCancelled)
        result = {
            "status": "cancelled" if _is_cancel else "failed",
            "error": str(exc),
            "traceback": "" if _is_cancel else traceback.format_exc(),
            "run_id": kwargs.get("_run_id_hint", "—"),
            "n_rows": 0,
            "n_series_impacted": 0,
            "version": 1,
        }
    with _BG_LOCK:
        _BG_RESULTS[bg_key] = result
import plotly.graph_objects as go

from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.cache import (
    get_actuals, get_actuals_monthly_summary, get_dim_scenarios, get_fact_for_scenario,
)
from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header, kpi_card, apply_chart_layout,
    fmt_fin, fmt_pct,
    C_NAVY, C_NAVY_MID, C_GOLD, C_POS, C_NEG, C_NEUTRAL, C_WARN, C_BORDER,
    CHART_COLORS,
)


def _build_feature_dataset(*a, **kw):
    from ml.feature_engineering import build_feature_dataset
    return build_feature_dataset(*a, **kw)


def _get_train_module():
    from ml import train_model
    return train_model


def _get_model_feature_importance(*a, **kw):
    from ml.explainability import get_model_feature_importance
    return get_model_feature_importance(*a, **kw)
RUN_STATUS_RUNNING    = "running"
RUN_STATUS_CANCELLING = "cancelling"
RUN_STATUS_SUCCESS    = "success"
RUN_STATUS_FAILED     = "failed"
RUN_STATUS_PUBLISHED  = "published"


def _backend_run_forecast(**kwargs):
    from ml.policy_executor import run_forecast
    return run_forecast(**kwargs)


def _get_policy(code):
    from ml.policy_configs import get_policy
    return get_policy(code)


def _is_manual_only(code):
    from ml.policy_configs import is_manual_only
    return is_manual_only(code)


def _is_reference_scenario(code):
    from ml.policy_configs import is_reference_scenario
    return is_reference_scenario(code)


def _get_enhancements():
    from ml.model_enhancements import (
        run_hyperparameter_tuning,
        walk_forward_with_persistence,
        train_quantile_models,
        get_persisted_metrics,
        winsorize_target,
        select_features_by_importance,
    )
    return {
        "run_hyperparameter_tuning": run_hyperparameter_tuning,
        "walk_forward_with_persistence": walk_forward_with_persistence,
        "train_quantile_models": train_quantile_models,
        "get_persisted_metrics": get_persisted_metrics,
        "winsorize_target": winsorize_target,
        "select_features_by_importance": select_features_by_importance,
    }


def _get_active_run(target_scenario=None):
    from database.forecast_runs import get_active_run
    return get_active_run(target_scenario)


def _get_runs_for_scenario(code):
    from database.forecast_runs import get_runs_for_scenario
    return get_runs_for_scenario(code)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_classify_series(df: pd.DataFrame) -> pd.DataFrame:
    from ml.policy_executor import classify_series_by_type
    return classify_series_by_type(df)


from config.settings import MODEL_FOLDER

try:
    st.set_page_config(page_title="Sistem Operațional Prognoză — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()

if "_calib_metrics_loaded" not in st.session_state:
    _persisted = _get_train_module().load_calibration_metrics()
    if _persisted and "models" in _persisted:
        for _mn, _mv in _persisted["models"].items():
            if _mv.get("WAPE_mean") is not None:
                st.session_state[f"last_wape_{_mn}"] = _mv["WAPE_mean"]
            if _mv.get("Bias_mean") is not None:
                st.session_state[f"last_bias_{_mn}"] = _mv["Bias_mean"]
            if _mv.get("Accuracy") is not None:
                st.session_state[f"last_accuracy_{_mn}"] = _mv["Accuracy"]
    st.session_state["_calib_metrics_loaded"] = True


FORECAST_POLICIES = {
    "conservative": {
        "label": "Conservator",
        "icon": "◎",
        "tagline": "Stabilitate · Volatilitate redusă",
        "behavior": "Prioritizează realizările stabile, aplică ipoteze prudente, reduce riscul de supraestimare.",
        "best_for": "Scenarii de stres și perioade de incertitudine",
        "revenue_bias": "Scăzut",
        "risk": "Scăzut",
        "confidence": "Ridicat",
        "volatility": "Scăzut",
        "color": C_POS,
        "internal_engine": "random_forest",
    },
    "growth_strategy": {
        "label": "Strategie de Creștere",
        "icon": "▲",
        "tagline": "Continuare trend de creștere",
        "behavior": "Aplică logică ambițioasă pe baza momentum-ului. Necesită validare manuală explicită.",
        "best_for": "Plan strategic multi-an",
        "revenue_bias": "Ridicat",
        "risk": "Ridicat",
        "confidence": "Mediu",
        "volatility": "Ridicat",
        "color": "#EA580C",
        "internal_engine": "gradient_boosting",
    },
    "statistical_trend": {
        "label": "Tendință Statistică",
        "icon": "↗",
        "tagline": "Tendință istorică + medie mobilă",
        "behavior": "Extrapoleaza pe baza tendințelor istorice și mediilor mobile. Transparent și auditabil.",
        "best_for": "Benchmark de referință",
        "revenue_bias": "Mediu",
        "risk": "Scăzut",
        "confidence": "Ridicat",
        "volatility": "Scăzut",
        "color": C_NEUTRAL,
        "internal_engine": "linear_regression",
    },
    "hybrid_fpa": {
        "label": "FP&A Hibrid",
        "icon": "⊕",
        "tagline": "Continuitate + reguli financiare",
        "behavior": "Combină detecția algoritmică cu reguli de planificare și continuitatea față de RF anterior.",
        "best_for": "RF lunar de producție",
        "revenue_bias": "Mediu",
        "risk": "Mediu",
        "confidence": "Ridicat",
        "volatility": "Mediu",
        "color": C_GOLD,
        "internal_engine": "gradient_boosting",
    },
    "reference_scenario": {
        "label": "Scenariu de Referință",
        "icon": "▣",
        "tagline": "Continuitate față de RF/BDG anterior",
        "behavior": "Folosește scenariul RF sau BDG anterior ca punct de plecare. Ajustările sunt incrementale.",
        "best_for": "RF lunar cu devieri minime",
        "revenue_bias": "Scăzut",
        "risk": "Scăzut",
        "confidence": "Ridicat",
        "volatility": "Scăzut",
        "color": "#7C3AED",
        "internal_engine": "linear_regression",
    },
    "manual_only": {
        "label": "Doar Manual",
        "icon": "○",
        "tagline": "Fără generare automată",
        "behavior": "Toate valorile sunt introduse manual de planificatori. Control total al echipei FP&A.",
        "best_for": "Entități noi, istoric insuficient",
        "revenue_bias": "—",
        "risk": "—",
        "confidence": "—",
        "volatility": "—",
        "color": C_NEUTRAL,
        "internal_engine": None,
    },
}

WRITE_MODES = {
    "draft_forecast": {
        "label": "Prognoză Draft",
        "desc": "Salvează rezultatul în ForecastDraft. Necesită aprobare în Workflow Aprobare (pag. 10) pentru promovare în FinanceFact.",
    },
    "simulation_only": {
        "label": "Doar Simulare",
        "desc": "Calculează prognoza fără a scrie nimic în baza de date. Util pentru scenarii what-if.",
    },
}

PIPELINE_STEPS = [
    {"id": "actuals",    "label": "Încărcare Realizate",            "desc": "Perioadele inchise sunt preluate din ACT.",                    "progress": 10},
    {"id": "continuity", "label": "Aplicare Continuitate",          "desc": "RF-ul anterior este folosit ca baseline.",                     "progress": 22},
    {"id": "signals",    "label": "Detectare Semnale Financiare",   "desc": "Trend, sezonalitate, momentum si comparative sunt evaluate.",  "progress": 35},
    {"id": "baseline",   "label": "Generare Prognoză de Bază",     "desc": "Politica activa produce prognoza initiala pe perioade deschise.", "progress": 55},
    {"id": "rules",      "label": "Aplicare Reguli Financiare",     "desc": "Reguli per tip de cont: sezonalitate, BS carry-forward, CAPEX.", "progress": 70},
    {"id": "assumptions","label": "Aplicare Ipoteze",               "desc": "Ipoteze macro (inflatie, FX, dobanda) incorporate in prognoza.", "progress": 82},
    {"id": "overrides",  "label": "Aplicare Ajustări Manuale",      "desc": "Ajustarile aprobate ale planificatorilor sunt aplicate ultimele.", "progress": 92},
    {"id": "publish",    "label": "Publicare Prognoză",             "desc": "Forecastul intra in registry conform modului de scriere ales.",   "progress": 100},
]


def _step_label_ro(step) -> str:
    """Traduce id-ul/statusul pasului curent în eticheta română din PIPELINE_STEPS."""
    if not step:
        return "Inițializare…"
    for s in PIPELINE_STEPS:
        if step == s["id"] or step == s["label"]:
            return s["label"]
    _map = {"running": "În execuție", "queued": "În așteptare", "success": "Finalizat",
            "failed": "Eșuat", "cancelling": "Anulare în curs", "cancelled": "Anulat",
            "pending": "În așteptare"}
    return _map.get(str(step).lower(), str(step))


GOVERNANCE_STATES = [
    ("draft",     "Proiect",      C_NEUTRAL, "○"),
    ("review",    "În Revizuire", C_WARN,    "◑"),
    ("approved",  "Aprobat",      C_POS,     "◉"),
    ("published", "Publicat",     C_GOLD,    "★"),
]

ENGINE_META = {
    "random_forest": {
        "label": "Random Forest", "icon": "◆", "color": C_POS,
        "desc": "Robust, gestioneaza non-linearitati. Recomandat pentru productie.",
        "best_for": "Serii stabile cu sezonalitate clara",
    },
    "gradient_boosting": {
        "label": "Gradient Boosting", "icon": "▲", "color": "#FF9800",
        "desc": "Precizie maxima pe date complexe. Antrenament mai lent.",
        "best_for": "Date complexe cu relatii neliniare multiple",
    },
    "linear_regression": {
        "label": "Regresie Liniara", "icon": "↗", "color": C_NAVY_MID,
        "desc": "Simplu si rapid. Ideal ca benchmark si pentru serii liniare.",
        "best_for": "Date cu trend liniar clar",
    },
}



def _parse_rf_horizon(scenario_code: str, horizon_years: int = 2):
    """Parse RF06_2026 -> {rf_month:6, rf_year:2026, forecast_years:[2026,...]}
    horizon_years controls how many years appear (1-5)."""
    m = re.match(r"RF(\d{2})_(\d{4})", scenario_code.upper())
    if not m:
        return None
    rf_month = int(m.group(1))
    rf_year = int(m.group(2))
    forecast_years = [rf_year + i for i in range(horizon_years + 1)]
    return {"rf_month": rf_month, "rf_year": rf_year, "forecast_years": forecast_years}


def _open_locked_periods(scenario_code: str, horizon_years: int = 2) -> tuple[int, int]:
    """Returns (open_periods, locked_periods) for the given scenario code.

    Convenţie: RF06_2026 → prima lună FC = 6 → locked = rf_month - 1 = 5.
    Strip-ul afişat acoperă (horizon_years + 1) ani: rf_year + horizon_years ani viitori.
    open = (12 - locked) perioade în rf_year + horizon_years * 12 perioade în anii următori.
    """
    parsed = _parse_rf_horizon(scenario_code, horizon_years)
    if parsed:
        locked = max(0, parsed["rf_month"] - 1)
        open_p = (12 - locked) + (horizon_years * 12)
        return open_p, locked
    if scenario_code and scenario_code.upper().startswith("BDG"):
        return horizon_years * 12, 0
    return 0, 0


def _render_horizon_strip(scenario_code: str, horizon_years: int = 2):
    """Compact horizon visualizer: locked (navy) vs open (gold). Dynamic based on horizon_years.

    Convenţie: RF06_2026 → perioadele 1-5 sunt ACT (navy), perioadele 6-12 sunt FC (gold).
    """
    parsed = _parse_rf_horizon(scenario_code, horizon_years)
    if not parsed:
        if scenario_code and scenario_code.startswith("BDG"):
            try:
                year = int(scenario_code.split("_")[1])
            except Exception:
                year = datetime.now().year
            years_display = ", ".join(str(year + i) for i in range(horizon_years))
            st.caption(f"BDG — {horizon_years * 12} perioade deschise ({years_display})")
        else:
            st.caption("Orizont nedeterminat. Codul scenariului nu respecta formatul RF##_YYYY.")
        return
    rf_month, rf_year = parsed["rf_month"], parsed["rf_year"]
    for yr in parsed["forecast_years"]:
        cols = st.columns([1] + [1] * 12)
        cols[0].markdown(f"<div style='font-size:11px;font-weight:600;padding-top:4px'>{yr}</div>",
                          unsafe_allow_html=True)
        for p in range(1, 13):
            is_locked = (yr == rf_year and p < rf_month)
            bg = C_NAVY if is_locked else C_GOLD + "33"
            fg = "white" if is_locked else C_NAVY
            border = C_NAVY if is_locked else C_GOLD
            cols[p].markdown(
                f"<div style='background:{bg};color:{fg};border:1px solid {border};"
                f"text-align:center;border-radius:3px;padding:2px 0;font-size:10px;font-weight:600'>"
                f"P{p:02d}</div>",
                unsafe_allow_html=True,
            )


def _badge(text: str, color: str, bg: str | None = None) -> str:
    """Return inline HTML badge."""
    bg = bg or (color + "1A")
    return (
        f"<span style='display:inline-block;background:{bg};color:{color};"
        f"border:1px solid {color}55;border-radius:10px;padding:2px 10px;"
        f"font-size:11px;font-weight:600;margin:2px 4px 2px 0'>{text}</span>"
    )


_MODEL_CACHE: dict[str, dict] = {}


def _model_info(mn: str, load_object: bool = False) -> dict:
    """File metadata for a model. Only deserializes .pkl when load_object=True."""
    if mn in _MODEL_CACHE and (not load_object or _MODEL_CACHE[mn].get("model") is not None):
        return _MODEL_CACHE[mn]

    path = os.path.join(MODEL_FOLDER, f"{mn}.pkl")
    exists = os.path.exists(path)
    info = {"exists": exists, "path": path, "modified": None, "size_kb": 0, "model": None}
    if exists:
        info["modified"] = pd.Timestamp(os.path.getmtime(path), unit="s").strftime("%d.%m.%Y %H:%M")
        info["size_kb"] = round(os.path.getsize(path) / 1024, 1)
        if load_object:
            try:
                import joblib as _jl
                info["model"] = _jl.load(path)
            except Exception:
                pass
    _MODEL_CACHE[mn] = info
    return info


def _confidence_from_wape(wape) -> tuple[str, str]:
    """Map WAPE to confidence label. Thresholds reflect line-item FP&A reality (mixed accounts)."""
    if wape is None:
        return "Necunoscut", C_NEUTRAL
    if wape < 25:
        return "Inalta", C_POS
    if wape < 50:
        return "Buna", C_POS
    if wape < 75:
        return "Medie", C_WARN
    return "Redusa", C_NEG


def _best_calibration_mape() -> tuple[float | None, str | None]:
    """Returns (best_mape, engine_name) from session state."""
    best_mape, best_engine = None, None
    for mn in ENGINE_META:
        v = st.session_state.get(f"last_wape_{mn}")
        if v is not None and (best_mape is None or v < best_mape):
            best_mape, best_engine = v, mn
    return best_mape, best_engine


@st.cache_data(ttl=120, show_spinner=False)
def _scenario_pl_summary(scenario_code: str) -> dict:
    """Compute Revenue / OPEX / EBITDA / Net Profit from a scenario's facts."""
    out = {"revenue": 0.0, "opex": 0.0, "ebitda": 0.0, "net_profit": 0.0}
    if not scenario_code:
        return out
    try:
        df = get_fact_for_scenario(scenario_code)
    except Exception:
        return out
    _amt = "mtd_rpt_amount" if "mtd_rpt_amount" in (df.columns if df is not None else []) else "ytd_rpt_amount"
    if df is None or df.empty or _amt not in df.columns:
        return out
    import re as _re
    _ym = _re.search(r"(\d{4})$", scenario_code)
    if _ym and "fiscal_year" in df.columns:
        df = df[df["fiscal_year"] == int(_ym.group(1))]
    if "statement_type" in df.columns:
        df = df[df["statement_type"] == "PL"]
    if df.empty:
        return out
    rev = float(df[df[_amt] > 0][_amt].sum())
    opex = abs(float(df[df[_amt] < 0][_amt].sum()))
    out["revenue"] = rev
    out["opex"] = opex
    out["ebitda"] = rev - opex
    out["net_profit"] = (rev - opex) * 0.78
    return out


def _resolve_reference_scenarios(target_code: str, all_codes: list[str]) -> dict[str, str | None]:
    """Pick sensible default reference scenarios: previous RF, current BDG, prior-year ACT."""
    refs = {"prev_rf": None, "budget": None, "prior_year_act": None}
    if not target_code:
        return refs
    parsed = _parse_rf_horizon(target_code)
    if parsed:
        rf_month, rf_year = parsed["rf_month"], parsed["rf_year"]
        rf_candidates = [
            f"RF{(rf_month - 1):02d}_{rf_year}",
            f"RF12_{rf_year - 1}",
        ]
        for c in rf_candidates:
            if c in all_codes:
                refs["prev_rf"] = c
                break
        bdg = f"BDG_{rf_year}"
        if bdg in all_codes:
            refs["budget"] = bdg
        for c in all_codes:
            if c.upper() == f"ACT_{rf_year - 1}":
                refs["prior_year_act"] = c
                break
    return refs


def _format_aed(value: float, unit: str = "M") -> str:
    """Formatare valoare financiară fără simbol monedă — sufixul AED este adăugat explicit."""
    if value is None:
        return "—"
    try:
        return f"{fmt_fin(float(value), unit=unit, decimals=1, currency='')} AED"
    except Exception:
        return "—"


def _variance(actual: float, baseline: float) -> tuple[float, float]:
    delta = (actual or 0) - (baseline or 0)
    pct = (delta / abs(baseline) * 100.0) if baseline else 0.0
    return delta, pct


def _compute_live_signals(actuals_df: pd.DataFrame, best_wape: float | None) -> list[dict]:
    """
    Compute BUSINESS_SIGNALS from real ACT data where possible.
    Falls back gracefully for each signal if data is insufficient.
    Returns a list of signal dicts in the same format as BUSINESS_SIGNALS.
    """
    import numpy as _np

    def _safe_score(v, lo=0.0, hi=1.0):
        """Clamp to [0, 1]."""
        return float(max(lo, min(hi, v or 0.0)))

    signals = []

    monthly_totals: list[float] = []
    if not actuals_df.empty and "mtd_rpt_amount" in actuals_df.columns:
        try:
            _df = actuals_df.copy()
            if "statement_type" in _df.columns:
                _df = _df[_df["statement_type"].str.upper() == "PL"]
            _df = _df[_df["mtd_rpt_amount"].fillna(0) > 0]
            _by_month = (
                _df.sort_values(["fiscal_year", "period_id"])
                   .groupby(["fiscal_year", "period_id"])["mtd_rpt_amount"]
                   .sum()
                   .reset_index()
            )
            monthly_totals = _by_month["mtd_rpt_amount"].tolist()
        except Exception:
            pass

    recent_6 = monthly_totals[-6:] if len(monthly_totals) >= 6 else monthly_totals
    recent_3 = monthly_totals[-3:] if len(monthly_totals) >= 3 else monthly_totals
    prev_3   = monthly_totals[-6:-3] if len(monthly_totals) >= 6 else []

    try:
        if len(recent_6) >= 4:
            x = _np.arange(len(recent_6), dtype=float)
            y = _np.array(recent_6, dtype=float)
            y_std = y.std()
            if y_std > 0:
                slope = _np.polyfit(x, (y - y.mean()) / y_std, 1)[0]
                trend_score = _safe_score(0.5 + slope * 0.5)
            else:
                trend_score = 0.5
            trend_up = trend_score >= 0.5
        else:
            trend_score, trend_up = 0.5, True
    except Exception:
        trend_score, trend_up = 0.5, True
    signals.append({
        "name": "Forță Trend",
        "icon": "↗" if trend_up else "↘",
        "level": "Puternic" if trend_score >= 0.75 else ("Moderat" if trend_score >= 0.45 else "Slab"),
        "score": trend_score,
        "color": C_POS if trend_score >= 0.6 else (C_GOLD if trend_score >= 0.4 else C_NEG),
        "desc": "Direcția și viteza de evoluție pe ultimele 6 luni (ACT).",
    })

    try:
        last_12 = monthly_totals[-12:] if len(monthly_totals) >= 12 else monthly_totals
        if len(last_12) >= 4 and _np.mean(last_12) != 0:
            cov = _np.std(last_12) / abs(_np.mean(last_12))
            stab_score = _safe_score(1.0 - min(1.0, cov))
        else:
            stab_score = 0.5
    except Exception:
        stab_score = 0.5
    signals.append({
        "name": "Stabilitate Prognoză",
        "icon": "◉",
        "level": "Înaltă" if stab_score >= 0.7 else ("Medie" if stab_score >= 0.45 else "Redusă"),
        "score": stab_score,
        "color": C_POS if stab_score >= 0.65 else (C_GOLD if stab_score >= 0.45 else C_NEG),
        "desc": "Consistența lunară a veniturilor — volatilitate redusă = stabilitate ridicată.",
    })

    try:
        if len(monthly_totals) >= 14:
            arr = _np.array(monthly_totals, dtype=float)
            arr = (arr - arr.mean()) / (arr.std() or 1)
            lag12 = float(_np.correlate(arr[:-12], arr[12:])[0] / len(arr[:-12]))
            seas_score = _safe_score(abs(lag12))
            detected = seas_score >= 0.3
        else:
            seas_score, detected = 0.5, False
    except Exception:
        seas_score, detected = 0.5, False
    signals.append({
        "name": "Pattern Sezonier",
        "icon": "◈",
        "level": "Detectat" if detected else "Insuficient",
        "score": seas_score,
        "color": C_GOLD if detected else C_NEUTRAL,
        "desc": "Pattern-uri recurente lunare detectate din date ACT (min. 14 luni necesare).",
    })

    rf_cont_score = 1.0 if _engine_ready else 0.3
    signals.append({
        "name": "Continuitate RF",
        "icon": "↻",
        "level": "Păstrată" if _engine_ready else "Necalibrată",
        "score": rf_cont_score,
        "color": C_POS if _engine_ready else C_WARN,
        "desc": "Motor calibrat — baza pentru continuitate față de RF anterior.",
    })

    try:
        if recent_3 and prev_3:
            curr_avg = _np.mean(recent_3)
            prev_avg = _np.mean(prev_3)
            growth = (curr_avg - prev_avg) / abs(prev_avg) * 100.0 if prev_avg else 0.0
            grow_score = _safe_score(0.5 + growth / 20.0)
        else:
            growth, grow_score = 0.0, 0.5
    except Exception:
        growth, grow_score = 0.0, 0.5
    signals.append({
        "name": "Creștere Recentă",
        "icon": "▲" if growth >= 0 else "▼",
        "level": f"{growth:+.1f}%",
        "score": grow_score,
        "color": C_POS if growth >= 0 else C_NEG,
        "desc": "Momentum agregat pe ultimele 3 perioade închise față de precedentele 3.",
    })

    signals.append({
        "name": "Varianță vs Buget",
        "icon": "⊕",
        "level": "Nedisponibil",
        "score": 0.5,
        "color": C_NEUTRAL,
        "desc": "Poziționare YTD față de planul aprobat — accesibilă după rularea unui forecast BDG.",
    })

    try:
        mom_score = _safe_score((trend_score + stab_score + grow_score) / 3.0)
    except Exception:
        mom_score = 0.5
    signals.append({
        "name": "Momentum Operațional",
        "icon": "◆",
        "level": "Pozitiv" if mom_score >= 0.55 else ("Neutru" if mom_score >= 0.45 else "Negativ"),
        "score": mom_score,
        "color": C_POS if mom_score >= 0.6 else (C_NAVY_MID if mom_score >= 0.45 else C_NEG),
        "desc": "Indicator compus: trend, stabilitate și creștere recentă.",
    })

    if best_wape is not None:
        conf_score = _safe_score(1.0 - best_wape / 100.0)
        conf_label_sig, _ = _confidence_from_wape(best_wape)
    else:
        conf_score = 0.0
        conf_label_sig = "Necalibrat"
    signals.append({
        "name": "Încredere Prognoză",
        "icon": "★",
        "level": conf_label_sig,
        "score": conf_score,
        "color": C_POS if conf_score >= 0.7 else (C_GOLD if conf_score >= 0.5 else C_WARN),
        "desc": f"Fiabilitate globală a prognozei — WAPE {best_wape:.1f}%" if best_wape is not None else "Recalibrare necesară.",
    })

    return signals


page_header("Sistem Operațional de Prognoză")

_model_files  = glob.glob(os.path.join(MODEL_FOLDER, "*.pkl"))
_engine_ready = len(_model_files) > 0

@st.cache_data(ttl=60, show_spinner=False)
def _get_active_engine_cached() -> str | None:
    try:
        return _get_train_module().get_active_model_name()
    except Exception:
        return None

_active_engine_now = _get_active_engine_cached()
_selected_policy_key = st.session_state.get("selected_policy", "hybrid_fpa")
_active_policy = FORECAST_POLICIES.get(_selected_policy_key, FORECAST_POLICIES["hybrid_fpa"])

@st.cache_data(ttl=300, show_spinner=False)
def _get_actuals_meta() -> dict:
    """Returnează doar metadata (are date?, ani, nr. serii) fără să încarce rândurile."""
    try:
        from database.connection import get_connection as _gc
        conn = _gc()
        cur  = conn.cursor()
        cur.execute("""
            SELECT
                COUNT(*)                    AS n_rows,
                MIN(ff.fiscal_year)         AS yr_min,
                MAX(ff.fiscal_year)         AS yr_max,
                COUNT(DISTINCT ff.account_id) AS n_series
            FROM dbo.FinanceFact ff
            WHERE ff.scenario_code LIKE 'ACT%'
        """)
        row = cur.fetchone()
        conn.close()
        if row and row[0]:
            return {
                "has_data":  True,
                "yr_min":    int(row[1]),
                "yr_max":    int(row[2]),
                "n_series":  int(row[3]),
                "years":     list(range(int(row[1]), int(row[2]) + 1)),
            }
    except Exception:
        pass
    return {"has_data": False, "yr_min": None, "yr_max": None, "n_series": 0, "years": []}

_actuals_meta  = _get_actuals_meta()
_has_actuals   = _actuals_meta["has_data"]
_years_avail   = _actuals_meta["years"]
_coverage_label = (
    f"ACT {_actuals_meta['yr_min']}–{_actuals_meta['yr_max']}"
    if _has_actuals else "Fara date"
)

_all_actuals_df = pd.DataFrame()

_best_mape_top, _best_engine_top = _best_calibration_mape()
_conf_lbl_top, _conf_color_top = _confidence_from_wape(_best_mape_top)
_current_gov_stage = st.session_state.get("gov_current_stage", "review")
_gov_label = next((lbl for k, lbl, _, _ in GOVERNANCE_STATES if k == _current_gov_stage), "—")


@st.cache_data(ttl=10, show_spinner=False)
def _get_active_run_cached():
    try:
        from database.forecast_runs import get_active_run
        return get_active_run()
    except Exception:
        return None

if st.session_state.get("_bg_running"):
    try:
        _active_run = _get_active_run()
    except Exception:
        _active_run = None
else:
    _active_run = _get_active_run_cached()

if _active_run:
    _ar_target = _active_run.get("scenario_code", "—")
    _ar_step   = _step_label_ro(_active_run.get("current_step"))
    _ar_pct    = int(_active_run.get("progress_pct") or 0)
    _ar_policy = _active_run.get("policy_key") or "—"
    _ar_run_id = _active_run.get("forecast_run_id", "—")
    st.markdown(
        f"<div style='background:{C_GOLD}1A;border-left:4px solid {C_GOLD};"
        f"border-radius:6px;padding:10px 14px;margin:6px 0'>"
        f"<div style='font-size:12px;font-weight:700;color:{C_GOLD}'>"
        f"FORECAST IN RULARE · Run #{_ar_run_id}</div>"
        f"<div style='font-size:13px;color:{C_NAVY};margin-top:2px'>"
        f"<b>{_ar_target}</b> · {_ar_policy} · pas curent: <b>{_ar_step}</b> ({_ar_pct}%)"
        f"</div></div>",
        unsafe_allow_html=True,
    )
    st.progress(_ar_pct / 100 if _ar_pct else 0.0)

st.divider()


_mode = st.radio(
    "Vizualizare",
    ["Manager", "Tehnic"],
    horizontal=True,
    key="fos_mode",
    label_visibility="collapsed",
)
st.divider()


if _mode == "Manager":

    section_header("Centru Execuție Prognoze")

    _scen_df = get_dim_scenarios()
    _all_codes = sorted(_scen_df["scenario_code"].dropna().tolist()) if not _scen_df.empty else []
    _act_codes = [c for c in _all_codes if c.upper().startswith("ACT")]

    try:
        from database.forecast_runs import get_published_scenario_codes
        @st.cache_data(ttl=30, show_spinner=False)
        def _get_published_codes_cached():
            return set(get_published_scenario_codes())
        _published = _get_published_codes_cached()
    except Exception:
        _published = set()
    _target_codes = [
        c for c in _all_codes
        if c.upper().startswith(("RF", "BDG"))
    ]

    _rf_codes  = [c for c in _all_codes if c.upper().startswith("RF")]

    _rc_left, _rc_right = st.columns([3, 2], gap="large")

    with _rc_left:
        with st.container(border=True):
            st.markdown("**Configuratie Run**")

            _cfg_c1, _cfg_c2 = st.columns(2)
            with _cfg_c1:
                _default_sources = _act_codes[-3:] if _act_codes else []
                source_act_codes = st.multiselect(
                    "Scenarii Sursă (ACT — multi)",
                    options=_act_codes,
                    default=_default_sources,
                    key="rc_sources",
                    help="Unul sau mai multe scenarii ACT folosite ca date istorice.",
                )
            with _cfg_c2:
                target_scenario = st.selectbox(
                    "Scenariu Țintă (RF / BDG)",
                    _target_codes or ["—"],
                    key="rc_target",
                    help="Scenariul RF sau BDG in care va fi scris forecastul.",
                )
                if target_scenario and target_scenario != "—" and target_scenario in _published:
                    st.warning(
                        f"⚠️ **{target_scenario}** a mai fost publicat. "
                        "O nouă rulare va suprascrie datele din FinanceFact după aprobare.",
                        icon=None,
                    )

            _cfg_c3, _cfg_c4 = st.columns(2)
            with _cfg_c3:
                _baseline_options = ["(fara baseline)"] + _rf_codes
                _bl_sel = st.selectbox(
                    "Baseline RF (continuitate — optional)",
                    _baseline_options, index=0,
                    key="rc_baseline_rf",
                    help="RF anterior folosit ca punct de continuitate. Lasa gol pentru forecast fara baseline.",
                )
                baseline_rf_code = None if _bl_sel == "(fara baseline)" else _bl_sel
            with _cfg_c4:
                _policy_keys = list(FORECAST_POLICIES.keys())
                run_policy_key = st.selectbox(
                    "Direcție Strategică",
                    _policy_keys,
                    format_func=lambda k: f"{FORECAST_POLICIES[k]['icon']} {FORECAST_POLICIES[k]['label']}",
                    index=_policy_keys.index(_selected_policy_key)
                    if _selected_policy_key in _policy_keys else 0,
                    key="rc_policy",
                    help=(
                        "Afectează Venituri și CAPEX.\n"
                        "Costuri → trend liniar (automat).\n"
                        "Bilanț → reportare sold (automat)."
                    ),
                )
                st.session_state["selected_policy"] = run_policy_key

            _cfg_c5, _cfg_c6 = st.columns(2)
            with _cfg_c5:
                horizon_years = st.slider(
                    "Orizont Prognoză (ani, max 5)",
                    min_value=1, max_value=5, value=2, step=1,
                    key="rc_horizon",
                    help="Numar de ani de prognoza. Pentru orizonturi > 2 ani, intervalul de incredere scade progresiv.",
                )
            with _cfg_c6:
                _wm_keys = list(WRITE_MODES.keys())
                write_mode_key = st.selectbox(
                    "Mod Scriere", _wm_keys,
                    format_func=lambda k: WRITE_MODES[k]["label"],
                    key="rc_write_mode",
                )

            st.caption(
                f"**Politică:** {FORECAST_POLICIES[run_policy_key]['label']} · "
                f"**Baseline:** {baseline_rf_code or '—'} · "
                f"**Orizont:** {horizon_years} an(i)"
            )

        with st.container(border=True):
            st.markdown("**Orizont Prognoză**")
            if target_scenario and target_scenario != "—":
                _render_horizon_strip(target_scenario, horizon_years)
                _open_n, _locked_n = _open_locked_periods(target_scenario, horizon_years)
                _h1, _h2, _h3 = st.columns(3)
                _h1.metric("Perioade Închise", f"{_locked_n}", delta="ACT preluate", delta_color="off")
                _h2.metric("Perioade Deschise", f"{_open_n}", delta="Generate de motor", delta_color="off")
                _h3.metric("Orizont Total", f"{_open_n + _locked_n} luni", delta_color="off")
            else:
                st.info("Selecteaza un scenariu target pentru a vizualiza orizontul.")

        @st.fragment(run_every="3s" if st.session_state.get("_bg_running") else None)
        def _forecast_execution_panel():
            _bg_running = st.session_state.get("_bg_running", False)
            _bg_key     = st.session_state.get("_bg_key", "")

            if _bg_running and _bg_key:
                with _BG_LOCK:
                    _bg_result = _BG_RESULTS.get(_bg_key)
                _bg_thread   = st.session_state.get("_bg_thread")
                _thread_done = _bg_thread is not None and not _bg_thread.is_alive()
                if _thread_done and _bg_result is None:
                    st.session_state["_bg_running"] = False
                    st.session_state.pop("_pipeline_last_valid_idx", None)
                    st.session_state.pop("_pipeline_prev_idx", None)
                    st.rerun()
                    return
                if _thread_done and _bg_result is not None:
                    with _BG_LOCK:
                        _BG_RESULTS.pop(_bg_key, None)
                    st.session_state["_bg_running"] = False
                    st.session_state["rc_last_result"] = _bg_result
                    st.session_state.pop("rc_result_acknowledged", None)
                    st.session_state.pop("_pipeline_last_valid_idx", None)
                    st.session_state.pop("_pipeline_prev_idx", None)
                    if _bg_result.get("status") == RUN_STATUS_SUCCESS:
                        st.session_state["fos_last_run_ts"]     = datetime.now().strftime("%d.%m.%Y %H:%M")
                        st.session_state["fos_last_run_policy"] = FORECAST_POLICIES.get(
                            st.session_state.get("rc_policy", "hybrid_fpa"), {}
                        ).get("label", "—")
                        st.session_state["fos_last_run_target"] = st.session_state.get("rc_target", "—")
                        st.session_state["fos_version_counter"] = _bg_result.get("version", 1)
                        st.session_state["gov_current_stage"]   = "review"
                        st.cache_data.clear()
                    st.rerun()
                    return

            _is_locked = bool(_active_run) and not _bg_running
            _can_run = (
                target_scenario not in (None, "—")
                and bool(source_act_codes)
                and _has_actuals
                and not _is_locked
                and not _bg_running
            )

            with st.container(border=True):
                _ex_c1, _ex_c2 = st.columns([2, 3])
                with _ex_c1:
                    start_btn = st.button(
                        "Rulează Prognoză", type="primary", use_container_width=True,
                        key="rc_run_btn", disabled=not _can_run,
                    )
                with _ex_c2:
                    _impacted_series = _actuals_meta.get("n_series", 0)
                    _runtime_est = max(15, min(180, _impacted_series // 40 + horizon_years * 10))
                    st.caption(
                        f"**Timp estimat:** ~{_runtime_est}s · "
                        f"**Serii estimate:** {_impacted_series:,} · "
                        f"**Politică:** {FORECAST_POLICIES[run_policy_key]['label']} · "
                        f"**Orizont:** {horizon_years} an(i)"
                    )

                _pipeline_placeholder = st.empty()

                def _render_pipeline(progress_idx: int = -1, pct=None, cur_label=None, note=None):
                    head = ""
                    if pct is not None:
                        head = (
                            f"<div style='font-size:13px;font-weight:600;color:{C_GOLD};margin-bottom:4px'>"
                            f"⏳ {cur_label or 'Inițializare…'} · {pct}%</div>"
                            f"<div style='background:#e9ecef;border-radius:6px;height:10px;overflow:hidden;margin-bottom:4px'>"
                            f"<div style='background:{C_GOLD};height:100%;width:{pct}%;transition:width .4s ease'></div>"
                            f"</div>"
                        )
                        if note:
                            head += f"<div style='font-size:11px;color:{C_NEUTRAL};margin-bottom:8px'>{note}</div>"
                    lines = []
                    for i, step in enumerate(PIPELINE_STEPS):
                        if i < progress_idx:
                            mark = f"<span style='color:{C_POS};font-weight:700'>✓</span>"
                            label_style = f"color:{C_POS}"
                        elif i == progress_idx:
                            mark = f"<span style='color:{C_GOLD};font-weight:700'>◐</span>"
                            label_style = f"color:{C_GOLD};font-weight:600"
                        else:
                            mark = f"<span style='color:{C_NEUTRAL}'>○</span>"
                            label_style = f"color:{C_NEUTRAL}"
                        lines.append(
                            f"<div style='padding:4px 0;font-size:13px'>"
                            f"{mark} <span style='{label_style}'>{step['label']}</span> "
                            f"<span style='color:{C_NEUTRAL};font-size:11px'>· {step['desc']}</span>"
                            f"</div>"
                        )
                    return "<div>" + head + "".join(lines) + "</div>"

                if _bg_running:
                    try:
                        _live_run = _get_active_run(target_scenario)
                    except Exception:
                        _live_run = None
                    _live_pct    = int((_live_run or {}).get("progress_pct") or 0)
                    _live_step   = (_live_run or {}).get("current_step")
                    _live_label  = _step_label_ro(_live_step)
                    _live_run_id = (_live_run or {}).get("forecast_run_id")
                    _live_status = (_live_run or {}).get("status", "running")

                    _step_idx = next(
                        (i for i, s in enumerate(PIPELINE_STEPS)
                         if s["label"] == _live_step or s["id"] == _live_step),
                        -1,
                    )
                    _last_idx_key = "_pipeline_last_valid_idx"
                    if _step_idx >= 0:
                        st.session_state[_last_idx_key] = _step_idx
                    else:
                        _step_idx = st.session_state.get(_last_idx_key, -1)

                    _note = ("⏸ Anulare în curs — se așteaptă finalizarea pasului curent…"
                             if _live_status == RUN_STATUS_CANCELLING
                             else f"Prognoză rulează în fundal — <b>{target_scenario}</b> · pagina rămâne responsivă.")
                    _pipeline_placeholder.markdown(
                        _render_pipeline(_step_idx, _live_pct, _live_label, _note),
                        unsafe_allow_html=True,
                    )

                    if _live_run_id and _live_status not in (RUN_STATUS_CANCELLING, RUN_STATUS_SUCCESS, RUN_STATUS_FAILED):
                        if st.button(
                            "✕ Anulează",
                            key="cancel_forecast_btn",
                            type="secondary",
                            help="Oprește prognoza după finalizarea pasului curent.",
                        ):
                            try:
                                from database.forecast_runs import cancel_forecast_run
                                cancel_forecast_run(int(_live_run_id))
                                st.session_state["_cancelling"] = True
                                st.rerun()
                            except Exception as _ce:
                                st.error(f"Eroare la anulare: {_ce}")
                else:
                    _pipeline_placeholder.markdown(_render_pipeline(-1), unsafe_allow_html=True)

            if _is_locked:
                st.warning(
                    f"⏳ Prognoză în curs pentru **{_active_run.get('scenario_code', '—')}** "
                    f"(Run #{_active_run.get('forecast_run_id', '—')}) — altă sesiune."
                )

            if not _can_run and not _is_locked and not _bg_running:
                _missing = []
                if target_scenario in (None, "—"):
                    _missing.append("Scenariu Țintă")
                if not source_act_codes:
                    _missing.append("Scenarii Sursă (cel putin unul)")
                if not _has_actuals:
                    _missing.append("Date ACT in baza de date")
                if _missing:
                    st.warning("Configuratie incompleta: " + " · ".join(_missing))

            if start_btn and _can_run:
                st.session_state.pop("rc_last_result", None)
                st.session_state.pop("rc_result_acknowledged", None)

                _bg_key_new = f"bg_{datetime.now().timestamp()}"
                _thread = threading.Thread(
                    target=_run_forecast_background,
                    kwargs=dict(
                        bg_key=_bg_key_new,
                        target_scenario=target_scenario,
                        source_act_codes=source_act_codes,
                        baseline_rf_code=baseline_rf_code,
                        policy_key=run_policy_key,
                        horizon_years=horizon_years,
                        write_mode=WRITE_MODES[write_mode_key]["label"],
                        started_by=st.session_state.get("gov_owner") or "Manager",
                    ),
                    daemon=True,
                )
                _thread.start()
                st.session_state["_bg_thread"]  = _thread
                st.session_state["_bg_key"]     = _bg_key_new
                st.session_state["_bg_running"] = True
                st.rerun()

            _last = st.session_state.get("rc_last_result")
            if _last and not st.session_state.get("rc_result_acknowledged"):

                @st.dialog("Rezultat Rulare Prognoză")
                def _end_dialog():
                    if _last.get("status") == RUN_STATUS_SUCCESS:
                        st.success(
                            f"Forecast publicat in `ForecastDraft` cu succes."
                        )
                        _r1, _r2 = st.columns(2)
                        _r1.metric("Run ID", f"#{_last.get('run_id', '—')}")
                        _r2.metric("Version", f"v{_last.get('version', '—')}")
                        _r3, _r4 = st.columns(2)
                        _r3.metric("Serii impactate", f"{_last.get('n_series_impacted', 0):,}")
                        _r4.metric("Randuri scrise",  f"{_last.get('n_rows', 0):,}")
                        if _last.get("skipped_reason"):
                            st.info(_last["skipped_reason"])
                        if _last.get("n_approved_overrides"):
                            st.caption(
                                f"Overlay-uri aprobate detectate pentru target: "
                                f"{_last['n_approved_overrides']}. Vor fi aplicate la afisare."
                            )
                        st.caption("Forecast salvat în ForecastDraft. Promovare → Workflow Aprobare.")
                        with st.expander("Despre coloanele de monedă (lcl / ccy / rpt)", expanded=False):
                            st.markdown(
                                """
**De ce lcl_amount = ccy_amount = rpt_amount?**

În versiunea curentă, motorul de prognoză calculează doar suma în **moneda de raportare (AED)**
și o copiază în toate cele 3 coloane de monedă. Acesta este un simplificator de versiune 1.

**Diferența conceptuală:**
- `rpt_amount` — suma în moneda de raportare (AED) ✓ calculată corect
- `lcl_amount` — suma în moneda funcțională a entității (ex: USD pentru o entitate internațională) — necesită curs FX entitate
- `ccy_amount` — suma în moneda tranzacției originale — necesită tabela DimFXRate

**Cum se va rezolva:**
La rularea prognozei, când ratele FX vor fi disponibile în tabela `DimFXRate`, motorul
va converti automat: `lcl = rpt × FX_rate(rpt→lcl)`. Până atunci, toate sumele sunt AED.
                                """,
                            )
                    elif _last.get("status") == "cancelled":
                        st.warning(
                            f"⏹ Prognoza a fost anulată (Run #{_last.get('run_id', '—')}). "
                            "Niciun rând nu a fost scris în ForecastDraft."
                        )
                        st.session_state.pop("_cancelling", None)
                    else:
                        st.error(
                            f"Run #{_last.get('run_id', '—')} esuat: "
                            f"{_last.get('error', 'eroare necunoscuta')}"
                        )
                    if st.button("Inchide", type="primary", use_container_width=True,
                                 key="rc_end_close"):
                        st.session_state["rc_result_acknowledged"] = True
                        st.rerun()

                _end_dialog()
            elif _last and st.session_state.get("rc_result_acknowledged"):
                if _last.get("status") == RUN_STATUS_SUCCESS:
                    st.success(
                        f"Run #{_last.get('run_id')} (v{_last.get('version')}) — "
                        f"{_last.get('n_rows', 0):,} randuri scrise in ForecastDraft. "
                        f"Pentru promovare → Workflow Aprobare."
                    )

        _forecast_execution_panel()

    with _rc_right:
        _hist_target = target_scenario

        section_header("Avizare & Aprobare")
        _gov_cols = st.columns(len(GOVERNANCE_STATES))
        for (_k, _lbl, _color, _icon), _col in zip(GOVERNANCE_STATES, _gov_cols):
            _is_cur = (_k == _current_gov_stage)
            with _col:
                _bg = _color + ("33" if _is_cur else "0A")
                _border = _color if _is_cur else C_BORDER
                _weight = "700" if _is_cur else "400"
                st.markdown(
                    f"<div style='background:{_bg};border:1px solid {_border};border-radius:6px;"
                    f"padding:8px;text-align:center'>"
                    f"<div style='color:{_color};font-size:14px'>{_icon}</div>"
                    f"<div style='color:{_color};font-size:11px;font-weight:{_weight}'>{_lbl}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            _gov_l, _gov_r = st.columns(2)
            with _gov_l:
                _gov_owner = st.text_input(
                    "Responsabil Aprobare",
                    value=st.session_state.get("gov_owner", ""),
                    placeholder="Nume responsabil aprobare",
                    key="gov_owner_input",
                )
                if _gov_owner:
                    st.session_state["gov_owner"] = _gov_owner
            with _gov_r:
                _gov_next = st.selectbox(
                    "Tranziteaza la",
                    [s[0] for s in GOVERNANCE_STATES],
                    format_func=lambda k: dict((s[0], s[1]) for s in GOVERNANCE_STATES)[k],
                    index=[s[0] for s in GOVERNANCE_STATES].index(_current_gov_stage),
                    key="gov_next_input",
                )
                if st.button("Aplica tranzitia", use_container_width=True, key="gov_apply"):
                    st.session_state["gov_current_stage"] = _gov_next
                    st.session_state["gov_last_transition_ts"] = datetime.now().strftime("%d.%m.%Y %H:%M")
                    st.rerun()

            _last_recal = st.session_state.get("fos_last_run_ts", "—")
            _audit_ts = st.session_state.get("gov_last_transition_ts", _last_recal)
            _ver_idx = st.session_state.get("fos_version_counter", 1)
            st.caption(
                f"**Ultima recalibrare:** {_last_recal} · "
                f"**Audit timestamp:** {_audit_ts} · "
                f"**Versiune curentă:** v{_ver_idx}"
            )

            st.markdown("**Istoric Versiuni**")
            _hist_scen = _hist_target if _hist_target not in (None, "—") else None
            if _hist_scen:
                try:
                    _runs_hist = _get_runs_for_scenario(_hist_scen)
                    if not _runs_hist.empty:
                        _disp_cols = [c for c in [
                            "version", "status", "policy_key", "write_mode",
                            "started_by", "created_at", "completed_at", "n_series_impacted", "error_message"
                        ] if c in _runs_hist.columns]
                        _runs_disp = _runs_hist[_disp_cols].copy()
                        _runs_disp.columns = [c.replace("_", " ").title() for c in _disp_cols]
                        if "Version" in _runs_disp.columns:
                            _runs_disp["Version"] = _runs_disp["Version"].apply(
                                lambda v: f"v{int(v)}" if pd.notna(v) else "—"
                            )
                        st.dataframe(_runs_disp.head(10), use_container_width=True, hide_index=True)
                        st.caption(
                            f"Ultimele {min(10, len(_runs_hist))} din {len(_runs_hist)} rulări — {_hist_target}."
                        )
                    else:
                        st.info(f"Nicio rulare anterioară pentru {_hist_target}.")
                except Exception as _e_hist:
                    st.caption(f"Nu s-a putut încărca istoricul: {_e_hist}")
            else:
                st.info("Selectează un scenariu țintă pentru a vedea istoricul versiunilor.")

    st.divider()

    section_header("Ghid Strategii")

    _policy_cmp_rows = []
    for _pk, _pv in FORECAST_POLICIES.items():
        _ie = _pv.get("internal_engine")
        _motor = (
            f"{ENGINE_META[_ie]['icon']} {ENGINE_META[_ie]['label']}"
            if _ie and _ie in ENGINE_META else "Fără ML (copiere)"
        )
        _policy_cmp_rows.append({
            "Strategie":          f"{_pv['icon']} {_pv['label']}",
            "Motor ML":           _motor,
            "Comportament":       _pv["behavior"],
            "Recomandat pentru":  _pv["best_for"],
        })
    st.dataframe(pd.DataFrame(_policy_cmp_rows), use_container_width=True, hide_index=True)

    section_header("Rezultate Reale per Strategie")

    _comp_target = st.session_state.get("rc_target", None)
    if not _comp_target or _comp_target == "—":
        st.info("Selectează un scenariu țintă în secțiunea de configurare de mai sus "
                "pentru a vedea rezultatele comparative.")
    else:
        import re as _re_pc
        _m_yr = _re_pc.search(r"(\d{4})$", _comp_target)
        _comp_fy = int(_m_yr.group(1)) if _m_yr else None
        _bdg_baseline = f"BDG_{_comp_fy}" if _comp_fy else None

        @st.cache_data(ttl=30, show_spinner=False)
        def _pc_load_runs_per_policy(scenario_code: str) -> pd.DataFrame:
            from database.connection import db_connection
            with db_connection() as _c:
                _df = pd.read_sql("""
                    SELECT fr.policy_key,
                           MAX(fr.forecast_run_id) AS latest_run_id,
                           MAX(fr.created_at)      AS last_run_at,
                           COUNT(*)                AS n_runs
                    FROM dbo.ForecastRun fr
                    WHERE fr.scenario_code = ?
                      AND fr.status IN ('success','published')
                      AND fr.policy_key IS NOT NULL
                      AND fr.kpi_snapshot_json IS NOT NULL
                    GROUP BY fr.policy_key
                """, _c, params=[scenario_code])
            return _df

        @st.cache_data(ttl=30, show_spinner=False)
        def _pc_kpi_for_run(scenario_code: str, run_id: int, fy: int) -> dict:
            import json as _json_pc
            from database.connection import db_connection
            with db_connection() as _c:
                _df = pd.read_sql(
                    "SELECT kpi_snapshot_json FROM dbo.ForecastRun WHERE forecast_run_id = ?",
                    _c, params=[int(run_id)]
                )
            if _df.empty or pd.isna(_df.iloc[0, 0]):
                return {"revenue": 0.0, "costs": 0.0, "net": 0.0, "bs_audit": None}
            try:
                _snap = _json_pc.loads(_df.iloc[0, 0])
            except Exception:
                return {"revenue": 0.0, "costs": 0.0, "net": 0.0, "bs_audit": None}
            return {
                "revenue":  float(_snap.get("revenue", 0)),
                "costs":    float(_snap.get("costs", 0)),
                "net":      float(_snap.get("net", 0)),
                "bs_audit": _snap.get("bs_audit"),
            }

        @st.cache_data(ttl=300, show_spinner=False)
        def _pc_bdg_kpi(bdg_code: str, fy: int) -> dict:
            from database.connection import db_connection
            with db_connection() as _c:
                _df = pd.read_sql("""
                    SELECT CASE WHEN da.statement_type='PL' AND ff.mtd_rpt_amount > 0 THEN 'REVENUE'
                                WHEN da.statement_type='PL' AND ff.mtd_rpt_amount < 0 THEN 'COST'
                                ELSE 'OTHER' END AS cat,
                           SUM(ff.mtd_rpt_amount) AS sum_mtd
                    FROM dbo.FinanceFact ff
                    INNER JOIN dbo.DimAccount da ON ff.account_id = da.account_id
                    WHERE ff.scenario_code = ? AND ff.fiscal_year = ? AND da.statement_type = 'PL'
                    GROUP BY CASE WHEN da.statement_type='PL' AND ff.mtd_rpt_amount > 0 THEN 'REVENUE'
                                  WHEN da.statement_type='PL' AND ff.mtd_rpt_amount < 0 THEN 'COST'
                                  ELSE 'OTHER' END
                """, _c, params=[bdg_code, fy])
            if _df.empty:
                return None
            _rev = float(_df.loc[_df["cat"] == "REVENUE", "sum_mtd"].sum())
            _cst = float(_df.loc[_df["cat"] == "COST",    "sum_mtd"].sum())
            return {"revenue": _rev, "costs": _cst, "net": _rev + _cst}

        _runs_df = _pc_load_runs_per_policy(_comp_target)
        _bdg_kpi = _pc_bdg_kpi(_bdg_baseline, _comp_fy) if _bdg_baseline and _comp_fy else None

        _rows_real = []
        _is_first_rf = False
        _m_rf = _re_pc.match(r"RF(\d{2})_\d{4}$", _comp_target)
        if _m_rf and int(_m_rf.group(1)) <= 3:
            _is_first_rf = True

        for _pk, _pmeta in FORECAST_POLICIES.items():
            _pname = f"{_pmeta.get('icon','')} {_pmeta.get('label', _pk)}"
            _match = _runs_df[_runs_df["policy_key"] == _pk]
            if _match.empty:
                if _pk == "reference_scenario" and _is_first_rf:
                    _status_txt = "➖ N/A (necesită RF anterior)"
                else:
                    _status_txt = "❌ Nerulată"
                _rows_real.append({
                    "Strategie":      _pname,
                    "Run ID":         "—",
                    "Profit Net (M)": None,
                    "Δ vs BDG (M)":   None,
                    "Δ vs BDG %":     None,
                    "Ultima rulare":  _status_txt,
                })
            else:
                _rid = int(_match.iloc[0]["latest_run_id"])
                _kpi = _pc_kpi_for_run(_comp_target, _rid, _comp_fy)
                _net = _kpi["net"]
                _delta = (_net - _bdg_kpi["net"]) if _bdg_kpi else None
                _delta_pct = (
                    (_delta / abs(_bdg_kpi["net"]) * 100)
                    if (_bdg_kpi and _bdg_kpi["net"] != 0 and _delta is not None) else None
                )
                _rows_real.append({
                    "Strategie":      _pname,
                    "Run ID":         _rid,
                    "Profit Net (M)": _net / 1e6 if _net else 0.0,
                    "Δ vs BDG (M)":   (_delta / 1e6) if _delta is not None else None,
                    "Δ vs BDG %":     _delta_pct,
                    "Ultima rulare":  str(_match.iloc[0]["last_run_at"])[:16],
                })

        _real_df = pd.DataFrame(_rows_real)

        _has_results = _real_df["Profit Net (M)"].notna().any()
        if _has_results and _bdg_kpi:
            _valid = _real_df.dropna(subset=["Δ vs BDG %"]).copy()
            if not _valid.empty:
                _best_idx = _valid["Δ vs BDG %"].abs().idxmin()
                _best_strategy = _valid.loc[_best_idx, "Strategie"]
                _best_delta = _valid.loc[_best_idx, "Δ vs BDG %"]
                st.success(
                    f"🎯 **Cea mai aproape de BDG**: {_best_strategy} cu abatere "
                    f"{_best_delta:+.1f}% (vs. {_bdg_baseline} = "
                    f"{_bdg_kpi['net']/1e6:,.0f} M AED)."
                )

        st.dataframe(
            _real_df, use_container_width=True, hide_index=True,
            column_config={
                "Profit Net (M)": st.column_config.NumberColumn("Profit Net (M)", format="%,.0f"),
                "Δ vs BDG (M)":   st.column_config.NumberColumn("Δ vs BDG (M)",   format="%+,.0f"),
                "Δ vs BDG %":     st.column_config.NumberColumn("Δ vs BDG %",     format="%+.2f%%"),
            },
        )

        _missing = [_pk for _pk in FORECAST_POLICIES.keys()
                    if _pk not in set(_runs_df["policy_key"].tolist())]
        if _missing:
            _missing_labels = ", ".join(
                FORECAST_POLICIES[_pk].get("label", _pk) for _pk in _missing
            )
            st.caption(f"⚪ Nerulate pentru `{_comp_target}`: {_missing_labels}.")
        elif _has_results:
            st.caption(
                f"✅ Toate cele {len(FORECAST_POLICIES)} strategii au cel puțin un run pentru `{_comp_target}`."
            )

    st.divider()

    section_header("Rutare Automată pe Tip Cont")

    try:
        from ml.policy_executor import CATEGORY_LABELS, _CATEGORY_ENGINE
        _tech_actuals = get_actuals() if _has_actuals else pd.DataFrame()
        _cat_df = _cached_classify_series(_tech_actuals) if _has_actuals else pd.DataFrame()
        _cat_live = _cat_df["acct_category"].value_counts().to_dict() if not _cat_df.empty else {}
    except Exception:
        _cat_df  = pd.DataFrame()
        _cat_live = {}

    _last_run_cats = {}
    _last_res = st.session_state.get("rc_last_result", {})
    if _last_res:
        _last_run_cats = _last_res.get("category_counts", {})

    _sel_engine_key   = FORECAST_POLICIES.get(run_policy_key, {}).get("internal_engine")
    _sel_engine_label = (
        ENGINE_META.get(_sel_engine_key, {}).get("label", _sel_engine_key)
        if _sel_engine_key else "Fără ML"
    )
    _sel_policy_label = FORECAST_POLICIES.get(run_policy_key, {}).get("label", "—")

    _routing_def = [
        ("REVENUE", "Venituri",      "↗", C_POS,
         f"{_sel_engine_label} · {_sel_policy_label}",
         "Sezonalitate + trend dinamic.",
         _sel_policy_label),
        ("COST",    "Costuri / OPEX", "≡", C_NAVY_MID,
         "Regresie Liniară (automat)",
         "Trend stabil, independent de direcție.",
         "Tendință Statistică"),
        ("BS",      "Bilanț",         "◫", "#7C3AED",
         "Reportare sold (fără ML)",
         "Sold raportat din ultima perioadă. Override via pag. 3.",
         "Conservator"),
        ("CAPEX",   "CAPEX",          "◇", C_WARN,
         f"{_sel_engine_label} · zero-inflated · {_sel_policy_label}",
         "Forțare zero pe lunile istoric nule.",
         _sel_policy_label),
    ]

    _rt_cols = st.columns(4)
    for _col, (cat_key, cat_lbl, cat_icon, cat_color, engine_lbl, logic_lbl, policy_lbl) in zip(_rt_cols, _routing_def):
        with _col:
            with st.container(border=True):
                _n_series = _cat_live.get(cat_key, 0)
                _n_run    = _last_run_cats.get(cat_key, 0)
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:6px'>"
                    f"<span style='color:{cat_color};font-size:20px'>{cat_icon}</span>"
                    f"<span style='font-weight:700;font-size:14px;color:{C_NAVY}'>{cat_lbl}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.metric("Serii ACT", _n_series,
                          delta=f"{_n_run} la ultima rulare" if _n_run else None,
                          delta_color="off")
                st.markdown(
                    f"<div style='margin-top:4px'>"
                    f"<div style='font-size:11px;color:{C_NEUTRAL}'>Engine:</div>"
                    f"<div style='font-size:12px;font-weight:700;color:{cat_color}'>{engine_lbl}</div>"
                    f"<div style='font-size:11px;color:{C_NEUTRAL};margin-top:4px'>{logic_lbl}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    st.divider()

    section_header("Semnale Financiare")

    with st.expander("ℹ️ Cum sunt calculate semnalele? — metodologie detaliată", expanded=False):
        st.markdown(
            f"""
Toate semnalele sunt calculate **automat din datele ACT** încărcate în sistem. Nu există valori hardcodate.
Bara de progres indică scorul normalizat 0–1 (stânga = slab, dreapta = puternic).

| Semnal | Ce măsoară | Cum se calculează |
|--------|-----------|-------------------|
| **↗ Forță Trend** | Direcția și viteza trendului pe ultimele 6 luni | Regresie liniară (OLS) pe totalul lunar al veniturilor ACT. Panta normalizată → score 0–1. Panta pozitivă = trend în creștere. |
| **◉ Stabilitate Prognoză** | Cât de consistent este fiecare lună față de celelalte | Coeficientul de variație (CV = deviație standard / medie) pe ultimele 12 luni. CV mic = stabilitate mare. Score = 1 − CV. |
| **◈ Pattern Sezonier** | Dacă luna lui Iunie seamănă mereu cu Iunie din alți ani | Autocorelație la lag 12 (corelația seriei cu ea însăși decalată cu 12 luni). Valoare mare = sezonalitate clară. Necesită minim 14 luni de ACT. |
| **↻ Continuitate RF** | Dacă există un motor calibrat pe care să se bazeze prognoza | Verifică fizic dacă există fișier `.pkl` antrenat. Verde = motor disponibil. |
| **▲ Creștere Recentă** | Cât a crescut/scăzut față de urmă cu 3 luni | Media ultimelor 3 luni vs media celor 3 luni precedente. Afișează procentul efectiv. |
| **⊕ Varianță vs Buget** | Abaterea față de planul aprobat | **Indisponibil** — se activează automat după rularea unui forecast BDG. |
| **◆ Momentum Operațional** | Indicator compus: combină trend + stabilitate + creștere recentă | Media aritmetică a celor 3 scoruri de mai sus. Rezumat al stării operaționale generale. |
| **★ Încredere Prognoză** | Cât de precis a fost motorul în testele de calibrare | Bazat pe WAPE (Weighted Absolute Percentage Error) din ultima calibrare. WAPE < 25% = Înaltă, 25–50% = Bună, 50–75% = Medie, >75% = Redusă. |

> **Notă:** Semnalele reflectă **starea istoricului ACT**, nu a prognozei generate. Dacă nu există date ACT suficiente (ex: mai puțin de 6 luni), unele semnale afișează valori neutre (0.5).
            """,
            unsafe_allow_html=False,
        )

    _signals_actuals = get_actuals_monthly_summary() if _has_actuals else pd.DataFrame()
    _live_signals = _compute_live_signals(_signals_actuals, _best_mape_top)
    _sig_cols = st.columns(4)
    for _i, _sig in enumerate(_live_signals):
        with _sig_cols[_i % 4]:
            with st.container(border=True):
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                    f"<span style='color:{_sig['color']};font-size:14px;font-weight:700'>"
                    f"{_sig['icon']} {_sig['name']}</span>"
                    f"<span style='color:{_sig['color']};font-size:12px;font-weight:600'>{_sig['level']}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.progress(_sig["score"])
                st.caption(_sig["desc"])

    st.divider()

    section_header("Sumar Rezultate Prognoză")

    _refs = _resolve_reference_scenarios(target_scenario if target_scenario != "—" else "", _all_codes)
    _tgt_kpi = _scenario_pl_summary(target_scenario if target_scenario != "—" else "")
    _rf_kpi  = _scenario_pl_summary(_refs.get("prev_rf") or "")
    _bdg_kpi = _scenario_pl_summary(_refs.get("budget") or "")
    _py_kpi  = _scenario_pl_summary(_refs.get("prior_year_act") or "")

    _growth_pct = (
        ((_tgt_kpi["revenue"] - _py_kpi["revenue"]) / abs(_py_kpi["revenue"]) * 100.0)
        if _py_kpi["revenue"] else 0.0
    )
    _conf_label_out, _ = _confidence_from_wape(_best_mape_top)

    _kc = st.columns(6)
    _kc[0].metric("Venituri",             _format_aed(_tgt_kpi["revenue"]))
    _kc[1].metric("OPEX",                 _format_aed(_tgt_kpi["opex"]))
    _kc[2].metric("EBITDA",               _format_aed(_tgt_kpi["ebitda"]))
    _kc[3].metric("Profit Net",           _format_aed(_tgt_kpi["net_profit"]))
    _kc[4].metric("Creștere % (vs AP)",   f"{_growth_pct:+.1f}%")
    _kc[5].metric("Încredere Prognoză",   _conf_label_out,
                  delta=f"Dev {_best_mape_top:.1f}%" if _best_mape_top is not None else "—",
                  delta_color="off")

    _var_l, _var_r = st.columns([3, 2], gap="large")
    with _var_l:
        with st.container(border=True):
            st.markdown("**Analiză Varianță — Profit Net**")
            _var_rows = [
                ("vs RF Anterior",              _rf_kpi["net_profit"],  _refs.get("prev_rf")  or "—"),
                ("vs Buget",                    _bdg_kpi["net_profit"], _refs.get("budget")   or "—"),
                ("vs Realizări An Anterior",    _py_kpi["net_profit"],  _refs.get("prior_year_act") or "—"),
            ]
            _tbl = []
            for lbl, base, ref in _var_rows:
                d, p = _variance(_tgt_kpi["net_profit"], base)
                _tbl.append({
                    "Comparativ": lbl,
                    "Referință":  ref,
                    "Prognoză":   _format_aed(_tgt_kpi["net_profit"]),
                    "Valoare Referință": _format_aed(base),
                    "Varianță":   _format_aed(d),
                    "Varianță %": f"{p:+.1f}%" if base else "—",
                })
            st.dataframe(pd.DataFrame(_tbl), use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.markdown("**Punte Profit Net (an precedent → an curent)**")
            _rev_delta = _tgt_kpi["revenue"] - _py_kpi["revenue"]
            _opex_delta = -(_tgt_kpi["opex"] - _py_kpi["opex"])
            _net_delta_other = (_tgt_kpi["net_profit"] - _py_kpi["net_profit"]) - (_rev_delta + _opex_delta) * 0.78
            _wf = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "total"],
                x=["PN An Anterior", "Venituri Δ", "OPEX Δ", "Altele Δ", "PN Prognoză"],
                y=[_py_kpi["net_profit"], _rev_delta * 0.78, _opex_delta * 0.78, _net_delta_other, _tgt_kpi["net_profit"]],
                connector={"line": {"color": C_NEUTRAL}},
                increasing={"marker": {"color": C_POS}},
                decreasing={"marker": {"color": C_NEG}},
                totals={"marker": {"color": C_NAVY_MID}},
            ))
            apply_chart_layout(_wf, height=300)
            _wf.update_layout(margin=dict(l=20, r=20, t=30, b=20), yaxis_title="AED")
            st.plotly_chart(_wf, use_container_width=True)

    with _var_r:
        with st.container(border=True):
            st.markdown("**Comparare Scenarii**")
            _comp_rows = []
            for lbl, kpi in [
                ("Prognoză (țintă)",       _tgt_kpi),
                ("RF Anterior",            _rf_kpi),
                ("Buget",                  _bdg_kpi),
                ("Realizări An Anterior",  _py_kpi),
            ]:
                _comp_rows.append({
                    "Scenariu":    lbl,
                    "Venituri":    _format_aed(kpi["revenue"]),
                    "OPEX":        _format_aed(kpi["opex"]),
                    "EBITDA":      _format_aed(kpi["ebitda"]),
                    "Profit Net":  _format_aed(kpi["net_profit"]),
                })
            st.dataframe(pd.DataFrame(_comp_rows), use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.markdown("**Factori Cheie de Mișcare**")
            _rev_d, _rev_p = _variance(_tgt_kpi["revenue"], _rf_kpi["revenue"])
            _opex_d, _opex_p = _variance(_tgt_kpi["opex"], _rf_kpi["opex"])
            _ebitda_d, _ebitda_p = _variance(_tgt_kpi["ebitda"], _rf_kpi["ebitda"])
            for name, msg, p, good in [
                ("Dinamica Veniturilor",
                 "Creștere față de RF anterior" if _rev_d >= 0 else "Decelerare față de RF anterior",
                 _rev_p, _rev_d >= 0),
                ("Eficiență OPEX",
                 "Costuri sub RF — eficiență operațională" if _opex_d < 0 else "Presiune pe costuri vs RF",
                 _opex_p, _opex_d < 0),
                ("Calitate EBITDA",
                 "Marjă EBITDA în expansiune" if _ebitda_d >= 0 else "Marjă EBITDA sub presiune",
                 _ebitda_p, _ebitda_d >= 0),
            ]:
                _color = C_POS if good else C_NEG
                _arrow = "▲" if good else "▼"
                st.markdown(
                    f"<div style='padding:6px 0;border-bottom:1px solid {C_BORDER}'>"
                    f"<div style='font-weight:600;color:{C_NAVY};font-size:13px'>"
                    f"<span style='color:{_color}'>{_arrow}</span> {name}</div>"
                    f"<div style='color:{C_NEUTRAL};font-size:11px'>{msg} — {p:+.1f}% vs RF</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


else:

    tab_data, tab_engines, tab_audit = st.tabs([
        "Calibrare",
        "Motoare ML",
        "Jurnal Audit",
    ])

    with tab_data:
        section_header("Sursă Date Calibrare")

        _all_actuals_df = get_actuals() if _has_actuals else pd.DataFrame()

        _t_all_act_codes = (
            sorted(_all_actuals_df["scenario_code"].dropna().unique().tolist())
            if _has_actuals and "scenario_code" in _all_actuals_df.columns else []
        )

        _src_l, _src_r = st.columns([1, 2])
        with _src_l:
            with st.container(border=True):
                st.markdown("**Configuratie**")
                t_source_act_codes = st.multiselect(
                    "Scenarii Sursă (ACT — multi)",
                    options=_t_all_act_codes,
                    default=_t_all_act_codes,
                    key="t_sources",
                    help="Unul sau mai multe scenarii ACT folosite pentru calibrare.",
                )

                if _years_avail:
                    _yr_min, _yr_max = _years_avail[0], _years_avail[-1]
                    if _yr_min < _yr_max:
                        _sel_years = st.select_slider(
                            "Interval ani fiscali (filtru aditional)",
                            options=_years_avail,
                            value=(_yr_min, _yr_max),
                            key="t_year_slider",
                        )
                        year_from_t, year_to_t = _sel_years[0], _sel_years[1]
                    else:
                        year_from_t = year_to_t = _yr_min
                        st.info(f"Un singur an disponibil: {_yr_min}")
                else:
                    year_from_t = year_to_t = None
                    st.warning("Nu exista date ACT in baza de date.")

                st.divider()
                min_history_t = st.slider(
                    "Minim luni de istoric per serie", 3, 24, 6,
                    key="t_min_hist",
                    help="Serii cu mai putine luni sunt excluse din calibrare.",
                )
                include_prev_rf_t = st.checkbox(
                    "Include continuitate RF ca semnal",
                    value=False, key="t_prev_rf",
                )
                st.divider()
                st.markdown("**Moneda calibrare**")
                st.info("**mtd_rpt_amount (AED)** — fixata pentru comparabilitate.")

        if _has_actuals and year_from_t is not None:
            _src_df = _all_actuals_df[
                (_all_actuals_df["fiscal_year"] >= year_from_t)
                & (_all_actuals_df["fiscal_year"] <= year_to_t)
            ].copy()
            if t_source_act_codes and "scenario_code" in _src_df.columns:
                _src_df = _src_df[_src_df["scenario_code"].isin(t_source_act_codes)]
        else:
            _src_df = _all_actuals_df.copy()
            if t_source_act_codes and "scenario_code" in _src_df.columns:
                _src_df = _src_df[_src_df["scenario_code"].isin(t_source_act_codes)]

        _years_in_src = (
            sorted(_src_df["fiscal_year"].dropna().astype(int).unique().tolist())
            if not _src_df.empty and "fiscal_year" in _src_df.columns else []
        )

        with _src_r:
            with st.container(border=True):
                st.markdown("**Acoperire date**")
                if _src_df.empty:
                    st.warning("Nu exista date pentru intervalul selectat.")
                else:
                    _codes_in = (
                        sorted(_src_df["scenario_code"].dropna().unique().tolist())
                        if "scenario_code" in _src_df.columns else []
                    )
                    st.markdown("Scenarii: " + " · ".join(f"`{c}`" for c in _codes_in))
                    _k1, _k2, _k3, _k4 = st.columns(4)
                    _k1.metric("Ani", len(_years_in_src))
                    _k2.metric("Entitati", _src_df["entity_id"].nunique() if "entity_id" in _src_df.columns else "—")
                    _k3.metric("Conturi", _src_df["account_id"].nunique() if "account_id" in _src_df.columns else "—")
                    _k4.metric("Randuri", f"{len(_src_df):,}")

                    if "fiscal_year" in _src_df.columns:
                        _yc = _src_df.groupby("fiscal_year").size().reset_index(name="rows")
                        _yc["fiscal_year"] = _yc["fiscal_year"].astype(str)
                        _fig_cov = go.Figure(go.Bar(
                            x=_yc["fiscal_year"], y=_yc["rows"],
                            marker_color=C_NAVY_MID,
                            text=_yc["rows"].apply(lambda x: f"{x:,}"),
                            textposition="outside",
                        ))
                        apply_chart_layout(_fig_cov, "Randuri per an fiscal", height=200)
                        _fig_cov.update_layout(margin=dict(l=10, r=10, t=30, b=20))
                        st.plotly_chart(_fig_cov, use_container_width=True)

        st.divider()

        section_header("Calibrare directă")

        @st.fragment
        def _run_calibration(_src_data, _min_hist, _incl_prev_rf):
            import time as _time
            st.warning("Nu naviga de pe această pagină în timpul calibrării.")
            with st.container(border=True):
                st.markdown("**Calibrare manuală (mod standard)**")
                if st.button("Calibrează acum", type="primary", key="t_calib_btn"):
                    import logging as _logging
                    _log = _logging.getLogger("calibrare")
                    _log.setLevel(_logging.INFO)
                    if not _log.handlers:
                        _log.addHandler(_logging.StreamHandler())
                    _t0 = _time.time()
                    _progress = st.empty()
                    _status = st.empty()
                    try:
                        if _src_data.empty:
                            st.error("Nu exista date pentru calibrare.")
                        else:
                            _log.info(f"[CALIB] Start — {len(_src_data):,} randuri sursa")
                            _progress.progress(10, text="Pas 1/3 — Construire features...")
                            _feat_t = _build_feature_dataset(
                                _src_data, amount_basis="rpt",
                                min_history=_min_hist,
                                include_prev_rf=_incl_prev_rf,
                            )
                            _t1 = _time.time()
                            _log.info(f"[CALIB] Features: {len(_feat_t):,} randuri in {_t1-_t0:.1f}s")
                            if _feat_t.empty:
                                st.error("Date insuficiente dupa procesare.")
                            else:
                                _progress.progress(30, text=f"Pas 2/3 — Antrenare modele ({len(_feat_t):,} serii)...")
                                _res_t = _get_train_module().standard_mode_training(_feat_t)
                                _t2 = _time.time()
                                _log.info(f"[CALIB] Training complet in {_t2-_t1:.1f}s — recomandat: {_res_t['recommended_model_name']}")
                                _cols_t = _res_t["training_columns"]
                                _progress.progress(85, text="Pas 3/3 — Salvare modele...")
                                for _mn_t, _tm_t in _res_t["trained_models"].items():
                                    _get_train_module().save_trained_model(_tm_t, _mn_t, training_columns=_cols_t)
                                    _rt = _res_t["results_table"]
                                    _row_mask = _rt["model_name"] == _mn_t
                                    for _metric_key in ["WAPE_mean", "Bias_mean", "Accuracy"]:
                                        _vals = _rt.loc[_row_mask, _metric_key].values
                                        if len(_vals) and pd.notna(_vals[0]):
                                            _ss_key = _metric_key.replace("_mean", "").lower()
                                            st.session_state[f"last_{_ss_key}_{_mn_t}"] = float(_vals[0])
                                _get_train_module().set_active_model(_res_t["recommended_model_name"])
                                _get_train_module().save_calibration_metrics(
                                    _res_t["results_table"], _res_t["recommended_model_name"]
                                )
                                _elapsed = _time.time() - _t0
                                _log.info(f"[CALIB] TOTAL: {_elapsed:.1f}s ({_elapsed/60:.1f} min)")
                                _progress.progress(100, text="Complet!")
                                st.success(
                                    f"Calibrare completă în **{_elapsed/60:.1f} min**. "
                                    f"Engine recomandat: **{ENGINE_META[_res_t['recommended_model_name']]['label']}**"
                                )
                                st.cache_data.clear()
                    except Exception as _e_t:
                        _log.error(f"[CALIB] EROARE: {_e_t}")
                        st.error(f"Eroare calibrare: {_e_t}")

        _run_calibration(_src_df, min_history_t, include_prev_rf_t)

        st.divider()

        section_header("Optimizare Hiperparametri (avansat)")
        with st.container(border=True):
            _tune_cols = st.columns([1, 1, 1])
            with _tune_cols[0]:
                _tune_engine = st.selectbox(
                    "Engine de optimizat",
                    ["random_forest", "gradient_boosting"],
                    format_func=lambda x: ENGINE_META[x]["label"],
                    key="t_tune_engine",
                )
            with _tune_cols[1]:
                _tune_iters = st.slider("Combinatii de testat", 10, 60, 30, key="t_tune_iters")
            with _tune_cols[2]:
                _tune_folds = st.slider("CV folds (TimeSeriesSplit)", 2, 5, 3, key="t_tune_folds")

            _tune_outlier = st.checkbox("Winsorize valori extreme (percentila 1/99)", value=True, key="t_tune_winsor")
            _tune_feat_sel = st.checkbox("Selecție variabile (corelație > 0.01)", value=False, key="t_tune_feat_sel")

            if st.button("Lansează Optimizare", type="primary", key="t_tune_btn"):
                with st.spinner(f"Optimizare {ENGINE_META[_tune_engine]['label']}..."):
                    try:
                        if _src_df.empty:
                            st.error("Nu exista date pentru tuning.")
                        else:
                            _feat_tune = _build_feature_dataset(
                                _src_df, amount_basis="rpt",
                                min_history=min_history_t,
                                include_prev_rf=include_prev_rf_t,
                            )
                            if _feat_tune.empty:
                                st.error("Date insuficiente dupa procesare.")
                            else:
                                _, _X_tune, _y_tune, _cols_tune = _get_train_module().prepare_training_data(_feat_tune)

                                _enh = _get_enhancements()

                                if _tune_outlier:
                                    _y_tune = _enh["winsorize_target"](_y_tune)

                                if _tune_feat_sel:
                                    _sel_cols = _enh["select_features_by_importance"](_X_tune, _y_tune)
                                    _X_tune = _X_tune[_sel_cols]
                                    _cols_tune = _sel_cols

                                _tune_result = _enh["run_hyperparameter_tuning"](
                                    model_name=_tune_engine,
                                    X=_X_tune,
                                    y=_y_tune,
                                    n_iter=_tune_iters,
                                    cv_splits=_tune_folds,
                                )
                                st.success(
                                    f"Optimizare completă! Îmbunătățire: **{_tune_result['improvement_pct']:.1f}%**  \n"
                                    f"Scor optim (MAE negativ): {_tune_result['best_score']:.2f}"
                                )
                                st.json(_tune_result["best_params"])

                                if _tune_result["improvement_pct"] > 0:
                                    _get_train_module().save_trained_model(
                                        _tune_result["best_model"], _tune_engine,
                                        training_columns=_cols_tune,
                                    )
                                    st.info(f"Model salvat cu parametrii optimizați.")

                                    _wf_res = _enh["walk_forward_with_persistence"](
                                        model=_tune_result["best_model"],
                                        model_name=_tune_engine,
                                        X=_X_tune, y=_y_tune,
                                        persist=True,
                                    )
                                    _new_mape = _wf_res["metrics_summary"].get("WAPE_mean")
                                    if _new_mape is not None:
                                        st.session_state[f"last_wape_{_tune_engine}"] = _new_mape
                                    st.cache_data.clear()
                                    st.rerun()
                    except Exception as _e_tune:
                        st.error(f"Eroare tuning: {_e_tune}")

        st.divider()

        section_header("Intervale de Încredere (Modele Quantile)")
        with st.container(border=True):
            _qi_engine = st.selectbox(
                "Motor pentru intervale quantile",
                list(ENGINE_META.keys()),
                format_func=lambda x: ENGINE_META[x]["label"],
                key="t_qi_engine",
            )
            if st.button("Antrenează Modele Quantile", key="t_qi_btn"):
                with st.spinner("Antrenare modele quantile..."):
                    try:
                        if _src_df.empty:
                            st.error("Nu exista date.")
                        else:
                            _feat_qi = _build_feature_dataset(
                                _src_df, amount_basis="rpt",
                                min_history=min_history_t,
                                include_prev_rf=include_prev_rf_t,
                            )
                            _, _X_qi, _y_qi, _cols_qi = _get_train_module().prepare_training_data(_feat_qi)
                            _qi_res = _get_enhancements()["train_quantile_models"](_X_qi, _y_qi, model_name=_qi_engine)
                            st.success(
                                f"Modele quantile antrenate cu metoda **{_qi_res['method']}**. "
                                f"Intervalul P10–P90 va fi disponibil la generarea prognozei."
                            )
                            st.session_state["quantile_models"] = _qi_res
                            st.session_state["quantile_cols"] = _cols_qi
                    except Exception as _e_qi:
                        st.error(f"Eroare: {_e_qi}")

    with tab_engines:

        _models_info_reg = {mn: _model_info(mn, load_object=True) for mn in ENGINE_META}
        _any_calibrated = any(info["exists"] for info in _models_info_reg.values())

        if not _any_calibrated:
            st.info("Niciun motor calibrat. Mergi la tab-ul **Calibrare**.")

        section_header("Mapare Politică → Motor")
        _map_rows = []
        for _pk, _pv in FORECAST_POLICIES.items():
            _ie = _pv.get("internal_engine")
            if _ie and _ie in ENGINE_META:
                _status = "Calibrat" if _models_info_reg[_ie]["exists"] else "Necalibrat"
                _map_rows.append({
                    "Politică": f"{_pv['icon']} {_pv['label']}",
                    "Motor":    f"{ENGINE_META[_ie]['icon']} {ENGINE_META[_ie]['label']}",
                    "Status":   _status,
                    "Context":  _pv["best_for"],
                })
            else:
                _map_rows.append({
                    "Politică": f"{_pv['icon']} {_pv['label']}",
                    "Motor":    "—",
                    "Status":   "Manual",
                    "Context":  _pv["best_for"],
                })
        st.dataframe(pd.DataFrame(_map_rows), use_container_width=True, hide_index=True)

        st.divider()

        section_header("Motoare disponibile")
        _eng_cols = st.columns(len(ENGINE_META))
        for _ecol, (mn, meta) in zip(_eng_cols, ENGINE_META.items()):
            _info = _models_info_reg[mn]
            with _ecol:
                with st.container(border=True):
                    st.markdown(
                        f"<span style='color:{meta['color']};font-size:20px'>{meta['icon']}</span> "
                        f"**{meta['label']}**", unsafe_allow_html=True,
                    )
                    if _info["exists"]:
                        st.success("Calibrat")
                    else:
                        st.warning("Necalibrat")
                    st.caption(meta["desc"])
                    if _info["exists"]:
                        st.divider()
                        _r1, _r2 = st.columns([2, 3])
                        _r1.caption("Calibrat la")
                        _r2.caption(f"**{_info['modified'] or '—'}**")
                        _obj = _info["model"]
                        if _obj:
                            _cfg = []
                            if hasattr(_obj, "n_estimators"):
                                _cfg.append(f"{_obj.n_estimators} arbori")
                            if hasattr(_obj, "max_depth"):
                                _cfg.append(f"depth {_obj.max_depth}")
                            _nf = getattr(_obj, "n_features_in_", None)
                            if _nf:
                                _cfg.append(f"{_nf} variabile")
                            if _cfg:
                                st.caption(" · ".join(_cfg))
                    else:
                        st.caption("Vezi tab-ul **Calibrare** pentru antrenare.")

    with tab_engines:
        st.divider()
        section_header("Importanță Variabile")

        _trained_d = {mn: _model_info(mn, load_object=True) for mn in ENGINE_META if _model_info(mn)["exists"]}
        if not _trained_d:
            st.info("Niciun motor calibrat. Calibrează din tab-ul **Calibrare**.")
        else:
            _d_l, _d_r = st.columns([1, 3])
            with _d_l:
                _diag_engine = st.selectbox(
                    "Motor",
                    list(_trained_d.keys()),
                    format_func=lambda x: f"{ENGINE_META[x]['icon']} {ENGINE_META[x]['label']}",
                    key="diag_engine_sel",
                )
                _diag_top_n = st.slider("Top variabile", 5, 30, 15, key="diag_top_n")
            with _d_r:
                try:
                    _model_d = _trained_d[_diag_engine]["model"]
                    if _model_d:
                        _cols_d = _get_train_module().load_training_columns(_diag_engine, fallback_include_rf=False)
                        _imp_d = _get_model_feature_importance(_model_d, _cols_d, _diag_engine)
                        if not _imp_d.empty:
                            _top_d = _imp_d.sort_values("importance_score", ascending=True).tail(_diag_top_n)
                            _fig_d = go.Figure(go.Bar(
                                x=_top_d["importance_score"],
                                y=_top_d["feature_name"],
                                orientation="h",
                                marker_color=C_NAVY_MID,
                                text=[f"{v:.3f}" for v in _top_d["importance_score"]],
                                textposition="outside",
                            ))
                            apply_chart_layout(
                                _fig_d,
                                f"Top {_diag_top_n} variabile — {ENGINE_META[_diag_engine]['label']}",
                                height=450,
                            )
                            _fig_d.update_layout(margin=dict(l=10, r=70, t=40, b=10))
                            st.plotly_chart(_fig_d, use_container_width=True)
                except Exception as _e_d:
                    st.warning(f"Nu s-a putut calcula importance: {_e_d}")

        st.divider()

        section_header("Glosar Variabile")
        _VAR_DESC = {
            "lag_1":            ("Valoare întârziată", "Valoarea seriei la t-1 (luna anterioară)."),
            "lag_2":            ("Valoare întârziată", "Valoarea seriei la t-2."),
            "lag_3":            ("Valoare întârziată", "Valoarea seriei la t-3 (trimestru anterior)."),
            "lag_6":            ("Valoare întârziată", "Valoarea seriei la t-6 (semestru anterior)."),
            "lag_12":           ("Valoare întârziată", "Valoarea seriei la t-12 (an precedent)."),
            "rolling_mean_3":   ("Statistică fereastră", "Medie mobilă pe 3 luni."),
            "rolling_mean_6":   ("Statistică fereastră", "Medie mobilă pe 6 luni."),
            "rolling_std_3":    ("Statistică fereastră", "Deviație standard pe 3 luni."),
            "rolling_std_6":    ("Statistică fereastră", "Deviație standard pe 6 luni."),
            "run_rate_recent":  ("Derivată", "Ritmul recent (medie mobilă 3 luni)."),
            "volatility_ratio": ("Derivată", "Raport între std recent și media recentă."),
            "mom_change":       ("Derivată", "Variația lună-la-lună (%)."),
            "actual_vs_previous_year_abs": ("Derivată", "Diferența absolută față de aceeași lună anul trecut."),
            "actual_vs_previous_year_pct": ("Derivată", "Variația procentuală față de anul trecut."),
            "ytd_previous":     ("Derivată", "Estimare YTD până la luna curentă."),
            "currency_effect_abs": ("Valută", "Efectul de curs valutar (absolut)."),
            "currency_effect_pct": ("Valută", "Efectul de curs valutar (procentual)."),
            "history_count":    ("Calendar", "Numărul de observații istorice disponibile."),
            "has_quarter_history":   ("Calendar", "Flag — minim un trimestru de istoric."),
            "has_half_year_history": ("Calendar", "Flag — minim un semestru de istoric."),
            "has_full_year_history": ("Calendar", "Flag — minim un an de istoric."),
            "month_number":     ("Calendar", "Luna calendaristică (1..12)."),
            "year_number":      ("Calendar", "Anul fiscal."),
            "quarter":          ("Calendar", "Trimestrul fiscal (1..4)."),
            "is_quarter_end":   ("Calendar", "Flag pentru sfârșit de trimestru."),
            "is_year_end":      ("Calendar", "Flag pentru sfârșit de an."),
            "is_pl":            ("Tip cont", "Flag — cont de profit și pierdere."),
            "is_bs":            ("Tip cont", "Flag — cont de bilanț."),
            "prev_rf_amount":   ("Continuitate RF", "Valoarea echivalentă din RF anterior."),
            "actual_vs_prev_rf_pct": ("Continuitate RF", "Abaterea procentuală față de RF anterior."),
        }
        _real_cols = []
        if _trained_d:
            try:
                _sel_eng = st.session_state.get("diag_engine_sel", list(_trained_d.keys())[0])
                _real_cols = _get_train_module().load_training_columns(_sel_eng, fallback_include_rf=True) or []
            except Exception:
                _real_cols = []
        _glossary = [
            {"Variabilă": _c, "Tip": _VAR_DESC[_c][0], "Descriere": _VAR_DESC[_c][1]}
            for _c in _real_cols if _c in _VAR_DESC
        ]
        if _glossary:
            st.dataframe(pd.DataFrame(_glossary), use_container_width=True, hide_index=True)
        else:
            st.caption("Calibrează un motor pentru a vedea variabilele utilizate.")

    with tab_audit:
        section_header("Jurnal de Audit")

        try:
            from database.forecast_runs import get_connection
            _audit_conn = get_connection()
            _audit_df = pd.read_sql(
                """SELECT
                          scenario_code AS [Țintă],
                          policy_key    AS [Politică],
                          write_mode    AS [Mod Scriere],
                          status        AS [Status],
                          n_series_impacted AS [Serii],
                          started_by    AS [Responsabil],
                          created_at    AS [Start],
                          completed_at  AS [Finalizat],
                          error_message AS [Eroare]
                     FROM dbo.ForecastRun
                    ORDER BY created_at DESC""",
                _audit_conn,
            )
            _audit_conn.close()
            if _audit_df.empty:
                st.info("Nu exista rulari inregistrate.")
            else:
                for _col_dt in ["Start", "Finalizat"]:
                    if _col_dt in _audit_df.columns:
                        _audit_df[_col_dt] = pd.to_datetime(_audit_df[_col_dt], errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
                _audit_df["Eroare"] = _audit_df["Eroare"].fillna("—")
                st.caption(f"{len(_audit_df)} rulări înregistrate total.")
                _row_h = 35
                _audit_height = int(_row_h * (len(_audit_df) + 1) + 3)
                st.dataframe(_audit_df, use_container_width=True, hide_index=True, height=_audit_height)
        except Exception as _e_audit:
            st.warning(f"Nu s-a putut incarca jurnalul: {_e_audit}")
