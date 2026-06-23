"""
Ajustări Planificare — FinPlan
==============================
Suprascrieri manuale controlate cu guvernanță workflow și redistribuire automată.

RF: distribuie DOAR pe lunile de forecast (actualizările sunt blocate).
BDG: distribuie pe întreg anul fiscal.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import re
import uuid
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from streamlit_app.utils.state import (
    init_session_state, add_draft_adjustment,
)
from streamlit_app.utils.cache import (
    get_fact_for_scenario, get_actuals, get_dim_entities, get_dim_accounts,
    get_dim_departments, get_dim_coverages, get_dim_scenarios,
    get_scenarios_including_drafts,
    get_dim_segments, get_dim_products,
    get_dim_hierarchy, build_select_options, build_dim_lookup, get_assumptions,
    get_all_fiscal_years,
)
from database.hierarchy import (
    build_hierarchy_options, normalize_hierarchy_df,
    build_hierarchy_options_from_raw, build_hierarchy_options_from_names,
)
from streamlit_app.utils.formatters import fmt_number, MONTH_NAMES_RO
from database.save_assumptions import (
    save_assumptions_to_db,
    promote_assumption_to_finance_fact,
    apply_assumption_to_draft,
)
from database.workflow import (
    log_status_change, get_current_status, get_workflow_history,
    get_workflow_history_for_scenario, STATUS_LABELS_RO, VALID_TRANSITIONS,
    can_transition, get_allowed_transitions,
)
from streamlit_app.utils.workflow_helpers import is_locked, render_locked_banner, get_cached_scenario_status
from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header, kpi_card, apply_chart_layout,
    skeleton_table, fmt_fin, fmt_pct,
    C_NAVY_MID, CHART_REF,
)

try:
    st.set_page_config(page_title="Ajustări Planificare — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()

_M = 1_000_000

_MONTH_SHORT = {m: MONTH_NAMES_RO.get(m, f"L{m}") for m in range(1, 13)}

_OVERLAY_TYPES = [
    "Ajustare Business",
    "Suprascriere Management",
    "Ajustare Risc",
    "Suprascriere FX",
    "Înregistrare Top-Side",
    "Reclasificare",
]

_WORKFLOW_COLORS = {
    "Draft":     ("var(--fp-bg-purple)",  "var(--fp-purple-text)",    "var(--fp-purple-border)"),
    "Submitted": ("var(--fp-bg-info)",    "var(--fp-info-text)",      "var(--fp-info-border)"),
    "In Review": ("var(--fp-bg-warn)",    "var(--fp-warn-text)",      "var(--fp-warn-border)"),
    "Approved":  ("var(--fp-bg-success)", "var(--fp-pos-text)",       "var(--fp-pos-border)"),
    "Rejected":  ("var(--fp-bg-danger)",  "var(--fp-neg-text)",       "var(--fp-neg-border)"),
}



def _scope_col(col, label: str, value: str) -> None:
    """Render a label+value pair: small muted uppercase label + bold value."""
    col.markdown(
        f'<div style="line-height:1.45">'
        f'<div style="color:var(--fp-text-muted);font-size:0.78rem;text-transform:uppercase;'
        f'letter-spacing:0.04em;margin-bottom:3px">{label}</div>'
        f'<div style="font-size:1.5rem;font-weight:600;color:var(--fp-text-primary);'
        f'overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{value}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _parse_scenario_context(code: str, dim_df: pd.DataFrame) -> dict:
    cu = code.upper()
    if cu.startswith("RF"):
        stype = "RF"
    elif cu.startswith("BDG"):
        stype = "BDG"
    else:
        stype = "ACT"

    actuals_through = 0
    base_scenario   = None
    ref_scenario    = None

    if not dim_df.empty and "scenario_code" in dim_df.columns:
        _m = dim_df[dim_df["scenario_code"] == code]
        if not _m.empty:
            _r = _m.iloc[0]
            _at = _r.get("actuals_through_period_id")
            if _at and pd.notna(_at):
                actuals_through = int(_at)
            _bs = _r.get("base_scenario_code")
            base_scenario = str(_bs) if _bs and str(_bs) not in ("nan", "None", "") else None
            _rs = _r.get("reference_scenario_code")
            ref_scenario = str(_rs) if _rs and str(_rs) not in ("nan", "None", "") else None

    rf_month = None
    year     = None
    m_rf = re.match(r"RF(\d{2})_(\d{4})", cu)
    if m_rf:
        rf_month = int(m_rf.group(1))
        year     = int(m_rf.group(2))
    else:
        yrs = re.findall(r"\d{4}", code)
        if yrs:
            year = int(yrs[-1])

    if actuals_through == 0 and stype == "RF" and rf_month is not None:
        actuals_through = rf_month - 1

    forecast_months = list(range(actuals_through + 1, 13)) if stype == "RF" else list(range(1, 13))

    return {
        "stype":           stype,
        "year":            year,
        "rf_month":        rf_month,
        "actuals_through": actuals_through,
        "forecast_months": forecast_months,
        "base_scenario":   base_scenario,
        "ref_scenario":    ref_scenario,
    }


def _render_month_timeline(ctx: dict) -> str:
    parts: list[str] = []
    at  = ctx["actuals_through"]
    stp = ctx["stype"]
    for m in range(1, 13):
        mname = _MONTH_SHORT.get(m, f"L{m}")
        is_boundary = (m == at)
        if m <= at:
            bg     = "var(--fp-bg-success)"
            border = f"2px solid var(--fp-pos-border)" if is_boundary else "1px solid var(--fp-pos-border)"
            color  = "var(--fp-pos-text)"
            lbl    = f"<span style='font-size:0.72rem;font-weight:800'>{mname}</span><br><span style='font-size:0.56rem;opacity:0.85'>ACT —</span>"
        else:
            if stp == "RF":
                bg     = "var(--fp-bg-info)"
                border = "1px solid var(--fp-info-border)"
                color  = "var(--fp-info-text)"
                lbl    = f"<span style='font-size:0.72rem;font-weight:800'>{mname}</span><br><span style='font-size:0.56rem;opacity:0.85'>RF</span>"
            else:
                bg     = "var(--fp-bg-purple)"
                border = "1px solid var(--fp-purple-border)"
                color  = "var(--fp-purple-text)"
                lbl    = f"<span style='font-size:0.72rem;font-weight:800'>{mname}</span><br><span style='font-size:0.56rem;opacity:0.85'>BDG</span>"
        parts.append(
            f'<span style="background:{bg};border:{border};color:{color};'
            f'padding:6px 4px;border-radius:6px;font-weight:700;'
            f'text-align:center;display:inline-block;min-width:42px;line-height:1.4">{lbl}</span>'
        )
    result_parts: list[str] = []
    for i, p in enumerate(parts):
        result_parts.append(p)
        if i + 1 == at and at < 12:
            result_parts.append(
                '<span style="color:var(--fp-text-muted);font-size:1rem;align-self:center;padding:0 2px">│</span>'
            )
    return '<div style="display:flex;gap:3px;flex-wrap:nowrap;overflow-x:auto;padding:4px 0;align-items:center">' + "".join(result_parts) + "</div>"


def _approval_threshold_info(delta_abs: float) -> tuple[str, str, str]:
    if delta_abs < 1_000_000:
        return "● Revizie FP&A — Nivel 1 (< 1M)", "var(--fp-bg-success)", "var(--fp-pos-text)"
    if delta_abs < 10_000_000:
        return "◉ Revizie FP&A standard necesară — Nivel 2 (1M–10M)", "var(--fp-bg-info)", "var(--fp-info-text)"
    return "◈ Aprobare management necesară — Nivel 3 (> 10M)", "var(--fp-bg-warn)", "var(--fp-warn-text)"


def _fmt_m(v) -> str:
    if v is None:
        return "—"
    try:
        return fmt_fin(float(v), unit="M", decimals=2)
    except Exception:
        return "—"


def _dim_mask(df: pd.DataFrame, col: str, val) -> pd.Series:
    if val is None:
        return pd.Series(True, index=df.index)
    if isinstance(val, (list, set)):
        return df[col].isin(val)
    return df[col] == val


def _current_ytd_for_scope(
    df: pd.DataFrame, year,
    entity_val, dept_val, cov_val, acc_val,
    seg_val=None, prod_val=None,
) -> float:
    """Returnează suma anuală = SUM(mtd_rpt_amount) pe toate lunile disponibile.

    IMPORTANT: Nu folosi ytd_rpt_amount.sum() — aceasta sumează valorile cumulative
    (ytd_Ian + ytd_Feb + ... + ytd_Dec) producând o sumă triunghiulară de ~6.5×
    mai mare decât totalul real. mtd_rpt_amount.sum() = totalul corect indiferent
    dacă scenariul are 1 lună sau 12 luni de date.
    """
    if df.empty or "mtd_rpt_amount" not in df.columns:
        return 0.0
    m = (df["fiscal_year"] == year)
    m &= _dim_mask(df, "entity_id",     entity_val)
    m &= _dim_mask(df, "department_id", dept_val)
    m &= _dim_mask(df, "coverage_id",   cov_val)
    m &= _dim_mask(df, "account_id",    acc_val)
    if seg_val is not None and "segment_id" in df.columns:
        m &= _dim_mask(df, "segment_id", seg_val)
    if prod_val is not None and "product_id" in df.columns:
        m &= _dim_mask(df, "product_id", prod_val)
    sub = df[m]
    if sub.empty:
        return 0.0
    if "statement_type" in sub.columns and set(sub["statement_type"].dropna().unique()) == {"BS"}:
        if "period_id" in sub.columns and sub["period_id"].notna().any():
            sub = sub[sub["period_id"] == sub["period_id"].max()]
    return float(sub["mtd_rpt_amount"].fillna(0).sum())


def _monthly_values(
    df: pd.DataFrame, year,
    entity_val, dept_val, cov_val, acc_val,
    seg_val=None, prod_val=None,
) -> dict[int, float]:
    if df.empty or "mtd_rpt_amount" not in df.columns:
        return {}
    m = (df["fiscal_year"] == year)
    m &= _dim_mask(df, "entity_id",     entity_val)
    m &= _dim_mask(df, "department_id", dept_val)
    m &= _dim_mask(df, "coverage_id",   cov_val)
    m &= _dim_mask(df, "account_id",    acc_val)
    if seg_val is not None and "segment_id" in df.columns:
        m &= _dim_mask(df, "segment_id", seg_val)
    if prod_val is not None and "product_id" in df.columns:
        m &= _dim_mask(df, "product_id", prod_val)
    sub = df[m].copy()
    if sub.empty:
        return {}
    return (
        sub.groupby("period_id")["mtd_rpt_amount"].sum().fillna(0).astype(float).to_dict()
    )


def _compute_actuals_weights(
    actuals_df: pd.DataFrame,
    year: int,
    entity_val, dept_val, cov_val, acc_val,
    forecast_months: list[int],
    seg_val=None, prod_val=None,
) -> dict[int, float]:
    _eq = {m: 1.0 / len(forecast_months) for m in forecast_months} if forecast_months else {}
    if actuals_df is None or actuals_df.empty:
        return _eq

    m = pd.Series(True, index=actuals_df.index)
    m &= _dim_mask(actuals_df, "entity_id",     entity_val)
    m &= _dim_mask(actuals_df, "department_id", dept_val)
    m &= _dim_mask(actuals_df, "coverage_id",   cov_val)
    m &= _dim_mask(actuals_df, "account_id",    acc_val)
    if seg_val is not None and "segment_id" in actuals_df.columns:
        m &= _dim_mask(actuals_df, "segment_id", seg_val)
    if prod_val is not None and "product_id" in actuals_df.columns:
        m &= _dim_mask(actuals_df, "product_id", prod_val)
    sub = actuals_df[m].copy()

    if sub.empty or "mtd_rpt_amount" not in sub.columns:
        return _eq

    avail_years = sorted(sub["fiscal_year"].dropna().unique(), reverse=True)
    pattern = {}
    for fy in avail_years:
        fy_data = sub[sub["fiscal_year"] == fy]
        monthly = dict(zip(fy_data["period_id"].astype(int), fy_data["mtd_rpt_amount"].fillna(0)))
        relevant = {m_id: abs(monthly.get(m_id, 0.0)) for m_id in forecast_months}
        if sum(relevant.values()) > 0:
            pattern = relevant
            break

    if not pattern or sum(pattern.values()) == 0:
        return _eq

    total = sum(pattern.values())
    return {m_id: pattern[m_id] / total for m_id in forecast_months}


def _distribute_overlay(
    new_ytd: float,
    current_monthly: dict[int, float],
    forecast_months: list[int],
    actuals_through: int,
    method: str = "seasonal",
    seasonal_weights: dict[int, float] | None = None,
) -> list[dict]:
    """Distribuie new_ytd direct pe lunile de forecast (SET, nu ADD).

    Logica identică cu apply_assumption_to_draft:
      target[m] = new_ytd * weight[m]
      delta[m]  = target[m] - valoare_curentă[m]
      after[m]  = target[m]

    Lunile de realizări (≤ actuals_through) rămân blocate.
    """
    n_fc = len(forecast_months)
    if n_fc == 0:
        return []

    if method == "seasonal" and seasonal_weights:
        total_w = sum(seasonal_weights.get(m, 0.0) for m in forecast_months)
        if total_w > 0:
            weights = {m: seasonal_weights.get(m, 0.0) / total_w for m in forecast_months}
        else:
            weights = {m: 1.0 / n_fc for m in forecast_months}
    elif method == "proportional":
        fc_values    = {m: abs(current_monthly.get(m, 0.0)) for m in forecast_months}
        total_weight = sum(fc_values.values())
        if total_weight > 0:
            weights = {m: fc_values[m] / total_weight for m in forecast_months}
        else:
            weights = {m: 1.0 / n_fc for m in forecast_months}
    else:
        weights = {m: 1.0 / n_fc for m in forecast_months}

    rows = []
    for m_id in range(1, 13):
        before = current_monthly.get(m_id, 0.0)
        if m_id <= actuals_through:
            after, delta, locked = before, 0.0, True
        elif m_id in forecast_months:
            target = new_ytd * weights.get(m_id, 0.0)
            delta  = target - before
            after  = target
            locked = False
        else:
            after, delta, locked = before, 0.0, True

        rows.append({
            "period_id":   m_id,
            "period_name": _MONTH_SHORT.get(m_id, f"L{m_id}"),
            "locked":      locked,
            "before":      before,
            "after":       after,
            "delta":       delta,
        })
    return rows


def _workflow_stepper_html(current_status: str, history: list[str] | None = None) -> str:
    order = ["Draft", "Submitted", "In Review", "Approved"]
    if current_status == "Rejected":
        order = ["Draft", "Submitted", "In Review", "Rejected"]

    reached = False
    parts: list[str] = []
    for step in order:
        is_current = (step == current_status)
        is_past    = not reached and not is_current
        if is_current:
            reached = True
        bg, txt, border = _WORKFLOW_COLORS.get(step, _WORKFLOW_COLORS["Draft"])
        if is_current:
            icon, opacity = "◉", "1"
        elif is_past:
            icon, opacity = "✓", "0.85"
        else:
            icon, opacity = "○", "0.35"
        parts.append(
            f'<span style="opacity:{opacity};background:{bg};border:1px solid {border};'
            f'color:{txt};border-radius:20px;padding:3px 10px;font-size:0.72rem;'
            f'font-weight:{"800" if is_current else "600"};white-space:nowrap">'
            f'{icon} {STATUS_LABELS_RO.get(step, step)}</span>'
        )
        if step != order[-1]:
            parts.append('<span style="color:var(--fp-border-muted);font-size:0.85rem;margin:0 3px">→</span>')
    return '<div style="display:flex;align-items:center;flex-wrap:wrap;gap:2px">' + "".join(parts) + "</div>"


def _materiality_label(delta_pct: float) -> tuple[str, str, str]:
    abs_pct = abs(delta_pct)
    if abs_pct < 1.0:
        return "Impact Redus",  "var(--fp-bg-success)", "var(--fp-pos-text)"
    if abs_pct < 5.0:
        return "Impact Mediu",  "var(--fp-bg-warn)",    "var(--fp-warn-text)"
    return   "Impact Ridicat", "var(--fp-bg-danger)",  "var(--fp-neg-text)"


def _governance_flags(row: pd.Series, related_df: pd.DataFrame, ctx: dict) -> list[tuple[str, str, str]]:
    flags: list[tuple[str, str, str]] = []
    flags.append(("●", "Scenariul este activ și acceptă ajustări", "var(--fp-pos-text)"))

    adj_val = abs(float(row.get("assumption_value", 0) or 0))
    if adj_val > 10_000_000:
        flags.append(("●", "Ajustare mare (> 10M) — revizie CFO necesară", "var(--fp-neg-text)"))
    elif adj_val > 1_000_000:
        flags.append(("●", "Ajustare semnificativă (> 1M) — aprobare manager necesară", "var(--fp-warn-text)"))
    else:
        flags.append(("●", "Ajustare în pragul standard FP&A (< 1M)", "var(--fp-pos-text)"))

    if not related_df.empty:
        flags.append(("●", f"{len(related_df)} suprascriere(i) conexă/conexe detectată/detectate pe același scop", "var(--fp-warn-text)"))
    else:
        flags.append(("●", "Nu s-au detectat suprascrieri duplicate pe acest scop", "var(--fp-pos-text)"))

    _broad = (
        row.get("entity_id") is None or row.get("coverage_id") is None
        or row.get("department_id") is None or row.get("account_id") is None
    )
    if _broad:
        flags.append(("●", "Scop larg — ajustarea afectează multiple noduri de planificare", "var(--fp-warn-text)"))

    _justif = str(row.get("assumption_text") or "")
    if len(_justif.strip()) < 10:
        flags.append(("●", "Justificarea business este insuficientă — aprobare blocată", "var(--fp-neg-text)"))
    else:
        flags.append(("●", "Justificare business furnizată", "var(--fp-pos-text)"))

    return flags


def _render_wf_timeline_html(wf_history: pd.DataFrame) -> str:
    if wf_history is None or wf_history.empty:
        return '<div style="color:var(--fp-text-muted);font-size:0.82rem;padding:12px 0">Nu există istoric workflow disponibil.</div>'
    rows_iter = (
        wf_history.sort_values("changed_at").iterrows()
        if "changed_at" in wf_history.columns
        else wf_history.iterrows()
    )
    rows_list = list(rows_iter)
    parts: list[str] = []
    for i, (_, ev) in enumerate(rows_list):
        new_st  = str(ev.get("new_status", ""))
        at      = str(ev.get("changed_at", ""))[:16]
        by      = str(ev.get("changed_by", "") or "Sistem")
        comment = str(ev.get("comment", "") or "")
        if comment in ("None", "nan"):
            comment = ""
        bg, txt, border = _WORKFLOW_COLORS.get(new_st, _WORKFLOW_COLORS["Draft"])
        is_last = (i == len(rows_list) - 1)
        connector = (
            "" if is_last
            else '<div style="width:2px;flex:1;background:var(--fp-border-muted);min-height:18px;margin-top:2px"></div>'
        )
        comment_html = (
            f'<div style="color:var(--fp-text-secondary);font-size:0.78rem;margin-top:6px;font-style:italic">„{comment}"</div>'
            if comment else ""
        )
        parts.append(
            f'<div style="display:flex;gap:12px;align-items:flex-start">'
            f'<div style="display:flex;flex-direction:column;align-items:center;min-width:16px">'
            f'<div style="width:14px;height:14px;border-radius:50%;background:{txt};'
            f'border:2px solid {border};margin-top:2px;flex-shrink:0"></div>'
            + connector +
            f'</div>'
            f'<div style="flex:1;background:var(--fp-bg-card);border:1px solid var(--fp-border);'
            f'border-radius:6px;padding:10px 14px;margin-bottom:8px;box-shadow:var(--fp-shadow-sm)">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px">'
            f'<span style="background:{bg};color:{txt};border:1px solid {border};'
            f'border-radius:10px;padding:2px 10px;font-size:0.72rem;font-weight:700">'
            f'{STATUS_LABELS_RO.get(new_st, new_st)}</span>'
            f'<span style="color:var(--fp-text-muted);font-size:0.72rem">{at}</span>'
            f'</div>'
            f'<div style="color:var(--fp-text-muted);font-size:0.78rem;margin-top:4px">de {by}</div>'
            + comment_html +
            f'</div></div>'
        )
    return '<div style="padding:4px 0">' + "".join(parts) + "</div>"


_ACTION_DEFS = {
    "Submitted": ("Trimite spre aprobare", "primary"),
    "In Review": ("Trimite la revizie",    "secondary"),
    "Approved":  ("Aprobă",                "primary"),
    "Rejected":  ("Respinge",              "secondary"),
    "Draft":     ("Returnează la Draft",   "secondary"),
}
_ROLE_HINTS = {
    "Draft":     "Analist — editează și trimite spre revizie FP&A",
    "Submitted": "Manager FP&A — aprobă, respinge sau trimite la revizie suplimentară",
    "In Review": "Manager Senior / Controller — decizie finală de aprobare",
    "Approved":  "Controller Financiar — îngheață scenariul oficial sau redeschide",
    "Rejected":  "Analist — redeschide draft-ul, modifică și retrimite",
}
_COMMENT_PLACEHOLDERS = {
    "Approved":  "Ex: Aprobat — aliniat cu planul comercial și țintele de volum Q4 revizuite cu Business Head.",
    "Rejected":  "Ex: Respins — suport insuficient pentru ipoteza de volum. Furnizați defalcarea pe centru de cost.",
    "In Review": "Ex: Înaintat la Controller Senior pentru revizie de materialitate.",
    "Draft":     "Ex: Returnare la draft — necesită justificare suplimentară.",
    "Submitted": "Ex: Trimis pentru ciclul standard de revizie FP&A.",
}


page_header("Ajustări Planificare")

_dim_sc_df = get_dim_scenarios()

try:
    _all_codes = (
        _dim_sc_df["scenario_code"].dropna().tolist()
        if not _dim_sc_df.empty and "scenario_code" in _dim_sc_df.columns else []
    )
    _incl_draft = get_scenarios_including_drafts()
    _draft_only = set(
        _incl_draft.loc[_incl_draft.get("is_draft_only", 0) == 1, "scenario_code"]
        .dropna().tolist()
    ) if not _incl_draft.empty else set()
except Exception:
    _all_codes, _draft_only = [], set()

_all_sc_raw = sorted(
    c for c in _all_codes
    if str(c).upper().startswith(("RF", "BDG", "SP")) and c not in _draft_only
)

if not _all_sc_raw:
    st.stop()

_sc_default = (
    st.session_state.get("adj_active_scenario")
    or st.session_state.get("dash_viewing")
)
if _sc_default not in _all_sc_raw:
    _sc_default = next((c for c in _all_sc_raw if str(c).upper().startswith("RF")),
                       _all_sc_raw[0])
_sc_idx = _all_sc_raw.index(_sc_default) if _sc_default in _all_sc_raw else 0

active_scenario: str = st.selectbox(
    "Scenariu pentru ajustare",
    options=_all_sc_raw,
    index=_sc_idx,
    key="adj_sc_sel",
)
st.session_state["adj_active_scenario"] = active_scenario


_dim_df      = _dim_sc_df
_ctx         = _parse_scenario_context(active_scenario, _dim_df)
_wf_status   = get_cached_scenario_status(active_scenario)
_locked      = is_locked(active_scenario)

_sc_loaded_key = f"_sc_loaded_{active_scenario}"
_first_load    = not st.session_state.get(_sc_loaded_key, False)

_load_placeholder = st.empty()
if _first_load:
    with _load_placeholder.container():
        st.markdown(
            '<div style="display:flex;align-items:center;gap:10px;background:var(--fp-bg-card);'
            'border:1px solid var(--fp-border);border-radius:8px;padding:10px 16px;margin:4px 0">'
            '<div style="width:18px;height:18px;border:2px solid var(--fp-info-border);'
            'border-top-color:var(--fp-info-text);border-radius:50%;'
            'animation:spin 0.8s linear infinite"></div>'
            '<span style="color:var(--fp-text-secondary);font-size:0.83rem">Se încarcă datele scenariului…</span>'
            '</div>'
            '<style>@keyframes spin{to{transform:rotate(360deg)}}</style>',
            unsafe_allow_html=True,
        )

_forecast_df = get_fact_for_scenario(active_scenario)
_actuals_df  = None

_entities_df = get_dim_entities()
_depts_df    = get_dim_departments()
_covs_df     = get_dim_coverages()
_accounts_df = get_dim_accounts()
_segs_df     = get_dim_segments()
_prods_df    = get_dim_products()

_entity_lookup = build_dim_lookup(_entities_df, "entity_id",     "entity_name")
_dept_lookup   = build_dim_lookup(_depts_df,    "department_id", "department_name")
_cov_lookup    = build_dim_lookup(_covs_df,     "coverage_id",   "coverage_name")
_acc_lookup    = build_dim_lookup(_accounts_df, "account_id",    "account_name")
_seg_lookup    = build_dim_lookup(_segs_df,     "segment_id",    "segment_name")  if not _segs_df.empty  else {}
_prod_lookup   = build_dim_lookup(_prods_df,    "product_id",    "product_name")  if not _prods_df.empty else {}

_hier_ent_raw   = get_dim_hierarchy("entity")
_hier_dept      = normalize_hierarchy_df(get_dim_hierarchy("department"))
_hier_cov       = normalize_hierarchy_df(get_dim_hierarchy("coverage"))
_hier_acc       = normalize_hierarchy_df(get_dim_hierarchy("account"))

_load_placeholder.empty()
st.session_state[_sc_loaded_key] = True

@st.cache_data(ttl=3600, show_spinner=False)
def _build_hier_opts_cached(hdf: pd.DataFrame, dim_df: pd.DataFrame, id_col: str, name_col: str) -> list:
    opts = build_hierarchy_options(hdf, dim_df, id_col, name_col, add_all=True)
    if len(opts) <= 1 and not dim_df.empty:
        opts = build_hierarchy_options_from_names(dim_df, id_col, name_col, add_all=True)
    return opts

@st.cache_data(ttl=3600, show_spinner=False)
def _build_ent_hier_cached(hier_raw: pd.DataFrame, entities_df: pd.DataFrame) -> list:
    opts = build_hierarchy_options_from_raw(hier_raw, entities_df, "entity_id", "entity_name", group_level=4, add_all=True)
    if len(opts) <= 1 and not entities_df.empty:
        opts = build_hierarchy_options_from_names(entities_df, "entity_id", "entity_name", add_all=True)
    return opts

@st.cache_data(ttl=3600, show_spinner=False)
def _build_flat_hier_cached(dim_df: pd.DataFrame, id_col: str, name_col: str) -> list:
    if dim_df.empty:
        return [{"label": "Toate", "ids": None, "node_name": None}]
    return build_hierarchy_options_from_names(dim_df, id_col, name_col, add_all=True)

_ent_hier_opts  = _build_ent_hier_cached(_hier_ent_raw, _entities_df)
_dept_hier_opts = _build_hier_opts_cached(_hier_dept, _depts_df,    "department_id", "department_name")
_cov_hier_opts  = _build_hier_opts_cached(_hier_cov,  _covs_df,     "coverage_id",   "coverage_name")
_acc_hier_opts  = _build_hier_opts_cached(_hier_acc,  _accounts_df, "account_id",    "account_name")

_seg_hier_opts  = _build_flat_hier_cached(_segs_df,  "segment_id",  "segment_name")
_prod_hier_opts = _build_flat_hier_cached(_prods_df, "product_id",  "product_name")

_fy_all = get_all_fiscal_years()
if _ctx.get("year") and _ctx["year"] not in _fy_all:
    _fy_all = sorted(set(_fy_all) | {_ctx["year"]})


section_header("Scop ajustare")

def _sel(opts: list[dict], label: str, key: str) -> dict:
    labels     = [o["label"] for o in opts]
    chosen_lbl = st.selectbox(label, labels, key=key)
    return next((o for o in opts if o["label"] == chosen_lbl), opts[0])

_prev_ent  = st.session_state.get("adj_entity",      None)
_prev_dept = st.session_state.get("adj_dept",        None)
_prev_fy   = st.session_state.get("adj_fiscal_year", None)
_filter_parts = []
if _prev_ent  and _prev_ent  != "Toate": _filter_parts.append(_prev_ent)
if _prev_dept and _prev_dept != "Toate": _filter_parts.append(_prev_dept)
if _prev_fy:                             _filter_parts.append(f"FY {_prev_fy}")
_exp_label = "Filtre dimensionale — " + (" · ".join(_filter_parts) if _filter_parts else "toate dimensiunile")

with st.expander(_exp_label, expanded=True):
    _dim_r1c1, _dim_r1c2, _dim_r1c3, _dim_r1c4 = st.columns(4)

    with _dim_r1c1:
        _ent_sel  = _sel(_ent_hier_opts,  "Entitate",       "adj_entity")
        ent_ids   = _ent_sel["ids"]
        ent_node  = _ent_sel["node_name"]

    with _dim_r1c2:
        _cov_sel  = _sel(_cov_hier_opts,  "Acoperire",      "adj_cov")
        cov_ids   = _cov_sel["ids"]
        cov_node  = _cov_sel["node_name"]

    with _dim_r1c3:
        _dept_sel = _sel(_dept_hier_opts, "Centru de cost", "adj_dept")
        dept_ids  = _dept_sel["ids"]
        dept_node = _dept_sel["node_name"]

    with _dim_r1c4:
        _acc_sel  = _sel(_acc_hier_opts,  "Linie bugetară", "adj_acc")
        acc_ids   = _acc_sel["ids"]
        acc_node  = _acc_sel["node_name"]

    _dim_r2c1, _dim_r2c2, _dim_r2c3, _dim_r2c4 = st.columns(4)

    with _dim_r2c1:
        _seg_sel  = _sel(_seg_hier_opts,  "Segment",        "adj_seg")
        seg_ids   = _seg_sel["ids"]
        seg_node  = _seg_sel["node_name"]

    with _dim_r2c2:
        _prod_sel = _sel(_prod_hier_opts, "Produs",         "adj_prod")
        prod_ids  = _prod_sel["ids"]
        prod_node = _prod_sel["node_name"]

    with _dim_r2c3:
        _fy_str_opts = [str(y) for y in _fy_all] if _fy_all else [str(_ctx.get("year", 2025))]
        _fy_default  = str(_ctx.get("year", _fy_str_opts[0]))
        _fy_idx      = _fy_str_opts.index(_fy_default) if _fy_default in _fy_str_opts else 0
        _adj_fy_sel  = st.selectbox(
            "An fiscal",
            options=_fy_str_opts,
            index=_fy_idx,
            key="adj_fiscal_year",
        )

entity_id     = ent_ids[0]  if (ent_ids  and len(ent_ids)  == 1) else None
department_id = dept_ids[0] if (dept_ids and len(dept_ids) == 1) else None
coverage_id   = cov_ids[0]  if (cov_ids  and len(cov_ids)  == 1) else None
account_id    = acc_ids[0]  if (acc_ids  and len(acc_ids)  == 1) else None
segment_id    = seg_ids[0]  if (seg_ids  and len(seg_ids)  == 1) else None
product_id    = prod_ids[0] if (prod_ids and len(prod_ids) == 1) else None

_year_override = int(_adj_fy_sel) if _adj_fy_sel else (_ctx.get("year") or 2025)

_is_broad = (ent_ids is None or dept_ids is None or cov_ids is None or acc_ids is None)
_scope_parts = [
    f'<span style="color:var(--fp-text-muted);font-size:0.8rem">Entitate</span> <strong>{ent_node or "Toate"}</strong>',
    f'<span style="color:var(--fp-text-muted);font-size:0.8rem">Acoperire</span> <strong>{cov_node or "Toate"}</strong>',
    f'<span style="color:var(--fp-text-muted);font-size:0.8rem">Centru cost</span> <strong>{dept_node or "Toate"}</strong>',
    f'<span style="color:var(--fp-text-muted);font-size:0.8rem">Linie bug.</span> <strong>{acc_node or "Toate"}</strong>',
    f'<span style="color:var(--fp-text-muted);font-size:0.8rem">Segment</span> <strong>{seg_node or "Toate"}</strong>',
    f'<span style="color:var(--fp-text-muted);font-size:0.8rem">Produs</span> <strong>{prod_node or "Toate"}</strong>',
    f'<span style="color:var(--fp-text-muted);font-size:0.8rem">FY</span> <strong>{_year_override}</strong>',
]
with st.container(border=True):
    st.caption("Scop selectat")
    st.markdown(
        ' &nbsp;<span style="color:var(--fp-border);font-size:0.9rem">|</span>&nbsp; '.join(_scope_parts),
        unsafe_allow_html=True,
    )

if _is_broad:
    st.warning("Această suprascriere afectează multiple noduri de planificare. Asigurați-vă că toate combinațiile de dimensiuni sunt incluse intenționat.")



render_locked_banner(active_scenario)

_year         = _year_override
_stype        = _ctx["stype"]
_at           = _ctx["actuals_through"]
_fc_months    = _ctx["forecast_months"]
_at_str       = f"{_MONTH_SHORT.get(_at, '—')} {_year}" if _at > 0 else "—"
_fc_start_str = f"{_MONTH_SHORT.get(_fc_months[0], '—')} {_year}" if _fc_months else "—"
_fc_end_str   = f"{_MONTH_SHORT.get(_fc_months[-1], '—')} {_year}" if _fc_months else "—"
_base_str     = _ctx["base_scenario"] or "—"
_ref_str      = _ctx["ref_scenario"] or "—"
_type_label   = (
    "Prognoză Continuă" if _stype == "RF"
    else ("Plan (Buget)" if _stype == "BDG" else _stype)
)
_FC_NOUN = (
    "Buget" if _stype == "BDG"
    else ("Prognoză" if _stype == "RF"
          else ("Realizat" if _stype == "ACT" else "Valoare"))
)

_wf_bg_s, _wf_txt_s, _wf_brd_s = _WORKFLOW_COLORS.get(_wf_status, _WORKFLOW_COLORS["Draft"])
_badge_s = (
    f'<span style="background:{_wf_bg_s};color:{_wf_txt_s};border:1px solid {_wf_brd_s};'
    f'border-radius:5px;padding:2px 11px;font-size:0.8rem;font-weight:700">'
    f'{STATUS_LABELS_RO.get(_wf_status, _wf_status)}</span>'
)
with st.container(border=True):
    _sh_l, _sh_r = st.columns([2, 3])
    with _sh_l:
        st.markdown(
            f'<div style="font-size:1.5rem;font-weight:700;color:var(--fp-text-primary);line-height:1.2">{active_scenario}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<span style="color:var(--fp-text-muted);font-size:0.85rem">{_type_label}</span>'
            f' &nbsp; {_badge_s}',
            unsafe_allow_html=True,
        )
    with _sh_r:
        _cxa, _cxb, _cxc = st.columns(3)
        _scope_col(_cxa, "An fiscal",         f"FY {_year}")
        _scope_col(_cxb, "Realizate blocate",  _at_str)
        _scope_col(_cxc, "Orizont forecast",   f"{_fc_start_str} → {_fc_end_str}")
        _cxd, _cxe = st.columns(2)
        _scope_col(_cxd, "Scenariu de bază",   _base_str)
        _scope_col(_cxe, "Referință",          _ref_str)

    st.markdown(_render_month_timeline(_ctx), unsafe_allow_html=True)
    _locked_txt = f"Blocate: {_MONTH_SHORT.get(1,'Ian')}–{_MONTH_SHORT.get(_at,'—')} {_year}  ·  " if _at > 0 else ""
    _fc_txt     = f"Forecast: {_fc_start_str}–{_fc_end_str}" if _fc_months else "Nu există luni de forecast"
    st.caption(_locked_txt + _fc_txt)

if not _fc_months:
    st.error("Nu există luni de forecast disponibile pentru ajustare în acest scenariu.")
    st.stop()



section_header("Definește ajustarea")

forecast_df  = _forecast_df
actuals_df   = _actuals_df

current_ytd     = _current_ytd_for_scope(forecast_df, _year, ent_ids, dept_ids, cov_ids, acc_ids, seg_ids, prod_ids)
current_monthly = _monthly_values(forecast_df, _year, ent_ids, dept_ids, cov_ids, acc_ids, seg_ids, prod_ids)

_is_bs_sel = False
if not forecast_df.empty and "statement_type" in forecast_df.columns:
    _scope_mask = _dim_mask(forecast_df, "account_id", acc_ids)
    _scope_stmts = set(forecast_df[_scope_mask]["statement_type"].dropna().unique())
    _is_bs_sel = _scope_stmts == {"BS"}

_adj_val_mode = st.radio(
    "Mod valoare",
    ["Δ Adaugă (+/−)", "Target absolut"],
    horizontal=True,
    key="adj_value_mode",
    help="Δ Adaugă: valoarea introdusă se ADAUGĂ la forecast-ul curent (curent + Δ). "
         "Target absolut: valoarea ÎNLOCUIEȘTE totalul anual.",
)
_is_delta_mode = _adj_val_mode.startswith("Δ")

_inp_c1, _inp_c2, _inp_c3 = st.columns([2, 2, 1])
with _inp_c1:
    overlay_type = st.selectbox(
        "Tip suprascriere",
        _OVERLAY_TYPES,
        key="adj_overlay_type",
    )
with _inp_c2:
    if _is_delta_mode:
        _delta_label = (
            f"Valoare de adăugat la sold (Δ) — {_year}" if _is_bs_sel
            else f"Valoare de adăugat (Δ) — {_year}"
        )
        _delta_input = st.number_input(
            _delta_label,
            value=0.0, step=1_000.0, format="%.0f",
            key="adj_delta_input",
            help="Se ADAUGĂ la forecast-ul curent (curent + Δ). Negativ = scade.",
        )
        new_ytd = current_ytd + _delta_input
    else:
        _ytd_label = (
            f"Sold nou — {_year} (sold țintă/lună)" if _is_bs_sel
            else f"Target YTD nou — {_year} (sumă anuală țintă)"
        )
        _ytd_help = (
            "Bilanț (sold): soldul țintă se aplică pe fiecare lună de forecast."
            if _is_bs_sel else
            "RF: delta pe lunile de forecast · BDG: suma / 12."
        )
        new_ytd = st.number_input(
            _ytd_label,
            value=float(round(current_ytd)),
            step=1_000.0, format="%.0f",
            key="adj_new_ytd",
            help=_ytd_help,
        )
with _inp_c3:
    kpi_card("Sold Curent" if _is_bs_sel else "YTD Curent", _fmt_m(current_ytd), accent="gold")

_delta_abs = abs(new_ytd - current_ytd)
_delta_val = new_ytd - current_ytd
_delta_pct = (_delta_val / abs(current_ytd) * 100) if current_ytd != 0 else 0.0

yoy_pct      = 0.0
_show_yoy    = (_stype == "RF")
_n_yoy_years = 3
if _show_yoy:
    section_header("Planificare ani viitori (propagare RF)")
    st.info(
        f"Ajustarea RF se propagă automat pe **FY {_year} → FY {_year + _n_yoy_years}**. "
        f"La 0% creștere, aceeași valoare anuală se aplică în toți anii viitori. "
        f"Adaugă o creștere AoA pentru a modela evoluția an-peste-an."
    )
    _yoy_c1, _yoy_c2 = st.columns([1, 2])
    with _yoy_c1:
        yoy_pct = st.number_input(
            "Creștere AoA (%)", value=0.0, min_value=-100.0, max_value=500.0,
            step=0.5, format="%.1f", key="adj_yoy_pct",
        )
    with _yoy_c2:
        _proj_rows = []
        _prev_ytd  = new_ytd
        for _fy in range(_year + 1, _year + _n_yoy_years + 1):
            _proj_ytd = _prev_ytd * (1 + yoy_pct / 100.0)
            _proj_rows.append({
                "An fiscal":       f"FY {_fy}",
                "AoA %":           f"{yoy_pct:+.1f}%",
                "YTD Proiectat M": f"{_proj_ytd / _M:.2f} M",
            })
            _prev_ytd = _proj_ytd
        st.dataframe(pd.DataFrame(_proj_rows), use_container_width=True, hide_index=True)

justification = st.text_area(
    "Justificare business (obligatorie)",
    placeholder=(
        "Ex: Creștere așteptată a volumelor de retail lending în Q4 datorită cererii sezoniere. "
        "Aliniat cu planul comercial agreat cu Business Head pe 10-Mai-2025."
    ),
    key="adj_justification",
    height=90,
    help="Minimum 10 caractere. Obligatorie pentru audit și guvernanță.",
)
_justification_ok = len(justification.strip()) >= 10



_gov_issues: list[str] = []
_gov_warns:  list[str] = []

if _locked:
    _gov_issues.append(f"Scenariul este în status **{STATUS_LABELS_RO.get(_wf_status, _wf_status)}** și nu poate fi modificat.")
if not _justification_ok:
    _gov_warns.append("Justificarea business este obligatorie (min. 10 caractere).")
if _delta_abs == 0:
    _gov_warns.append("Delta este zero — ajustarea nu are impact.")
if _is_broad:
    _gov_warns.append("Ajustarea acoperă multiple noduri de planificare (dimensiuni parțial selectate).")
if acc_ids is None:
    _gov_warns.append("Nicio linie bugetară selectată — ajustarea va afecta TOATE conturile.")
elif len(acc_ids) > 1:
    _gov_warns.append(
        f"Nodul selectat '{acc_node}' include {len(acc_ids)} conturi — "
        f"ajustarea se aplică tuturor conturilor din acest nod ierarhic."
    )
if seg_ids is None and not _segs_df.empty:
    _gov_warns.append("Niciun segment selectat — ajustarea va afecta TOATE segmentele.")
if prod_ids is None and not _prods_df.empty:
    _gov_warns.append("Niciun produs selectat — ajustarea va afecta TOATE produsele.")

if _gov_issues:
    st.error(
        "**Ajustarea nu poate fi salvată — rezolvați problemele de mai jos:**\n\n"
        + "\n".join(f"- {gi}" for gi in _gov_issues)
    )
    st.stop()

if _gov_warns:
    if len(_gov_warns) == 1:
        st.warning(_gov_warns[0])
    else:
        with st.expander(f"⚠️ {len(_gov_warns)} avertizări guvernanță — verificați înainte de salvare", expanded=False):
            for _gw in _gov_warns:
                st.warning(_gw)


_prev_key     = "adj_dist_shown"
_prev_ytd_key = "adj_prev_ytd"
_calc_ctx_key = "adj_calc_ctx"

_calc_c1, _calc_c2, _calc_c3 = st.columns([2, 1, 2])
with _calc_c2:
    _calc_clicked = st.button(
        "Previzualizează distribuția",
        type="primary",
        use_container_width=True,
        key="adj_calc_btn",
        disabled=not _justification_ok or _delta_abs == 0,
    )

if _calc_clicked:
    st.session_state[_prev_key]     = True
    st.session_state[_prev_ytd_key] = new_ytd
    st.session_state[_calc_ctx_key] = {
        "ent_ids": ent_ids,  "dept_ids": dept_ids,
        "cov_ids": cov_ids,  "acc_ids":  acc_ids,
        "seg_ids": seg_ids,  "prod_ids": prod_ids,
        "year":    _year,    "yoy_pct":  yoy_pct,
    }



if st.session_state.get(_prev_key):
    _saved_ytd = st.session_state.get(_prev_ytd_key, new_ytd)

    if actuals_df is None:
        actuals_df = get_actuals()

    _act_weights = _compute_actuals_weights(
        actuals_df, _year, ent_ids, dept_ids, cov_ids, acc_ids,
        _ctx["forecast_months"],
        seg_val=seg_ids, prod_val=prod_ids,
    )

    _has_actuals   = bool(_act_weights and any(v > 0 for v in _act_weights.values()))
    _fc_month_vals = {m: current_monthly.get(m, 0.0) for m in _ctx["forecast_months"]}
    _has_fc_vals   = any(abs(v) > 0 for v in _fc_month_vals.values())

    _dist_method = st.radio(
        "Metoda de distribuție (breakback)",
        ["seasonal", "proportional", "equal"],
        horizontal=True,
        key="adj_dist_method",
        format_func=lambda m: {
            "seasonal":    "Sezonier (din Realizate)",
            "proportional":"Proporțional (din Forecast curent)",
            "equal":       "Egal (split uniform)",
        }.get(m, m),
        help=(
            "Sezonier: distribuie delta proporțional cu tiparul lunar din realizate (ACT). "
            "Recomandat — reflectă sezonalitatea reală a afacerii.\n\n"
            "Proporțional: distribuie delta proporțional cu valorile lunare ale forecast-ului "
            "CURENT al scenariului (ex. dacă L3=100 și L9=200 în forecast, delta → 33% în L3, 67% în L9).\n\n"
            "Egal: împarte delta uniform pe toate lunile de forecast (delta / N luni)."
        ),
    )

    if _dist_method == "seasonal" and not _has_actuals:
        st.warning(
            "**Sezonier → fallback la Egal**: Nu există date de realizate (ACT) pentru "
            "dimensiunile selectate. Delta va fi distribuită uniform.",
        )
    elif _dist_method == "proportional" and not _has_fc_vals:
        st.warning(
            "**Proporțional → fallback la Egal**: Forecast-ul curent al scenariului "
            f"**{active_scenario}** este zero/gol pe lunile de forecast selectate. "
            "Delta va fi distribuită uniform.",
        )

    _dist_rows = _distribute_overlay(
        new_ytd=_saved_ytd,
        current_monthly=current_monthly,
        forecast_months=_ctx["forecast_months"],
        actuals_through=_ctx["actuals_through"],
        method=_dist_method,
        seasonal_weights=_act_weights if _dist_method == "seasonal" else None,
    )
    dist_df = pd.DataFrame(_dist_rows)

    section_header("Simulare impact ajustare")

    _kc1, _kc2, _kc3, _kc4 = st.columns(4)
    with _kc1:
        kpi_card(f"{_FC_NOUN} curent",      _fmt_m(current_ytd), accent="gold")
    with _kc2:
        kpi_card(f"{_FC_NOUN} nou (țintă)",  _fmt_m(_saved_ytd))
    with _kc3:
        _dp = _delta_pct
        kpi_card(
            "Impact Delta", _fmt_m(_delta_val),
            delta=fmt_pct(_dp) if _dp else "",
            delta_positive=(_delta_val >= 0),
            accent="pos" if _delta_val >= 0 else "neg",
        )
    with _kc4:
        _scope_months = (
            f"{_MONTH_SHORT.get(_fc_months[0],'?')}–{_MONTH_SHORT.get(_fc_months[-1],'?')} {_year}"
            if _fc_months else "—"
        )
        kpi_card(
            "Orizont distribuție",
            f"{len(_fc_months)} luni",
            delta=_scope_months,
            delta_positive=None,
        )

    _thr_label, _thr_bg, _thr_txt = _approval_threshold_info(_delta_abs)
    if "success" in _thr_bg:
        st.success(_thr_label)
    elif "warn" in _thr_bg:
        st.warning(_thr_label)
    else:
        st.info(_thr_label)

    _method_labels = {"seasonal": "sezonier (din realizate)", "proportional": "proporțional (din forecast)", "equal": "egal"}
    _method_lbl    = _method_labels.get(_dist_method, _dist_method)
    if _stype == "RF":
        st.info(
            f"**Distribuție Prognoză Continuă ({_method_lbl})** — "
            f"Delta față de YTD curent (AED {current_ytd / _M:.2f} M) se distribuie "
            f"pe **{len(_fc_months)} luni de forecast** "
            f"({_MONTH_SHORT.get(_fc_months[0], '?')}–{_MONTH_SHORT.get(_fc_months[-1], '?')} {_year}). "
            f"Lunile de realizate ({_MONTH_SHORT.get(1,'Ian')}–{_MONTH_SHORT.get(_ctx['actuals_through'], '—')}) rămân blocate."
        )
    else:
        st.info(
            f"**Distribuție Buget ({_method_lbl})** — "
            f"Noul target YTD (AED {_saved_ytd / _M:.2f} M) se distribuie "
            f"pe **toate cele 12 luni** din FY {_year}."
        )

    _dt_rows = []
    for r in _dist_rows:
        _lock_icon = "—" if r["locked"] else "+"
        _dt_rows.append({
            "Lună":      f"{_lock_icon} {r['period_name']}",
            "Înainte M": round(r["before"] / _M, 3),
            "După M":    round(r["after"]  / _M, 3),
            "Delta M":   round(r["delta"]  / _M, 3),
        })
    _dt_df = pd.DataFrame(_dt_rows)
    st.dataframe(
        _dt_df, use_container_width=True, hide_index=True, height=320,
        column_config={
            "Înainte M": st.column_config.NumberColumn("Înainte M", format="%.3f"),
            "După M":    st.column_config.NumberColumn("După M",    format="%.3f"),
            "Delta M":   st.column_config.NumberColumn("Delta M",   format="%.3f"),
        },
    )

    _fig = go.Figure()
    _fig.add_trace(go.Bar(
        x=[r["period_name"] for r in _dist_rows],
        y=[r["before"] / _M for r in _dist_rows],
        name="Înainte",
        marker_color=CHART_REF,
        opacity=0.75,
    ))
    _fig.add_trace(go.Bar(
        x=[r["period_name"] for r in _dist_rows],
        y=[r["after"] / _M for r in _dist_rows],
        name="După",
        marker_color=C_NAVY_MID,
    ))
    _fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.2), yaxis_title="M EUR")
    apply_chart_layout(
        _fig,
        title=f"Impact lunar — {acc_node or 'Toate'} — FY {_year}",
        height=280,
    )
    st.plotly_chart(_fig, use_container_width=True)


    section_header("Salvare și aprobare")

    _sv_c1, _sv_c2, _sv_c3 = st.columns([3, 1, 1])
    with _sv_c1:
        with st.container(border=True):
            st.markdown(f"**[{overlay_type}]** {justification[:150]}{'…' if len(justification) > 150 else ''}")
    with _sv_c2:
        _save_disabled = _locked or not _justification_ok
        _save_clicked  = st.button(
            "Salvează Draft",
            type="primary",
            use_container_width=True,
            key="adj_save_btn",
            disabled=_save_disabled,
            help="Salvează ca Draft → intră în workflow.",
        )
    with _sv_c3:
        _cancel_clicked = st.button("✕ Anulează", key="adj_cancel_btn", use_container_width=True)
        if _cancel_clicked:
            st.session_state[_prev_key] = False
            st.rerun()

    if _save_clicked:
        _full_justification = f"[{overlay_type}] {justification.strip()}"

        _ent_db_id  = ent_ids[0]  if (ent_ids  and len(ent_ids)  == 1) else None
        _dept_db_id = dept_ids[0] if (dept_ids and len(dept_ids) == 1) else None
        _cov_db_id  = cov_ids[0]  if (cov_ids  and len(cov_ids)  == 1) else None
        _acc_db_id  = acc_ids[0]  if (acc_ids  and len(acc_ids)  == 1) else None
        _seg_db_id  = seg_ids[0]  if (seg_ids  and len(seg_ids)  == 1) else None
        _prod_db_id = prod_ids[0] if (prod_ids and len(prod_ids) == 1) else None

        _hiernode_tags = ""
        if ent_node  and ent_ids  and len(ent_ids)  > 1: _hiernode_tags += f"[HIERNODE_ENT:{ent_node}]"
        if dept_node and dept_ids and len(dept_ids) > 1: _hiernode_tags += f"[HIERNODE_DEPT:{dept_node}]"
        if cov_node  and cov_ids  and len(cov_ids)  > 1: _hiernode_tags += f"[HIERNODE_COV:{cov_node}]"
        if acc_node  and acc_ids  and len(acc_ids)  > 1: _hiernode_tags += f"[HIERNODE_ACCT:{acc_node}]"

        _hiernode_tags += f"[BASELINE:{float(current_ytd):.4f}]"

        _batch_tag = f"[BATCH:{uuid.uuid4().hex[:8]}]"

        _base_dims = {
            "scenario_code": active_scenario,
            "entity_id":     _ent_db_id,
            "department_id": _dept_db_id,
            "coverage_id":   _cov_db_id,
            "segment_id":    _seg_db_id,
            "product_id":    _prod_db_id,
            "account_id":    _acc_db_id,
            "period_from":   int(dist_df["period_id"].min()),
            "period_to":     int(dist_df["period_id"].max()),
            "input_source":  "MANUAL",
            "assumption_text": (_hiernode_tags + _batch_tag + _full_justification)[:500],
            "priority_order": 1,
            "is_active":      1,
        }

        _rows_to_save = [{
            **_base_dims,
            "fiscal_year":      _year,
            "period_from":      int(dist_df["period_id"].min()),
            "period_to":        int(dist_df["period_id"].max()),
            "assumption_type":  "ytd_target",
            "assumption_value": float(_saved_ytd),
        }]

        if _stype == "RF":
            _chain_ytd = float(_saved_ytd)
            for _fy_offset in range(1, _n_yoy_years + 1):
                _chain_ytd = round(_chain_ytd * (1 + yoy_pct / 100.0), 2)
                _rows_to_save.append({
                    **_base_dims,
                    "fiscal_year":      _year + _fy_offset,
                    "period_from":      1,
                    "period_to":        12,
                    "assumption_type":  "ytd_target",
                    "assumption_value": _chain_ytd,
                })

        try:
            with st.spinner(f"Se salvează {len(_rows_to_save)} ajustare(i)..."):
                _inserted_ids = save_assumptions_to_db(pd.DataFrame(_rows_to_save))

            try:
                for _sid in _inserted_ids:
                    log_status_change("ForecastAssumption", _sid, None, "Draft", _full_justification)
            except Exception as _log_err:
                st.caption(f"Workflow log: {_log_err}")

            _draft_total_rows = 0
            _draft_run_id     = "?"
            _draft_errors     = []
            _draft_zero_ids   = []
            with st.spinner("Se aplică ajustările în draft..."):
                for _sid in _inserted_ids:
                    try:
                        _dr = apply_assumption_to_draft(_sid)
                        _n  = _dr.get("n_rows_written", 0)
                        _draft_total_rows += _n
                        _draft_run_id      = _dr.get("run_id", "?")
                        if _n == 0:
                            _draft_zero_ids.append(
                                (_sid, _dr.get("reason", "motivul necunoscut"))
                            )
                    except Exception as _de:
                        import traceback as _tb
                        _draft_errors.append(
                            f"ID #{_sid}: {_de}\n```\n{_tb.format_exc()}\n```"
                        )

            _base_id   = _inserted_ids[0] if _inserted_ids else "?"
            _id_range  = (
                f"ID #{_base_id}"
                if len(_inserted_ids) == 1
                else f"ID #{_inserted_ids[0]}–#{_inserted_ids[-1]}"
            )
            if _draft_total_rows > 0 and not _draft_errors:
                st.success(
                    f"{len(_inserted_ids)} ajustare(i) salvată(e) ca **Draft** ({_id_range}). "
                    f"ForecastDraft actualizat: **{_draft_total_rows} rânduri** (Run #{_draft_run_id}). "
                    f"Utilizează butoanele workflow de mai jos pentru a trimite spre aprobare.",
                )
            else:
                st.warning(
                    f"{len(_inserted_ids)} ajustare(i) salvată(e) ({_id_range}) dar "
                    f"ForecastDraft actualizat cu **{_draft_total_rows} rânduri**. "
                    f"Verifică erorile de mai jos — poate nu există date de bază în FinanceFact "
                    f"sau ACT pentru această intersecție.",
                )
            if _draft_errors:
                for _de_msg in _draft_errors:
                    st.error(f"Eroare la aplicarea în draft — {_de_msg}")
            if _draft_zero_ids:
                for _z_sid, _z_reason in _draft_zero_ids:
                    st.warning(
                        f"**ADJ #{_z_sid}** — 0 rânduri scrise în ForecastDraft.\n\n"
                        f"{_z_reason}\n\n"
                        f"Deschide ajustarea și apasă **🔄 Re-aplică în Draft** "
                        f"după ce verifici că există date de bază."
                    )

            if len(_inserted_ids) > 1:
                st.info(
                    f"Ajustări salvate pe {len(_inserted_ids)} ani fiscali: "
                    + ", ".join(
                        f"FY {r['fiscal_year']} ({r['assumption_type']})"
                        for r in _rows_to_save
                    ),
                )

            add_draft_adjustment(_rows_to_save[0])
            st.session_state[_prev_key] = False
            get_assumptions.clear()
            get_fact_for_scenario.clear()
            if _draft_total_rows > 0 and not _draft_errors and not _draft_zero_ids:
                st.rerun()

        except Exception as e:
            st.error(f"Eroare la salvare: {e}")



assumptions_df = get_assumptions(active_scenario)
if not assumptions_df.empty and "input_source" in assumptions_df.columns:
    assumptions_df = assumptions_df[
        assumptions_df["input_source"].str.upper().fillna("MANUAL") != "AI"
    ]

if st.session_state.get("adj_review_id"):
    _rid = int(st.session_state["adj_review_id"])

    _back_col, _title_col = st.columns([1, 8])
    with _back_col:
        if st.button("← Listă", key="adj_review_back", use_container_width=True):
            st.session_state.pop("adj_review_id", None)
            st.session_state.pop(f"adj_action_pending_{_rid}", None)
            st.rerun()
    with _title_col:
        st.markdown(f"### Revizie Ajustare — ADJ_{str(_rid).zfill(6)}")

    _rev_row = pd.Series(dtype=object)
    if not assumptions_df.empty and "assumption_id" in assumptions_df.columns:
        _rm = assumptions_df[assumptions_df["assumption_id"] == _rid]
        if not _rm.empty:
            _rev_row = _rm.iloc[0]

    if _rev_row.empty:
        st.error(f"Ajustarea #{_rid} nu a fost găsită în scenariul curent.")
    else:
        try:
            _rev_wf = get_current_status("ForecastAssumption", _rid) or "Draft"
        except Exception:
            _rev_wf = "Draft"

        _rev_text       = str(_rev_row.get("assumption_text") or "")
        _rev_text_clean = re.sub(r'\[HIERNODE_[A-Z]+:[^\]]+\]|\[BATCH:[A-Za-z0-9]+\]|\[BASELINE:[^\]]+\]', '', _rev_text).strip()
        _rev_m_ov       = re.match(r"^\[([^\]]+)\]", _rev_text_clean)
        _rev_ovtype     = _rev_m_ov.group(1) if _rev_m_ov else "—"
        _rev_justif     = _rev_text_clean[len(_rev_m_ov.group(0)):].strip() if _rev_m_ov else _rev_text_clean
        _rev_atype      = str(_rev_row.get("assumption_type") or "")
        _rev_aval       = float(_rev_row.get("assumption_value", 0) or 0)
        _rev_fy         = int(_rev_row.get("fiscal_year") or _year)

        _rev_batch_m   = re.search(r'\[BATCH:([A-Za-z0-9]+)\]', _rev_text)
        _rev_batch_key = _rev_batch_m.group(1) if _rev_batch_m else None
        _rev_siblings  = pd.DataFrame()
        if _rev_batch_key and not assumptions_df.empty:
            _sib_mask     = assumptions_df.apply(
                lambda _r: f"[BATCH:{_rev_batch_key}]" in str(_r.get("assumption_text", "")), axis=1
            ) & (assumptions_df["assumption_id"] != _rid)
            _rev_siblings = assumptions_df[_sib_mask].sort_values("fiscal_year")
        _rev_ent_id     = _rev_row.get("entity_id")
        _rev_dept_id    = _rev_row.get("department_id")
        _rev_cov_id     = _rev_row.get("coverage_id")
        _rev_acc_id     = _rev_row.get("account_id")
        _rev_pf         = _rev_row.get("period_from")
        _rev_pt         = _rev_row.get("period_to")
        _rev_created    = str(_rev_row.get("created_at", ""))[:16]

        _hnode_ent_m    = re.search(r'\[HIERNODE_ENT:([^\]]+)\]',  _rev_text)
        _hnode_dept_m   = re.search(r'\[HIERNODE_DEPT:([^\]]+)\]', _rev_text)
        _hnode_cov_m    = re.search(r'\[HIERNODE_COV:([^\]]+)\]',  _rev_text)
        _hnode_acc_m    = re.search(r'\[HIERNODE_ACCT:([^\]]+)\]', _rev_text)
        _rev_ent_name   = _hnode_ent_m.group(1)  if _hnode_ent_m  else _entity_lookup.get(_rev_ent_id,  "Toate entitățile")
        _rev_dept_name  = _hnode_dept_m.group(1) if _hnode_dept_m else _dept_lookup.get(_rev_dept_id,   "Toate centrele de cost")
        _rev_cov_name   = _hnode_cov_m.group(1)  if _hnode_cov_m  else _cov_lookup.get(_rev_cov_id,     "Toate acoperirile")
        _rev_acc_name   = _hnode_acc_m.group(1)  if _hnode_acc_m  else _acc_lookup.get(_rev_acc_id,     "Toate conturile")
        _rev_broad      = (
            (_rev_ent_id is None  and not _hnode_ent_m)  or
            (_rev_dept_id is None and not _hnode_dept_m) or
            (_rev_cov_id is None  and not _hnode_cov_m)  or
            (_rev_acc_id is None  and not _hnode_acc_m)
        )
        _rev_horizon = (
            f"{_MONTH_SHORT.get(int(_rev_pf), 'P'+str(_rev_pf))}–"
            f"{_MONTH_SHORT.get(int(_rev_pt), 'P'+str(_rev_pt))} {_rev_fy}"
            if (_rev_pf and _rev_pt) else f"FY {_rev_fy}"
        )

        _rev_monthly     = _monthly_values(forecast_df, _rev_fy, _rev_ent_id, _rev_dept_id, _rev_cov_id, _rev_acc_id)
        _bl_m = re.search(r'\[BASELINE:(-?\d+(?:\.\d+)?)\]', _rev_text)
        _rev_current_ytd = float(_bl_m.group(1)) if _bl_m else sum(_rev_monthly.values())

        if _rev_atype == "ytd_target":
            _rev_new_ytd = _rev_aval
        elif _rev_atype == "yoy_pct":
            _rev_base_monthly = _monthly_values(
                forecast_df, _rev_fy - 1,
                _rev_ent_id, _rev_dept_id, _rev_cov_id, _rev_acc_id,
            )
            _rev_base_ytd = sum(_rev_base_monthly.values())
            _rev_new_ytd  = _rev_base_ytd * (1 + _rev_aval)
        else:
            _rev_new_ytd = _rev_current_ytd

        _rev_delta       = _rev_new_ytd - _rev_current_ytd
        _rev_delta_pct   = (_rev_delta / abs(_rev_current_ytd) * 100) if _rev_current_ytd != 0 else 0.0
        _rev_act_weights = _compute_actuals_weights(
            actuals_df, _rev_fy, _rev_ent_id, _rev_dept_id, _rev_cov_id, _rev_acc_id,
            _ctx["forecast_months"],
        )
        _rev_dist_rows = _distribute_overlay(
            new_ytd=_rev_new_ytd,
            current_monthly=_rev_monthly,
            forecast_months=_ctx["forecast_months"],
            actuals_through=_ctx["actuals_through"],
            method="seasonal",
            seasonal_weights=_rev_act_weights,
        )

        _rel_df = pd.DataFrame()
        if not assumptions_df.empty:
            _rel_mask = assumptions_df["assumption_id"] != _rid
            if _rev_ent_id is not None and "entity_id" in assumptions_df.columns:
                _rel_mask &= assumptions_df["entity_id"] == _rev_ent_id
            if _rev_acc_id is not None and "account_id" in assumptions_df.columns:
                _rel_mask &= assumptions_df["account_id"] == _rev_acc_id
            _rel_raw = assumptions_df[_rel_mask]
            if not _rel_raw.empty:
                _seen_batches: set = set()
                _keep_idx = []
                for _idx2, _rrow2 in _rel_raw.iterrows():
                    _rtxt2 = str(_rrow2.get("assumption_text") or "")
                    _rbm2  = re.search(r'\[BATCH:([A-Za-z0-9]+)\]', _rtxt2)
                    _rkey2 = _rbm2.group(1) if _rbm2 else f"_nb_{_idx2}"
                    if _rkey2 not in _seen_batches:
                        _seen_batches.add(_rkey2)
                        _keep_idx.append(_idx2)
                _rel_df = _rel_raw.loc[_keep_idx].head(10)

        try:
            _rev_wf_hist = get_workflow_history("ForecastAssumption", _rid)
        except Exception:
            _rev_wf_hist = pd.DataFrame()

        _rhc_bg, _rhc_txt, _rhc_brd = _WORKFLOW_COLORS.get(_rev_wf, _WORKFLOW_COLORS["Draft"])
        _rev_badge = (
            f'<span style="background:{_rhc_bg};color:{_rhc_txt};border:1px solid {_rhc_brd};'
            f'border-radius:5px;padding:2px 11px;font-size:0.8rem;font-weight:700">'
            f'{STATUS_LABELS_RO.get(_rev_wf, _rev_wf)}</span>'
        )
        with st.container(border=True):
            _hc1, _hc2 = st.columns([1, 2])
            with _hc1:
                st.markdown(
                    f'<div style="font-size:1.3rem;font-weight:700;color:var(--fp-text-primary)">'
                    f'ADJ_{str(_rid).zfill(6)}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(_rev_badge, unsafe_allow_html=True)
            with _hc2:
                _hf1, _hf2, _hf3 = st.columns(3)
                _scope_col(_hf1, "Scenariu",       active_scenario)
                _scope_col(_hf2, "Orizont",         _rev_horizon)
                _scope_col(_hf3, "An fiscal",       f"FY {_rev_fy}")
                _hf4, _hf5, _hf6 = st.columns(3)
                _scope_col(_hf4, "Tip suprascriere", _rev_ovtype)
                if _rev_atype == "yoy_pct":
                    _scope_col(_hf5, "Creștere AoA", f"{_rev_aval:+.1f}%")
                else:
                    _scope_col(_hf5, "Tip asumpție", _rev_atype)
                _scope_col(_hf6, "Creat la", _rev_created)

        if _rev_atype == "yoy_pct":
            _rev_base_ytd_disp = sum(
                _monthly_values(forecast_df, _rev_fy - 1, _rev_ent_id, _rev_dept_id, _rev_cov_id, _rev_acc_id).values()
            )
            st.info(
                f"**Proiecție AoA — creștere {_rev_aval:+.1f}%** față de FY {_rev_fy - 1}. "
                f"Bază: {_fmt_m(_rev_base_ytd_disp)} → Proiectat FY {_rev_fy}: {_fmt_m(_rev_new_ytd)} "
                f"(delta: {_fmt_m(_rev_delta)})."
            )

        if not _rev_siblings.empty:
            _sib_parts = []
            _sib_prev_val = _rev_aval
            for _, _sib_r in _rev_siblings.iterrows():
                _sib_fy  = int(_sib_r.get("fiscal_year") or 0)
                _sib_val = float(_sib_r.get("assumption_value", 0) or 0)
                _sib_type = str(_sib_r.get("assumption_type") or "")
                if _sib_type == "yoy_pct":
                    _sib_abs  = _sib_prev_val * (1 + _sib_val)
                    _sib_pct  = _sib_val * 100.0
                else:
                    _sib_abs  = _sib_val
                    _sib_pct  = ((_sib_abs / _sib_prev_val) - 1) * 100 if _sib_prev_val != 0 else 0.0
                _sib_color = "var(--fp-pos-text)" if _sib_abs > 0 else "var(--fp-neg-text)"
                _sib_parts.append(
                    f'<span style="color:var(--fp-text-muted);font-size:0.78rem">FY {_sib_fy}</span> '
                    f'<b style="color:{_sib_color}">{_fmt_m(_sib_abs)}</b> '
                    f'<span style="color:var(--fp-text-muted);font-size:0.73rem">({_sib_pct:+.1f}%)</span>'
                )
                _sib_prev_val = _sib_abs
            _this_color = "var(--fp-pos-text)" if _rev_aval > 0 else "var(--fp-neg-text)"
            _chain_html = (
                f'<span style="color:var(--fp-text-muted);font-size:0.78rem">FY {_rev_fy}</span> '
                f'<b style="color:{_this_color}">{_fmt_m(_rev_aval)}</b>'
                f'<span style="color:var(--fp-text-muted);font-size:0.73rem"> (baza lotului)</span>'
                + ' &nbsp;<span style="color:var(--fp-border)">→</span>&nbsp; '
                + ' &nbsp;<span style="color:var(--fp-border)">→</span>&nbsp; '.join(_sib_parts)
            )
            with st.container(border=True):
                st.caption(f"Lot AoA — {len(_rev_siblings) + 1} ani fiscali impactați")
                st.markdown(_chain_html, unsafe_allow_html=True)

        _rev_left, _rev_right = st.columns([3, 2], gap="large")

        with _rev_left:
            st.caption("Scop business")
            with st.container(border=True):
                _rev_seg_name  = _seg_lookup.get(_rev_row.get("segment_id"),  "Toate") if _rev_row.get("segment_id")  else "Toate"
                _rev_prod_name = _prod_lookup.get(_rev_row.get("product_id"), "Toate") if _rev_row.get("product_id") else "Toate"
                _bs1, _bs2, _bs3, _bs4 = st.columns(4)
                _scope_col(_bs1, "Entitate",    _rev_ent_name)
                _scope_col(_bs2, "Acoperire",   _rev_cov_name)
                _scope_col(_bs3, "Centru cost", _rev_dept_name)
                _scope_col(_bs4, "Linie bug.",  _rev_acc_name)
                _bs5, _bs6, _bs7, _bs8 = st.columns(4)
                _scope_col(_bs5, "Segment",  _rev_seg_name)
                _scope_col(_bs6, "Produs",   _rev_prod_name)
                _scope_col(_bs7, "Orizont",  _rev_horizon)
            if _rev_broad:
                st.warning("Această ajustare afectează multiple noduri de planificare.")

            st.caption("Previzualizare distribuție")
            st.markdown(_render_month_timeline(_ctx), unsafe_allow_html=True)
            if _stype == "RF":
                _at_month_str = _MONTH_SHORT.get(_ctx["actuals_through"], "—")
                st.info(
                    f"**RF:** Lunile de realizate ({_MONTH_SHORT.get(1,'Ian')}–{_at_month_str}) sunt blocate. "
                    f"Suprascriere distribuită pe {len(_ctx['forecast_months'])} luni de forecast."
                )
            else:
                st.info("**BDG:** Suprascrierile de buget se distribuie pe întreg anul fiscal (12 luni).")

            _rev_dt_rows = [
                {
                    "Lună":      f'{"—" if r["locked"] else "+"} {r["period_name"]}',
                    "Înainte M": round(r["before"] / _M, 3),
                    "După M":    round(r["after"]  / _M, 3),
                    "Delta M":   round(r["delta"]   / _M, 3),
                }
                for r in _rev_dist_rows
            ]
            st.dataframe(
                pd.DataFrame(_rev_dt_rows),
                use_container_width=True, hide_index=True, height=290,
                column_config={
                    "Înainte M": st.column_config.NumberColumn("Înainte M", format="%.3f"),
                    "După M":    st.column_config.NumberColumn("După M",    format="%.3f"),
                    "Delta M":   st.column_config.NumberColumn("Delta M",   format="%.3f"),
                },
            )

            st.caption("Justificare business")
            with st.container(border=True):
                st.markdown(f"_{_rev_justif or '(nicio justificare furnizată)'}_")
            if not _rev_justif.strip():
                st.error("Justificarea business lipsește — aprobarea este blocată.")

        with _rev_right:
            st.caption("Impact financiar")
            _mat_label, _mat_bg, _mat_txt = _materiality_label(_rev_delta_pct)
            _fkc1, _fkc2 = st.columns(2)
            with _fkc1:
                kpi_card(f"{_FC_NOUN} (bază)",  _fmt_m(_rev_current_ytd), accent="gold")
            with _fkc2:
                kpi_card(f"{_FC_NOUN} ajustat", _fmt_m(_rev_new_ytd))
            _fkc3, _fkc4 = st.columns(2)
            with _fkc3:
                kpi_card(
                    "Impact Delta", _fmt_m(_rev_delta),
                    delta=f"{_rev_delta_pct:+.1f}%",
                    delta_positive=(_rev_delta >= 0),
                    accent="pos" if _rev_delta >= 0 else "neg",
                )
            with _fkc4:
                kpi_card("Materialitate", _mat_label, accent="gold")

            _thr_lbl, _thr_bg_c, _thr_txt_c = _approval_threshold_info(abs(_rev_delta))
            if "success" in _thr_bg_c:
                st.success(_thr_lbl)
            elif "warn" in _thr_bg_c:
                st.warning(_thr_lbl)
            else:
                st.info(_thr_lbl)

            st.caption("Ajustări conexe")
            if _rel_df.empty:
                st.success("Nu s-au găsit suprascrieri conexe pe același scop.")
            else:
                st.warning(f"{len(_rel_df)} suprascriere(i) pe {_rev_ent_name} / {_rev_acc_name}")
                _rel_disp = []
                for _, _rr in _rel_df.iterrows():
                    _rr_s = "—"
                    try:
                        _rr_s = get_current_status("ForecastAssumption", int(_rr["assumption_id"])) or "Draft"
                    except Exception:
                        pass
                    _rr_m = re.match(r"^\[([^\]]+)\]", str(_rr.get("assumption_text") or ""))
                    _rel_disp.append({
                        "ID":        f'ADJ_{str(int(_rr["assumption_id"])).zfill(6)}',
                        "Valoare M": round(float(_rr.get("assumption_value", 0) or 0) / _M, 2),
                        "Status":    STATUS_LABELS_RO.get(_rr_s, _rr_s),
                        "Tip":       _rr_m.group(1) if _rr_m else "—",
                    })
                st.dataframe(pd.DataFrame(_rel_disp), use_container_width=True, hide_index=True, height=160)

            st.caption("Istoric workflow")
            st.markdown(_render_wf_timeline_html(_rev_wf_hist), unsafe_allow_html=True)

        st.divider()
        _recovery_actions = []

        if _rev_wf not in ("Approved", "Applied"):
            _recovery_actions.append("reapply")

        if _recovery_actions:
            _rec_cols = st.columns(len(_recovery_actions))
            for _ri_idx, _ra in enumerate(_recovery_actions):
                with _rec_cols[_ri_idx]:
                    if _ra == "reapply":
                        if st.button(
                            "🔄 Re-aplică în Draft",
                            key=f"reapply_draft_{_rid}",
                            help="Rescrie ForecastDraft dacă ajustarea nu apare în comparații.",
                            use_container_width=True,
                        ):
                            try:
                                import traceback as _tb2
                                _reapply_result = apply_assumption_to_draft(_rid)
                                _reapply_n = _reapply_result.get("n_rows_written", 0)
                                _reapply_run = _reapply_result.get("run_id", "?")
                                if _reapply_n > 0:
                                    st.success(
                                        f"ForecastDraft actualizat: {_reapply_n} rânduri (Run #{_reapply_run})."
                                    )
                                    get_fact_for_scenario.clear()
                                    st.rerun()
                                else:
                                    _z_reason = _reapply_result.get("reason", "")
                                    st.error(
                                        "0 rânduri scrise în ForecastDraft.\n\n"
                                        + (_z_reason or
                                           f"Nu există date de bază în FinanceFact/ACT pentru "
                                           f"scenariul {active_scenario} cu dimensiunile selectate.")
                                    )
                            except Exception as _re_err:
                                import traceback as _tb2
                                st.error(
                                    f"Eroare re-aplicare:\n\n**{_re_err}**\n\n"
                                    f"```\n{_tb2.format_exc()}\n```"
                                )

        st.divider()
        _allowed_transitions = get_allowed_transitions(_rev_wf, object_type="ForecastAssumption")
        _justif_ok_for_action = bool(_rev_justif.strip())

        st.info(f"**Rol recomandat:** {_ROLE_HINTS.get(_rev_wf, '')}")
        st.markdown(_workflow_stepper_html(_rev_wf), unsafe_allow_html=True)

        _action_pending_key = f"adj_action_pending_{_rid}"
        _pending_target     = st.session_state.get(_action_pending_key)

        if _pending_target:
            _pend_lbl = _ACTION_DEFS.get(_pending_target, (f"→ {_pending_target}", "secondary"))[0]
            st.warning(
                f"**{_pend_lbl} — Comentariu Aprobare Necesar**\n\n"
                f"Tranziție către **{STATUS_LABELS_RO.get(_pending_target, _pending_target)}**. "
                f"Un comentariu este obligatoriu pentru jurnalul de audit și guvernanță."
            )
            _comment_key    = f"adj_comment_{_rid}_{_pending_target}"
            _action_comment = st.text_area(
                "Comentariu aprobare (obligatoriu — min. 10 caractere)",
                key=_comment_key,
                placeholder=_COMMENT_PLACEHOLDERS.get(_pending_target, ""),
                height=90,
            )
            _comment_valid = len((_action_comment or "").strip()) >= 10

            _cf_c1, _cf_c2, _cf_c3 = st.columns([3, 1, 1])
            with _cf_c2:
                _confirm_ok = st.button(
                    "Confirmă",
                    type="primary", use_container_width=True,
                    key=f"adj_confirm_{_rid}_{_pending_target}",
                    disabled=not _comment_valid,
                )
            with _cf_c3:
                if st.button("✕ Anulează", key=f"adj_cancel_action_{_rid}", use_container_width=True):
                    st.session_state.pop(_action_pending_key, None)
                    st.rerun()

            if _confirm_ok and _comment_valid:
                if not can_transition(_rev_wf, _pending_target, object_type="ForecastAssumption"):
                    st.error(
                        f"Tranziție invalidă: {STATUS_LABELS_RO.get(_rev_wf, _rev_wf)} → "
                        f"{STATUS_LABELS_RO.get(_pending_target, _pending_target)}. "
                        f"Statusul curent s-a schimbat — reîncarcă pagina.",
                    )
                    st.session_state.pop(_action_pending_key, None)
                else:
                    try:
                        log_status_change(
                            "ForecastAssumption", _rid, _rev_wf, _pending_target,
                            _action_comment.strip(),
                        )
                        st.success(f"Status → {STATUS_LABELS_RO.get(_pending_target, _pending_target)}")

                        if _pending_target == "Approved":
                            try:
                                from database.save_assumptions import (
                                    find_batch_siblings,
                                    _load_assumption_by_id as _load_ass,
                                    apply_assumption_to_draft as _apply_draft,
                                )
                                _sibling_ids = find_batch_siblings(_rid)
                                _n_upd = 0
                                _promo_errors: list[str] = []
                                for _sib_id in _sibling_ids:
                                    try:
                                        _sib_res = promote_assumption_to_finance_fact(_sib_id)
                                        _n_upd += _sib_res.get("n_rows_updated", 0)
                                    except Exception as _se:
                                        _promo_errors.append(f"#{_sib_id}: {_se}")

                                if _n_upd == 0 and not _promo_errors:
                                    st.warning(
                                        "Promovarea a returnat 0 rânduri actualizate. "
                                        "Scenariul poate nu are date de bază în FinanceFact — "
                                        "verifică că există rânduri pentru această intersecție.",
                                    )
                                else:
                                    st.success(
                                        f"Ajustarea aplicată în FinanceFact — "
                                        f"{_n_upd} rânduri actualizate"
                                        + (f" ({len(_sibling_ids)} ani fiscali)" if len(_sibling_ids) > 1 else "")
                                        + ". Datele sunt acum vizibile în Dashboard și comparații.",
                                    )
                                if _promo_errors:
                                    for _pe in _promo_errors:
                                        st.warning(f"Promovare parțial eșuată — {_pe}")

                                try:
                                    from database.connection import get_connection as _gc
                                    _ass = _load_ass(_rid)
                                    if _ass:
                                        _sc = _ass["scenario_code"]
                                        _cc = _gc()
                                        _ccur = _cc.cursor()

                                        _ccur.execute(
                                            """UPDATE dbo.ForecastRun
                                                  SET status = 'published', published_at = GETDATE()
                                                WHERE write_mode    = 'MANUAL_ADJ'
                                                  AND status        = 'pending'
                                                  AND scenario_code = ?""",
                                            _sc,
                                        )

                                        _all_sib_set = set(_sibling_ids)
                                        _ph = ",".join(["?"] * len(_all_sib_set))
                                        _ccur.execute(
                                            f"""SELECT assumption_id
                                                 FROM dbo.ForecastAssumption
                                                WHERE scenario_code = ?
                                                  AND is_active     = 1
                                                  AND ISNULL(status, 'draft') != 'applied'
                                                  AND assumption_id NOT IN ({_ph})
                                                ORDER BY created_at ASC""",
                                            _sc, *list(_all_sib_set),
                                        )
                                        _remaining_ids = [int(r[0]) for r in _ccur.fetchall()]
                                        _cc.commit()
                                        _cc.close()

                                        if _remaining_ids:
                                            _re_ok = 0
                                            for _rem_id in _remaining_ids:
                                                try:
                                                    _apply_draft(_rem_id)
                                                    _re_ok += 1
                                                except Exception:
                                                    pass
                                            if _re_ok:
                                                st.info(
                                                    f"{_re_ok} ajustare(i) neaprobată(e) "
                                                    f"re-aplicate în ForecastDraft.",
                                                )
                                except Exception as _cleanup_err:
                                    st.caption(f"Re-materializare draft: {_cleanup_err}")

                            except Exception as _promo_err:
                                st.warning(
                                    f"Statusul a fost actualizat la Aprobat, dar promovarea "
                                    f"în FinanceFact a eșuat: {_promo_err}",
                                )

                        st.session_state.pop(_action_pending_key, None)
                        get_assumptions.clear()
                        get_fact_for_scenario.clear()
                        st.rerun()
                    except Exception as _wf_err:
                        st.error(f"Eroare workflow: {_wf_err}")
        else:
            if not _allowed_transitions:
                st.info(f"Status final: **{STATUS_LABELS_RO.get(_rev_wf, _rev_wf)}** — nicio tranziție disponibilă.")
                if _rev_wf == "Approved":
                    if st.button(
                        "🔁 Re-promovează în FinanceFact",
                        key=f"adj_repromo_{_rid}",
                        help="Reia promovarea dacă datele nu au ajuns în FinanceFact.",
                    ):
                        try:
                            _repr = promote_assumption_to_finance_fact(_rid)
                            _rn = _repr.get("n_rows_updated", 0)
                            if _rn > 0:
                                st.success(f"Re-promovare reușită — {_rn} rânduri actualizate în FinanceFact.")
                                get_assumptions.clear()
                                get_fact_for_scenario.clear()
                                st.rerun()
                            else:
                                st.warning(
                                    "Re-promovare: 0 rânduri actualizate. "
                                    "Ajustarea poate nu are rânduri în ForecastDraft — "
                                    "apasă '🔄 Re-aplică în Draft' mai întâi."
                                )
                        except Exception as _repr_err:
                            st.error(f"Eroare re-promovare: {_repr_err}")
            else:
                _act_cols = st.columns(min(len(_allowed_transitions), 4))
                for _bi, _target in enumerate(_allowed_transitions):
                    _albl, _abtn_type = _ACTION_DEFS.get(_target, (f"→ {_target}", "secondary"))
                    with _act_cols[_bi]:
                        _can_act = _justif_ok_for_action or _target == "Draft"
                        if st.button(
                            _albl, key=f"adj_wf_rev_{_rid}_{_target}",
                            use_container_width=True, type=_abtn_type,
                            disabled=not _can_act,
                            help="Justificare business necesară" if not _can_act else None,
                        ):
                            st.session_state[_action_pending_key] = _target
                            st.rerun()



else:
    section_header(f"Registru ajustări — {active_scenario}")

    _wf_status_cache: dict[int, str] = {}
    _last_event_cache: dict[int, dict] = {}
    _wf_hist_all = pd.DataFrame()
    try:
        _wf_hist_all = get_workflow_history_for_scenario(active_scenario)
        if not _wf_hist_all.empty and "object_id" in _wf_hist_all.columns and "new_status" in _wf_hist_all.columns:
            _sort_cols = [c for c in ["changed_at", "object_id"] if c in _wf_hist_all.columns]
            _latest_wf = _wf_hist_all.sort_values(_sort_cols).groupby("object_id").last().reset_index()
            _wf_status_cache = dict(zip(_latest_wf["object_id"], _latest_wf["new_status"]))
            for _, _ev in _latest_wf.iterrows():
                _last_event_cache[int(_ev["object_id"])] = {
                    "status":  str(_ev.get("new_status", "")),
                    "by":      str(_ev.get("changed_by", "") or "—"),
                    "at":      str(_ev.get("changed_at", ""))[:16],
                    "comment": str(_ev.get("comment", "") or ""),
                }
    except Exception:
        pass

    if not assumptions_df.empty:
        _bulk_c1, _bulk_c2, _bulk_c3, _bulk_c4 = st.columns([3, 1, 1, 1])
        with _bulk_c1:
            st.info("**Trimite toate Draft-urile** — Draft-urile devin read-only până la finalizarea reviziei.")
        with _bulk_c2:
            _submit_all = st.button("Trimite toate Draft-urile", key="adj_submit_all", use_container_width=True)
        with _bulk_c3:
            _sync_draft = st.button(
                "🔄 Sincronizează Draft",
                key="adj_sync_draft",
                use_container_width=True,
                help="Re-aplică ajustările active în ForecastDraft.",
            )
        with _bulk_c4:
            st.download_button(
                "Export CSV",
                assumptions_df.to_csv(index=False).encode("utf-8"),
                file_name=f"ajustari_{active_scenario}.csv",
                mime="text/csv", use_container_width=True, key="adj_export_csv",
            )

        if _submit_all:
            _submitted_n = 0
            with st.spinner("Se trimit ajustările spre aprobare..."):
                for _, _a in assumptions_df.iterrows():
                    _aid_b = _a.get("assumption_id")
                    if _aid_b:
                        _wfs_b = get_current_status("ForecastAssumption", int(_aid_b)) or "Draft"
                        if _wfs_b == "Draft":
                            log_status_change("ForecastAssumption", int(_aid_b), "Draft", "Submitted",
                                              "Trimitere bulk", changed_by=None)
                            _submitted_n += 1
            if _submitted_n:
                st.success(f"{_submitted_n} ajustări trimise spre aprobare.")
                get_assumptions.clear()
                st.rerun()
            else:
                st.info("Nu există ajustări în Draft.")

        if _sync_draft:
            _sync_ok, _sync_zero, _sync_err = 0, 0, []
            with st.spinner("Se re-aplică ajustările în ForecastDraft..."):
                for _, _a in assumptions_df.iterrows():
                    _aid_s = _a.get("assumption_id")
                    if not _aid_s:
                        continue
                    try:
                        _dr_s = apply_assumption_to_draft(int(_aid_s))
                        if _dr_s.get("n_rows_written", 0) > 0:
                            _sync_ok += 1
                        else:
                            _sync_zero += 1
                    except Exception as _se:
                        _sync_err.append(f"#{_aid_s}: {_se}")
            _sync_total = _sync_ok + _sync_zero + len(_sync_err)
            if _sync_ok > 0:
                st.success(
                    f"Sincronizare completă: {_sync_ok}/{_sync_total} ajustări scrise în ForecastDraft."
                    + (f" {_sync_zero} ajustare(i) fără date de bază." if _sync_zero else "")
                )
                get_fact_for_scenario.clear()
                st.rerun()
            else:
                st.warning(
                    f"Nicio ajustare nu a putut fi sincronizată ({_sync_total} procesate, "
                    f"{_sync_zero} fără date de bază). "
                    f"Verifică că există date FinanceFact / ACT pentru intersecțiile selectate."
                )
            for _se_msg in _sync_err:
                st.error(f"Eroare sync: {_se_msg}")

    _sf_c1, _sf_c2 = st.columns([2, 5])
    with _sf_c1:
        _status_filter = st.selectbox(
            "Filtrează după status",
            ["Toate", "Draft", "Submitted", "In Review", "Approved", "Rejected"],
            key="adj_status_filter",
            format_func=lambda s: "Toate" if s == "Toate" else STATUS_LABELS_RO.get(s, s),
        )

    def _parse_row(row):
        """Extrage câmpurile relevante dintr-un rând de ajustare."""
        atext = str(row.get("assumption_text") or "")
        hn_ent  = re.search(r'\[HIERNODE_ENT:([^\]]+)\]',  atext)
        hn_dept = re.search(r'\[HIERNODE_DEPT:([^\]]+)\]', atext)
        hn_cov  = re.search(r'\[HIERNODE_COV:([^\]]+)\]',  atext)
        hn_acc  = re.search(r'\[HIERNODE_ACCT:([^\]]+)\]', atext)
        ent_n  = hn_ent.group(1)  if hn_ent  else _entity_lookup.get(row.get("entity_id"),     "Toate")
        dept_n = hn_dept.group(1) if hn_dept else _dept_lookup.get(row.get("department_id"),   "Toate")
        cov_n  = hn_cov.group(1)  if hn_cov  else _cov_lookup.get(row.get("coverage_id"),      "Toate")
        acc_n  = hn_acc.group(1)  if hn_acc  else _acc_lookup.get(row.get("account_id"),       "Toate")
        seg_n  = _seg_lookup.get(row.get("segment_id"),  "Toate") if row.get("segment_id")  else "Toate"
        prod_n = _prod_lookup.get(row.get("product_id"), "Toate") if row.get("product_id") else "Toate"
        atext_clean = re.sub(r'\[HIERNODE_[A-Z]+:[^\]]+\]|\[BATCH:[A-Za-z0-9]+\]|\[BASELINE:[^\]]+\]', '', atext).strip()
        m_ov = re.match(r"^\[([^\]]+)\]", atext_clean)
        return {
            "aid": row.get("assumption_id"),
            "atype": str(row.get("assumption_type") or ""),
            "aval": float(row.get("assumption_value", 0) or 0),
            "fy": int(row.get("fiscal_year") or _year),
            "pf": row.get("period_from"),
            "pt": row.get("period_to"),
            "created": str(row.get("created_at", ""))[:16],
            "ovtype": m_ov.group(1) if m_ov else "—",
            "justify": atext_clean[len(m_ov.group(0)):].strip() if m_ov else atext_clean,
            "ent_n": ent_n, "dept_n": dept_n, "cov_n": cov_n, "acc_n": acc_n,
            "seg_n": seg_n, "prod_n": prod_n,
            "batch_id": (re.search(r'\[BATCH:([A-Za-z0-9]+)\]', atext) or type('', (), {'group': lambda s, x: None})()).group(1),
        }

    _groups: list[list] = []
    _df_sorted = assumptions_df.sort_values("created_at", ascending=False).head(50)

    _batch_map: dict = {}
    for _, _row in _df_sorted.iterrows():
        _p = _parse_row(_row)
        _bid = _p["batch_id"]
        if _bid:
            _batch_map.setdefault(_bid, []).append(_p)
        else:
            _groups.append([_p])

    for _bid, _rows in _batch_map.items():
        _groups.append(sorted(_rows, key=lambda r: r["fy"]))

    def _group_created(g):
        base = min(g, key=lambda r: r["fy"])
        return base["created"]
    _groups.sort(key=_group_created, reverse=True)

    _n_logical = len(_groups)
    _n_db_rows = len(assumptions_df) if not assumptions_df.empty else 0
    _n_batches = sum(1 for g in _groups if len(g) > 1)
    if _n_db_rows > _n_logical:
        _reg_caption = (
            f"**{_n_logical}** ajustare(i) logică/logice"
            + (f" — din care **{_n_batches}** lot(uri) AoA ({_n_db_rows} rânduri BD total)" if _n_batches else f" · {_n_db_rows} rânduri BD")
        )
    else:
        _reg_caption = f"**{_n_logical}** ajustare(i)"
    st.caption(_reg_caption)

    if assumptions_df.empty:
        skeleton_table(["ID", "Tip", "Valoare", "Status"])
        st.caption("Nu există ajustări salvate pentru acest scenariu.")
    else:
        _shown = 0
        for _grp in _groups:
            _base = min(_grp, key=lambda r: r["fy"])
            _yoy_rows = sorted([r for r in _grp if r["fy"] != _base["fy"]], key=lambda r: r["fy"])
            _is_batch = len(_yoy_rows) > 0

            _aid_c    = _base["aid"]
            _aval_c   = _base["aval"]
            _fy_c     = _base["fy"]
            _pf_c     = _base["pf"]
            _pt_c     = _base["pt"]
            _atype_c  = _base["atype"]
            _created_c = _base["created"]
            _ovtype_c  = _base["ovtype"]
            _justify_c = _base["justify"]
            _ent_n_c   = _base["ent_n"]
            _dept_n_c  = _base["dept_n"]
            _cov_n_c   = _base["cov_n"]
            _acc_n_c   = _base["acc_n"]
            _seg_n_c   = _base["seg_n"]
            _prod_n_c  = _base["prod_n"]

            _wf_adj_c = "Draft"
            _last_ev: dict = {}
            if _aid_c:
                _wf_adj_c = _wf_status_cache.get(int(_aid_c), "Draft")
                _last_ev  = _last_event_cache.get(int(_aid_c), {})

            if _status_filter != "Toate" and _wf_adj_c != _status_filter:
                continue

            _shown += 1
            _wf_bg_c, _wf_txt_c, _wf_border_c = _WORKFLOW_COLORS.get(_wf_adj_c, _WORKFLOW_COLORS["Draft"])
            _aid_str   = str(int(_aid_c)).zfill(6) if _aid_c else "—"
            _val_color = (
                "var(--fp-pos-text)" if _aval_c > 0
                else ("var(--fp-neg-text)" if _aval_c < 0 else "var(--fp-text-primary)")
            )
            _period_str_c = (
                f"{_MONTH_SHORT.get(int(_pf_c), f'P{_pf_c}')}–{_MONTH_SHORT.get(int(_pt_c), f'P{_pt_c}')}"
                if (_pf_c and _pt_c and _pf_c != _pt_c)
                else (f"{_MONTH_SHORT.get(int(_pf_c), f'P{_pf_c}')}" if _pf_c else "Toate lunile")
            )

            if _last_ev:
                _ev_lbl_c = STATUS_LABELS_RO.get(_last_ev["status"], _last_ev["status"])
                _ev_cmt_c = f' — "{_last_ev["comment"][:70]}…"' if _last_ev.get("comment") else ""
                _footer_txt_c = f"{_ev_lbl_c} · {_last_ev['at']}{_ev_cmt_c}"
            else:
                _footer_txt_c = f"Creat la {_created_c}"

            _badge_html_c = (
                f'<span style="background:{_wf_bg_c};color:{_wf_txt_c};'
                f'border:1px solid {_wf_border_c};border-radius:5px;'
                f'padding:2px 10px;font-size:0.88rem;font-weight:700;white-space:nowrap">'
                f'{STATUS_LABELS_RO.get(_wf_adj_c, _wf_adj_c)}</span>'
            )
            _dim_inline = (
                f'<span style="color:var(--fp-text-muted);font-size:0.85rem">Entitate</span> <b style="font-size:0.95rem">{_ent_n_c}</b>'
                f' &nbsp;·&nbsp; <span style="color:var(--fp-text-muted);font-size:0.85rem">Acoperire</span> <b style="font-size:0.95rem">{_cov_n_c}</b>'
                f' &nbsp;·&nbsp; <span style="color:var(--fp-text-muted);font-size:0.85rem">CC</span> <b style="font-size:0.95rem">{_dept_n_c}</b>'
                f' &nbsp;·&nbsp; <span style="color:var(--fp-text-muted);font-size:0.85rem">Linie</span> <b style="font-size:0.95rem">{_acc_n_c}</b>'
                f' &nbsp;·&nbsp; <span style="color:var(--fp-text-muted);font-size:0.85rem">Seg.</span> <b style="font-size:0.95rem">{_seg_n_c}</b>'
                f' &nbsp;·&nbsp; <span style="color:var(--fp-text-muted);font-size:0.85rem">Produs</span> <b style="font-size:0.95rem">{_prod_n_c}</b>'
                f' &nbsp;·&nbsp; <span style="color:var(--fp-text-muted);font-size:0.85rem">Perioadă</span> <b style="font-size:0.95rem">FY {_fy_c} · {_period_str_c}</b>'
            )

            with st.container(border=True):
                _cl, _cr = st.columns([3, 1])

                with _cl:
                    st.markdown(
                        f'<span style="font-size:1.25rem;font-weight:700;color:var(--fp-text-primary)">ADJ_{_aid_str}</span>'
                        f' &nbsp; {_badge_html_c}'
                        f' &nbsp; <span style="color:var(--fp-text-muted);font-size:0.92rem">{_ovtype_c}</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(_dim_inline, unsafe_allow_html=True)

                    if _is_batch:
                        _proj_parts = [
                            f'<span style="color:var(--fp-text-muted);font-size:0.85rem">FY {_fy_c}</span> '
                            f'<b style="color:{_val_color};font-size:0.95rem">{_fmt_m(_aval_c)}</b>'
                            f'<span style="color:var(--fp-text-muted);font-size:0.82rem"> (bază)</span>'
                        ]
                        _prev_val = _aval_c
                        for _yr in _yoy_rows:
                            if _yr["atype"] == "yoy_pct":
                                _proj_val = _prev_val * (1 + _yr["aval"] / 100.0)
                                _pct_disp = _yr["aval"]
                            else:
                                _proj_val = _yr["aval"]
                                _pct_disp = ((_proj_val / _prev_val) - 1) * 100 if _prev_val != 0 else 0.0
                            _yr_color = "var(--fp-pos-text)" if _proj_val > 0 else "var(--fp-neg-text)"
                            _proj_parts.append(
                                f'<span style="color:var(--fp-text-muted);font-size:0.85rem">FY {_yr["fy"]}</span> '
                                f'<b style="color:{_yr_color};font-size:0.95rem">{_fmt_m(_proj_val)}</b> '
                                f'<span style="color:var(--fp-text-muted);font-size:0.82rem">({_pct_disp:+.1f}%)</span>'
                            )
                            _prev_val = _proj_val
                        st.markdown(
                            ' &nbsp;<span style="color:var(--fp-border)">→</span>&nbsp; '.join(_proj_parts),
                            unsafe_allow_html=True,
                        )

                    _footer_parts = []
                    if _justify_c.strip():
                        _footer_parts.append(f"_{_justify_c[:120]}{'…' if len(_justify_c) > 120 else ''}_")
                    _footer_parts.append(_footer_txt_c)
                    st.caption("  ·  ".join(_footer_parts))

                with _cr:
                    _aval_disp_c = _fmt_m(_aval_c) if _atype_c == "ytd_target" else f"{_aval_c:+.1f}%"
                    st.markdown(
                        f'<div style="text-align:right;padding-top:4px">'
                        f'<div style="font-size:1.5rem;font-weight:700;color:{_val_color};line-height:1.1">{_aval_disp_c}</div>'
                        f'<div style="font-size:0.82rem;color:var(--fp-text-muted);text-transform:uppercase;'
                        f'letter-spacing:0.05em;margin-top:3px">{"Bază FY " + str(_fy_c) if _is_batch else "Valoare ajustare"}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.write("")
                    if _aid_c and st.button(
                        "Deschide →", key=f"adj_open_review_{_aid_c}",
                        use_container_width=True, type="primary",
                    ):
                        st.session_state["adj_review_id"] = int(_aid_c)
                        st.rerun()

        if _shown == 0:
            st.info(
                f"Nu există ajustări cu status «{STATUS_LABELS_RO.get(_status_filter, _status_filter)}» "
                f"pentru scenariul {active_scenario}.",
            )

