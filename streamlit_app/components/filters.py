"""Reusable dimension filter widgets."""
import streamlit as st
import pandas as pd
from typing import Callable

from streamlit_app.utils.cache import (
    get_dim_entities, get_dim_accounts, get_dim_departments,
    get_dim_coverages, get_dim_scenarios, get_dim_hierarchy, build_select_options,
)
from streamlit_app.utils.theme import (
    C_GOLD, C_NEUTRAL, C_NAVY_MID, C_POS, C_NEG, C_WARN,
    C_GRAY_LIGHT, C_WARN_BG, C_POS_BG, C_NEG_BG, C_BORDER, C_NAVY,
    status_pill,
)
from streamlit_app.utils.workflow_helpers import (
    get_cached_scenario_status, status_badge_html, WORKFLOW_COLORS,
)

_LABEL_CSS = (
    'color:var(--fp-text-secondary);font-size:0.68rem;font-weight:600;'
    'text-transform:uppercase;letter-spacing:0.07em;margin-bottom:2px'
)


def _render_scenario_topbar(
    page_actions: Callable | None = None,
) -> tuple[str | None, str | None]:
    """
    Bara orizontală de scenarii în main content.
    Layout: [logo] | [RF dropdown + status] | [BDG dropdown + status] | [acțiuni opționale]
    """
    try:
        scenarios_df = get_dim_scenarios()
    except Exception:
        scenarios_df = pd.DataFrame()
    all_codes: list[str] = []
    if not scenarios_df.empty and "scenario_code" in scenarios_df.columns:
        all_codes = scenarios_df["scenario_code"].dropna().tolist()

    rf_codes  = sorted([c for c in all_codes if c.upper().startswith("RF")],  reverse=True)
    bdg_codes = sorted([c for c in all_codes if c.upper().startswith("BDG_")], reverse=True)

    n_action_cols = 1 if page_actions is not None else 0
    col_widths = [1.2, 1.4, 1.4] + ([1] * n_action_cols)
    cols = st.columns(col_widths, gap="medium")

    with cols[0]:
        st.markdown(
            '<div style="padding-top:6px">'
            '<span style="color:var(--fp-accent);font-size:1.2rem;font-weight:800;letter-spacing:0.05em">FINPLAN</span>'
            '<br><span style="color:var(--fp-text-muted);font-size:0.7rem">Planificare financiară</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    with cols[1]:
        st.markdown(f'<div style="{_LABEL_CSS}">Rolling Forecast</div>', unsafe_allow_html=True)
        rf_options = ["(Niciunul)"] + rf_codes
        prev_rf = st.session_state.get("active_rf", "")
        rf_default_idx = rf_options.index(prev_rf) if prev_rf in rf_options else (
            1 if len(rf_options) > 1 else 0
        )
        sel_rf = st.selectbox(
            "RF", rf_options, index=rf_default_idx,
            key="parallel_rf_sel", label_visibility="collapsed",
        )
        active_rf = None if sel_rf == "(Niciunul)" else sel_rf
        st.session_state["active_rf"] = active_rf or ""
        if active_rf:
            st.markdown(
                f'<div style="margin-top:3px">{status_badge_html(get_cached_scenario_status(active_rf))}</div>',
                unsafe_allow_html=True,
            )

    with cols[2]:
        st.markdown(f'<div style="{_LABEL_CSS}">Plan (Buget)</div>', unsafe_allow_html=True)
        bdg_options = ["(Niciunul)"] + bdg_codes
        prev_bdg = st.session_state.get("active_bdg", "")
        bdg_default_idx = bdg_options.index(prev_bdg) if prev_bdg in bdg_options else 0
        sel_bdg = st.selectbox(
            "BDG", bdg_options, index=bdg_default_idx,
            key="parallel_bdg_sel", label_visibility="collapsed",
        )
        active_bdg = None if sel_bdg == "(Niciunul)" else sel_bdg
        st.session_state["active_bdg"] = active_bdg or ""
        if active_bdg:
            st.markdown(
                f'<div style="margin-top:3px">{status_badge_html(get_cached_scenario_status(active_bdg))}</div>',
                unsafe_allow_html=True,
            )

    if page_actions is not None and n_action_cols > 0:
        with cols[3]:
            st.markdown(f'<div style="{_LABEL_CSS}">&nbsp;</div>', unsafe_allow_html=True)
            page_actions()

    st.markdown('<hr style="margin:8px 0 18px 0;border:none;border-top:1px solid var(--fp-border)">', unsafe_allow_html=True)

    combined = active_rf or active_bdg
    st.session_state["active_scenario"] = combined or ""
    return active_rf, active_bdg


def render_page_sidebar(
    page_actions: Callable | None = None,
) -> tuple[str | None, str | None]:
    """
    Randează bara de scenarii în MAIN CONTENT (nu în sidebar).
    Sidebar-ul rămâne gol — doar navigarea auto-generată de Streamlit.

    Returnează (active_rf, active_bdg) — oricare poate fi None.
    Stochează în st.session_state['active_rf'] și ['active_bdg'].
    """
    return _render_scenario_topbar(page_actions=page_actions)


def render_active_run_banner() -> None:
    """
    Renders a gold-highlighted banner if there is a running/pending ForecastRun.
    Call this on any page after render_page_sidebar() to show cross-page status.
    Safe to call — if no active run or import fails, does nothing.
    """
    try:
        from database.forecast_runs import get_active_run
        run = get_active_run()
    except Exception:
        return
    if not run:
        return

    scenario = run.get("scenario_code", "—")
    step = run.get("current_step", "—")
    pct = int(run.get("progress_pct") or 0)
    status = run.get("status", "pending")
    policy = run.get("policy_key", "—")
    run_id = run.get("forecast_run_id", "?")

    icon = "○" if status == "pending" else "●"
    st.markdown(
        f'<div style="background:linear-gradient(90deg, #fef3cd 0%, #ffeeba 100%);'
        f'border:1px solid #f0c36d;border-radius:10px;padding:10px 18px;margin-bottom:14px;'
        f'display:flex;align-items:center;gap:14px;flex-wrap:wrap">'
        f'<span style="font-size:1.3rem">{icon}</span>'
        f'<div style="flex:1;min-width:200px">'
        f'<div style="font-size:0.78rem;font-weight:700;color:#856404">'
        f'Forecast Run #{run_id} în curs — {scenario} ({policy})</div>'
        f'<div style="font-size:0.7rem;color:#856404;opacity:0.8">Pas: {step}</div>'
        f'</div>'
        f'<div style="width:120px;background:#f8e5a0;border-radius:6px;height:10px;overflow:hidden">'
        f'<div style="width:{pct}%;height:100%;background:#d4a017;border-radius:6px;'
        f'transition:width 0.5s ease"></div>'
        f'</div>'
        f'<span style="font-size:0.72rem;font-weight:700;color:#856404">{pct}%</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def scenario_selector(key: str = "scenario_sel", label: str = "Scenariu activ") -> str | None:
    scenarios_df = get_dim_scenarios()
    scenario_hierarchy_df = get_dim_hierarchy("scenario")

    if scenarios_df.empty or "scenario_code" not in scenarios_df.columns:
        st.warning("Nu există scenarii disponibile.")
        return None

    def _sort_key(code: str) -> tuple:
        if code.startswith("RF"):
            return (0, code)
        if code.startswith("BDG_"):
            return (1, code)
        if code.startswith("SP_"):
            return (2, code)
        if code.startswith("ACT"):
            return (3, code)
        return (4, code)

    from itertools import groupby as _groupby
    raw_codes = scenarios_df["scenario_code"].dropna().unique().tolist()
    grouped = sorted(raw_codes, key=lambda c: (_sort_key(c)[0], c))
    sorted_codes: list[str] = []
    for _, grp in _groupby(grouped, key=lambda c: _sort_key(c)[0]):
        sorted_codes.extend(sorted(grp, reverse=True))

    if not sorted_codes:
        st.warning("Nu există scenarii disponibile.")
        return None

    current = st.session_state.get("active_scenario")

    if current in sorted_codes:
        idx = sorted_codes.index(current)
    else:
        rf_codes  = [c for c in sorted_codes if c.startswith("RF")]
        bdg_codes = [c for c in sorted_codes if c.startswith("BDG_")]
        default   = rf_codes[0] if rf_codes else (bdg_codes[0] if bdg_codes else sorted_codes[0])
        idx = sorted_codes.index(default)

    selected_val = st.selectbox(label, sorted_codes, index=idx, key=key)
    st.session_state["active_scenario"] = selected_val
    return selected_val


def dimension_filters(
    col_layout: list | None = None,
    show_entity: bool = True,
    show_department: bool = True,
    show_coverage: bool = True,
    show_account: bool = True,
    key_prefix: str = "",
) -> dict:
    """
    Renders dimension filter selectboxes. Returns dict with selected IDs.
    """
    entities_df = get_dim_entities()
    departments_df = get_dim_departments()
    coverages_df = get_dim_coverages()
    accounts_df = get_dim_accounts()

    entity_opts = build_select_options(entities_df, "entity_id", "entity_name")
    dept_opts = build_select_options(departments_df, "department_id", "department_name")
    cov_opts = build_select_options(coverages_df, "coverage_id", "coverage_name")
    acc_opts = build_select_options(accounts_df, "account_id", "account_name")

    cols = col_layout or st.columns(4)
    result = {}
    col_idx = 0

    if show_entity and col_idx < len(cols):
        with cols[col_idx]:
            sel = st.selectbox(
                "Entitate",
                [o[0] for o in entity_opts],
                key=f"{key_prefix}entity_sel",
            )
            result["entity_id"] = dict(entity_opts)[sel]
        col_idx += 1

    if show_department and col_idx < len(cols):
        with cols[col_idx]:
            sel = st.selectbox(
                "Departament",
                [o[0] for o in dept_opts],
                key=f"{key_prefix}dept_sel",
            )
            result["department_id"] = dict(dept_opts)[sel]
        col_idx += 1

    if show_coverage and col_idx < len(cols):
        with cols[col_idx]:
            sel = st.selectbox(
                "Coverage",
                [o[0] for o in cov_opts],
                key=f"{key_prefix}cov_sel",
            )
            result["coverage_id"] = dict(cov_opts)[sel]
        col_idx += 1

    if show_account and col_idx < len(cols):
        with cols[col_idx]:
            sel = st.selectbox(
                "Cont",
                [o[0] for o in acc_opts],
                key=f"{key_prefix}acc_sel",
            )
            result["account_id"] = dict(acc_opts)[sel]
        col_idx += 1

    return result


def fiscal_year_selector(
    available_years: list[int],
    key: str = "fiscal_year_sel",
    label: str = "An fiscal",
) -> int | None:
    if not available_years:
        return None
    selected = st.selectbox(label, available_years, key=key)
    st.session_state["active_fiscal_year"] = selected
    return selected


def period_selector(
    key: str = "period_sel",
    label: str = "Perioadă",
    include_all: bool = True,
) -> int | None:
    from streamlit_app.utils.formatters import MONTH_NAMES_RO_FULL
    options = [(name, i) for i, name in MONTH_NAMES_RO_FULL.items()]
    if include_all:
        options = [("Toate perioadele", None)] + options
    labels = [o[0] for o in options]
    values = [o[1] for o in options]
    sel = st.selectbox(label, labels, key=key)
    return values[labels.index(sel)]
