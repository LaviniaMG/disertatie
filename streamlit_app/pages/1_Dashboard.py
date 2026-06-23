"""
Management Cockpit — FinPlan
============================
Enterprise Banking FP&A dashboard with scenario comparison, KPI cards,
variance bridge, monthly trend, alerts, workflow status and insights.

Architecture notes:
- NO render_page_sidebar() call — Dashboard manages its own selectors.
- Session keys: dash_viewing, dash_compare (separate from global active_rf/active_bdg).
- All HTML is single-line (implicit f-string concat in parens). Never triple-quoted HTML.
"""

import sys
import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header,
    kpi_card, kpi_card_empty, skeleton_chart, skeleton_table,
    fmt_fin, fmt_pct, apply_chart_layout,
    C_NAVY_MID, C_BORDER, C_GRAY_MID, C_POS, C_NEG,
    CHART_POS, CHART_NEG, CHART_REF,
)
from streamlit_app.utils.workflow_helpers import (
    status_badge_html, scenario_type_badge_html,
    WORKFLOW_COLORS, WORKFLOW_ICONS, get_cached_scenario_status,
)
from streamlit_app.utils.cache import (
    get_published_scenarios, get_scenarios_including_drafts,
    get_dim_accounts, get_dim_hierarchy,
    get_fact_only, get_fact_multi, get_actuals,
    get_assumptions, get_forecast_runs, get_scenarios_with_status,
    get_all_fiscal_years, get_ff_adj_summary,
)
from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.formatters import MONTH_NAMES_RO, MONTH_NAMES_RO_FULL
from streamlit_app.utils import fp_analytics as fp
from database.workflow import STATUS_LABELS_RO

try:
    from database.scenarios import (
        get_scenario_metadata, get_scenario_lineage,
        parse_scenario_year, parse_scenario_month,
    )
except ImportError:
    def get_scenario_metadata(code):
        return None
    def get_scenario_lineage(code, max_depth=10):
        return [code]
    def parse_scenario_year(code):
        import re
        m = re.search(r'(\d{4})$', str(code).upper().strip())
        return int(m.group(1)) if m else None
    def parse_scenario_month(code):
        import re
        code = str(code).upper().strip()
        for pat in [r'^RF(\d{1,2})_\d{4}$', r'^RF_(\d{1,2})_\d{4}$']:
            m = re.match(pat, code)
            if m:
                mo = int(m.group(1))
                return mo if 1 <= mo <= 12 else None
        return None


try:
    st.set_page_config(page_title="Cockpit Management — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()



def _stype(code: str) -> str:
    code = str(code).upper().strip()
    if code.startswith("RF"):    return "RF"
    if code.startswith("BDG"):   return "BDG"
    if code.startswith("ACT"):   return "ACT"
    if code.startswith("STRAT"): return "STRAT"
    if code.startswith("SP"):    return "SP"
    return "OTHER"


def _stype_label(stype: str) -> str:
    return {
        "RF":              "Prognoză Continuă (RF)",
        "BDG":             "Buget (BDG)",
        "ACT":             "Realizat (ACT)",
        "SP":              "Plan Special",
        "STRAT":           "Plan Strategic",
        "STRATEGIC_PLAN":  "Plan Strategic",
    }.get(stype, stype)


def _sort_scenario(code: str):
    st_ = _stype(code)
    yr  = parse_scenario_year(code) or 0
    mo  = parse_scenario_month(code) or 0
    pri = {"RF": 0, "BDG": 1, "ACT": 2}.get(st_, 3)
    return (pri, -yr, -mo, code)


_M = 1_000_000


def _fmt_m(value: float | None, decimals: int = 1) -> str:
    """Format a raw amount as millions: fmt_fin(value, unit='M', decimals=1)."""
    return fmt_fin(value, unit="M", decimals=decimals)


def _get_period_label(period_id) -> str:
    try:
        mo = int(period_id) % 100
        return MONTH_NAMES_RO.get(mo, f"P{period_id}")
    except Exception:
        return str(period_id)


_dash_preview_draft = st.session_state.get("dash_preview_draft", False)
try:
    _dim_df = get_scenarios_including_drafts() if _dash_preview_draft else get_published_scenarios()
    _all_codes_raw = _dim_df["scenario_code"].dropna().tolist() if not _dim_df.empty and "scenario_code" in _dim_df.columns else []
    _draft_codes_dash = set(
        _dim_df.loc[_dim_df["is_draft_only"] == 1, "scenario_code"].tolist()
        if _dash_preview_draft and "is_draft_only" in _dim_df.columns else []
    )
except Exception as _e:
    st.error(f"Nu s-au putut încărca scenariile din baza de date: {_e}")
    _all_codes_raw = []
    _draft_codes_dash = set()

_all_codes = sorted(_all_codes_raw, key=_sort_scenario)
_NO_COMPARE = "(Fără referință)"

try:
    _hier_acc = get_dim_hierarchy("account")
except Exception:
    _hier_acc = pd.DataFrame()

try:
    _accounts_df = get_dim_accounts()
except Exception:
    _accounts_df = pd.DataFrame()

_measure_ids: dict[str, set] = fp.build_measure_ids(_hier_acc, _accounts_df)
_pl_ids:      set[int]       = fp.get_pl_account_ids(_accounts_df)
_bs_ids:      set[int]       = fp.get_bs_account_ids(_accounts_df)



def _smart_compare_default(viewing: str, all_codes: list) -> str | None:
    stype = _stype(viewing)
    yr    = parse_scenario_year(viewing) or 0

    def _codes_of(t, year=None):
        out = [c for c in all_codes if _stype(c) == t]
        if year is not None:
            out = [c for c in out if (parse_scenario_year(c) or 0) == year]
        return out

    if stype == "RF":
        bdgs = _codes_of("BDG", yr)
        if bdgs:
            return sorted(bdgs, key=_sort_scenario)[0]
        rfs = [c for c in _codes_of("RF", yr) if c != viewing]
        if rfs:
            return sorted(rfs, key=_sort_scenario)[0]
        return None

    if stype == "BDG":
        acts = _codes_of("ACT", yr - 1)
        if acts:
            return sorted(acts, key=_sort_scenario)[0]
        return None

    if stype == "ACT":
        acts = [c for c in _codes_of("ACT") if (parse_scenario_year(c) or 0) == yr - 1]
        if acts:
            return sorted(acts, key=_sort_scenario)[0]
        bdgs = _codes_of("BDG", yr)
        if bdgs:
            return sorted(bdgs, key=_sort_scenario)[0]
        return None

    return None



page_header("Dashboard")

_dash_draft_col, _ = st.columns([2, 5])
with _dash_draft_col:
    st.toggle(
        "Include scenarii nepublicate (Draft)",
        value=False,
        key="dash_preview_draft",
    )

_hdr_v, _hdr_c, _hdr_btn1, _hdr_btn2 = st.columns([2, 2, 1, 1])

_dash_sc_fmt = lambda c: f"{c} [DRAFT]" if c in _draft_codes_dash else c

with _hdr_v:
    _options_v = _all_codes if _all_codes else ["(fără scenarii)"]
    _v_default_idx = 0
    _prev_v = st.session_state.get("dash_viewing")
    if _prev_v and _prev_v in _options_v:
        _v_default_idx = _options_v.index(_prev_v)
    viewing_code = st.selectbox(
        "Scenariu vizualizat",
        options=_options_v,
        index=_v_default_idx,
        key="_sel_viewing",
        format_func=_dash_sc_fmt,
    )
    if _prev_v != viewing_code:
        st.session_state["dash_viewing"] = viewing_code
        _smart = _smart_compare_default(viewing_code, _all_codes)
        st.session_state["dash_compare"] = _smart
        st.rerun()
    st.session_state["dash_viewing"] = viewing_code

with _hdr_c:
    _compare_options = [_NO_COMPARE] + _all_codes
    _c_state = st.session_state.get("dash_compare")
    if _c_state and _c_state in _compare_options:
        _c_default_idx = _compare_options.index(_c_state)
    else:
        _c_default_idx = 0
    compare_sel = st.selectbox(
        "Comparare cu",
        options=_compare_options,
        index=_c_default_idx,
        key="_sel_compare",
        format_func=lambda c: c if c == _NO_COMPARE else _dash_sc_fmt(c),
    )
    compare_code: str | None = None if compare_sel == _NO_COMPARE else compare_sel
    st.session_state["dash_compare"] = compare_code

with _hdr_btn1:
    st.caption("​")
    if st.button("Registru Scenarii", key="btn_registry", use_container_width=True):
        st.switch_page("pages/11_Scenario_Registry.py")

with _hdr_btn2:
    st.caption("​")
    if st.button("Workflow Aprobare", key="btn_workflow", use_container_width=True):
        st.switch_page("pages/10_Workflow_Aprobare.py")

st.divider()

_yr_str = str(parse_scenario_year(viewing_code)) if viewing_code else "—"
_context_line = (
    f"Vizualizare: **{viewing_code}**"
    + (f"  ·  Comparare cu: **{compare_code}**" if compare_code else "  ·  Fără referință selectată")
    + f"  ·  Perioadă: FY{_yr_str}"
)
st.caption(_context_line)



_load_codes: set = set()
if viewing_code and viewing_code != "(fără scenarii)":
    _load_codes.add(viewing_code)
if compare_code:
    _load_codes.add(compare_code)

_dash_loading = st.empty()
with _dash_loading.container():
    with st.spinner(f"Se încarcă datele pentru {viewing_code or '—'} …"):
        try:
            _dash_load_fn = get_fact_multi if _dash_preview_draft else get_fact_only
            fact_df = _dash_load_fn(tuple(sorted(_load_codes))) if _load_codes else pd.DataFrame()
        except Exception as _e:
            st.error(f"Eroare la încărcarea datelor financiare: {_e}")
            fact_df = pd.DataFrame()

        try:
            assumptions_df = get_assumptions(viewing_code) if viewing_code else pd.DataFrame()
        except Exception:
            assumptions_df = pd.DataFrame()

        try:
            actuals_all = get_actuals()
        except Exception:
            actuals_all = pd.DataFrame()

        try:
            runs_df = get_forecast_runs()
        except Exception:
            runs_df = pd.DataFrame()

_dash_loading.empty()

_has_draft_data = (
    not fact_df.empty
    and "_data_source" in fact_df.columns
    and (fact_df["_data_source"] == "draft").any()
)
if _has_draft_data:
    st.info(
        "Vizualizare din **ForecastDraft** (nepublicat). "
        "Datele vor fi disponibile complet după publicare din **Workflow Aprobare**."
    )
fact_df = fact_df.drop(columns=["_data_source"], errors="ignore") if not fact_df.empty else fact_df

_ff_adj_count = 0
if not fact_df.empty and "assumption_id" in fact_df.columns:
    _ff_adj_count = int(fact_df["assumption_id"].notna().sum())

v_df = (
    fact_df[fact_df["scenario_code"] == viewing_code].copy()
    if (viewing_code and not fact_df.empty and "scenario_code" in fact_df.columns)
    else pd.DataFrame()
)
c_df = (
    fact_df[fact_df["scenario_code"] == compare_code].copy()
    if (compare_code and not fact_df.empty and "scenario_code" in fact_df.columns)
    else pd.DataFrame()
)

_fy_for_kpi = parse_scenario_year(viewing_code)
if _fy_for_kpi and not v_df.empty and "fiscal_year" in v_df.columns:
    v_df = v_df[v_df["fiscal_year"] == _fy_for_kpi].copy()
if _fy_for_kpi and not c_df.empty and "fiscal_year" in c_df.columns:
    c_df = c_df[c_df["fiscal_year"] == _fy_for_kpi].copy()

has_data = not v_df.empty

overlay_count = len(assumptions_df) if not assumptions_df.empty else 0

_stype_v = _stype(viewing_code) if viewing_code else ""
_yr_int = parse_scenario_year(viewing_code) if viewing_code else None
has_actuals_yr = False
if _yr_int and not actuals_all.empty and "fiscal_year" in actuals_all.columns:
    has_actuals_yr = not actuals_all[actuals_all["fiscal_year"] == _yr_int].empty

has_fc_run = False
if _stype_v == "RF" and not runs_df.empty and "scenario_code" in runs_df.columns:
    has_fc_run = not runs_df[runs_df["scenario_code"] == viewing_code].empty



section_header("Context Scenariu")

_v_meta: dict = {}
_c_meta: dict = {}
try:
    _v_meta = get_scenario_metadata(viewing_code) or {}
except Exception:
    _v_meta = {}
try:
    _c_meta = get_scenario_metadata(compare_code) or {} if compare_code else {}
except Exception:
    _c_meta = {}

_lineage: list = []
if viewing_code:
    try:
        _lineage = get_scenario_lineage(viewing_code)
    except Exception:
        _lineage = [viewing_code]

_banner_cols = st.columns([1, 1]) if compare_code else st.columns([1, 2])

with _banner_cols[0]:
    _wf_status_v = get_cached_scenario_status(viewing_code) if viewing_code else "Draft"
    _base_sc     = _v_meta.get("base_scenario_code") or "—"
    _atp         = _v_meta.get("actuals_through_period_id")
    _atp_label   = _get_period_label(_atp) if _atp else "—"
    _created_at  = _v_meta.get("created_at")
    _created_str = str(_created_at)[:10] if _created_at else "—"

    with st.container(border=True):
        st.markdown(f"{scenario_type_badge_html(_stype_v)} &nbsp; **{viewing_code}**", unsafe_allow_html=True)
        st.caption(_stype_label(_stype_v))
        st.divider()
        _c1, _c2 = st.columns(2)
        _c1.markdown(f"**Realizate până la:** {_atp_label}")
        _c1.markdown(f"**Scenariu de bază:** {_base_sc}")
        _c2.markdown(f"**Stare:** {status_badge_html(_wf_status_v)}", unsafe_allow_html=True)
        _c2.markdown(f"**Creat la:** {_created_str}")

with _banner_cols[1]:
    if compare_code:
        _wf_status_c   = get_cached_scenario_status(compare_code)
        _base_sc_c     = _c_meta.get("base_scenario_code") or "—"
        _atp_c         = _c_meta.get("actuals_through_period_id")
        _atp_label_c   = _get_period_label(_atp_c) if _atp_c else "—"
        _created_at_c  = _c_meta.get("created_at")
        _created_str_c = str(_created_at_c)[:10] if _created_at_c else "—"
        _stype_c       = _stype(compare_code)

        with st.container(border=True):
            st.markdown(f"{scenario_type_badge_html(_stype_c)} &nbsp; **{compare_code}**", unsafe_allow_html=True)
            st.caption(_stype_label(_stype_c))
            st.divider()
            _c1, _c2 = st.columns(2)
            _c1.markdown(f"**Realizat până la:** {_atp_label_c}")
            _c1.markdown(f"**Scenariu de bază:** {_base_sc_c}")
            _c2.markdown(f"**Stare:** {status_badge_html(_wf_status_c)}", unsafe_allow_html=True)
            _c2.markdown(f"**Creat la:** {_created_str_c}")
    else:
        with st.container(border=True):
            st.markdown("**Niciun scenariu de referință selectat.**")
            st.caption("Analiza abaterilor este dezactivată. Selectează o referință din selectorul de sus.")

if len(_lineage) > 1:
    _pills_parts = []
    for _i, _anc in enumerate(_lineage):
        _is_curr = (_anc == viewing_code)
        _bg = "var(--fp-accent)" if _is_curr else "var(--fp-accent-blue)"
        _fg = "var(--fp-bg-page)" if _is_curr else "var(--fp-text-on-header)"
        _label = f"{_anc} · activ" if _is_curr else _anc
        _pills_parts.append(
            f'<span style="background:{_bg};color:{_fg};font-size:0.85rem;font-weight:700;'
            f'padding:3px 12px;border-radius:10px;display:inline-block">{_label}</span>'
        )
        if _i < len(_lineage) - 1:
            _pills_parts.append(f'<span style="color:var(--fp-text-muted);margin:0 4px">&#8594;</span>')
    st.markdown(
        f'<div style="margin-top:8px;display:flex;flex-wrap:wrap;align-items:center;gap:2px">{"".join(_pills_parts)}</div>',
        unsafe_allow_html=True,
    )



if has_data:
    st.write("")
    section_header("Validare Integritate Date")

    @st.cache_data(ttl=300, show_spinner=False)
    def _audit_scenario_bs(scenario_code: str, fy: int) -> dict:
        """Cached audit per (scenariu, an fiscal). TTL 5 min."""
        try:
            from ml.forecast_rules import audit_bs_equation
            from streamlit_app.utils.cache import get_fact_multi
            df = get_fact_multi((scenario_code,))
            if df.empty:
                return {"n_groups": 0, "n_balanced": 0, "n_unbalanced": 0,
                        "max_residual_pct": 0.0, "no_data": True}
            df = df[df["scenario_code"] == scenario_code]
            df = df[df["fiscal_year"] == fy] if "fiscal_year" in df.columns else df
            result = audit_bs_equation(df, accounts_df=_accounts_df)
            return result
        except Exception as _e:
            return {"error": str(_e)}

    def _render_bs_card(title: str, code: str, summary: dict):
        with st.container(border=True):
            st.markdown(
                f"**{title}** &nbsp; "
                f"<span style='background:var(--fp-bg-neutral);color:var(--fp-text-secondary);"
                f"font-size:0.78rem;font-weight:600;padding:2px 9px;border-radius:4px;"
                f"letter-spacing:0.03em'>{code}</span>",
                unsafe_allow_html=True,
            )
            if summary.get("no_data"):
                st.caption("Niciun rând în date.")
                return
            if "error" in summary:
                st.warning(f"Audit eșuat: {summary['error']}")
                return
            n_total = summary.get("n_groups", 0)
            n_bal   = summary.get("n_balanced", 0)
            n_unb   = summary.get("n_unbalanced", 0)
            res_pct = summary.get("max_residual_pct", 0.0)
            if n_total == 0:
                st.caption("Niciun cont de bilanț în date.")
                return
            ok = (n_unb == 0)
            _c1, _c2, _c3 = st.columns(3)
            if ok:
                _c1.markdown(
                    f"<div style='color:{C_POS};font-weight:700;font-size:1.1rem'>"
                    f"✓ Bilanț închis</div>"
                    f"<div style='font-size:0.85rem;color:var(--fp-text-muted)'>"
                    f"A + L + E = 0 algebric</div>",
                    unsafe_allow_html=True,
                )
            else:
                _c1.markdown(
                    f"<div style='color:{C_NEG};font-weight:700;font-size:1.1rem'>"
                    f"⚠ Bilanț cu reziduu</div>"
                    f"<div style='font-size:0.85rem;color:var(--fp-text-muted)'>"
                    f"Coliniaritatea NU se respectă</div>",
                    unsafe_allow_html=True,
                )
            _c2.metric("Intersecții distincte", f"{n_bal}/{n_total}",
                       delta=None if ok else f"-{n_unb} neînchise",
                       delta_color="off" if ok else "inverse")
            _c3.metric("Reziduu maxim", f"{res_pct:.3f}%")

    _vc, _cc = st.columns(2)
    _fy_audit = _fy_for_kpi if _fy_for_kpi else (2026)
    with _vc:
        _v_audit = _audit_scenario_bs(viewing_code, _fy_audit) if viewing_code else {"no_data": True}
        _render_bs_card("Scenariu vizualizat", viewing_code or "—", _v_audit)
    with _cc:
        if compare_code:
            _c_audit = _audit_scenario_bs(compare_code, _fy_audit)
            _render_bs_card("Scenariu comparare", compare_code, _c_audit)
        else:
            with st.container(border=True):
                st.markdown("**Scenariu comparare**")
                st.caption("Niciun scenariu selectat pentru comparare.")




st.write("")
section_header("Indicatori Cheie de Performanță")

v_kpi = fp.pl_kpis(v_df, _measure_ids, _accounts_df)
c_kpi: dict | None = (
    fp.pl_kpis(c_df, _measure_ids, _accounts_df)
    if (compare_code and not c_df.empty) else None
)

_v_bs_total  = fp.total_assets(v_df, _bs_ids)
_c_bs_total  = fp.total_assets(c_df, _bs_ids) if (compare_code and not c_df.empty) else 0.0
_v_roa       = (v_kpi["net"] / _v_bs_total * 100) if _v_bs_total else None
_c_roa       = (c_kpi["net"] / _c_bs_total * 100) if (_c_bs_total and c_kpi) else None
_v_nim       = (v_kpi["nii"] / _v_bs_total * 100) if (_v_bs_total and v_kpi["nii"]) else None
_c_nim       = (c_kpi["nii"] / _c_bs_total * 100) if (_c_bs_total and c_kpi and c_kpi["nii"]) else None


_DASH_TOL_PCT = 2.5
_DASH_TOL_PP  = 1.0


def _pp_pos(delta_pp, lower_is_better: bool = False, tol: float = _DASH_TOL_PP):
    """True/False/'ontarget' pentru delte în puncte procentuale.
    'ontarget' = în toleranță → colorat albastru (reprezentativ), nu gri."""
    if delta_pp is None:
        return None
    if abs(delta_pp) <= tol:
        return "ontarget"
    return (delta_pp <= 0) if lower_is_better else (delta_pp >= 0)


def _kpi_delta(curr: float, ref_kpi, key: str, lower_is_better: bool = False):
    """Returns (delta_str, delta_positive) for a KPI card — amounts in millions.
    delta_positive = None când abaterea e în toleranță (±_DASH_TOL_PCT%) → neutru."""
    if ref_kpi is None:
        return "", None
    ref = ref_kpi.get(key, 0.0)
    d   = curr - ref
    pct = fp.delta_pct(curr, ref)
    if pct is None:
        return "", None
    _str = f"{_fmt_m(abs(d))} ({abs(pct):.1f}%)"
    if abs(pct) <= _DASH_TOL_PCT:
        return _str, "ontarget"
    d_positive = (d <= 0) if lower_is_better else (d >= 0)
    return _str, d_positive


_r1c1, _r1c2, _r1c3, _r1c4 = st.columns(4)

with _r1c1:
    if has_data:
        _np = v_kpi["net"]
        _d_str, _d_pos = _kpi_delta(_np, c_kpi, "net")
        kpi_card("Profit Net YTD", _fmt_m(_np), _d_str, _d_pos,
                 accent="gold" if _np >= 0 else "neg")
    else:
        kpi_card_empty("Profit Net YTD")

with _r1c2:
    if has_data:
        _nii = v_kpi["nii"]
        _d_str_nii, _d_pos_nii = _kpi_delta(_nii, c_kpi, "nii")
        kpi_card("NII", _fmt_m(_nii), _d_str_nii, _d_pos_nii,
                 help_text="Venit net din dobânzi")
    else:
        kpi_card_empty("NII")

with _r1c3:
    if has_data and v_kpi["revenue"] != 0:
        _rev = v_kpi["revenue"]
        _cst = abs(v_kpi["costs"])
        _cti = (_cst / _rev * 100) if _rev != 0 else 0.0
        _d_str_cti, _d_pos_cti = "", None
        if c_kpi is not None and c_kpi["revenue"] != 0:
            _ref_cti = abs(c_kpi["costs"]) / c_kpi["revenue"] * 100
            _cti_d = _cti - _ref_cti
            _d_str_cti = f"{abs(_cti_d):.1f} pp"
            _d_pos_cti = _pp_pos(_cti_d, lower_is_better=True)
        kpi_card("Cost/Venit", f"{_cti:.1f}%", _d_str_cti, _d_pos_cti,
                 help_text="Costuri / Venituri · mai mic = mai bine")
    else:
        kpi_card_empty("Cost/Venit")

with _r1c4:
    if has_data and _v_roa is not None:
        _roa_d = f"{_v_roa - _c_roa:+.2f} pp" if _c_roa is not None else ""
        _roa_pos = _pp_pos(_v_roa - _c_roa) if _c_roa is not None else None
        kpi_card("ROA", f"{_v_roa:.2f}%", _roa_d, _roa_pos,
                 help_text="Profit Net / Total Active · referință GCC 1.5–2.5%")
    else:
        kpi_card_empty("ROA")

_r2c1, _r2c2, _r2c3, _r2c4 = st.columns(4)

with _r2c1:
    if has_data:
        _opex = v_kpi["costs"]
        _d_str_op, _d_pos_op = _kpi_delta(_opex, c_kpi, "costs", lower_is_better=True)
        kpi_card("OPEX YTD", _fmt_m(_opex), _d_str_op, _d_pos_op)
    else:
        kpi_card_empty("OPEX YTD")

with _r2c2:
    if has_data and _v_nim is not None:
        _nim_d = f"{_v_nim - _c_nim:+.2f} pp" if _c_nim is not None else ""
        _nim_pos = _pp_pos(_v_nim - _c_nim) if _c_nim is not None else None
        kpi_card("NIM", f"{_v_nim:.2f}%", _nim_d, _nim_pos,
                 help_text="Marjă netă din dobânzi = NII / Total Active · referință GCC 2.5–4.0%")
    else:
        kpi_card_empty("NIM")

with _r2c3:
    if has_data and compare_code and not c_df.empty and c_kpi is not None:
        _var_net = v_kpi["net"] - c_kpi["net"]
        _var_pct = fp.delta_pct(v_kpi["net"], c_kpi["net"])
        _ref_lbl = compare_code if len(compare_code) <= 12 else compare_code[:12] + "…"
        _var_in_tol = (_var_pct is not None and abs(_var_pct) <= _DASH_TOL_PCT)
        _var_pos = "ontarget" if _var_in_tol else ((_var_net >= 0) if _var_net != 0 else None)
        kpi_card(
            f"Prognoză vs {_ref_lbl}",
            _fmt_m(_var_net),
            fmt_pct(_var_pct) if _var_pct is not None else "",
            _var_pos,
            accent="info" if _var_in_tol else ("pos" if _var_net >= 0 else "neg"),
        )
    else:
        kpi_card_empty("Prognoză vs Referință")

with _r2c4:
    _adj_display = _ff_adj_count if _ff_adj_count > 0 else overlay_count
    if _adj_display > 0:
        _adj_label = "rânduri ajustate" if _ff_adj_count > 0 else "ipoteze active"
        kpi_card(
            "Ajustări Aprobate" if _ff_adj_count > 0 else "Ajustări Manuale",
            str(_adj_display),
            _adj_label,
            None,
        )
    else:
        kpi_card_empty("Ajustări")

st.caption(f"Sursă: {_stype_label(_stype_v)} — {viewing_code} · Sumele sunt YTD în milioane AED")



st.write("")
section_header("Evoluție Lunară")

_tr_c1, _tr_c2, _tr_c3 = st.columns([2, 1, 1])
with _tr_c1:
    _trend_sel = st.radio(
        "Măsură", ["Profit Net", "Venituri", "OPEX", "NII"],
        horizontal=True, key="trend_measure_radio",
    )
with _tr_c2:
    st.radio("Vizualizare", ["MTD", "YTD"], horizontal=True, key="trend_view_radio")
with _tr_c3:
    _incl_ref = st.checkbox(
        "Include referință",
        value=bool(compare_code),
        disabled=not bool(compare_code),
        key="trend_incl_ref",
    )

_trend_ytd  = st.session_state.get("trend_view_radio", "YTD") == "YTD"
_amount_col = "ytd_rpt_amount" if _trend_ytd else "mtd_rpt_amount"

_trend_key_map = {
    "Profit Net": "net",
    "Venituri":   "revenue",
    "OPEX":       "costs",
    "NII":        "nii",
}
_t_key = _trend_key_map.get(_trend_sel, "net")
_t_ids = _measure_ids.get(_t_key, set())

if not has_data:
    skeleton_chart(title="Trend Lunar", height=320, message="Nu există date lunare pentru scenariul selectat.")
else:
    if _amount_col not in v_df.columns:
        _amount_col = next((c for c in ["ytd_rpt_amount", "mtd_rpt_amount"] if c in v_df.columns), None)
    _period_col = "period_id" if "period_id" in v_df.columns else None

    if _amount_col and _period_col:
        _pl_ids = fp.get_pl_account_ids(_accounts_df)
        _v_filtered = v_df[v_df["account_id"].isin(_t_ids)] if _t_ids else v_df
        if not _t_ids:
            _scope_v = v_df[v_df["account_id"].isin(_pl_ids)] if _pl_ids else v_df
            _by = _scope_v.groupby("account_id")[_amount_col].sum()
            if _t_key in ("revenue", "nii"):
                _keep = _by[_by > 0].index
            elif _t_key == "costs":
                _keep = _by[_by < 0].index
            else:
                _keep = _by.index
            _v_filtered = _scope_v[_scope_v["account_id"].isin(_keep)]

        _v_monthly = (
            _v_filtered.groupby(_period_col)[_amount_col]
            .sum()
            .reset_index()
            .sort_values(_period_col)
        )
        _v_monthly["label"]  = _v_monthly[_period_col].apply(_get_period_label)
        _v_monthly["val_m"]  = _v_monthly[_amount_col] / _M

        _trend_fig = go.Figure()
        _trend_fig.add_trace(go.Bar(
            x=_v_monthly["label"],
            y=_v_monthly["val_m"],
            name=viewing_code,
            marker_color=C_NAVY_MID,
        ))

        if (_incl_ref and compare_code and not c_df.empty
                and _amount_col in c_df.columns and _period_col in c_df.columns):
            _c_filtered = c_df[c_df["account_id"].isin(_t_ids)] if _t_ids else c_df
            if not _t_ids:
                _scope_c = c_df[c_df["account_id"].isin(_pl_ids)] if _pl_ids else c_df
                _cby = _scope_c.groupby("account_id")[_amount_col].sum()
                if _t_key in ("revenue", "nii"):
                    _ckeep = _cby[_cby > 0].index
                elif _t_key == "costs":
                    _ckeep = _cby[_cby < 0].index
                else:
                    _ckeep = _cby.index
                _c_filtered = _scope_c[_scope_c["account_id"].isin(_ckeep)]
            _c_monthly = (
                _c_filtered.groupby(_period_col)[_amount_col]
                .sum()
                .reset_index()
                .sort_values(_period_col)
            )
            _c_monthly["label"] = _c_monthly[_period_col].apply(_get_period_label)
            _c_monthly["val_m"] = _c_monthly[_amount_col] / _M
            _trend_fig.add_trace(go.Scatter(
                x=_c_monthly["label"],
                y=_c_monthly["val_m"],
                name=compare_code,
                mode="lines+markers",
                line={"color": CHART_REF, "width": 2, "dash": "dot"},
                marker={"size": 5},
            ))

        _view_lbl = st.session_state.get("trend_view_radio", "YTD")
        apply_chart_layout(
            _trend_fig,
            title=f"Trend Lunar — {_trend_sel} · {_view_lbl} (M AED)",
            height=380,
        )
        _trend_fig.update_yaxes(ticksuffix=" M")
        st.plotly_chart(_trend_fig, use_container_width=True)
    else:
        skeleton_chart(title="Trend Lunar", height=320, message="Coloana de perioadă sau valoare nu a fost găsită în date.")



st.write("")
sec_a, sec_b, sec_c = st.columns([1, 1, 1])

with sec_a:
    section_header("Alerte & Riscuri")

    fin_alerts: list = []
    dq_alerts:  list = []
    wf_alerts:  list = []

    _opex_thr = st.session_state.get("alert_thr_opex", 10.0)
    _net_thr  = st.session_state.get("alert_thr_net",   5.0)

    if has_data and compare_code and not c_df.empty and c_kpi is not None:
        _opex_d = fp.delta_pct(v_kpi["costs"], c_kpi["costs"])
        if _opex_d is not None and _opex_d > _opex_thr:
            fin_alerts.append(("amber", f"OPEX peste referință cu {_opex_d:.1f}% (prag: {_opex_thr:.0f}%)"))
        _np_d_pct = fp.delta_pct(v_kpi["net"], c_kpi["net"])
        if _np_d_pct is not None and _np_d_pct < -_net_thr:
            fin_alerts.append(("red", f"Profit Net sub referință: {_np_d_pct:.1f}% (prag: -{_net_thr:.0f}%)"))
    if not has_data:
        fin_alerts.append(("red", f"Nu există date financiare pentru {viewing_code}"))

    if _yr_int and not actuals_all.empty and "fiscal_year" in actuals_all.columns:
        if actuals_all[actuals_all["fiscal_year"] == _yr_int].empty:
            dq_alerts.append(("amber", f"Realizate lipsesc pentru FY{_yr_int}"))
    else:
        dq_alerts.append(("amber", "Date realizate indisponibile"))

    if _stype_v == "RF" and not has_fc_run:
        dq_alerts.append(("amber", "Nicio prognoză găsită pentru acest scenariu RF"))

    _wf_s = get_cached_scenario_status(viewing_code) if viewing_code else "Draft"
    if _wf_s == "Draft":
        wf_alerts.append(("blue", "Scenariul este Draft — nu este potrivit ca bază oficială"))
    elif _wf_s in ("Submitted", "In Review"):
        wf_alerts.append(("blue", f"Scenariu în așteptarea aprobării ({STATUS_LABELS_RO.get(_wf_s, _wf_s)})"))
    elif _wf_s == "Rejected":
        wf_alerts.append(("amber", "Scenariul a fost respins — verifică comentariile"))

    if not fin_alerts and not dq_alerts and not wf_alerts:
        st.success("Nicio alertă critică detectată.")
    else:
        if fin_alerts:
            st.markdown("**Financiar**")
            for _sev, _msg in fin_alerts:
                if _sev == "red":
                    st.error(_msg)
                else:
                    st.warning(_msg)
        if dq_alerts:
            st.markdown("**Calitate Date**")
            for _sev, _msg in dq_alerts:
                st.warning(_msg)
        if wf_alerts:
            st.markdown("**Workflow**")
            for _, _msg in wf_alerts:
                st.info(_msg)


with sec_b:
    section_header("Status Workflow")

    try:
        _wf_df = get_scenarios_with_status()
    except Exception:
        _wf_df = pd.DataFrame()

    if _wf_df.empty:
        st.caption("Nu există date workflow.")
    else:
        _v_yr  = parse_scenario_year(viewing_code) or 0
        _v_mo  = parse_scenario_month(viewing_code) or 0
        _v_st  = _stype(viewing_code)

        _all_wf_codes = (
            _wf_df["scenario_code"].dropna().tolist()
            if "scenario_code" in _wf_df.columns else []
        )

        _prev_rfs = sorted(
            [
                c for c in _all_wf_codes
                if _stype(c) == "RF"
                and (parse_scenario_year(c) or 0) == _v_yr
                and c != viewing_code
                and (parse_scenario_month(c) or 0) < _v_mo
            ],
            key=lambda c: -(parse_scenario_month(c) or 0),
        )[:2]

        _act_codes = sorted(
            [c for c in _all_wf_codes if _stype(c) == "ACT"],
            key=lambda c: -(parse_scenario_year(c) or 0),
        )
        _latest_act = _act_codes[:1]

        _bdg_codes = sorted(
            [c for c in _all_wf_codes if _stype(c) == "BDG"
             and (parse_scenario_year(c) or 0) == _v_yr],
            key=_sort_scenario,
        )
        _latest_bdg = _bdg_codes[:1]

        _relevant_set = (
            [viewing_code]
            + _prev_rfs
            + _latest_act
            + _latest_bdg
            + ([compare_code] if compare_code and compare_code not in
               [viewing_code] + _prev_rfs + _latest_act + _latest_bdg else [])
        )

        _wf_map = {
            r["scenario_code"]: r
            for r in _wf_df.to_dict("records")
            if "scenario_code" in r
        }

        for _sc in _relevant_set:
            _row = _wf_map.get(_sc)
            if not _row:
                continue
            _st_  = _row.get("scenario_type") or _stype(_sc)
            _wfs  = _row.get("workflow_status", "Draft")
            _ts   = _row.get("last_transition")
            _ts_s = str(_ts)[:10] if _ts else "—"

            _extra_badges = ""
            if _sc == viewing_code:
                _extra_badges += (
                    ' &nbsp;<span style="background:var(--fp-accent);color:var(--fp-bg-page);'
                    'font-size:0.78rem;font-weight:800;padding:2px 8px;border-radius:3px">Vizualizat</span>'
                )
            if _sc == compare_code:
                _extra_badges += (
                    ' &nbsp;<span style="background:var(--fp-accent-blue);color:var(--fp-text-on-header);'
                    'font-size:0.78rem;font-weight:800;padding:2px 8px;border-radius:3px">Referință</span>'
                )

            _wc1, _wc2, _wc3 = st.columns([4, 3, 2])
            with _wc1:
                st.markdown(
                    f"{scenario_type_badge_html(_st_)}{_extra_badges} **{_sc}**",
                    unsafe_allow_html=True,
                )
            with _wc2:
                st.markdown(status_badge_html(_wfs), unsafe_allow_html=True)
            with _wc3:
                st.caption(_ts_s)


with sec_c:
    section_header("Stare Date & Sistem")

    _pending_wf = 0
    try:
        _all_wf_df = get_scenarios_with_status()
        if not _all_wf_df.empty and "workflow_status" in _all_wf_df.columns:
            _pending_wf = int(
                (_all_wf_df["workflow_status"].isin(["Submitted", "In Review"])).sum()
            )
    except Exception:
        _pending_wf = 0

    _unmapped = 0
    if not v_df.empty and not _accounts_df.empty and "account_id" in v_df.columns:
        _known_ids = set(_accounts_df["account_id"].dropna().astype(int))
        _fact_ids  = set(v_df["account_id"].dropna().astype(int))
        _unmapped  = len(_fact_ids - _known_ids)
    _mapping_status = "OK" if _unmapped == 0 else f"{_unmapped} conturi nemapate"

    _status_rows_all = [
        ("Realizate încărcate", "OK" if has_actuals_yr else "Lipsă"),
        ("Rulare prognoză (RF)",
            ("OK" if has_fc_run else "Lipsă") if _stype_v == "RF" else None),
        ("Date buget (BDG)",
            ("OK" if has_data else "Lipsă") if _stype_v == "BDG" else None),
        ("Ajustări manuale active",
            f"{overlay_count} ajustări" if overlay_count else "Niciuna"),
        ("Aprobări în așteptare",
            f"{_pending_wf} scenarii" if _pending_wf else "Niciuna"),
        ("Mapare conturi", _mapping_status),
    ]
    _status_rows = [(item, s) for item, s in _status_rows_all if s is not None]

    _status_df = pd.DataFrame(_status_rows, columns=["Element", "Stare"])
    st.dataframe(
        _status_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Element": st.column_config.TextColumn("Element", width="medium"),
            "Stare":   st.column_config.TextColumn("Stare",   width="small"),
        },
    )



if _ff_adj_count > 0 and not v_df.empty and "assumption_id" in v_df.columns:
    st.write("")
    section_header("Ajustări Aprobate în FinanceFact")
    st.caption(
        f"Rânduri din FinanceFact cu `assumption_id IS NOT NULL` pentru **{viewing_code}** — "
        f"valori aprobate reflectate direct din baza de date."
    )

    _adj_db = get_ff_adj_summary(viewing_code)
    _adj_ytd_total = _adj_db["ytd_total"]
    _adj_mtd_total = _adj_db["mtd_last"]
    _adj_last_pid  = _adj_db["last_period_id"]
    _adj_n_accounts = _adj_db["n_accounts"]
    _adj_n_entities = _adj_db["n_entities"]

    _ak1, _ak2, _ak3, _ak4 = st.columns(4)
    with _ak1:
        kpi_card(
            "Impact YTD Total",
            _fmt_m(_adj_ytd_total),
            "M AED · ajustări aprobate",
            accent="pos" if _adj_ytd_total >= 0 else "neg",
        )
    with _ak2:
        _mtd_label = f"M AED · luna {_adj_last_pid}" if _adj_last_pid else "M AED"
        kpi_card(
            "Impact MTD (ultima lună)",
            _fmt_m(_adj_mtd_total),
            _mtd_label,
            accent="pos" if _adj_mtd_total >= 0 else "neg",
        )
    with _ak3:
        kpi_card(
            "Conturi Ajustate",
            str(_adj_n_accounts),
            "conturi distincte",
        )
    with _ak4:
        kpi_card(
            "Entități Ajustate",
            str(_adj_n_entities),
            "entități distincte",
        )

    st.write("")

    _adj_v = v_df[v_df["assumption_id"].notna()].copy()
    _adj_last_rows = _adj_v[_adj_v["period_id"] == _adj_last_pid] if _adj_last_pid is not None else _adj_v

    _grp_cols = [c for c in ["account_id", "account_name", "account_code"] if c in _adj_v.columns]
    if _grp_cols and "mtd_rpt_amount" in _adj_v.columns:
        _adj_ytd_by_acc = (
            _adj_v.groupby(_grp_cols, dropna=False)["mtd_rpt_amount"]
            .sum()
            .reset_index()
            .rename(columns={"mtd_rpt_amount": "ytd_sum_mtd"})
        )
        _adj_mtd_by_acc = (
            _adj_last_rows.groupby(_grp_cols, dropna=False)["mtd_rpt_amount"]
            .sum()
            .reset_index()
            .rename(columns={"mtd_rpt_amount": "mtd_last"})
        ) if _adj_last_pid is not None else pd.DataFrame(columns=_grp_cols + ["mtd_last"])

        _adj_by_acc = _adj_ytd_by_acc.merge(_adj_mtd_by_acc, on=_grp_cols, how="left").fillna(0)
        _adj_by_acc = _adj_by_acc.sort_values("ytd_sum_mtd", key=abs, ascending=False)

        _adj_disp = _adj_by_acc.copy()
        _adj_disp["ytd_sum_mtd"] = (_adj_disp["ytd_sum_mtd"] / _M).round(3)
        _adj_disp["mtd_last"]    = (_adj_disp["mtd_last"] / _M).round(3)

        _col_cfg_adj: dict = {
            "ytd_sum_mtd": st.column_config.NumberColumn("YTD Total (M AED)", format="%.3f"),
            "mtd_last":    st.column_config.NumberColumn(f"MTD L{_adj_last_pid or '?'} (M AED)", format="%.3f"),
        }
        if "account_name" in _adj_disp.columns:
            _col_cfg_adj["account_name"] = st.column_config.TextColumn("Cont", width="large")
        if "account_code" in _adj_disp.columns:
            _col_cfg_adj["account_code"] = st.column_config.TextColumn("Cod", width="small")
        if "account_id" in _adj_disp.columns:
            _col_cfg_adj["account_id"] = st.column_config.NumberColumn("ID", width="small")

        st.dataframe(
            _adj_disp,
            use_container_width=True,
            hide_index=True,
            column_config=_col_cfg_adj,
        )
