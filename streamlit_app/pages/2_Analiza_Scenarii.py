"""
Analiză Scenarii — FinPlan
==========================
Pagina principală de analiză FP&A cu filtrare completă pe toate dimensiunile,
evoluție lunară, punte de variație și raport management complet pentru CFO.

Dimensiuni: Entitate · Coverage · Departament · Segment · Produs · Cont
Filtre temporale: Interval luni · An fiscal · Tip cont (PL/BS)
Tabs:
  1. Evolutie lunara   — trend P&L + YTD cumulat + tabel detaliu complet + export
  2. Analiza Variatie  — waterfall bridge + tabel detaliu pe cont
  3. Raport Management — P&L complet, KPI bancare, C2I lunar, structuri,
                           rată anualizare, acuratețe prognoză, comparație YoY
"""
from __future__ import annotations

import re as _re
import sys
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header,
    fmt_fin, fmt_pct, apply_chart_layout,
    CHART_POS, CHART_NEG, CHART_REF, C_NAVY_MID,
)
from streamlit_app.utils.cache import (
    get_published_scenarios, get_scenarios_including_drafts,
    get_dim_accounts, get_dim_hierarchy,
    get_dim_entities, get_dim_coverages, get_dim_departments,
    get_dim_products, get_dim_segments,
    get_fact_only, get_fact_multi, get_actuals,
)
from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.formatters import MONTH_NAMES_RO
from streamlit_app.utils import fp_analytics as fp
from database.hierarchy import (
    build_hierarchy_options, normalize_hierarchy_df,
    build_hierarchy_options_from_raw, build_hierarchy_options_from_names,
    build_ancestor_map_by_id,
)

try:
    from database.scenarios import parse_scenario_year, parse_scenario_month
except ImportError:
    import re as _re
    def parse_scenario_year(code):
        m = _re.search(r'(\d{4})$', str(code).upper().strip())
        return int(m.group(1)) if m else None
    def parse_scenario_month(code):
        code = str(code).upper().strip()
        for pat in [r'^RF(\d{1,2})_\d{4}$', r'^RF_(\d{1,2})_\d{4}$']:
            m = _re.match(pat, code)
            if m:
                mo = int(m.group(1))
                return mo if 1 <= mo <= 12 else None
        return None

st.set_page_config(page_title="Analiză Scenarii — FinPlan", layout="wide")
init_session_state()
apply_theme()

_M      = 1_000_000
_AMT    = "mtd_rpt_amount"
_NO_REF = "(Fără referință)"
_PALETTE = [
    "#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd",
    "#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf",
]

def _fmt_m(v, decimals: int = 2) -> str:
    return fmt_fin(v, unit="M", decimals=decimals) if v is not None else "—"

def _safe_div(a: float, b: float) -> float | None:
    return (a / b) if b != 0 else None

def _top_abs(s: pd.Series, n: int) -> pd.Series:
    """Top N entries by absolute value, preserving sign."""
    if s.empty:
        return s
    return s.reindex(s.abs().nlargest(n).index)

def _pie(labels, values, title, height=300, colors=None):
    kwargs = dict(labels=labels, values=values, hole=0.4, textinfo="label+percent")
    if colors:
        kwargs["marker_colors"] = colors
    fig = go.Figure(go.Pie(**kwargs))
    apply_chart_layout(fig, title=title, height=height)
    return fig

def _hbar(labels, values, title, height=300, color=None):
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=color or C_NAVY_MID,
        text=[_fmt_m(v * _M) for v in values],
        textposition="outside",
    ))
    apply_chart_layout(fig, title=title, height=height)
    return fig

def _month_label(p) -> str:
    """Convert period_id (e.g. 202509 or 9) → month name."""
    try:
        return MONTH_NAMES_RO.get(int(p) % 100, f"P{int(p) % 100}")
    except Exception:
        return str(p)

def _period_to_month(p) -> int:
    try:
        return int(p) % 100
    except Exception:
        return 0


page_header("Analiză Scenarii")

_sc_preview_draft = st.toggle(
    "Include scenarii nepublicate (Draft)",
    value=False,
    key="sc_preview_draft",
    help=None,
)

try:
    _dim_sc = get_scenarios_including_drafts() if _sc_preview_draft else get_published_scenarios()
    _all_codes = sorted(_dim_sc["scenario_code"].dropna().tolist()) if not _dim_sc.empty else []
    _draft_codes_sc = set(
        _dim_sc.loc[_dim_sc["is_draft_only"] == 1, "scenario_code"].tolist()
        if _sc_preview_draft and "is_draft_only" in _dim_sc.columns else []
    )
except Exception:
    _all_codes = []
    _draft_codes_sc = set()

if not _all_codes:
    st.info("Nu există scenarii disponibile.")
    st.stop()

_sc_fmt = lambda c: f"{c} [DRAFT]" if c in _draft_codes_sc else c

try: _accounts_df  = get_dim_accounts()
except Exception: _accounts_df = pd.DataFrame()

try: _entities_df  = get_dim_entities()
except Exception: _entities_df = pd.DataFrame()

try: _covs_df      = get_dim_coverages()
except Exception: _covs_df = pd.DataFrame()

try: _depts_df     = get_dim_departments()
except Exception: _depts_df = pd.DataFrame()

try: _products_df  = get_dim_products()
except Exception: _products_df = pd.DataFrame()

try: _segments_df  = get_dim_segments()
except Exception: _segments_df = pd.DataFrame()

try: _hier_ent_raw = get_dim_hierarchy("entity")
except Exception: _hier_ent_raw = pd.DataFrame()

try: _hier_acc  = normalize_hierarchy_df(get_dim_hierarchy("account"))
except Exception: _hier_acc = pd.DataFrame()

try: _hier_cov  = normalize_hierarchy_df(get_dim_hierarchy("coverage"))
except Exception: _hier_cov = pd.DataFrame()

try: _hier_dept = normalize_hierarchy_df(get_dim_hierarchy("department"))
except Exception: _hier_dept = pd.DataFrame()

try: _hier_prod = normalize_hierarchy_df(get_dim_hierarchy("product"))
except Exception: _hier_prod = pd.DataFrame()

try: _hier_seg  = normalize_hierarchy_df(get_dim_hierarchy("segment"))
except Exception: _hier_seg = pd.DataFrame()

_measure_ids = fp.build_measure_ids(_hier_acc, _accounts_df)
_pl_ids      = fp.get_pl_account_ids(_accounts_df)
_bs_ids      = fp.get_bs_account_ids(_accounts_df)

def _lookup(df, id_col, name_col):
    if df.empty or id_col not in df.columns or name_col not in df.columns:
        return {}
    return dict(zip(df[id_col], df[name_col]))

_eid_to_name  = _lookup(_entities_df,  "entity_id",     "entity_name")
_cid_to_name  = _lookup(_covs_df,      "coverage_id",   "coverage_name")
_did_to_name  = _lookup(_depts_df,     "department_id", "department_name")
_pid_to_name  = _lookup(_products_df,  "product_id",    "product_name")   if not _products_df.empty  else {}
_sid_to_name  = _lookup(_segments_df,  "segment_id",    "segment_name")   if not _segments_df.empty  else {}
_aid_to_name  = _lookup(_accounts_df,  "account_id",    "account_name")
_aid_to_code  = _lookup(_accounts_df,  "account_id",    "account_code")   if "account_code"  in _accounts_df.columns else {}
_aid_to_stmt  = _lookup(_accounts_df,  "account_id",    "statement_type") if "statement_type" in _accounts_df.columns else {}

_ent_ancestor_map: dict[int, str] = {}
_ent_group_level: int = 4
if not _hier_ent_raw.empty and not _entities_df.empty:
    _hier_max_lvl = int(_hier_ent_raw["level_number"].max()) if "level_number" in _hier_ent_raw.columns else 4
    _target_candidates = sorted({
        max(1, _hier_max_lvl - 1),
        max(1, _hier_max_lvl - 2),
        4, 3, 2,
    })
    _n_entities = len(_entities_df)
    for _tgt in _target_candidates:
        try:
            _tmp_map = build_ancestor_map_by_id(
                _hier_ent_raw, _entities_df, "entity_id", "entity_name", target_level=_tgt,
            )
            _n_groups = len(set(_tmp_map.values()))
            if _n_groups >= 2 and _n_groups < _n_entities:
                _ent_ancestor_map = _tmp_map
                _ent_group_level  = _tgt
                break
        except Exception:
            pass
    if not _ent_ancestor_map:
        for _tgt in [4, 3, 2, 1]:
            try:
                _tmp_map = build_ancestor_map_by_id(
                    _hier_ent_raw, _entities_df, "entity_id", "entity_name", target_level=_tgt,
                )
                if len(set(_tmp_map.values())) >= 2:
                    _ent_ancestor_map = _tmp_map
                    _ent_group_level  = _tgt
                    break
            except Exception:
                pass

_sel_c1, _sel_c2 = st.columns(2)
with _sel_c1:
    _prev_sc  = st.session_state.get("as_viewing") or st.session_state.get("dash_viewing")
    _sc_idx   = _all_codes.index(_prev_sc) if _prev_sc and _prev_sc in _all_codes else 0
    viewing_code: str = st.selectbox(
        "Scenariu analizat", _all_codes, index=_sc_idx, key="as_viewing_sel",
        format_func=_sc_fmt,
    )
    st.session_state["as_viewing"] = viewing_code

with _sel_c2:
    _ref_opts = [_NO_REF] + [c for c in _all_codes if c != viewing_code]
    _prev_ref = st.session_state.get("as_ref", _NO_REF)
    _ref_idx  = _ref_opts.index(_prev_ref) if _prev_ref in _ref_opts else 0
    _ref_sel  = st.selectbox(
        "Scenariu referință", _ref_opts, index=_ref_idx, key="as_ref_sel",
        format_func=lambda c: c if c == _NO_REF else _sc_fmt(c),
    )
    ref_code: str | None = None if _ref_sel == _NO_REF else _ref_sel
    st.session_state["as_ref"] = _ref_sel

if _sc_preview_draft and viewing_code in _draft_codes_sc:
    st.info(
        f"**{viewing_code} — DRAFT nepublicat.** "
        "Datele provin din ForecastDraft (prognoză generată, neaprobată încă). "
        "Mergi la **Workflow Aprobare** pentru a publica.",
        icon="ℹ️",
    )

_yr_int       = parse_scenario_year(viewing_code)
_lock_month   = parse_scenario_month(viewing_code)
_is_rf        = _lock_month is not None

_codes_to_load = {viewing_code}
if ref_code:
    _codes_to_load.add(ref_code)

_sc_loading = st.empty()
with _sc_loading.container():
    with st.spinner(f"Se încarcă datele pentru {viewing_code or '—'} …"):
        try:
            _load_fn = get_fact_multi if _sc_preview_draft else get_fact_only
            _fact_all = _load_fn(tuple(sorted(_codes_to_load)))
            _fact_all = _fact_all.drop(columns=["_data_source"], errors="ignore")
        except Exception as _e:
            st.error(f"Eroare la încărcarea datelor: {_e}")
            _fact_all = pd.DataFrame()
_sc_loading.empty()

_period_col = (
    "fiscal_period" if not _fact_all.empty and "fiscal_period" in _fact_all.columns
    else "period_id"
)

_fy_available: list[int] = []
if not _fact_all.empty and "fiscal_year" in _fact_all.columns:
    _fy_available = sorted(
        _fact_all.loc[_fact_all["scenario_code"] == viewing_code, "fiscal_year"]
        .dropna().astype(int).unique().tolist()
    )
if not _fy_available and _yr_int:
    _fy_available = [_yr_int]

with st.expander("Filtre dimensionale si temporale", expanded=True):

    def _hier_opts_safe(hdf, dim_df, id_col, name_col):
        opts = build_hierarchy_options(hdf, dim_df, id_col, name_col, add_all=True)
        if len(opts) <= 1 and not dim_df.empty:
            opts = build_hierarchy_options_from_names(dim_df, id_col, name_col, add_all=True)
        return opts

    def _sel(opts, label, key):
        labels     = [o["label"] for o in opts]
        chosen_lbl = st.selectbox(label, labels, key=key)
        return next((o for o in opts if o["label"] == chosen_lbl), opts[0])

    _ent_hier_opts = build_hierarchy_options_from_raw(
        _hier_ent_raw, _entities_df, "entity_id", "entity_name", group_level=4, add_all=True,
    )
    if len(_ent_hier_opts) <= 1 and not _entities_df.empty:
        _ent_hier_opts = build_hierarchy_options_from_names(_entities_df, "entity_id", "entity_name", add_all=True)

    _flt_c1, _flt_c2, _flt_c3 = st.columns(3)
    _flt_c4, _flt_c5, _flt_c6 = st.columns(3)

    with _flt_c1:
        _ent_sel  = _sel(_ent_hier_opts, "Entitate", "as_entity")
        ent_ids   = _ent_sel["ids"]
        ent_node  = _ent_sel["node_name"]
        _all_ent  = (ent_ids is None)

    with _flt_c2:
        _cov_opts = _hier_opts_safe(_hier_cov, _covs_df, "coverage_id", "coverage_name")
        _cov_sel  = _sel(_cov_opts, "Acoperire (Coverage)", "as_cov")
        cov_ids   = _cov_sel["ids"]

    with _flt_c3:
        _dept_opts = _hier_opts_safe(_hier_dept, _depts_df, "department_id", "department_name")
        _dept_sel  = _sel(_dept_opts, "Departament", "as_dept")
        dept_ids   = _dept_sel["ids"]

    with _flt_c4:
        _seg_opts = _hier_opts_safe(_hier_seg, _segments_df, "segment_id", "segment_name") if not _segments_df.empty else [{"label":"Toate","node_name":None,"ids":None}]
        _seg_sel  = _sel(_seg_opts, "Segment", "as_seg")
        seg_ids   = _seg_sel["ids"]

    with _flt_c5:
        _prod_opts = _hier_opts_safe(_hier_prod, _products_df, "product_id", "product_name") if not _products_df.empty else [{"label":"Toate","node_name":None,"ids":None}]
        _prod_sel  = _sel(_prod_opts, "Produs", "as_prod")
        prod_ids   = _prod_sel["ids"]

    with _flt_c6:
        _acc_opts = _hier_opts_safe(_hier_acc, _accounts_df, "account_id", "account_name")
        _acc_sel  = _sel(_acc_opts, "Cont (Linie bugetară)", "as_acc")
        acc_ids   = _acc_sel["ids"]

    st.divider()

    _flt_t1, _flt_t2 = st.columns(2)

    with _flt_t1:
        _p_from, _p_to = st.select_slider(
            "Interval luni (perioadă)",
            options=list(range(1, 13)),
            value=(1, 12),
            format_func=lambda m: MONTH_NAMES_RO.get(m, f"L{m}"),
            key="as_period_range",
        )
        _filter_period = (_p_from != 1 or _p_to != 12)

    with _flt_t2:
        _fy_opts_str = ["Toți"] + [str(y) for y in _fy_available]
        _fy_default_idx = 1 if len(_fy_available) == 1 else 0
        _fy_sel = st.selectbox(
            "An fiscal",
            _fy_opts_str,
            index=_fy_default_idx,
            key="as_fiscal_year",
            help=f"Ani disponibili în date: {', '.join(str(y) for y in _fy_available) or 'N/A'}",
        )
        _filter_fy: int | None = None if _fy_sel == "Toți" else int(_fy_sel)

st.divider()
st.caption(
    f"Scenariu: **{viewing_code}**"
    + (f"  ·  Referință: **{ref_code}**" if ref_code else "")
    + (f"  ·  FY{_filter_fy}" if _filter_fy else (f"  ·  FY{_yr_int}" if _yr_int else ""))
    + (f"  ·  Luni {_p_from}–{_p_to}" if _filter_period else "")
    + (f"  ·   RF blocat luna {_lock_month}" if _is_rf else "")
)

def _filter_dim(df: pd.DataFrame, col: str, ids) -> pd.DataFrame:
    if ids is None or df.empty or col not in df.columns:
        return df
    return df[df[col].isin(ids)]

def _apply_filters(df: pd.DataFrame, fy: int | None = "__default__") -> pd.DataFrame:
    """Apply all active dimension + temporal filters.

    fy: anul fiscal pe care se filtrează. Implicit = _filter_fy (anul viewing-ului).
    Pentru scenariul de referință se poate trimite ANUL LUI propriu, ca să permitem
    comparații an-peste-an (ex. BDG_2026 vs BDG_2025) fără ca referința să iasă goală.
    """
    _fy = _filter_fy if fy == "__default__" else fy
    df = _filter_dim(df, "entity_id",     ent_ids)
    df = _filter_dim(df, "coverage_id",   cov_ids)
    df = _filter_dim(df, "department_id", dept_ids)
    df = _filter_dim(df, "segment_id",    seg_ids)
    df = _filter_dim(df, "product_id",    prod_ids)
    df = _filter_dim(df, "account_id",    acc_ids)
    if _filter_period and _period_col in df.columns:
        _mn = df[_period_col].apply(_period_to_month)
        df = df[_mn.between(_p_from, _p_to)]
    if _fy is not None and "fiscal_year" in df.columns:
        df = df[df["fiscal_year"] == _fy]
    return df


def _bs_latest_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rândurile BS de la ULTIMA perioadă (soldul de sfârșit de interval).

    BS = snapshot: fiecare lună stochează soldul. Sumarea peste 12 luni ar da
    ~12× soldul real. Pentru totaluri de bilanț folosim doar ultima perioadă.
    """
    if df.empty or _period_col not in df.columns:
        return df
    _bs = df[df["statement_type"].astype(str).str.upper() == "BS"] \
        if "statement_type" in df.columns else df
    if _bs.empty:
        return _bs
    return _bs[_bs[_period_col] == _bs[_period_col].max()].copy()

_v_raw = (
    _fact_all[_fact_all["scenario_code"] == viewing_code].copy()
    if not _fact_all.empty and "scenario_code" in _fact_all.columns
    else pd.DataFrame()
)
_r_raw = (
    _fact_all[_fact_all["scenario_code"] == ref_code].copy()
    if (ref_code and not _fact_all.empty and "scenario_code" in _fact_all.columns)
    else pd.DataFrame()
)

_v_df = _apply_filters(_v_raw)

_ref_fy = _filter_fy
_is_yoy_compare = False
if _filter_fy is not None and not _r_raw.empty and "fiscal_year" in _r_raw.columns:
    _ref_years = set(_r_raw["fiscal_year"].dropna().astype(int).tolist())
    if _filter_fy not in _ref_years and _ref_years:
        _ref_code_yr = parse_scenario_year(ref_code) if ref_code else None
        _ref_fy = _ref_code_yr if _ref_code_yr in _ref_years else max(_ref_years)
        _is_yoy_compare = True
_r_df = _apply_filters(_r_raw, fy=_ref_fy)

if _is_yoy_compare:
    st.caption(
        f"ℹ️ Comparație an-peste-an: **{viewing_code}** (FY{_filter_fy}) "
        f"vs **{ref_code}** (FY{_ref_fy}) — fiecare scenariu pe anul său."
    )


_tab_sum, _tab_mgmt, _tab_acc = st.tabs([
    "Evoluție lunară",
    "Raport de Management",
    "Acuratețe Prognoză",
])


with _tab_sum:
    if _v_df.empty:
        st.info("Nu există date pentru selecția curentă.")
    else:
        _has_period = _period_col in _v_df.columns

        if _has_period:
            _stmts = (
                set(_v_df["statement_type"].dropna().unique())
                if "statement_type" in _v_df.columns else set()
            )
            _is_bs_only = _stmts == {"BS"}
            _is_mixed   = len(_stmts) > 1

            _flow_col = "mtd_rpt_amount"

            def _monthly_agg(df):
                if df.empty:
                    return pd.DataFrame()
                if _is_mixed and _pl_ids:
                    df = df[df["account_id"].isin(_pl_ids)]
                _col = _flow_col if _flow_col in df.columns else _AMT
                m = (
                    df.groupby(_period_col)[_col].sum()
                    .reset_index().sort_values(_period_col)
                )
                m["_month_num"] = m[_period_col].apply(_period_to_month)
                m["Luna"]       = m["_month_num"].map(
                    lambda mm: MONTH_NAMES_RO.get(mm, f"P{mm}")
                )
                m["Valoare (M)"] = m[_col] / _M
                m["YTD (M)"] = (
                    m["Valoare (M)"] if _is_bs_only else m["Valoare (M)"].cumsum()
                )
                return m

            _monthly_v = _monthly_agg(_v_df)
            _monthly_r = _monthly_agg(_r_df) if not _r_df.empty else pd.DataFrame()

            _ev_col_left, _ev_col_right = st.columns([3, 1])
            with _ev_col_right:
                if not _is_bs_only:
                    _ev_mode = st.radio(
                        "Vedere",
                        ["Lunar (MTD)", "Cumulat (YTD)"],
                        index=0,
                        horizontal=False,
                        key="as_ev_mode",
                        label_visibility="collapsed",
                    )
                else:
                    _ev_mode = "Lunar (MTD)"

            _ytd_mode = (_ev_mode == "Cumulat (YTD)") and not _is_bs_only
            _y_col    = "YTD (M)" if _ytd_mode else "Valoare (M)"
            if _is_bs_only:
                _y_label, _kind = "Sold (M)", "sold Bilanț"
            elif _is_mixed:
                _y_label = "YTD (M)" if _ytd_mode else "Valoare lunară (M)"
                _kind    = "P&L"
            else:
                _y_label = "YTD (M)" if _ytd_mode else "Valoare lunară (M)"
                _kind    = "P&L"
            _title = (
                f"Evoluție sold — {_kind}" if _is_bs_only
                else (f"Evoluție {_kind} — YTD Cumulat" if _ytd_mode
                      else f"Evoluție lunară — {_kind}")
            )

            _fig_ev = go.Figure()

            if _ytd_mode:
                _fig_ev.add_trace(go.Scatter(
                    x=_monthly_v["Luna"], y=_monthly_v[_y_col],
                    mode="lines+markers+text", name=viewing_code,
                    line=dict(color=CHART_POS, width=2),
                    fill="tozeroy", fillcolor="rgba(31,119,180,0.08)",
                    text=[_fmt_m(v * _M, decimals=1) for v in _monthly_v[_y_col]],
                    textposition="top center", textfont=dict(size=9),
                ))
                if not _monthly_r.empty:
                    _fig_ev.add_trace(go.Scatter(
                        x=_monthly_r["Luna"], y=_monthly_r[_y_col],
                        mode="lines+markers", name=ref_code,
                        line=dict(color=CHART_REF, width=2, dash="dash"),
                    ))
            else:
                _fig_ev.add_trace(go.Bar(
                    x=_monthly_v["Luna"], y=_monthly_v[_y_col],
                    name=viewing_code, marker_color=CHART_POS,
                ))
                if not _monthly_r.empty:
                    _fig_ev.add_trace(go.Scatter(
                        x=_monthly_r["Luna"], y=_monthly_r[_y_col],
                        mode="lines+markers", name=ref_code,
                        line=dict(color=CHART_REF, width=2, dash="dash"),
                    ))

            _fig_ev.update_layout(xaxis_title="Luna", yaxis_title=_y_label)
            apply_chart_layout(_fig_ev, title=_title, height=380)
            with _ev_col_left:
                st.plotly_chart(_fig_ev, use_container_width=True)

        else:
            st.info("Coloana `fiscal_period` / `period_id` nu este disponibilă.")

        section_header("Detaliu conturi (toate dimensiunile)")
        _det_df = _v_df.copy()

        _det_df["Entitate"]     = _det_df["entity_id"].map(lambda x: _eid_to_name.get(x, str(x))) if "entity_id" in _det_df.columns else ""
        _det_df["Coverage"]     = _det_df["coverage_id"].map(lambda x: _cid_to_name.get(x, str(x))) if "coverage_id" in _det_df.columns else ""
        _det_df["Departament"]  = _det_df["department_id"].map(lambda x: _did_to_name.get(x, str(x))) if "department_id" in _det_df.columns else ""
        _det_df["Segment"]      = _det_df["segment_id"].map(lambda x: _sid_to_name.get(x, str(x))) if "segment_id" in _det_df.columns else ""
        _det_df["Produs"]       = _det_df["product_id"].map(lambda x: _pid_to_name.get(x, str(x))) if "product_id" in _det_df.columns else ""

        if "account_code" not in _det_df.columns:
            _det_df["account_code"] = _det_df["account_id"].map(lambda x: _aid_to_code.get(x, str(x)))
        if "account_name" not in _det_df.columns:
            _det_df["account_name"] = _det_df["account_id"].map(lambda x: _aid_to_name.get(x, str(x)))
        if "statement_type" not in _det_df.columns:
            _det_df["statement_type"] = _det_df["account_id"].map(lambda x: _aid_to_stmt.get(x, ""))

        if _has_period:
            _det_df["Luna"] = _det_df[_period_col].apply(_month_label)

        _disp_cols = []
        for _c in ["fiscal_year", "Luna", "Entitate", "Coverage", "Departament", "Segment", "Produs",
                   "account_code", "account_name", "statement_type", "mtd_rpt_amount", "ytd_rpt_amount"]:
            if _c in _det_df.columns:
                _disp_cols.append(_c)

        _det_rename = {
            "fiscal_year":    "An fiscal",
            "account_code":   "Cod cont",
            "account_name":   "Denumire cont",
            "statement_type": "Tip cont",
            "mtd_rpt_amount": "MTD (val)",
            "ytd_rpt_amount": "YTD (val)",
        }
        _det_show = _det_df[_disp_cols].rename(columns=_det_rename)
        _det_show = _det_show.loc[:, ~_det_show.columns.duplicated()]

        st.dataframe(
            _det_show,
            use_container_width=True, hide_index=True,
            column_config={
                "MTD (val)": st.column_config.NumberColumn("MTD (val)", format="%.2f"),
                "YTD (val)": st.column_config.NumberColumn("YTD (val)", format="%.2f"),
            },
        )

        st.download_button(
            "Export CSV",
            _det_show.to_csv(index=False).encode("utf-8"),
            f"analiza_{viewing_code}_{_yr_int or 'an'}.csv",
            "text/csv", key="as_export_csv",
        )


with _tab_mgmt:
    if _v_df.empty:
        st.info("Nu există date pentru selecția curentă.")
        st.stop()

    _kpis = fp.pl_kpis(_v_df, _measure_ids, _accounts_df)
    _rev  = _kpis["revenue"]
    _cst  = _kpis["costs"]
    _nii  = _kpis["nii"]
    _net  = _kpis["net"]
    _v_bs_latest = _bs_latest_rows(_v_df)
    _bs_total = fp.total_assets(_v_bs_latest, _bs_ids, _AMT)
    if _bs_total == 0.0 and not _v_bs_latest.empty:
        _bs_total = float(_v_bs_latest[_v_bs_latest[_AMT] > 0][_AMT].fillna(0).sum())

    _kpis_r    = fp.pl_kpis(_r_df, _measure_ids, _accounts_df) if not _r_df.empty else None
    _r_bs_latest = _bs_latest_rows(_r_df) if not _r_df.empty else pd.DataFrame()
    _bs_tot_r  = fp.total_assets(_r_bs_latest, _bs_ids, _AMT) if not _r_bs_latest.empty else 0.0
    if _bs_tot_r == 0.0 and not _r_bs_latest.empty:
        _bs_tot_r = float(_r_bs_latest[_r_bs_latest[_AMT] > 0][_AMT].fillna(0).sum())

    st.subheader("Cont de Profit și Pierdere")

    _pl_rows = [
        {"Indicator": "Venituri totale",                  "Valoare (M)": _rev / _M, "_type": "item"},
        {"Indicator": "Cheltuieli totale",                 "Valoare (M)": _cst / _M, "_type": "item"},
        {"Indicator": "Profit brut (Rev + Cost)",          "Valoare (M)": (_rev + _cst) / _M, "_type": "subtotal"},
        {"Indicator": "Venituri nete din dobânzi (NII)",   "Valoare (M)": _nii / _M, "_type": "item"},
        {"Indicator": "Profit net",                        "Valoare (M)": _net / _M, "_type": "total"},
    ]
    if _kpis_r:
        for _row, _key in zip(_pl_rows, ["revenue","costs","revenue","nii","net"]):
            _r_val = (
                (_kpis_r["revenue"] + _kpis_r["costs"]) / _M
                if _row["Indicator"].startswith("Profit brut")
                else _kpis_r[_key] / _M
            )
            _row[f"{ref_code} (M)"] = _r_val
            _row["Δ (M)"]          = (_row["Valoare (M)"] or 0) - _r_val

    _pl_df = pd.DataFrame(_pl_rows)

    def _style_pl(row):
        t = row.get("_type", "item")
        if t == "total":    return ["font-weight:bold;background-color:#dbeafe"] * len(row)
        if t == "subtotal": return ["font-weight:bold;background-color:#f0f9ff"] * len(row)
        return [""] * len(row)

    _pl_disp = _pl_df.drop(columns=["_type"])
    _pl_cfg  = {"Valoare (M)": st.column_config.NumberColumn(f"{viewing_code} (M)", format="%.2f")}
    if _kpis_r and f"{ref_code} (M)" in _pl_disp.columns:
        _pl_cfg[f"{ref_code} (M)"] = st.column_config.NumberColumn(f"{ref_code} (M)", format="%.2f")
        _pl_cfg["Δ (M)"]           = st.column_config.NumberColumn("Δ (M)", format="%.2f")

    st.dataframe(_pl_disp.style.apply(_style_pl, axis=1), use_container_width=True, hide_index=True, column_config=_pl_cfg)

    _wf_nodes  = ["Venituri totale", "  din care NII", "  Non-NII", "Cheltuieli", "Profit net"]
    _non_nii_w = _rev - _nii
    _wf_vals   = [_rev, _nii, _non_nii_w, _cst, _net]
    _wf_meas   = ["absolute", "relative", "relative", "relative", "total"]
    _wf_colors = [CHART_POS, "#1a6aaf", "#4da6ff", CHART_NEG, CHART_POS if _net >= 0 else CHART_NEG]
    _fig_pl_wf = go.Figure(go.Waterfall(
        orientation="v",
        measure=_wf_meas,
        x=_wf_nodes,
        y=[v / _M for v in _wf_vals],
        text=[_fmt_m(v) for v in _wf_vals],
        textposition="outside",
        connector={"line": {"color": "#aaa", "width": 1}},
        increasing={"marker": {"color": CHART_POS}},
        decreasing={"marker": {"color": CHART_NEG}},
        totals={"marker": {"color": CHART_POS if _net >= 0 else CHART_NEG}},
    ))
    _fig_pl_wf.update_layout(yaxis_title="Valoare (M)")
    apply_chart_layout(_fig_pl_wf, title="Punte P&L: de la Venituri la Profit net", height=340)
    st.plotly_chart(_fig_pl_wf, use_container_width=True)

    st.subheader("Indicatori de eficiență bancară")

    _c2i    = _safe_div(abs(_cst), _rev) * 100           if _rev != 0 else None
    _nii_rv = _safe_div(_nii, _rev) * 100                 if _rev != 0 else None
    _nim    = _safe_div(_nii, _bs_total) * 100            if _bs_total != 0 else None
    _roa    = _safe_div(_net, _bs_total) * 100            if _bs_total != 0 else None

    _c2i_r   = _safe_div(abs(_kpis_r["costs"]),  _kpis_r["revenue"]) * 100      if _kpis_r and _kpis_r["revenue"] != 0 else None
    _nii_r_v = _safe_div(_kpis_r["nii"],          _kpis_r["revenue"]) * 100      if _kpis_r and _kpis_r["revenue"] != 0 else None
    _nim_r   = _safe_div(_kpis_r["nii"],          _bs_tot_r) * 100               if _kpis_r and _bs_tot_r != 0 else None
    _roa_r   = _safe_div(_kpis_r["net"],          _bs_tot_r) * 100               if _kpis_r and _bs_tot_r != 0 else None

    def _delta_pp(cur, ref):
        if cur is None or ref is None: return None
        return f"{cur - ref:+.1f} pp"

    _kp1, _kp2, _kp3, _kp4 = st.columns(4)
    _kp1.metric("C2I",           f"{_c2i:.1f}%"    if _c2i    else "N/A", delta=_delta_pp(_c2i,   _c2i_r),   help="Cost/Venit. Referință GCC: 30–45%")
    _kp2.metric("NII / Venituri",f"{_nii_rv:.1f}%" if _nii_rv else "N/A", delta=_delta_pp(_nii_rv,_nii_r_v))
    _kp3.metric("NIM",           f"{_nim:.2f}%"    if _nim    else "N/A", delta=_delta_pp(_nim,   _nim_r),   help="Marjă netă din dobânzi = NII / Active totale. Referință GCC: 2.5–4.0%")
    _kp4.metric("ROA",           f"{_roa:.2f}%"    if _roa    else "N/A", delta=_delta_pp(_roa,   _roa_r),   help="Rentabilitatea activelor = Profit net / Active totale. Referință GCC: 1.5–2.5%")

    if _period_col in _v_df.columns and _pl_ids:
        _c2i_scope = _v_df[_v_df["account_id"].isin(_pl_ids)]
        _rev_ids_set = _measure_ids.get("revenue", set())
        _cst_ids_set = _measure_ids.get("costs", set())
        _monthly_rev_c2i = (
            _c2i_scope[_c2i_scope["account_id"].isin(_rev_ids_set)].groupby(_period_col)[_AMT].sum()
            if _rev_ids_set else
            _c2i_scope[_c2i_scope[_AMT] > 0].groupby(_period_col)[_AMT].sum()
        )
        _monthly_cst_c2i = (
            _c2i_scope[_c2i_scope["account_id"].isin(_cst_ids_set)].groupby(_period_col)[_AMT].sum()
            if _cst_ids_set else
            _c2i_scope[_c2i_scope[_AMT] < 0].groupby(_period_col)[_AMT].sum()
        )
        _c2i_idx = _monthly_rev_c2i.index.intersection(_monthly_cst_c2i.index)
        if len(_c2i_idx) > 0:
            _c2i_monthly = (
                _monthly_cst_c2i.loc[_c2i_idx].abs()
                / _monthly_rev_c2i.loc[_c2i_idx].replace(0, float("nan"))
                * 100
            ).dropna().sort_index()
            if not _c2i_monthly.empty:
                _c2i_labels = [_month_label(p) for p in _c2i_monthly.index]
                _fig_c2i = go.Figure()
                _fig_c2i.add_trace(go.Scatter(
                    x=_c2i_labels, y=_c2i_monthly.values,
                    mode="lines+markers+text",
                    name="C2I lunar",
                    line=dict(color="#e67e22", width=2),
                    text=[f"{v:.1f}%" for v in _c2i_monthly.values],
                    textposition="top center", textfont=dict(size=9),
                ))
                _fig_c2i.add_hrect(y0=30, y1=45, fillcolor="#27ae60", opacity=0.08,
                                   annotation_text="Referință GCC (30–45%)", annotation_position="top left")
                _fig_c2i.update_layout(yaxis_title="C2I (%)", xaxis_title="Luna")
                apply_chart_layout(_fig_c2i, title="Evoluție C2I lunar", height=280)
                st.plotly_chart(_fig_c2i, use_container_width=True)

    st.subheader("Structura veniturilor")

    _nii_ids  = _measure_ids.get("nii", set())
    _rev_ids  = _measure_ids.get("revenue", set())

    _nii_amt   = float(_v_df.loc[_v_df["account_id"].isin(_nii_ids),           _AMT].fillna(0).sum()) if _nii_ids else 0.0
    _non_nii_ids = _rev_ids - _nii_ids
    _non_nii_amt = float(_v_df.loc[_v_df["account_id"].isin(_non_nii_ids),      _AMT].fillna(0).sum()) if _non_nii_ids else 0.0
    _total_rev_chk = abs(_nii_amt) + abs(_non_nii_amt)

    _hier_mapped = bool(_nii_ids or _rev_ids)
    _pure_nii = _hier_mapped and (
        (_non_nii_ids == set() and _nii_ids) or
        (_total_rev_chk > 0 and abs(_nii_amt) / _total_rev_chk >= 0.95)
    )

    _sc1, _sc2 = st.columns(2)

    with _sc1:
        if _pure_nii and _nii_ids:
            _nii_by_acc = _v_df.loc[_v_df["account_id"].isin(_nii_ids)].groupby("account_id")[_AMT].sum()
            _nii_by_acc = _nii_by_acc[_nii_by_acc > 0].nlargest(6)
            if not _nii_by_acc.empty:
                _lbl_nii = [_aid_to_name.get(i, str(i)) for i in _nii_by_acc.index]
                st.plotly_chart(_pie(_lbl_nii, _nii_by_acc.values.tolist(), "Compoziție NII (conturi)", height=310), use_container_width=True)
                st.caption("ℹ️ Model bancă pur NII — veniturile sunt dominate de dobânzi (tipic GCC/MENA). Graficul arată compoziția internă a NII.")
        elif _nii_ids and _rev_ids and _total_rev_chk > 0:
            st.plotly_chart(
                _pie(["NII", "Non-NII (Fee/Trading)"], [abs(_nii_amt), abs(_non_nii_amt)],
                     "NII vs. Non-NII",
                     colors=["#1f77b4", "#ff7f0e"]),
                use_container_width=True,
            )
        else:
            _pos_acc = _v_df[_v_df[_AMT] > 0].groupby("account_id")[_AMT].sum().nlargest(8)
            if not _pos_acc.empty:
                _labels = [_aid_to_name.get(i, str(i)) for i in _pos_acc.index]
                st.plotly_chart(_pie(_labels, _pos_acc.values.tolist(), "Top conturi de venit"), use_container_width=True)
                st.caption("ℹ️ Ierarhia de venituri nu este configurată — se afișează conturile cu valori pozitive.")

    with _sc2:
        _rev_scope = _v_df[_v_df["account_id"].isin(_rev_ids)] if _rev_ids else _v_df[_v_df[_AMT] > 0]
        _rev_by_acc = _rev_scope.groupby("account_id")[_AMT].sum().nlargest(8) / _M
        if not _rev_by_acc.empty:
            _labels_r = [_aid_to_name.get(i, str(i)) for i in _rev_by_acc.index]
            st.plotly_chart(_hbar(_labels_r, _rev_by_acc.values.tolist(), "Top 8 conturi de venit (M)", color=CHART_POS), use_container_width=True)

    st.subheader("Distribuție pe entitate")
    _ec1, _ec2 = st.columns(2)
    _ent_agg = pd.Series(dtype=float)
    _ent_grp_named = pd.DataFrame()

    with _ec1:
        if "entity_id" in _v_df.columns:
            _ent_grp = _v_df.groupby("entity_id")[_AMT].sum().reset_index()
            if _all_ent and _ent_ancestor_map:
                _ent_grp["_group"] = _ent_grp["entity_id"].map(
                    lambda eid: _ent_ancestor_map.get(int(eid) if pd.notna(eid) else 0, _eid_to_name.get(eid, str(eid)))
                )
                _title_ent = f"Distribuție pe grup entitate (Nivel {_ent_group_level})"
            else:
                _ent_grp["_group"] = _ent_grp["entity_id"].map(lambda e: _eid_to_name.get(e, str(e)))
                _title_ent = "Distribuție pe entitate (Leaf)"
            _ent_agg = _ent_grp.groupby("_group")[_AMT].sum()
            _ent_agg = _ent_agg[_ent_agg.abs() > 0].pipe(_top_abs, 10)
            if not _ent_agg.empty:
                st.plotly_chart(_pie(_ent_agg.index.tolist(), _ent_agg.abs().values.tolist(), _title_ent), use_container_width=True)
            else:
                st.info("Date entitate indisponibile.")

    with _ec2:
        if "entity_id" in _v_df.columns and not _ent_agg.empty:
            _ent_bar = _ent_agg.pipe(_top_abs, 10) / _M
            _colors_ent = [CHART_POS if v >= 0 else CHART_NEG for v in _ent_bar.values]
            _fig_ent_bar = go.Figure(go.Bar(
                x=_ent_bar.index.tolist(), y=_ent_bar.values.tolist(),
                marker_color=_colors_ent,
            ))
            _fig_ent_bar.update_layout(xaxis_tickangle=-30)
            apply_chart_layout(_fig_ent_bar, title="Valoare per entitate (M)", height=300)
            st.plotly_chart(_fig_ent_bar, use_container_width=True)

    if not _ent_agg.empty and _rev > 0:
        _pareto_ser = _ent_agg[_ent_agg > 0].sort_values(ascending=False)
        if not _pareto_ser.empty:
            _pareto_cum = (_pareto_ser.cumsum() / _pareto_ser.sum() * 100)
            _fig_pareto = go.Figure()
            _fig_pareto.add_trace(go.Bar(
                x=_pareto_ser.index.tolist(),
                y=(_pareto_ser / _M).tolist(),
                name="Venituri (M)", marker_color=CHART_POS,
                yaxis="y",
            ))
            _fig_pareto.add_trace(go.Scatter(
                x=_pareto_cum.index.tolist(),
                y=_pareto_cum.values.tolist(),
                name="Cumulat %", mode="lines+markers",
                line=dict(color="#e67e22", width=2),
                yaxis="y2",
            ))
            _fig_pareto.add_hline(y=80, line_dash="dash", line_color="#c0392b", yref="y2",
                                   annotation_text="80%", annotation_position="right")
            _fig_pareto.update_layout(
                yaxis=dict(title="Venituri (M)"),
                yaxis2=dict(title="% cumulat", overlaying="y", side="right",
                            range=[0, 105], ticksuffix="%"),
                barmode="group", legend=dict(x=0.01, y=0.99),
            )
            apply_chart_layout(_fig_pareto, title="Concentrație Pareto — venituri pe entitate", height=300)
            st.plotly_chart(_fig_pareto, use_container_width=True)
            _n_at_80 = int((_pareto_cum <= 80).sum()) + 1
            _pct_ent = _n_at_80 / max(len(_pareto_ser), 1) * 100
            st.caption(f"**{_n_at_80}** din {len(_pareto_ser)} entități ({_pct_ent:.0f}%) generează 80% din venituri.")

    st.subheader("Structura costurilor")
    _cc1, _cc2 = st.columns(2)

    with _cc1:
        if "department_id" in _v_df.columns:
            _cst_ids_set2 = _measure_ids.get("costs", set())
            _cost_scope = _v_df[_v_df["account_id"].isin(_cst_ids_set2)] if _cst_ids_set2 else _v_df[_v_df[_AMT] < 0]
            if not _cost_scope.empty:
                _dept_cst = _cost_scope.groupby("department_id")[_AMT].sum().nsmallest(8) / _M
                _dept_labels = [_did_to_name.get(d, str(d)) for d in _dept_cst.index]
                st.plotly_chart(_hbar(_dept_labels, _dept_cst.abs().values.tolist(), "Top 8 departamente (cost)", color=CHART_NEG), use_container_width=True)
            else:
                st.info("Date departament indisponibile.")

    with _cc2:
        _cst_ids_set3 = _measure_ids.get("costs", set())
        _cst_scope2 = _v_df[_v_df["account_id"].isin(_cst_ids_set3)] if _cst_ids_set3 else _v_df[_v_df[_AMT] < 0]
        _cst_by_acc = _cst_scope2.groupby("account_id")[_AMT].sum().nsmallest(8) / _M
        if not _cst_by_acc.empty:
            _cst_labels = [_aid_to_name.get(i, str(i)) for i in _cst_by_acc.index]
            st.plotly_chart(_hbar(_cst_labels, _cst_by_acc.abs().values.tolist(), "Top 8 conturi de cost (M)", color=CHART_NEG), use_container_width=True)

    st.subheader("Distribuție Coverage · Produs · Segment")
    _dp1, _dp2, _dp3 = st.columns(3)

    with _dp1:
        if "coverage_id" in _v_df.columns and not _covs_df.empty:
            _cov_grp = _v_df.groupby("coverage_id")[_AMT].sum()
            _cov_grp = _cov_grp[_cov_grp.abs() > 0].pipe(_top_abs, 8)
            if not _cov_grp.empty:
                _cov_labels = [_cid_to_name.get(c, str(c)) for c in _cov_grp.index]
                st.plotly_chart(_pie(_cov_labels, _cov_grp.abs().values.tolist(), "Coverage", height=280), use_container_width=True)

    with _dp2:
        if "product_id" in _v_df.columns and not _products_df.empty:
            _prod_grp = _v_df.groupby("product_id")[_AMT].sum()
            _prod_grp = _prod_grp[_prod_grp.abs() > 0].pipe(_top_abs, 8)
            if not _prod_grp.empty:
                _prod_labels = [_pid_to_name.get(p, str(p)) for p in _prod_grp.index]
                st.plotly_chart(_pie(_prod_labels, _prod_grp.abs().values.tolist(), "Produs", height=280), use_container_width=True)

    with _dp3:
        if "segment_id" in _v_df.columns and not _segments_df.empty:
            _seg_grp = _v_df.groupby("segment_id")[_AMT].sum()
            _seg_grp = _seg_grp[_seg_grp.abs() > 0].pipe(_top_abs, 8)
            if not _seg_grp.empty:
                _seg_labels = [_sid_to_name.get(s, str(s)) for s in _seg_grp.index]
                st.plotly_chart(_pie(_seg_labels, _seg_grp.abs().values.tolist(), "Segment", height=280), use_container_width=True)

    st.subheader("Distribuție Islamic / Convențional")
    _ISL_KW = {"islamic", "sharia", "murabaha", "ijara", "sukuk"}

    def _is_islamic(name) -> bool:
        return bool(set(str(name).lower().split()) & _ISL_KW) if name else False

    _isl_col = None
    if "coverage_name" in _v_df.columns:
        _isl_col = "coverage_name"
    elif "coverage_id" in _v_df.columns and not _covs_df.empty and "coverage_name" in _covs_df.columns:
        _v_cov = _v_df.merge(_covs_df[["coverage_id","coverage_name"]], on="coverage_id", how="left")
        _v_df["coverage_name_joined"] = _v_cov["coverage_name"]
        _isl_col = "coverage_name_joined"

    _isl1, _isl2 = st.columns(2)
    with _isl1:
        if _isl_col and _isl_col in _v_df.columns:
            _isl_mask  = _v_df[_isl_col].apply(_is_islamic)
            _isl_amt   = float(_v_df.loc[_isl_mask,  _AMT].fillna(0).abs().sum())
            _conv_amt  = float(_v_df.loc[~_isl_mask, _AMT].fillna(0).abs().sum())
            if _isl_amt + _conv_amt > 0:
                st.plotly_chart(
                    _pie(["Islamic","Convențional"], [_isl_amt, _conv_amt],
                         "Defalcare islamică / convențională",
                         colors=["#27ae60","#2980b9"]),
                    use_container_width=True,
                )
            else:
                st.info("Date insuficiente pentru defalcarea pe finanțare islamică.")
        else:
            st.info("Numele acoperirii indisponibil — defalcarea pe finanțare islamică necesită această coloană.")

    with _isl2:
        if _isl_col and _isl_col in _v_df.columns:
            _isl_df  = _v_df[_v_df[_isl_col].apply(_is_islamic)]
            _conv_df = _v_df[~_v_df[_isl_col].apply(_is_islamic)]
            _kpi_isl  = fp.pl_kpis(_isl_df,  _measure_ids, _accounts_df)
            _kpi_conv = fp.pl_kpis(_conv_df, _measure_ids, _accounts_df)

            _comp_rows = []
            for _lbl, _key in [("Venituri","revenue"),("Cheltuieli","costs"),("NII","nii"),("Profit net","net")]:
                _comp_rows.append({
                    "Indicator":          _lbl,
                    "Islamic (M)":        round(_kpi_isl[_key]  / _M, 2),
                    "Convențional (M)":   round(_kpi_conv[_key] / _M, 2),
                })
            st.dataframe(pd.DataFrame(_comp_rows), use_container_width=True, hide_index=True,
                         column_config={
                             "Islamic (M)":      st.column_config.NumberColumn("Islamic (M)",      format="%.2f"),
                             "Convențional (M)": st.column_config.NumberColumn("Convențional (M)", format="%.2f"),
                         })

    st.subheader("Analiză Bilanț")

    if "statement_type" in _v_df.columns:
        _bs_df_raw = _v_df[_v_df["statement_type"] == "BS"].copy()
    elif _bs_ids:
        _bs_df_raw = _v_df[_v_df["account_id"].isin(_bs_ids)].copy()
    else:
        _bs_df_raw = pd.DataFrame()

    if not _bs_df_raw.empty and _period_col in _bs_df_raw.columns:
        _bs_df_raw = _bs_df_raw[
            _bs_df_raw[_period_col] == _bs_df_raw[_period_col].max()
        ].copy()

    if _bs_df_raw.empty:
        st.info("Nu există conturi de bilanț (BS) în selecția curentă sau statement_type nu este disponibil.")
    else:
        _bs_total_abs = float(_bs_df_raw[_AMT].fillna(0).abs().sum())

        _bs_assets  = _bs_df_raw[_bs_df_raw[_AMT] > 0]
        _bs_liab    = _bs_df_raw[_bs_df_raw[_AMT] < 0]
        _total_assets_bs  = float(_bs_assets[_AMT].fillna(0).sum())
        _total_liab_eq_bs = float(_bs_liab[_AMT].fillna(0).abs().sum())

        _bs_k1, _bs_k2, _bs_k3, _bs_k4 = st.columns(4)
        _bs_k1.metric("Total Active (proxy)",     _fmt_m(_total_assets_bs),  help="conturi BS cu sold pozitiv")
        _bs_k2.metric("Total Pasive + Equity",    _fmt_m(_total_liab_eq_bs), help="conturi BS cu sold negativ (valoare abs)")
        _bs_k3.metric("Total Bilanț",             _fmt_m(_bs_total_abs),     help="A ≈ P + E")

        _LOAN_KW = {"loan", "credit", "imprumut", "imprumuturi", "credite", "lending", "financing", "finantare"}
        _DEP_KW  = {"deposit", "depozit", "depozite", "deposits", "saving", "economii"}

        def _kw_match(name: str, kw: set) -> bool:
            return bool(set(str(name).lower().split()) & kw)

        _loan_ids = {aid for aid, nm in _aid_to_name.items() if _kw_match(nm, _LOAN_KW)}
        _dep_ids  = {aid for aid, nm in _aid_to_name.items() if _kw_match(nm, _DEP_KW)}

        _loan_bal = float(_bs_df_raw.loc[_bs_df_raw["account_id"].isin(_loan_ids), _AMT].fillna(0).sum()) if _loan_ids else 0.0
        _dep_bal  = float(_bs_df_raw.loc[_bs_df_raw["account_id"].isin(_dep_ids),  _AMT].fillna(0).abs().sum()) if _dep_ids else 0.0
        _ldr      = _safe_div(_loan_bal, _dep_bal) * 100 if _dep_bal else None

        if _ldr is not None:
            _bs_k4.metric("Loan-to-Deposit (LDR)", f"{_ldr:.1f}%", help="Credite nete / Depozite × 100. Referință: 70–90%")

        _bs_c1, _bs_c2 = st.columns(2)
        with _bs_c1:
            if not _bs_assets.empty:
                _top_assets = _bs_assets.groupby("account_id")[_AMT].sum().nlargest(8) / _M
                if not _top_assets.empty:
                    _lbl_assets = [_aid_to_name.get(i, str(i)) for i in _top_assets.index]
                    st.plotly_chart(_hbar(_lbl_assets, _top_assets.values.tolist(),
                                         "Top 8 conturi Active (M)", color="#2980b9"), use_container_width=True)
        with _bs_c2:
            if not _bs_liab.empty:
                _top_liab = _bs_liab.groupby("account_id")[_AMT].sum().nsmallest(8).abs() / _M
                if not _top_liab.empty:
                    _lbl_liab = [_aid_to_name.get(i, str(i)) for i in _top_liab.index]
                    st.plotly_chart(_hbar(_lbl_liab, _top_liab.values.tolist(),
                                         "Top 8 conturi Pasive+Equity (M)", color="#8e44ad"), use_container_width=True)

        with st.expander("Tabel conturi bilant", expanded=False):
            _bs_tbl = _bs_df_raw.copy()
            _bs_tbl["Cod cont"]    = _bs_tbl["account_id"].map(lambda x: _aid_to_code.get(x, str(x)))
            _bs_tbl["Denumire"]    = _bs_tbl["account_id"].map(lambda x: _aid_to_name.get(x, str(x)))
            _bs_tbl["Entitate"]    = _bs_tbl["entity_id"].map(lambda x: _eid_to_name.get(x, str(x))) if "entity_id" in _bs_tbl.columns else ""
            _bs_tbl["Tip"]         = _bs_tbl[_AMT].apply(lambda v: "Activ" if v > 0 else "Pasiv/Equity")
            _bs_tbl["Valoare (M)"] = _bs_tbl[_AMT] / _M
            _bs_cols = [c for c in ["Cod cont","Denumire","Tip","Entitate","Valoare (M)"] if c in _bs_tbl.columns]
            st.dataframe(_bs_tbl[_bs_cols].sort_values("Valoare (M)", ascending=False),
                         use_container_width=True, hide_index=True,
                         column_config={"Valoare (M)": st.column_config.NumberColumn("Valoare (M)", format="%.2f")})

    st.subheader("Costuri de Personal")

    _HR_KW = {
        "salary", "salaries", "salarii", "salariu",
        "wages", "wage",
        "staff", "personnel", "personal",
        "headcount", "angajati", "angajat",
        "hr", "human resources", "resurse umane",
        "benefits", "beneficii", "benefit",
        "bonus", "bonuses", "bonusuri",
        "pension", "pensii", "pensie",
        "insurance", "asigurare", "asigurari", "social",
        "overtime", "ore suplimentare",
        "training", "formare", "dezvoltare",
        "payroll",
    }

    def _is_hr_account(aid) -> bool:
        nm = str(_aid_to_name.get(aid, "")).lower()
        words = set(_re.split(r'[\s\-_/]+', nm))
        return bool(words & _HR_KW)

    _hr_acc_ids = {aid for aid in _v_df["account_id"].unique() if _is_hr_account(aid)} if "account_id" in _v_df.columns else set()

    _pl_cst_ids_hr = (_pl_ids & _hr_acc_ids) if _pl_ids and _hr_acc_ids else _hr_acc_ids

    _hr_df = _v_df[_v_df["account_id"].isin(_pl_cst_ids_hr)] if _pl_cst_ids_hr else pd.DataFrame()

    if _hr_df.empty:
        st.info(
            "Nu au fost detectate automat conturi de personal. "
            "Detectarea se bazează pe cuvinte cheie din denumirea contului."
        )
        with st.expander("Top costuri P&L", expanded=False):
            _cst_all_ids_hr = _measure_ids.get("costs", set())
            _cst_scope_hr = _v_df[_v_df["account_id"].isin(_cst_all_ids_hr)] if _cst_all_ids_hr else _v_df[_v_df[_AMT] < 0]
            if not _cst_scope_hr.empty:
                _top_cst_hr = _cst_scope_hr.groupby("account_id")[_AMT].sum().nsmallest(15)
                _tbl_hr_manual = pd.DataFrame({
                    "Cod cont":    [_aid_to_code.get(i, "") for i in _top_cst_hr.index],
                    "Denumire":    [_aid_to_name.get(i, str(i)) for i in _top_cst_hr.index],
                    "Valoare (M)": (_top_cst_hr / _M).values,
                })
                st.dataframe(_tbl_hr_manual, use_container_width=True, hide_index=True,
                             column_config={"Valoare (M)": st.column_config.NumberColumn(format="%.2f")})
    else:
        _hr_total     = float(_hr_df[_AMT].fillna(0).sum())
        _cst_total_hr = float(
            _v_df.loc[_v_df["account_id"].isin(_measure_ids.get("costs", set())), _AMT].fillna(0).sum()
            if _measure_ids.get("costs")
            else _v_df.loc[_v_df[_AMT] < 0, _AMT].fillna(0).sum()
        )
        _hr_pct_costs = _safe_div(abs(_hr_total), abs(_cst_total_hr)) * 100 if _cst_total_hr else None
        _hr_pct_rev   = _safe_div(abs(_hr_total), _rev) * 100             if _rev != 0 else None

        _hr_k1, _hr_k2, _hr_k3, _hr_k4 = st.columns(4)
        _hr_k1.metric("Total costuri de personal", _fmt_m(abs(_hr_total)))
        _hr_k2.metric("Personal % din Total Costuri",f"{_hr_pct_costs:.1f}%" if _hr_pct_costs else "N/A", help="Referință: 40–60% din OpEx")
        _hr_k3.metric("Personal % din Venituri",    f"{_hr_pct_rev:.1f}%"   if _hr_pct_rev   else "N/A")
        _hr_k4.metric("Nr. conturi personal detect.", f"{len(_pl_cst_ids_hr)}")

        _hr_c1, _hr_c2 = st.columns(2)

        with _hr_c1:
            _hr_by_acc = _hr_df.groupby("account_id")[_AMT].sum().nsmallest(8).abs() / _M
            if not _hr_by_acc.empty:
                _lbl_hr = [_aid_to_name.get(i, str(i)) for i in _hr_by_acc.index]
                st.plotly_chart(_hbar(_lbl_hr, _hr_by_acc.values.tolist(), "Compoziție costuri de personal (M)", color="#c0392b"), use_container_width=True)

        with _hr_c2:
            if "department_id" in _hr_df.columns:
                _hr_by_dept = _hr_df.groupby("department_id")[_AMT].sum().nsmallest(8).abs() / _M
                if not _hr_by_dept.empty:
                    _lbl_hr_dept = [_did_to_name.get(d, str(d)) for d in _hr_by_dept.index]
                    st.plotly_chart(_hbar(_lbl_hr_dept, _hr_by_dept.values.tolist(), "Personal pe departament (M)", color="#e74c3c"), use_container_width=True)
            else:
                if _period_col in _hr_df.columns:
                    _hr_monthly = _hr_df.groupby(_period_col)[_AMT].sum().abs().sort_index() / _M
                    if not _hr_monthly.empty:
                        _hr_lbl = [_month_label(p) for p in _hr_monthly.index]
                        _fig_hr = go.Figure(go.Scatter(
                            x=_hr_lbl, y=_hr_monthly.values,
                            mode="lines+markers", line=dict(color="#c0392b", width=2),
                            fill="tozeroy", fillcolor="rgba(192,57,43,0.08)",
                        ))
                        _fig_hr.update_layout(yaxis_title="Cost personal (M)")
                        apply_chart_layout(_fig_hr, title="Evoluție lunară costuri de personal", height=280)
                        st.plotly_chart(_fig_hr, use_container_width=True)

        if _period_col in _hr_df.columns and "department_id" in _hr_df.columns:
            _hr_monthly_tr = _hr_df.groupby(_period_col)[_AMT].sum().abs().sort_index() / _M
            if len(_hr_monthly_tr) > 1:
                _hr_lbl_tr = [_month_label(p) for p in _hr_monthly_tr.index]
                _fig_hr_tr = go.Figure(go.Bar(
                    x=_hr_lbl_tr, y=_hr_monthly_tr.values,
                    marker_color="#e74c3c",
                    text=[f"{v:.2f}" for v in _hr_monthly_tr.values],
                    textposition="outside",
                ))
                _fig_hr_tr.add_hline(y=float(_hr_monthly_tr.mean()), line_dash="dash", line_color="#7f8c8d",
                                     annotation_text=f"Medie: {_hr_monthly_tr.mean():.2f}M",
                                     annotation_position="top right")
                _fig_hr_tr.update_layout(yaxis_title="Cost personal (M)")
                apply_chart_layout(_fig_hr_tr, title="Evoluție lunară costuri de personal", height=250)
                st.plotly_chart(_fig_hr_tr, use_container_width=True)

    st.subheader("Rată de anualizare")

    _pl_scope_rr = _v_df[_v_df["account_id"].isin(_pl_ids)] if _pl_ids else _v_df
    if _period_col in _pl_scope_rr.columns and not _pl_scope_rr.empty:
        _monthly_net_rr = (
            _pl_scope_rr.groupby(_period_col)[_AMT].sum()
        )
        _months_active = int((_monthly_net_rr != 0).sum())
        _months_active = max(_months_active, 1)

        _rr_net = (_net / _months_active) * 12
        _rr_rev = (_rev / _months_active) * 12
        _rr_cst = (_cst / _months_active) * 12

        _rr1, _rr2, _rr3, _rr4 = st.columns(4)
        _rr1.metric("Luni cu date", f"{_months_active}")
        _rr2.metric("Venituri anualizate",  _fmt_m(_rr_rev), help=f"YTD {_fmt_m(_rev)} × 12/{_months_active}")
        _rr3.metric("Cheltuieli anualizate", _fmt_m(abs(_rr_cst)), help=f"YTD {_fmt_m(abs(_cst))} × 12/{_months_active}")
        _rr4.metric("Profit net anualizat", _fmt_m(_rr_net), help=f"YTD {_fmt_m(_net)} × 12/{_months_active}")

        _rr_labels = [_month_label(p) for p in _monthly_net_rr.sort_index().index]
        _rr_vals   = (_monthly_net_rr.sort_index() / _M).tolist()
        _fig_rr = go.Figure()
        _fig_rr.add_trace(go.Bar(
            x=_rr_labels, y=_rr_vals,
            name="Valoare lunară", marker_color=CHART_POS,
        ))
        _avg_monthly = _net / _months_active / _M
        _fig_rr.add_hline(y=_avg_monthly, line_dash="dash", line_color=CHART_REF,
                           annotation_text=f"Medie lunară: {_fmt_m(_avg_monthly * _M, 1)}",
                           annotation_position="top right")
        _fig_rr.update_layout(yaxis_title="Valoare lunară (M)")
        apply_chart_layout(_fig_rr, title=f"Evoluție lunară → Ritm anualizat: {_fmt_m(_rr_net)}", height=260)
        st.plotly_chart(_fig_rr, use_container_width=True)
    else:
        _rr1, _rr2, _rr3, _rr4 = st.columns(4)
        _rr2.metric("Venituri anualizate",  _fmt_m(_rev * 12 / max(_p_to - _p_from + 1, 1)))
        _rr3.metric("Cheltuieli anualizate", _fmt_m(abs(_cst) * 12 / max(_p_to - _p_from + 1, 1)))
        _rr4.metric("Profit net anualizat", _fmt_m(_net * 12 / max(_p_to - _p_from + 1, 1)))
        st.caption("ℹ️ Ritm anualizat calculat pe intervalul de luni selectat.")

    st.subheader("Comparație an-la-an (YoY)")

    _yoy_done = False
    if _yr_int and _period_col in _v_df.columns:
        try:
            _act_all_yoy = get_actuals()
            if not _act_all_yoy.empty and "fiscal_year" in _act_all_yoy.columns:
                _prev_yr = _yr_int - 1
                _act_prev = _act_all_yoy[_act_all_yoy["fiscal_year"] == _prev_yr].copy()
                _act_prev = _filter_dim(_act_prev, "entity_id",     ent_ids)
                _act_prev = _filter_dim(_act_prev, "coverage_id",   cov_ids)
                _act_prev = _filter_dim(_act_prev, "department_id", dept_ids)
                _act_prev = _filter_dim(_act_prev, "segment_id",    seg_ids)
                _act_prev = _filter_dim(_act_prev, "product_id",    prod_ids)
                _act_prev = _filter_dim(_act_prev, "account_id",    acc_ids)

                if not _act_prev.empty:
                    _pl_curr  = _v_df[_v_df["account_id"].isin(_pl_ids)] if _pl_ids else _v_df
                    _pl_prev  = _act_prev[_act_prev["account_id"].isin(_pl_ids)] if _pl_ids else _act_prev

                    _mo_curr = _pl_curr.groupby(_period_col)[_AMT].sum()
                    _mo_prev = _pl_prev.groupby(_period_col)[_AMT].sum()

                    _mo_curr.index = _mo_curr.index.map(_period_to_month)
                    _mo_prev.index = _mo_prev.index.map(_period_to_month)

                    _common_m = sorted(set(_mo_curr.index) & set(_mo_prev.index))
                    if _common_m:
                        _curr_v = [_mo_curr.get(m, 0) / _M for m in _common_m]
                        _prev_v = [_mo_prev.get(m, 0) / _M for m in _common_m]
                        _m_lbls = [MONTH_NAMES_RO.get(m, f"L{m}") for m in _common_m]

                        _fig_yoy = go.Figure()
                        _fig_yoy.add_trace(go.Bar(
                            x=_m_lbls, y=_prev_v,
                            name=f"Actuale {_prev_yr}", marker_color=CHART_REF, opacity=0.75,
                        ))
                        _fig_yoy.add_trace(go.Scatter(
                            x=_m_lbls, y=_curr_v,
                            mode="lines+markers", name=f"{viewing_code} ({_yr_int})",
                            line=dict(color=CHART_POS, width=2),
                        ))
                        _fig_yoy.update_layout(barmode="group", yaxis_title="Valoare (M)", xaxis_title="Luna")
                        apply_chart_layout(_fig_yoy,
                                           title=f"YoY: {viewing_code} ({_yr_int}) vs Actuale ({_prev_yr})",
                                           height=310)
                        st.plotly_chart(_fig_yoy, use_container_width=True)

                        _kpi_curr_yoy = fp.pl_kpis(_pl_curr, _measure_ids, _accounts_df)
                        _kpi_prev_yoy = fp.pl_kpis(_pl_prev, _measure_ids, _accounts_df)
                        _yc1, _yc2, _yc3, _yc4 = st.columns(4)
                        for _yc, _lbl, _key in zip([_yc1,_yc2,_yc3,_yc4],
                                                    ["Venituri","Cheltuieli","NII","Profit net"],
                                                    ["revenue","costs","nii","net"]):
                            _d = fp.delta_pct(_kpi_curr_yoy[_key], _kpi_prev_yoy[_key])
                            _yc.metric(
                                f"{_lbl} YoY",
                                _fmt_m(_kpi_curr_yoy[_key]),
                                delta=f"{_d:+.1f}% vs {_prev_yr}" if _d is not None else None,
                            )
                        _yoy_done = True
                else:
                    st.info(f"Nu există date actuale pentru FY{_yr_int - 1}.")
        except Exception as _err_yoy:
            st.info(f"Comparație YoY indisponibilă: {_err_yoy}")

    if not _yoy_done and not _is_rf:
        st.info("Comparația YoY necesită date actuale (ACT) pentru anul anterior și coloana `fiscal_year`.")


with _tab_acc:
    if _is_rf:
        st.subheader(f"Acuratețea prognozei — consolidare până în luna {_lock_month}")

        _bt_mode = st.radio(
            "Mod de evaluare",
            options=["Validare perioade consolidate", "Testare predictivă forward"],
            index=0,
            horizontal=True,
            key=f"_bt_mode_{viewing_code}",
            label_visibility="collapsed",
        )
        _is_forward_mode = _bt_mode.startswith("Testare predictivă")
        _p_from = (_lock_month + 1) if _is_forward_mode else 1
        _p_to   = 12 if _is_forward_mode else _lock_month
        if _p_from > _p_to:
            st.info("Acest scenariu nu conține perioade prognozate de evaluat "
                    "(consolidarea acoperă întregul an fiscal).")
            _p_from = 1
            _p_to = _lock_month

        st.caption(
            f"Evaluarea **{viewing_code}** față de valorile realizate (ACT), lunile "
            f"{_p_from}–{_p_to} — "
            + ("perioade prognozate, necunoscute modelului la momentul generării."
               if _is_forward_mode else
               "perioade consolidate, deja închise la momentul generării prognozei.")
        )
        st.caption(
            "ℹ️ Evaluarea utilizează întotdeauna valorile realizate (ACT) drept referință, "
            "independent de scenariul selectat în antet."
        )
        try:
            _actuals_df = get_actuals()
            if _actuals_df.empty:
                st.info("Date actuale (ACT) indisponibile.")
            else:
                _act_flt = _actuals_df.copy()
                if _filter_fy and "fiscal_year" in _act_flt.columns:
                    _act_flt = _act_flt[_act_flt["fiscal_year"] == _filter_fy]
                elif _yr_int and "fiscal_year" in _act_flt.columns:
                    _act_flt = _act_flt[_act_flt["fiscal_year"] == _yr_int]

                _act_flt = _filter_dim(_act_flt, "entity_id",     ent_ids)
                _act_flt = _filter_dim(_act_flt, "coverage_id",   cov_ids)
                _act_flt = _filter_dim(_act_flt, "department_id", dept_ids)
                _act_flt = _filter_dim(_act_flt, "segment_id",    seg_ids)
                _act_flt = _filter_dim(_act_flt, "product_id",    prod_ids)
                _act_flt = _filter_dim(_act_flt, "account_id",    acc_ids)

                if _period_col in _act_flt.columns:
                    _act_flt["_m"] = _act_flt[_period_col].apply(_period_to_month)
                    _act_flt = _act_flt[_act_flt["_m"].between(_p_from, _p_to)]

                _rf_flt = _v_raw.copy()
                if _filter_fy and "fiscal_year" in _rf_flt.columns:
                    _rf_flt = _rf_flt[_rf_flt["fiscal_year"] == _filter_fy]
                elif _yr_int and "fiscal_year" in _rf_flt.columns:
                    _rf_flt = _rf_flt[_rf_flt["fiscal_year"] == _yr_int]

                _rf_flt = _filter_dim(_rf_flt, "entity_id",     ent_ids)
                _rf_flt = _filter_dim(_rf_flt, "coverage_id",   cov_ids)
                _rf_flt = _filter_dim(_rf_flt, "department_id", dept_ids)
                _rf_flt = _filter_dim(_rf_flt, "segment_id",    seg_ids)
                _rf_flt = _filter_dim(_rf_flt, "product_id",    prod_ids)
                _rf_flt = _filter_dim(_rf_flt, "account_id",    acc_ids)

                if _period_col in _rf_flt.columns:
                    _rf_flt["_m"] = _rf_flt[_period_col].apply(_period_to_month)
                    _rf_flt = _rf_flt[_rf_flt["_m"].between(_p_from, _p_to)]

                if not _act_flt.empty and not _rf_flt.empty:
                    _act_monthly = (
                        _act_flt[_act_flt["account_id"].isin(_pl_ids)].groupby(_period_col)[_AMT].sum()
                        if _pl_ids else _act_flt.groupby(_period_col)[_AMT].sum()
                    )
                    _rf_monthly  = (
                        _rf_flt[_rf_flt["account_id"].isin(_pl_ids)].groupby(_period_col)[_AMT].sum()
                        if _pl_ids else _rf_flt.groupby(_period_col)[_AMT].sum()
                    )
                    _acc_idx = _act_monthly.index.intersection(_rf_monthly.index)

                    if len(_acc_idx) > 0:
                        _acc_cmp = pd.DataFrame({
                            "ACT": _act_monthly.loc[_acc_idx],
                            "RF":  _rf_monthly.loc[_acc_idx],
                        }).fillna(0)
                        _acc_cmp["Δ (M)"] = (_acc_cmp["RF"] - _acc_cmp["ACT"]) / _M
                        _acc_cmp["Abatere %"] = _acc_cmp.apply(
                            lambda r: fp.delta_pct(r["RF"], r["ACT"]), axis=1
                        )
                        _acc_cmp["Luna"] = [_month_label(p) for p in _acc_cmp.index]
                        _acc_cmp["ACT (M)"] = _acc_cmp["ACT"] / _M
                        _acc_cmp["RF (M)"]  = _acc_cmp["RF"]  / _M

                        _non_zero = _acc_cmp[_acc_cmp["ACT"] != 0]
                        _mape = float((_non_zero["Δ (M)"].abs() / (_non_zero["ACT"].abs() / _M)).mean() * 100) if not _non_zero.empty else None
                        _rmse = float((_acc_cmp["Δ (M)"] ** 2).mean()) ** 0.5
                        _bias = float(_acc_cmp["Δ (M)"].mean())
                        _ytd_act = float(_acc_cmp["ACT"].sum())
                        _ytd_rf  = float(_acc_cmp["RF"].sum())
                        _ytd_err = fp.delta_pct(_ytd_rf, _ytd_act)

                        if _is_forward_mode:
                            _fa1, _fa2, _fa3, _fa4, _fa5 = st.columns(5)
                            _fa1.metric("Luni evaluate", f"{len(_acc_idx)}")
                            _fa2.metric("MAPE", f"{_mape:.1f}%" if _mape is not None else "N/A",
                                        help="Eroare medie % · <10% excelent, 10-20% bun, >20% slab")
                            _fa3.metric("RMSE", f"{_rmse:.1f} M",
                                        help="penalizează erorile mari (M AED)")
                            _fa4.metric("Bias", f"{_bias:+.1f} M",
                                        help="+ supraestimare · − subestimare")
                            _fa5.metric("Abatere YTD", f"{_ytd_err:+.1f}%" if _ytd_err is not None else "N/A",
                                        delta=f"{(_ytd_rf - _ytd_act) / _M:.2f} M" if _ytd_act != 0 else None)

                            if _mape is not None:
                                if _mape < 10:
                                    _verdict = ("✅ **Acuratețe excelentă** — modelul prezice cu eroare "
                                                f"medie {_mape:.1f}%, sub pragul de referință 10%.")
                                elif _mape < 20:
                                    _verdict = ("✓ **Acuratețe bună** — eroarea medie de "
                                                f"{_mape:.1f}% e în plaja acceptabilă pentru o prognoză bancară.")
                                else:
                                    _verdict = ("⚠ **Acuratețe de îmbunătățit** — eroare medie "
                                                f"{_mape:.1f}% sugerează că modelul are bias sistematic "
                                                "sau perioada conține evenimente excepționale.")
                                st.info(_verdict)
                        else:
                            _fa1, _fa2, _fa3 = st.columns(3)
                            _fa1.metric("Luni comparate", f"{len(_acc_idx)}")
                            _fa2.metric("MAPE (eroare medie %)", f"{_mape:.1f}%" if _mape is not None else "N/A",
                                        help="Mean Absolute Percentage Error per lună")
                            _fa3.metric("Abatere YTD", f"{_ytd_err:+.1f}%" if _ytd_err is not None else "N/A",
                                        delta=f"{(_ytd_rf - _ytd_act) / _M:.2f} M" if _ytd_act != 0 else None)

                        _fig_acc = go.Figure()
                        _fig_acc.add_trace(go.Bar(
                            x=_acc_cmp["Luna"], y=_acc_cmp["ACT (M)"],
                            name="Actuale (ACT)", marker_color=CHART_REF,
                        ))
                        _fig_acc.add_trace(go.Scatter(
                            x=_acc_cmp["Luna"], y=_acc_cmp["RF (M)"],
                            mode="lines+markers", name=f"Prognoză ({viewing_code})",
                            line=dict(color=CHART_NEG, width=2, dash="dot"),
                        ))
                        _fig_acc.update_layout(yaxis_title="Valoare P&L (M)", barmode="group")
                        _chart_title = (
                            f"Prognoză vs realizat — luni {_p_from}–{_p_to} ({_yr_int or viewing_code})"
                            if _is_forward_mode else
                            f"Consolidat vs realizat — luni {_p_from}–{_p_to} ({_yr_int or viewing_code})"
                        )
                        apply_chart_layout(_fig_acc, title=_chart_title, height=300)
                        st.plotly_chart(_fig_acc, use_container_width=True)

                        st.dataframe(
                            _acc_cmp[["Luna","ACT (M)","RF (M)","Δ (M)","Abatere %"]].reset_index(drop=True),
                            use_container_width=True, hide_index=True,
                            column_config={
                                "ACT (M)":    st.column_config.NumberColumn("ACT (M)",    format="%.2f"),
                                "RF (M)":     st.column_config.NumberColumn("RF (M)",     format="%.2f"),
                                "Δ (M)":      st.column_config.NumberColumn("Δ (M)",      format="%.2f"),
                                "Abatere %":  st.column_config.NumberColumn("Abatere %",  format="%.1f"),
                            },
                        )
                    else:
                        st.info("Nu există luni comune între RF și actuale pentru comparație.")
                else:
                    st.info("Date insuficiente pentru comparație RF vs Actuale (verifică filtrele sau disponibilitatea datelor ACT).")
        except Exception as _err_fa:
            st.warning(f"Eroare la încărcarea actualelor: {_err_fa}")
    else:
        st.info(
            "Testarea de acuratețe este disponibilă doar pentru scenarii RF "
            "(prognoză continuă). Selectează un scenariu RF în selectorul de sus."
        )

