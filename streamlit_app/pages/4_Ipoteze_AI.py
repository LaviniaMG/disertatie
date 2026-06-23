"""
Ipoteze AI — Full AI assistant page.
Features:
  - Parse assumptions from natural language text
  - EBITDA optimizer: "What do I need to do to reach EBITDA X?"
  - Financial Q&A: any question about the data (with streaming)
  - Voice-style chat (text-based with conversation history)
  - History of applied assumptions
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import re
import traceback
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from streamlit_app.utils.state import (
    init_session_state, get_chat_history, append_chat, clear_chat,
    set_draft_assumptions, get_draft_assumptions,
)
from streamlit_app.utils.cache import (
    get_fact_multi, get_dim_accounts, get_dim_entities,
    get_dim_departments, get_dim_coverages, build_dim_lookup,
    get_assumptions, get_dim_scenarios,
)
from streamlit_app.utils.formatters import fmt_currency, fmt_number, MONTH_NAMES_RO
from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header, kpi_card, apply_chart_layout,
    skeleton_table, fmt_fin, fmt_pct,
    C_NAVY, C_NAVY_MID, C_GOLD, C_POS, C_NEG, C_NEUTRAL, C_BORDER,
)
from ai.assumption_parser import parse_assumptions_from_text, estimate_assumption_impact, parse_rf_start_month
from ai.ebitda_optimizer import stream_ebitda_analysis, answer_financial_question
from ai.financial_qa import ask_financial_question, build_financial_context, get_quick_insights
from database.save_assumptions import save_assumptions_to_db, apply_assumption_to_draft, promote_assumption_to_finance_fact
from database.workflow import (
    log_status_change, get_current_status, get_workflow_history,
    get_workflow_history_for_scenario, STATUS_LABELS_RO, VALID_TRANSITIONS,
    can_transition, get_allowed_transitions,
)
from database.load_assumptions import load_pending_ai_assumptions
from streamlit_app.utils.workflow_helpers import is_locked, render_locked_banner

try:
    st.set_page_config(page_title="Ipoteze AI — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()

page_header("Ipoteze & Analiză AI")

_sc_col, _act_col, _spacer = st.columns([2, 1, 2])
with _sc_col:
    _all_sc = get_dim_scenarios()
    _sc_options = sorted(_all_sc["scenario_code"].dropna().tolist()) if not _all_sc.empty else []
    _sc_sel = st.selectbox(
        "Scenariu",
        options=["— selectează —"] + _sc_options,
        key="ipoteze_scenario_sel",
        label_visibility="collapsed",
    )
    active_scenario = None if _sc_sel == "— selectează —" else _sc_sel

if not active_scenario:
    st.info("Selectează un scenariu pentru a continua.")
    st.stop()

_chat_last_sc = "_chat_last_scenario"
if st.session_state.get(_chat_last_sc) != active_scenario:
    clear_chat()
    st.session_state[_chat_last_sc] = active_scenario

render_locked_banner(active_scenario)
_scenario_locked = is_locked(active_scenario)

budget_year = active_scenario.split("_")[-1] if "_" in active_scenario else "2025"
budget_code = f"BDG_{budget_year}"

with st.spinner(f"Se încarcă datele pentru scenariul **{active_scenario}**…"):
    fact_df = get_fact_multi((active_scenario,))

    account_lookup = build_dim_lookup(get_dim_accounts(),    "account_id",    "account_name")
    entity_lookup  = build_dim_lookup(get_dim_entities(),    "entity_id",     "entity_name")
    dept_lookup    = build_dim_lookup(get_dim_departments(), "department_id", "department_name")
    cov_lookup     = build_dim_lookup(get_dim_coverages(),   "coverage_id",   "coverage_name")

    _sc_fact = fact_df[fact_df["scenario_code"] == active_scenario] if not fact_df.empty else pd.DataFrame()
    _pl_fact = (
        _sc_fact[_sc_fact["statement_type"] == "PL"]
        if not _sc_fact.empty and "statement_type" in _sc_fact.columns
        else _sc_fact
    )
    if not _pl_fact.empty and "ytd_rpt_amount" in _pl_fact.columns:
        _rev_e  = float(_pl_fact[_pl_fact["ytd_rpt_amount"] > 0]["ytd_rpt_amount"].sum())
        _cost_e = abs(float(_pl_fact[_pl_fact["ytd_rpt_amount"] < 0]["ytd_rpt_amount"].sum()))
        current_ebitda = _rev_e - _cost_e
    else:
        current_ebitda = 0.0
    ebitda_data = {"current": current_ebitda, "budget": 0.0, "variance": 0.0}

_ctx_key = f"_fin_ctx_{active_scenario}"
if _ctx_key not in st.session_state:
    _act_ref  = f"ACT_{budget_year}"
    _ctx_fact = get_fact_multi(tuple(sorted({active_scenario, _act_ref, budget_code})))
    st.session_state[_ctx_key] = (
        build_financial_context(_ctx_fact, active_scenario,
                                actuals_scenario=_act_ref, budget_scenario=budget_code)
        if not _ctx_fact.empty
        else "Nu există date financiare disponibile."
    )
financial_context = st.session_state[_ctx_key]

_M = 1_000_000
_MONTH_SHORT = {m: MONTH_NAMES_RO.get(m, f"L{m}") for m in range(1, 13)}


def _fmt_m(v) -> str:
    if v is None:
        return "—"
    try:
        return fmt_fin(float(v), unit="M", decimals=2)
    except Exception:
        return "—"


_PCT_TYPES = {"growth_pct", "inflation_pct", "fx_adjustment_pct",
              "headcount_growth_pct", "yoy_pct"}


def _fmt_assumption_value(atype: str, val) -> str:
    """Afișează valoarea ipotezei corect: procentele ca „%", restul ca sumă AED.
    Fără asta, growth_pct=0.02 apărea ca „AED 0,0 M"."""
    try:
        v = float(val or 0)
    except Exception:
        return "—"
    if atype in _PCT_TYPES:
        pct = v * 100 if abs(v) < 1 else v
        return f"{pct:+.1f}%"
    return _fmt_m(v)


def _scoped_current_for(a: dict) -> float:
    """Valoarea curentă (SUM mtd) pe scope-ul EXACT al ipotezei: contul (nod→frunze)
    + dimensiuni + intervalul de perioade. Folosită pentru impact, ca să NU se mai
    folosească EBITDA-ul global triunghiular (care umfla impactul ~16×)."""
    _f = fact_df[fact_df["scenario_code"] == active_scenario] if not fact_df.empty else pd.DataFrame()
    if _f.empty or "mtd_rpt_amount" not in _f.columns:
        return current_ebitda
    _acc_ids = None
    _nm = a.get("account_code") or a.get("account_category")
    try:
        from database.hierarchy import build_hierarchy_options
        _adf, _hdf = _load_account_hier_data()
        if not _nm and a.get("account_id") and not _adf.empty:
            _r = _adf[_adf["account_id"] == int(a["account_id"])]
            if not _r.empty:
                _nm = str(_r.iloc[0]["account_name"])
        if _nm:
            for _o in build_hierarchy_options(_hdf, _adf, "account_id", "account_name", add_all=False):
                if str(_o.get("node_name")) == str(_nm) and _o.get("ids"):
                    _acc_ids = [int(x) for x in _o["ids"]]
                    break
    except Exception:
        _acc_ids = None
    if not _acc_ids and a.get("account_id"):
        _acc_ids = [int(a["account_id"])]
    if _acc_ids:
        _f = _f[_f["account_id"].isin(_acc_ids)]
    for _col, _key in [("entity_id", "entity_id"), ("department_id", "department_id"),
                       ("coverage_id", "coverage_id"), ("segment_id", "segment_id")]:
        _v = a.get(_key)
        if _v is not None and _col in _f.columns:
            _f = _f[_f[_col] == _v]
    _pf, _pt = a.get("period_from"), a.get("period_to")
    if _pf and _pt and "period_id" in _f.columns:
        _f = _f[(_f["period_id"] >= int(_pf)) & (_f["period_id"] <= int(_pt))]
    if _f.empty:
        return 0.0
    return float(_f["mtd_rpt_amount"].fillna(0).sum())


_WORKFLOW_COLORS = {
    "Draft":     ("var(--fp-bg-card)",    "var(--fp-text-secondary)", "var(--fp-border-muted)"),
    "Submitted": ("var(--fp-bg-info)",    "var(--fp-info-text)",      "var(--fp-info-border)"),
    "In Review": ("var(--fp-bg-warn)",    "var(--fp-warn-text)",      "var(--fp-warn-border)"),
    "Approved":  ("var(--fp-bg-success)", "var(--fp-pos-text)",       "var(--fp-pos-border)"),
    "Rejected":  ("var(--fp-bg-danger)",  "var(--fp-neg-text)",       "var(--fp-neg-border)"),
}

_ACTION_DEFS = {
    "Submitted": ("Trimite spre aprobare", "primary"),
    "In Review": ("Trimite la revizie",    "secondary"),
    "Approved":  ("Aprobă & Promovează",   "primary"),
    "Rejected":  ("Respinge",              "secondary"),
    "Draft":     ("Returnează la Draft",   "secondary"),
}
_ROLE_HINTS = {
    "Draft":     "Analist — revizuiește și trimite spre aprobare FP&A",
    "Submitted": "Manager FP&A — aprobă, respinge sau trimite la revizie suplimentară",
    "In Review": "Manager Senior / Controller — decizie finală de aprobare",
    "Approved":  "Controller Financiar — ipoteză aplicată în FinanceFact",
    "Rejected":  "Analist — redeschide draft-ul, modifică și retrimite",
}
_COMMENT_PLACEHOLDERS = {
    "Approved":  "Ex: Aprobat — ipoteză AI aliniată cu decizia de management din ședința bugetară.",
    "Rejected":  "Ex: Respins — ipoteză AI necesită calibrare manuală a valorilor.",
    "In Review": "Ex: Înaintat la Controller Senior pentru revizie de materialitate.",
    "Draft":     "Ex: Returnare la draft — necesită ajustare parametri.",
    "Submitted": "Ex: Trimis pentru ciclul standard de revizie FP&A.",
}


def _workflow_stepper_html(current_status: str) -> str:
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


def _render_wf_timeline_html(wf_history: "pd.DataFrame") -> str:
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


_rf_start_month: int | None = parse_rf_start_month(active_scenario)


def _nan_to_none(val):
    """Convertește NaN pandas la None."""
    try:
        import math
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
    except (TypeError, ValueError):
        pass
    return val


def _reconstruct_from_db(row) -> dict:
    """Reconstruiește dict-ul de ipoteză din rândul DB."""
    _eid  = _nan_to_none(row.get("entity_id"))
    _did  = _nan_to_none(row.get("department_id"))
    _cid  = _nan_to_none(row.get("coverage_id"))
    _sid  = _nan_to_none(row.get("segment_id"))
    _pid  = _nan_to_none(row.get("product_id"))
    _aid  = _nan_to_none(row.get("account_id"))
    return {
        "saved_id":         int(row["assumption_id"]),
        "description":      str(row.get("assumption_text") or f"Ipoteză AI #{row['assumption_id']}"),
        "assumption_type":  str(row.get("assumption_type") or "growth_pct"),
        "assumption_value": float(_nan_to_none(row.get("assumption_value")) or 0),
        "entity_id":        _eid,
        "entity_scope":     "all" if _eid is None else None,
        "coverage_id":      _cid,
        "coverage_code":    None,
        "department_id":    _did,
        "department_scope": "all" if _did is None else None,
        "segment_id":       _sid,
        "segment_code":     None,
        "product_id":       _pid,
        "product_code":     None,
        "account_id":       _aid,
        "account_code":     None,
        "fiscal_year":      _nan_to_none(row.get("fiscal_year")),
        "period_from":      _nan_to_none(row.get("period_from")),
        "period_to":        _nan_to_none(row.get("period_to")),
        "input_source":     "AI",
        "needs_review":     False,
        "_from_db":         True,
    }


def _get_db_pending(scenario_code: str) -> list[dict]:
    """Încarcă ipotezele AI cu status Draft/Pending din DB."""
    try:
        df = load_pending_ai_assumptions(scenario_code)
        if df.empty:
            return []
        return [_reconstruct_from_db(row) for _, row in df.iterrows()]
    except Exception:
        return []



def _get_coverages() -> pd.DataFrame:
    try:
        from streamlit_app.utils.cache import get_dim_coverages
        return get_dim_coverages()
    except Exception:
        return pd.DataFrame(columns=["coverage_id", "coverage_name"])


def _get_segments() -> pd.DataFrame:
    try:
        from streamlit_app.utils.cache import get_dim_segments
        return get_dim_segments()
    except Exception:
        return pd.DataFrame(columns=["segment_id", "segment_name"])


def _get_products() -> pd.DataFrame:
    try:
        from streamlit_app.utils.cache import get_dim_products
        return get_dim_products()
    except Exception:
        return pd.DataFrame(columns=["product_id", "product_name"])


def _resolve_id(df: pd.DataFrame, name_col: str, id_col: str, value: str | None) -> int | None:
    """Case-insensitive name lookup; returns int ID or None."""
    if not value or df.empty or name_col not in df.columns or id_col not in df.columns:
        return None
    val_lower = str(value).strip().lower()
    match = df[df[name_col].str.strip().str.lower() == val_lower]
    if not match.empty:
        raw = match.iloc[0][id_col]
        return int(raw) if pd.notna(raw) else None
    return None


def resolve_entity(value: str | None) -> int | None:
    if not value or str(value).strip().lower() in ("all", ""):
        return None
    return _resolve_id(get_dim_entities(), "entity_name", "entity_id", value)


def resolve_dept(value: str | None) -> int | None:
    if not value or str(value).strip().lower() in ("all", ""):
        return None
    return _resolve_id(get_dim_departments(), "department_name", "department_id", value)


def resolve_account(value: str | None) -> int | None:
    if not value:
        return None
    df = get_dim_accounts()
    for col in ("account_code", "account_name"):
        if col in df.columns:
            result = _resolve_id(df, col, "account_id", value)
            if result is not None:
                return result
    return None


def resolve_coverage(value: str | None) -> int | None:
    if not value:
        return None
    return _resolve_id(_get_coverages(), "coverage_name", "coverage_id", value)


def resolve_segment(value: str | None) -> int | None:
    if not value:
        return None
    return _resolve_id(_get_segments(), "segment_name", "segment_id", value)


def resolve_product(value: str | None) -> int | None:
    if not value:
        return None
    return _resolve_id(_get_products(), "product_name", "product_id", value)



def _entity_options() -> list[str]:
    df = get_dim_entities()
    if df.empty or "entity_name" not in df.columns:
        return []
    return sorted(df["entity_name"].dropna().tolist())


def _dept_options() -> list[str]:
    df = get_dim_departments()
    if df.empty or "department_name" not in df.columns:
        return []
    return sorted(df["department_name"].dropna().tolist())


def _account_options() -> list[str]:
    df = get_dim_accounts()
    if df.empty or "account_name" not in df.columns:
        return []
    return sorted(df["account_name"].dropna().tolist())


def _coverage_options() -> list[str]:
    df = _get_coverages()
    if df.empty or "coverage_name" not in df.columns:
        return []
    return sorted(df["coverage_name"].dropna().tolist())


def _segment_options() -> list[str]:
    df = _get_segments()
    if df.empty or "segment_name" not in df.columns:
        return []
    return sorted(df["segment_name"].dropna().tolist())


def _product_options() -> list[str]:
    df = _get_products()
    if df.empty or "product_name" not in df.columns:
        return []
    return sorted(df["product_name"].dropna().tolist())


@st.cache_data(ttl=600, show_spinner=False)
def _dim_hier_options(dim: str) -> list[dict]:
    """Opțiuni IERARHICE (cu indentare „↳") pentru o dimensiune — aceeași logică
    ca în pagina Ajustări (build_hierarchy_options / _from_raw / _from_names).
    Întoarce list[dict] cu label, node_name, ids."""
    from database.hierarchy import (
        normalize_hierarchy_df, build_hierarchy_options,
        build_hierarchy_options_from_raw, build_hierarchy_options_from_names,
    )
    from database.load_data import load_dim_hierarchy
    _cfg = {
        "entity":     (get_dim_entities(),    "entity_id",     "entity_name"),
        "coverage":   (_get_coverages(),      "coverage_id",   "coverage_name"),
        "department": (get_dim_departments(), "department_id", "department_name"),
        "account":    (get_dim_accounts(),    "account_id",    "account_name"),
        "segment":    (_get_segments(),       "segment_id",    "segment_name"),
        "product":    (_get_products(),       "product_id",    "product_name"),
    }
    df, id_col, name_col = _cfg[dim]
    _fallback = [{"label": "— toate —", "node_name": None, "ids": None}]
    if df is None or df.empty or name_col not in df.columns:
        return _fallback
    try:
        if dim == "entity":
            opts = build_hierarchy_options_from_raw(load_dim_hierarchy("entity"), df, id_col, name_col, group_level=4, add_all=True)
        elif dim in ("account", "coverage", "department"):
            opts = build_hierarchy_options(normalize_hierarchy_df(load_dim_hierarchy(dim)), df, id_col, name_col, add_all=True)
        else:
            opts = build_hierarchy_options_from_names(df, id_col, name_col, add_all=True)
        if len(opts) <= 1:
            opts = build_hierarchy_options_from_names(df, id_col, name_col, add_all=True)
    except Exception:
        opts = build_hierarchy_options_from_names(df, id_col, name_col, add_all=True)
    for o in opts:
        if o.get("node_name") is None:
            o["label"] = "— toate —"
    return opts or _fallback


def _hopt_index(opts: list[dict], cur_name: str | None) -> int:
    """Indexul opțiunii al cărei node_name == cur_name (altfel 0 = Toate)."""
    if cur_name:
        for _i, _o in enumerate(opts):
            if str(_o.get("node_name")) == str(cur_name):
                return _i
    return 0


def _id_to_name(df: pd.DataFrame, id_col: str, name_col: str, id_val) -> str | None:
    if id_val is None or df.empty or id_col not in df.columns or name_col not in df.columns:
        return None
    match = df[df[id_col] == id_val]
    if not match.empty:
        return str(match.iloc[0][name_col])
    return None


ASSUMPTION_TYPES = [
    "growth_pct", "inflation_pct", "fixed_value", "delta_value",
    "fx_adjustment_pct", "headcount_growth_pct", "ytd_target", "yoy_pct",
]


def _card_row_html(*items: tuple) -> str:
    cols = "".join(
        f'<div style="min-width:0">'
        f'<div style="font-size:0.78rem;color:var(--fp-text-muted);text-transform:uppercase;'
        f'letter-spacing:0.04em;margin-bottom:3px">{lbl}</div>'
        f'<div style="font-size:1.5rem;font-weight:600;overflow:hidden;'
        f'text-overflow:ellipsis;white-space:nowrap" title="{val}">{val}</div>'
        f'</div>'
        for lbl, val in items
    )
    n = len(items)
    return (
        f'<div style="display:grid;grid-template-columns:repeat({n},1fr);'
        f'gap:10px;padding:4px 0 6px">{cols}</div>'
    )



@st.cache_data(ttl=300, show_spinner=False)
def _load_account_hier_data() -> tuple:
    """Încarcă și cache-uiește ierarhia conturilor (TTL 5 min)."""
    try:
        from database.load_data import load_dim_accounts, load_dim_hierarchy
        from database.hierarchy import normalize_hierarchy_df
        return load_dim_accounts(), normalize_hierarchy_df(load_dim_hierarchy("account"))
    except Exception:
        return pd.DataFrame(), pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def _get_account_hierarchy_node_names() -> list[str]:
    """
    Returnează lista completă de noduri unice din DimHierarchy (account) —
    atât noduri agregate cât și frunze — sortate alfabetic.
    Folosit pentru a injecta ierarhia reală în promptul AI.
    """
    try:
        acc_df, hier_df = _load_account_hier_data()
        nodes: set[str] = set()
        if not hier_df.empty:
            if "parent_node" in hier_df.columns:
                nodes.update(hier_df["parent_node"].dropna().astype(str).tolist())
            if "child_node" in hier_df.columns:
                nodes.update(hier_df["child_node"].dropna().astype(str).tolist())
        if not acc_df.empty and "account_name" in acc_df.columns:
            nodes.update(acc_df["account_name"].dropna().astype(str).tolist())
        nodes.discard("")
        return sorted(nodes)
    except Exception:
        return []


def _fuzzy_find_hierarchy_node(term: str, hier_df: pd.DataFrame) -> str | None:
    """
    Găsește cel mai bun nod din DimHierarchy pentru un termen dat (fuzzy, case-insensitive).

    Prioritate:
      1. Match exact (case-insensitive)
      2. Termenul e conținut în denumirea nodului  — ex: "marketing" → "Marketing & Communications"
      3. Denumirea nodului e conținută în termen   — ex: "Income" în "Total Income"

    Când există mai mulți candidați la pasul 2, preferă cel mai scurt (mai general / agregat).
    """
    if hier_df.empty:
        return None

    all_nodes: list[str] = []
    for col in ("parent_node", "child_node"):
        if col in hier_df.columns:
            all_nodes += hier_df[col].dropna().astype(str).tolist()
    seen: set[str] = set()
    unique_nodes: list[str] = []
    for n in all_nodes:
        if n and n not in seen:
            seen.add(n)
            unique_nodes.append(n)

    term_lower = term.strip().lower()

    for node in unique_nodes:
        if node.strip().lower() == term_lower:
            return node

    candidates = [n for n in unique_nodes if term_lower in n.lower()]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        return min(candidates, key=len)

    candidates = [n for n in unique_nodes if n.lower() in term_lower and len(n) > 3]
    if candidates:
        return max(candidates, key=len)

    return None


def _enrich_with_account_hierarchy(assumption: dict) -> dict:
    """
    Dacă ipoteza are account_category (ex: 'Marketing') dar nu are account_id,
    caută nodul în ierarhia de conturi (fuzzy match) și adaugă [HIERNODE_ACCT:X] în
    assumption_text astfel încât breakback-ul să știe exact ce leaf-uri să modifice.
    """
    if assumption.get("account_id"):
        return assumption

    acc_name = assumption.get("account_code") or assumption.get("account_category")
    if not acc_name:
        return assumption

    direct_id = resolve_account(acc_name)
    if direct_id:
        assumption["account_id"] = direct_id
        return assumption

    try:
        from database.hierarchy import resolve_to_leaf_ids
        acc_df, hier_df = _load_account_hier_data()
        if hier_df.empty or acc_df.empty:
            return assumption

        leaf_ids = resolve_to_leaf_ids(hier_df, acc_df, acc_name, "account_id", "account_name")

        resolved_node = acc_name
        if not leaf_ids:
            matched_node = _fuzzy_find_hierarchy_node(acc_name, hier_df)
            if matched_node and matched_node != acc_name:
                leaf_ids = resolve_to_leaf_ids(hier_df, acc_df, matched_node, "account_id", "account_name")
                if leaf_ids:
                    resolved_node = matched_node

        if leaf_ids:
            base = assumption.get("description") or ""
            tag  = f" [HIERNODE_ACCT:{resolved_node}]"
            if f"HIERNODE_ACCT:{resolved_node}" not in (assumption.get("assumption_text") or ""):
                assumption["assumption_text"] = base + tag
            assumption["_resolved_acct_count"]    = len(leaf_ids)
            assumption["_resolved_via_hierarchy"] = True
            if resolved_node != acc_name:
                assumption["account_category"] = resolved_node
        else:
            assumption["needs_review"] = True
    except Exception:
        pass

    return assumption

tab_ipoteze, tab_chat, tab_ebitda, tab_headcount = st.tabs([
    "Scriere Ipoteze",
    "Chat Financiar AI",
    "EBITDA Optimizer",
    "Planificator Personal",
])

with tab_ipoteze:

    _ai_all_df = get_assumptions(active_scenario)
    ai_applied = (
        _ai_all_df[_ai_all_df["input_source"].str.upper().fillna("") == "AI"]
        if not _ai_all_df.empty and "input_source" in _ai_all_df.columns
        else pd.DataFrame()
    )

    _wf_cache_ai: dict[int, str]  = {}
    _ev_cache_ai: dict[int, dict] = {}
    _wf_hist_ai = pd.DataFrame()
    try:
        _wf_hist_ai = get_workflow_history_for_scenario(active_scenario)
        if not _wf_hist_ai.empty and "object_id" in _wf_hist_ai.columns:
            _sort_c = [c for c in ["changed_at", "object_id"] if c in _wf_hist_ai.columns]
            _latest = _wf_hist_ai.sort_values(_sort_c).groupby("object_id").last().reset_index()
            _wf_cache_ai = dict(zip(_latest["object_id"], _latest["new_status"]))
            for _, _ev_row in _latest.iterrows():
                _ev_cache_ai[int(_ev_row["object_id"])] = {
                    "status":  str(_ev_row.get("new_status", "")),
                    "by":      str(_ev_row.get("changed_by", "") or "—"),
                    "at":      str(_ev_row.get("changed_at", ""))[:16],
                    "comment": str(_ev_row.get("comment", "") or ""),
                }
    except Exception:
        pass

    if st.session_state.get("ai_review_id"):
        _ai_rid = int(st.session_state["ai_review_id"])

        _back_col, _title_col = st.columns([1, 8])
        with _back_col:
            if st.button("← Listă", key="ai_review_back", use_container_width=True):
                st.session_state.pop("ai_review_id", None)
                st.session_state.pop(f"ai_action_pending_{_ai_rid}", None)
                st.rerun()
        with _title_col:
            st.markdown(f"### Revizie Ipoteză AI — AI_{str(_ai_rid).zfill(6)}")

        _rev_row = pd.Series(dtype=object)
        if not ai_applied.empty and "assumption_id" in ai_applied.columns:
            _rm = ai_applied[ai_applied["assumption_id"] == _ai_rid]
            if not _rm.empty:
                _rev_row = _rm.iloc[0]

        if _rev_row.empty:
            st.error(f"Ipoteza #{_ai_rid} nu a fost găsită în scenariul curent.")
        else:
            try:
                _rev_wf = get_current_status("ForecastAssumption", _ai_rid) or "Draft"
            except Exception:
                _rev_wf = "Draft"

            _rev_text    = str(_rev_row.get("assumption_text") or "")
            _rev_text_cl = re.sub(r'\[HIERNODE_[A-Z]+:[^\]]+\]|\[BATCH:[A-Za-z0-9]+\]|\[BASELINE:[^\]]+\]', '',_rev_text).strip()
            _rev_atype   = str(_rev_row.get("assumption_type") or "")
            _rev_aval    = float(_rev_row.get("assumption_value", 0) or 0)
            _rev_fy      = int(_rev_row.get("fiscal_year") or budget_year)
            _rev_ent_id  = _rev_row.get("entity_id")
            _rev_dept_id = _rev_row.get("department_id")
            _rev_cov_id  = _rev_row.get("coverage_id")
            _rev_acc_id  = _rev_row.get("account_id")
            _rev_pf      = _rev_row.get("period_from")
            _rev_pt      = _rev_row.get("period_to")
            _rev_crtd    = str(_rev_row.get("created_at", ""))[:16]

            _hn_ent_m  = re.search(r'\[HIERNODE_ENT:([^\]]+)\]',  _rev_text)
            _hn_dept_m = re.search(r'\[HIERNODE_DEPT:([^\]]+)\]', _rev_text)
            _hn_cov_m  = re.search(r'\[HIERNODE_COV:([^\]]+)\]',  _rev_text)
            _hn_acc_m  = re.search(r'\[HIERNODE_ACCT:([^\]]+)\]', _rev_text)
            _rev_ent_name  = _hn_ent_m.group(1)  if _hn_ent_m  else entity_lookup.get(_rev_ent_id,  "Toate entitățile")
            _rev_dept_name = _hn_dept_m.group(1) if _hn_dept_m else dept_lookup.get(_rev_dept_id,   "Toate centrele de cost")
            _rev_cov_name  = _hn_cov_m.group(1)  if _hn_cov_m  else cov_lookup.get(_rev_cov_id,     "Toate acoperirile")
            _rev_acc_name  = _hn_acc_m.group(1)  if _hn_acc_m  else account_lookup.get(_rev_acc_id, "Toate conturile")

            _rev_horizon = (
                f"{_MONTH_SHORT.get(int(_rev_pf), 'P'+str(_rev_pf))}–"
                f"{_MONTH_SHORT.get(int(_rev_pt), 'P'+str(_rev_pt))} {_rev_fy}"
                if (_rev_pf and _rev_pt) else f"FY {_rev_fy}"
            )
            _rev_aval_disp = _fmt_assumption_value(_rev_atype, _rev_aval)

            try:
                _rev_wf_hist = get_workflow_history("ForecastAssumption", _ai_rid)
            except Exception:
                _rev_wf_hist = pd.DataFrame()

            with st.container(border=True):
                _hc1, _hc2 = st.columns([1, 2])
                with _hc1:
                    st.markdown(f"**AI_{str(_ai_rid).zfill(6)}**")
                    _rev_wf_bg, _rev_wf_txt, _rev_wf_brd = _WORKFLOW_COLORS.get(_rev_wf, _WORKFLOW_COLORS["Draft"])
                    st.markdown(
                        f'<span style="background:{_rev_wf_bg};color:{_rev_wf_txt};'
                        f'border:1px solid {_rev_wf_brd};border-radius:10px;padding:2px 10px;'
                        f'font-size:0.75rem;font-weight:700">'
                        f'{STATUS_LABELS_RO.get(_rev_wf, _rev_wf)}</span>',
                        unsafe_allow_html=True,
                    )
                with _hc2:
                    st.markdown(_card_row_html(
                        ("Scenariu", active_scenario),
                        ("Orizont planificare", _rev_horizon),
                        ("An fiscal", f"FY {_rev_fy}"),
                    ), unsafe_allow_html=True)
                    st.markdown(_card_row_html(
                        ("Tip ipoteză", _rev_atype or "—"),
                        ("Valoare", _rev_aval_disp),
                        ("Creat la", _rev_crtd),
                    ), unsafe_allow_html=True)

            _rev_left, _rev_right = st.columns([3, 2], gap="large")

            with _rev_left:
                st.caption("Scop ipoteză")
                with st.container(border=True):
                    st.markdown(_card_row_html(
                        ("Entitate", _rev_ent_name),
                        ("Centru de cost", _rev_dept_name),
                        ("Acoperire", _rev_cov_name),
                        ("Linie bugetară", _rev_acc_name),
                    ), unsafe_allow_html=True)
                    st.markdown(_card_row_html(
                        ("Scenariu", active_scenario),
                        ("Orizont planificare", _rev_horizon),
                    ), unsafe_allow_html=True)

                _rev_broad = (
                    (_rev_ent_id  is None and not _hn_ent_m)  or
                    (_rev_dept_id is None and not _hn_dept_m) or
                    (_rev_cov_id  is None and not _hn_cov_m)  or
                    (_rev_acc_id  is None and not _hn_acc_m)
                )
                if _rev_broad:
                    st.warning("Această ipoteză afectează multiple noduri de planificare.")

                st.caption("Text ipoteză (original AI)")
                with st.container(border=True):
                    st.markdown(f"_{_rev_text_cl or '(nicio descriere)'}_")

            with _rev_right:
                st.caption("Detalii valoare")
                _fkc1, _fkc2 = st.columns(2)
                with _fkc1:
                    kpi_card("Valoare ipoteză", _rev_aval_disp, accent="gold")
                with _fkc2:
                    kpi_card("Tip calcul", _rev_atype or "—")

                st.caption("Istoric workflow")
                st.markdown(_render_wf_timeline_html(_rev_wf_hist), unsafe_allow_html=True)

            st.markdown("---")
            _rev_allowed = get_allowed_transitions(_rev_wf, object_type="ForecastAssumption")
            st.info(f"**Rol recomandat:** {_ROLE_HINTS.get(_rev_wf, '')}")
            st.markdown(_workflow_stepper_html(_rev_wf), unsafe_allow_html=True)

            _ai_action_key  = f"ai_action_pending_{_ai_rid}"
            _ai_pending_tgt = st.session_state.get(_ai_action_key)

            if _ai_pending_tgt:
                _pend_lbl = _ACTION_DEFS.get(_ai_pending_tgt, (f"→ {_ai_pending_tgt}", "secondary"))[0]
                st.warning(
                    f"**{_pend_lbl} — Comentariu Aprobare Necesar**\n\n"
                    f"Tranziție către **{STATUS_LABELS_RO.get(_ai_pending_tgt, _ai_pending_tgt)}**. "
                    f"Un comentariu este obligatoriu pentru jurnalul de audit și guvernanță."
                )
                _cmt_key_rev = f"ai_comment_rev_{_ai_rid}_{_ai_pending_tgt}"
                _rev_comment = st.text_area(
                    "Comentariu aprobare (obligatoriu — min. 10 caractere)",
                    key=_cmt_key_rev,
                    placeholder=_COMMENT_PLACEHOLDERS.get(_ai_pending_tgt, ""),
                    height=90,
                )
                _rev_cmt_ok = len((_rev_comment or "").strip()) >= 10

                _cf_c1, _cf_c2, _cf_c3 = st.columns([3, 1, 1])
                with _cf_c2:
                    _rev_confirm = st.button(
                        "Confirmă", type="primary", use_container_width=True,
                        key=f"ai_rev_confirm_{_ai_rid}_{_ai_pending_tgt}",
                        disabled=not _rev_cmt_ok,
                    )
                with _cf_c3:
                    if st.button("✕ Anulează", key=f"ai_rev_cancel_{_ai_rid}", use_container_width=True):
                        st.session_state.pop(_ai_action_key, None)
                        st.rerun()

                if _rev_confirm and _rev_cmt_ok:
                    if not can_transition(_rev_wf, _ai_pending_tgt, object_type="ForecastAssumption"):
                        st.error(
                            f"Tranziție invalidă: {STATUS_LABELS_RO.get(_rev_wf, _rev_wf)} → "
                            f"{STATUS_LABELS_RO.get(_ai_pending_tgt, _ai_pending_tgt)}. "
                            f"Statusul curent s-a schimbat — reîncarcă pagina.",
                        )
                        st.session_state.pop(_ai_action_key, None)
                    else:
                        try:
                            log_status_change(
                                "ForecastAssumption", _ai_rid, _rev_wf, _ai_pending_tgt,
                                _rev_comment.strip(),
                            )
                            st.success(f"Status → {STATUS_LABELS_RO.get(_ai_pending_tgt, _ai_pending_tgt)}")

                            if _ai_pending_tgt == "Approved":
                                try:
                                    from database.save_assumptions import find_batch_siblings
                                    _sibs = find_batch_siblings(_ai_rid)
                                    _n_upd = 0
                                    _promo_errs: list[str] = []
                                    for _sib in _sibs:
                                        try:
                                            _sr = promote_assumption_to_finance_fact(_sib)
                                            _n_upd += _sr.get("n_rows_updated", 0)
                                        except Exception as _se:
                                            _promo_errs.append(f"#{_sib}: {_se}")
                                    st.success(
                                        f"Ipoteză aplicată în FinanceFact — {_n_upd} rânduri"
                                        + (f" ({len(_sibs)} ani fiscali)" if len(_sibs) > 1 else "")
                                        + ". Vizibilă în Dashboard."
                                    )
                                    for _pe in _promo_errs:
                                        st.warning(f"Promovare parțial eșuată — {_pe}")
                                    try:
                                        from database.save_assumptions import _load_assumption_by_id
                                        from database.connection import get_connection as _gc
                                        _ass = _load_assumption_by_id(_ai_rid)
                                        if _ass:
                                            _cc = _gc()
                                            _cc.cursor().execute(
                                                """UPDATE dbo.ForecastRun
                                                      SET status = 'published', published_at = GETDATE()
                                                    WHERE write_mode = 'MANUAL_ADJ'
                                                      AND status = 'pending'
                                                      AND scenario_code = ?""",
                                                _ass["scenario_code"],
                                            )
                                            _cc.commit()
                                            _cc.close()
                                    except Exception:
                                        pass
                                except Exception as _pe:
                                    st.warning(
                                        f"Statusul a fost actualizat, dar promovarea în FinanceFact a eșuat: {_pe}"
                                    )

                            st.session_state.pop(_ai_action_key, None)
                            st.cache_data.clear()
                            st.rerun()
                        except Exception as _wfe:
                            st.error(f"Eroare workflow: {_wfe}")
            else:
                if not _rev_allowed:
                    st.info(f"Status final: **{STATUS_LABELS_RO.get(_rev_wf, _rev_wf)}** — nicio tranziție disponibilă.")
                else:
                    _act_cols = st.columns(min(len(_rev_allowed), 4))
                    for _bi, _target in enumerate(_rev_allowed):
                        _albl, _abtn_type = _ACTION_DEFS.get(_target, (f"→ {_target}", "secondary"))
                        with _act_cols[_bi]:
                            if st.button(
                                _albl, key=f"ai_rev_wf_{_ai_rid}_{_target}",
                                use_container_width=True, type=_abtn_type,
                            ):
                                st.session_state[_ai_action_key] = _target
                                st.rerun()

    else:
        section_header("Scriere ipoteze")

        assumption_text = st.text_area(
            "Descrie ipotezele în limbaj natural",
            height=120,
            placeholder=(
                "Exemplu:\n"
                "Aplică inflație de 3% pentru toate conturile din OPEX din Ian 2026\n"
                "Pentru costurile salariale aplică o creștere de 2.5% în H2 2025\n"
                "Setează costul cu marketing la 200k pentru Octombrie"
            ),
            key="assumption_text_input",
        )

        parse_clicked = st.button("Parsează", type="primary")

        if parse_clicked and assumption_text.strip():
            with st.status("Se procesează ipotezele...", expanded=True) as _parse_status:
                st.write("AI parsează...")
                try:
                    _hier_nodes = _get_account_hierarchy_node_names()
                    parsed = parse_assumptions_from_text(
                        text=assumption_text,
                        scenario_code=active_scenario,
                        active_year=int(budget_year),
                        rf_start_month=_rf_start_month,
                        account_hierarchy_nodes=_hier_nodes or None,
                    )
                    st.write("Se rezolvă dimensiunile...")
                    parsed = [_enrich_with_account_hierarchy(a) for a in parsed]
                    _existing_unsaved = [a for a in get_draft_assumptions() if not a.get("saved_id")]
                    set_draft_assumptions(_existing_unsaved + parsed)
                    _parse_status.update(label="Ipoteze parsate cu succes!", state="complete")
                except Exception as _parse_err:
                    _parse_status.update(label=f"Eroare: {_parse_err}", state="error")

        _unsaved = [a for a in get_draft_assumptions() if not a.get("saved_id") and not a.get("rejected", False)]

        if _unsaved:
            st.markdown("---")
            section_header("Revizuire — ipoteze parsate")

            any_needs_review = any(a.get("needs_review") for a in _unsaved)
            if any_needs_review:
                st.warning(
                    "Verifică fiecare ipoteză înainte de salvare. "
                    "AI-ul poate interpreta greșit contextul dimensional dacă textul e ambiguu."
                )

            for i, assumption in enumerate(_unsaved):
                if "error" in assumption:
                    st.error(f"Eroare la parsare: {assumption['error']}")
                    continue

                _is_editing = st.session_state.get(f"editing_{i}", False)

                with st.expander(
                    f"**{assumption.get('description', f'Ipoteză {i+1}')}** "
                    f"{'— necesită revizuire' if assumption.get('needs_review') else '— ok'}",
                    expanded=True,
                ):
                    if _is_editing:
                        st.markdown("##### Editare ipoteză")
                        _ent_h  = _dim_hier_options("entity")
                        _cov_h  = _dim_hier_options("coverage")
                        _dept_h = _dim_hier_options("department")
                        _seg_h  = _dim_hier_options("segment")
                        _prod_h = _dim_hier_options("product")
                        _acc_h  = _dim_hier_options("account")

                        def _cur_name(idkey, scopekey, df, idcol, namecol):
                            if assumption.get(idkey):
                                return _id_to_name(df, idcol, namecol, assumption[idkey])
                            _s = assumption.get(scopekey)
                            return _s if (_s and str(_s).lower() not in ("all", "none", "")) else None

                        _ent_idx  = _hopt_index(_ent_h,  _cur_name("entity_id", "entity_scope", get_dim_entities(), "entity_id", "entity_name"))
                        _cov_idx  = _hopt_index(_cov_h,  _cur_name("coverage_id", "coverage_code", _get_coverages(), "coverage_id", "coverage_name"))
                        _dept_idx = _hopt_index(_dept_h, _cur_name("department_id", "department_scope", get_dim_departments(), "department_id", "department_name"))
                        _seg_idx  = _hopt_index(_seg_h,  _cur_name("segment_id", "segment_code", _get_segments(), "segment_id", "segment_name"))
                        _prod_idx = _hopt_index(_prod_h, _cur_name("product_id", "product_code", _get_products(), "product_id", "product_name"))
                        _acc_idx  = _hopt_index(_acc_h,  _cur_name("account_id", "account_code", get_dim_accounts(), "account_id", "account_name"))

                        _atype_idx = ASSUMPTION_TYPES.index(assumption.get("assumption_type", "growth_pct")) if assumption.get("assumption_type") in ASSUMPTION_TYPES else 0

                        def _hsel(label, opts, idx, key):
                            _lbls = [o["label"] for o in opts]
                            _chosen = st.selectbox(label, _lbls, index=min(idx, len(_lbls) - 1), key=key)
                            return next((o for o in opts if o["label"] == _chosen), opts[0])

                        _edit_c1, _edit_c2, _edit_c3 = st.columns(3)
                        with _edit_c1:
                            _o_ent = _hsel("Entitate", _ent_h, _ent_idx, f"edit_entity_h_{i}")
                            _o_cov = _hsel("Coverage", _cov_h, _cov_idx, f"edit_coverage_h_{i}")
                        with _edit_c2:
                            _o_dept = _hsel("Centru cost", _dept_h, _dept_idx, f"edit_dept_h_{i}")
                            _o_seg  = _hsel("Segment", _seg_h, _seg_idx, f"edit_segment_h_{i}")
                        with _edit_c3:
                            _o_prod = _hsel("Produs", _prod_h, _prod_idx, f"edit_product_h_{i}")
                            _o_acc  = _hsel("Linie bugetară (cont)", _acc_h, _acc_idx, f"edit_account_h_{i}")

                        _edit_v1, _edit_v2 = st.columns(2)
                        with _edit_v1:
                            _sel_atype = st.selectbox("Tip ipoteză", options=ASSUMPTION_TYPES, index=_atype_idx, key=f"edit_atype_{i}")
                            _sel_value = st.number_input("Valoare", value=float(assumption.get("assumption_value", 0)), format="%.6f", key=f"edit_value_{i}")
                        with _edit_v2:
                            _sel_pf = st.number_input("Perioadă de la (1-12)", min_value=1, max_value=12, value=int(assumption.get("period_from") or 1), key=f"edit_pf_{i}")
                            _sel_pt = st.number_input("Perioadă până la (1-12)", min_value=1, max_value=12, value=int(assumption.get("period_to") or 12), key=f"edit_pt_{i}")

                        if st.button("Salvează modificările", key=f"save_edit_{i}", type="primary"):
                            def _apply_scope(opt, idkey, scopekey):
                                _ids = opt.get("ids")
                                _node = opt.get("node_name")
                                assumption[idkey]    = int(_ids[0]) if (_ids and len(_ids) == 1) else None
                                assumption[scopekey] = _node if _node else ("all" if scopekey.endswith("_scope") else None)

                            _apply_scope(_o_ent,  "entity_id",     "entity_scope")
                            _apply_scope(_o_cov,  "coverage_id",   "coverage_code")
                            _apply_scope(_o_dept, "department_id", "department_scope")
                            _apply_scope(_o_seg,  "segment_id",    "segment_code")
                            _apply_scope(_o_prod, "product_id",    "product_code")
                            _acc_ids  = _o_acc.get("ids")
                            _acc_node = _o_acc.get("node_name")
                            assumption["account_id"]       = int(_acc_ids[0]) if (_acc_ids and len(_acc_ids) == 1) else None
                            assumption["account_code"]     = _acc_node
                            assumption["account_category"] = _acc_node
                            assumption["assumption_type"] = _sel_atype
                            assumption["assumption_value"]= _sel_value
                            assumption["period_from"]     = _sel_pf
                            assumption["period_to"]       = _sel_pt
                            try:
                                _enrich_with_account_hierarchy(assumption)
                            except Exception:
                                pass
                            st.session_state[f"editing_{i}"] = False
                            set_draft_assumptions(_unsaved)
                            st.rerun()
                    else:
                        def _dim_label(value, id_val=None) -> str:
                            if id_val is not None:
                                return str(value) if value else str(id_val)
                            v = value
                            if not v or str(v).strip().lower() in ("all", "none", ""):
                                return "Toate — AI a presupus"
                            return str(v)

                        _dcol1, _dcol2, _dcol3 = st.columns(3)
                        with _dcol1:
                            st.markdown(f"**Tip:** {assumption.get('assumption_type', 'N/A')}")
                            st.markdown(f"**Valoare:** {_fmt_assumption_value(assumption.get('assumption_type', ''), assumption.get('assumption_value', 0))}")
                            st.markdown(f"**Entitate:** {_dim_label(assumption.get('entity_scope'), assumption.get('entity_id'))}")
                        with _dcol2:
                            st.markdown(f"**Centru de cost:** {_dim_label(assumption.get('department_scope'), assumption.get('department_id'))}")
                            st.markdown(f"**Coverage:** {_dim_label(assumption.get('coverage_code'), assumption.get('coverage_id'))}")
                            st.markdown(f"**Segment:** {_dim_label(assumption.get('segment_code'), assumption.get('segment_id'))}")
                        with _dcol3:
                            _acc_val = assumption.get('account_code') or assumption.get('account_category')
                            st.markdown(f"**Cont:** {_dim_label(_acc_val, assumption.get('account_id'))}")
                            st.markdown(f"**An fiscal:** {assumption.get('fiscal_year', budget_year)}")
                            pf = assumption.get('period_from', '')
                            pt = assumption.get('period_to', '')
                            period_str = f"P{pf}–P{pt}" if pf and pt and pf != pt else (f"P{pf}" if pf else "Tot anul")
                            st.markdown(f"**Perioadă:** {period_str}")

                        impact = estimate_assumption_impact(assumption, _scoped_current_for(assumption))
                        if impact is not None:
                            impact_color = "green" if impact > 0 else "red"
                            st.markdown(f"**Impact estimat:** :{impact_color}[{_fmt_m(impact)}] &nbsp; `{active_scenario}`")

                        btn_cols = st.columns(3)
                        with btn_cols[0]:
                            if st.button(
                                "Salvează Draft", key=f"apply_{i}", type="primary",
                                disabled=_scenario_locked,
                                help="Scenariul este blocat." if _scenario_locked else None,
                            ):
                                try:
                                    row = {
                                        "scenario_code":    active_scenario,
                                        "entity_id":        assumption.get("entity_id") or resolve_entity(assumption.get("entity_scope")),
                                        "coverage_id":      assumption.get("coverage_id") or resolve_coverage(assumption.get("coverage_code")),
                                        "department_id":    assumption.get("department_id") or resolve_dept(assumption.get("department_scope")),
                                        "segment_id":       assumption.get("segment_id") or resolve_segment(assumption.get("segment_code")),
                                        "product_id":       assumption.get("product_id") or resolve_product(assumption.get("product_code")),
                                        "account_id":       assumption.get("account_id") or resolve_account(assumption.get("account_code") or assumption.get("account_category")),
                                        "fiscal_year":      assumption.get("fiscal_year"),
                                        "period_from":      assumption.get("period_from"),
                                        "period_to":        assumption.get("period_to"),
                                        "assumption_type":  assumption.get("assumption_type", "growth_pct"),
                                        "assumption_value": float(assumption.get("assumption_value", 0)),
                                        "input_source":     "AI",
                                        "assumption_text":  assumption.get("assumption_text") or assumption.get("description", ""),
                                        "priority_order":   1,
                                        "is_active":        1,
                                        "status":           "draft",
                                    }
                                    _ids = save_assumptions_to_db(pd.DataFrame([row]))
                                    _aid = _ids[0] if _ids else None
                                    if _aid:
                                        try:
                                            log_status_change("ForecastAssumption", _aid, None, "Draft", "Ipoteză AI salvată")
                                        except Exception:
                                            pass
                                        try:
                                            apply_assumption_to_draft(_aid)
                                        except Exception as _dr_err:
                                            st.warning(f"Salvat în DB dar eroare la draft: {_dr_err}")
                                    set_draft_assumptions([a for a in _unsaved if a is not assumption])
                                    st.success(f"Ipoteză salvată ca **Draft** (#{_aid}) — aprobă din Registru.")
                                    st.cache_data.clear()
                                    st.rerun()
                                except Exception:
                                    st.error(f"Eroare la salvare:\n\n```\n{traceback.format_exc()}\n```")

                        with btn_cols[1]:
                            if st.button("Editează", key=f"edit_{i}"):
                                st.session_state[f"editing_{i}"] = True
                                st.rerun()
                        with btn_cols[2]:
                            if st.button("Respinge", key=f"reject_{i}"):
                                set_draft_assumptions([a for a in _unsaved if a is not assumption])
                                st.rerun()

        st.markdown("---")
        section_header(f"Registru ipoteze AI — {active_scenario}")

        if ai_applied.empty:
            skeleton_table(["ID", "Tip", "Valoare", "Status"])
            st.caption("Nu există ipoteze AI pentru acest scenariu.")
        else:
            _bulk_c1, _bulk_c2, _bulk_c3 = st.columns([3, 1, 1])
            with _bulk_c1:
                st.info("**Trimite toate Draft-urile** — Draft-urile devin read-only până la finalizarea reviziei.")
            with _bulk_c2:
                _submit_all_ai = st.button("Trimite toate Draft-urile", key="ai_submit_all", use_container_width=True)
            with _bulk_c3:
                st.download_button(
                    "Export CSV",
                    ai_applied.to_csv(index=False).encode("utf-8"),
                    file_name=f"ipoteze_ai_{active_scenario}.csv",
                    mime="text/csv", use_container_width=True, key="ai_export_csv",
                )

            if _submit_all_ai:
                _submitted_n = 0
                with st.spinner("Se trimit ipotezele spre aprobare..."):
                    for _, _a in ai_applied.iterrows():
                        _aid_b = _a.get("assumption_id")
                        if _aid_b:
                            _wfs_b = get_current_status("ForecastAssumption", int(_aid_b)) or "Draft"
                            if _wfs_b == "Draft":
                                log_status_change("ForecastAssumption", int(_aid_b), "Draft", "Submitted", "Trimitere bulk")
                                _submitted_n += 1
                if _submitted_n:
                    st.success(f"{_submitted_n} ipoteze trimise spre aprobare.")
                    st.cache_data.clear()
                    st.rerun()
                else:
                    st.info("Nu există ipoteze în Draft.")

            _sf_c1, _sf_c2 = st.columns([2, 5])
            with _sf_c1:
                _ai_sf = st.selectbox(
                    "Filtrează după status",
                    ["Toate", "Draft", "Submitted", "In Review", "Approved", "Rejected"],
                    key="ai_status_filter",
                    format_func=lambda s: "Toate" if s == "Toate" else STATUS_LABELS_RO.get(s, s),
                )

            _ai_shown = 0
            for _, _a in ai_applied.sort_values("created_at", ascending=False).head(50).iterrows():
                _aid   = _a.get("assumption_id")
                _atext = str(_a.get("assumption_text") or "")
                _aval  = float(_a.get("assumption_value", 0) or 0)
                _fy    = int(_a.get("fiscal_year") or 0)
                _pf    = _a.get("period_from")
                _pt    = _a.get("period_to")
                _atype = str(_a.get("assumption_type") or "")
                _crtd  = str(_a.get("created_at", ""))[:16]

                _wf = "Draft"
                _ev: dict = {}
                if _aid:
                    _wf = _wf_cache_ai.get(int(_aid), "Draft")
                    _ev = _ev_cache_ai.get(int(_aid), {})

                if _ai_sf != "Toate" and _wf != _ai_sf:
                    continue

                _ai_shown += 1

                _hn_ent  = re.search(r'\[HIERNODE_ENT:([^\]]+)\]',  _atext)
                _hn_dept = re.search(r'\[HIERNODE_DEPT:([^\]]+)\]', _atext)
                _hn_cov  = re.search(r'\[HIERNODE_COV:([^\]]+)\]',  _atext)
                _hn_acc  = re.search(r'\[HIERNODE_ACCT:([^\]]+)\]', _atext)
                _ent_n   = _hn_ent.group(1)  if _hn_ent  else entity_lookup.get(_a.get("entity_id"),     "Toate entitățile")
                _dept_n  = _hn_dept.group(1) if _hn_dept else dept_lookup.get(_a.get("department_id"),   "Toate CC")
                _cov_n   = _hn_cov.group(1)  if _hn_cov  else cov_lookup.get(_a.get("coverage_id"),      "Toate acop.")
                _acc_n   = _hn_acc.group(1)  if _hn_acc  else account_lookup.get(_a.get("account_id"),   "Toate conturile")

                _period_s = (
                    f"{_MONTH_SHORT.get(int(_pf), f'P{_pf}')}–{_MONTH_SHORT.get(int(_pt), f'P{_pt}')}"
                    if (_pf and _pt and _pf != _pt)
                    else (f"{_MONTH_SHORT.get(int(_pf), f'P{_pf}')}" if _pf else "Toate lunile")
                )
                _aval_disp = _fmt_assumption_value(_atype, _aval)

                _wf_bg, _wf_txt, _wf_brd = _WORKFLOW_COLORS.get(_wf, _WORKFLOW_COLORS["Draft"])
                _aid_str = str(int(_aid)).zfill(6) if _aid else "—"

                with st.container(border=True):
                    _hdr_l, _hdr_r = st.columns([5, 2])
                    with _hdr_l:
                        st.markdown(f"**AI_{_aid_str}** &nbsp;·&nbsp; Ipoteză AI", unsafe_allow_html=True)
                    with _hdr_r:
                        st.markdown(
                            f'<div style="text-align:right">'
                            f'<span style="background:{_wf_bg};color:{_wf_txt};border:1px solid {_wf_brd};'
                            f'border-radius:10px;padding:4px 14px;font-size:1.2rem;font-weight:700">'
                            f'{STATUS_LABELS_RO.get(_wf, _wf)}</span></div>',
                            unsafe_allow_html=True,
                        )

                    st.markdown(_card_row_html(
                        ("Entitate", _ent_n), ("Centru de cost", _dept_n),
                        ("Acoperire", _cov_n), ("Linie bugetară", _acc_n),
                    ), unsafe_allow_html=True)

                    st.markdown(_card_row_html(
                        ("Valoare", _aval_disp), ("Tip", _atype or "—"),
                        ("An fiscal", f"FY {_fy}" if _fy else "—"), ("Perioadă", _period_s),
                    ), unsafe_allow_html=True)

                    _atext_clean = re.sub(r'\[HIERNODE_[A-Z]+:[^\]]+\]|\[BATCH:[A-Za-z0-9]+\]|\[BASELINE:[^\]]+\]', '',_atext).strip()
                    if _atext_clean:
                        st.caption(f"_{_atext_clean[:180]}{'…' if len(_atext_clean) > 180 else ''}_")

                    _foot_l, _foot_r = st.columns([5, 1])
                    with _foot_l:
                        if _ev:
                            _ev_s   = STATUS_LABELS_RO.get(_ev["status"], _ev["status"])
                            _ev_cmt = f' — „{_ev["comment"][:80]}"' if _ev.get("comment") else ""
                            st.caption(f"Ultimul eveniment: **{_ev_s}** de {_ev['by']} la {_ev['at']}{_ev_cmt}")
                        else:
                            st.caption(f"Creat la {_crtd}")
                    with _foot_r:
                        if _aid and st.button(
                            "Revizuire →",
                            key=f"ai_open_review_{_aid}",
                            use_container_width=True,
                            type="primary",
                        ):
                            st.session_state["ai_review_id"] = int(_aid)
                            st.rerun()

            if _ai_shown == 0:
                st.info(
                    f"Nu există ipoteze AI cu status «{STATUS_LABELS_RO.get(_ai_sf, _ai_sf)}» "
                    f"pentru scenariul {active_scenario}."
                )



with tab_chat:
    section_header("Conversație financiară AI")
    st.caption(
        "Întreabă orice despre datele financiare: abateri, trenduri, KPI-uri, "
        "sau ce trebuie să faci pentru a atinge un anumit target."
    )

    if st.button("Generează insight-uri rapide"):
        with st.spinner("AI analizează datele..."):
            try:
                insights = get_quick_insights(financial_context, active_scenario)
                append_chat("assistant", insights)
            except Exception as e:
                st.error(f"Eroare AI: {e}")

    chat_history = get_chat_history()
    for msg in chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input(
        "Întreabă ceva... (ex: 'Dacă vreau EBITDA de 10M, ce trebuie să fac?')"
    )

    if user_input:
        append_chat("user", user_input)
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            try:
                stream = ask_financial_question(
                    question=user_input,
                    financial_context=financial_context,
                    history=chat_history[:-1],
                )
                for chunk in stream:
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                response_placeholder.markdown(full_response)
                append_chat("assistant", full_response)
            except Exception as e:
                err_msg = f"Eroare la conectarea cu AI: {str(e)}"
                response_placeholder.error(err_msg)
                append_chat("assistant", err_msg)

    st.markdown("---")
    st.caption("Întrebări sugerate:")
    sugg_cols = st.columns(3)
    suggested = [
        "Care sunt cele mai mari abateri față de plan?",
        "Ce conduce creșterea costurilor în Marketing?",
        "Cum stăm față de aceeași perioadă din anul trecut?",
        "Care e cel mai profitabil segment/entitate?",
        "Dacă vreau EBITDA cu 10% mai mare, ce trebuie să fac?",
        "Care conturi au cele mai mari riscuri (low confidence)?",
    ]
    for i, q in enumerate(suggested):
        with sugg_cols[i % 3]:
            if st.button(q, key=f"sugg_{i}", use_container_width=True):
                append_chat("user", q)
                with st.chat_message("assistant"):
                    response_placeholder = st.empty()
                    full_response = ""
                    try:
                        stream = ask_financial_question(
                            question=q,
                            financial_context=financial_context,
                            history=get_chat_history()[:-1],
                        )
                        for chunk in stream:
                            full_response += chunk
                            response_placeholder.markdown(full_response + "▌")
                        response_placeholder.markdown(full_response)
                        append_chat("assistant", full_response)
                        st.rerun()
                    except Exception as e:
                        response_placeholder.error(str(e))


with tab_ebitda:
    section_header("EBITDA Optimizer")
    st.caption(
        "Spune-i AI-ului ce target de EBITDA vrei să atingi și îți va oferi "
        "recomandări specifice și cuantificate pentru a închide gap-ul."
    )

    ebitda_cols = st.columns(3)
    with ebitda_cols[0]:
        st.metric("EBITDA curent (prognoză)", fmt_fin(current_ebitda))
    with ebitda_cols[1]:
        ebitda_target = st.number_input(
            "Target EBITDA",
            value=float(round(current_ebitda * 1.1)),
            step=100_000.0,
            format="%.0f",
            key="ebitda_target",
        )
    with ebitda_cols[2]:
        gap = ebitda_target - current_ebitda
        gap_pct = (gap / abs(current_ebitda) * 100) if current_ebitda != 0 else 0
        st.metric("GAP de închis", fmt_fin(gap), delta=f"{gap_pct:+.1f}%")

    additional_context = st.text_area(
        "Context suplimentar (opțional)",
        height=80,
        placeholder="Ex: suntem în Q3, avem o campanie nouă în H2, bugetul HR este fix...",
        key="ebitda_context",
    )

    if st.button("Analizează și recomandă", type="primary", use_container_width=False):
        _ebitda_fact = get_fact_multi(tuple({active_scenario, budget_code}))
        fc_pl = _ebitda_fact[_ebitda_fact["scenario_code"] == active_scenario] if not _ebitda_fact.empty else pd.DataFrame()
        bdg_pl = _ebitda_fact[_ebitda_fact["scenario_code"] == budget_code] if not _ebitda_fact.empty else pd.DataFrame()

        pl_summary = pd.DataFrame()
        if not fc_pl.empty and "account_id" in fc_pl.columns:
            fc_acc = fc_pl.groupby("account_id")["ytd_rpt_amount"].sum().reset_index().rename(columns={"ytd_rpt_amount": "forecast_ytd"})
            if not bdg_pl.empty:
                bdg_acc = bdg_pl.groupby("account_id")["ytd_rpt_amount"].sum().reset_index().rename(columns={"ytd_rpt_amount": "budget_ytd"})
                fc_acc = fc_acc.merge(bdg_acc, on="account_id", how="left")
            fc_acc["account_name"] = fc_acc["account_id"].map(account_lookup).fillna("N/A")
            pl_summary = fc_acc

        with st.spinner("AI analizează situația P&L și generează recomandări..."):
            response_area = st.empty()
            full_response = ""
            try:
                for chunk in stream_ebitda_analysis(
                    pl_summary_df=pl_summary,
                    current_ebitda=current_ebitda,
                    target_ebitda=ebitda_target,
                    scenario_code=active_scenario,
                    history=get_chat_history(),
                ):
                    full_response += chunk
                    response_area.markdown(full_response + "▌")
                response_area.markdown(full_response)
                append_chat("user", f"Vreau EBITDA de {fmt_fin(ebitda_target)}. Ce trebuie să fac?")
                append_chat("assistant", full_response)
            except Exception as e:
                response_area.error(f"Eroare AI: {e}")



with tab_headcount:
    section_header("Planificator Personal")
    st.caption(
        "Calculează costul total cu personalul pe baza numărului de FTE și a costului mediu. "
        "Compară cu planul și vezi impactul asupra EBITDA."
    )

    hc_c1, hc_c2 = st.columns(2)
    with hc_c1:
        st.markdown("##### Parametri forță de muncă")
        current_fte = st.number_input("FTE curent", min_value=0, value=100, step=1, key="hc_fte_curr")
        planned_fte = st.number_input("FTE planificat (sfârşit de an)", min_value=0, value=110, step=1, key="hc_fte_plan")
        avg_cost_fte = st.number_input(
            "Cost mediu anual per FTE (monedă raportare)",
            min_value=0.0, value=60_000.0, step=1_000.0, format="%.0f", key="hc_cost_fte",
        )
        employer_burden_pct = st.slider(
            "Contribuții angajator (%)", min_value=0, max_value=50, value=25, key="hc_burden",
            help="CASS, CAS angajator etc. adăugat peste salariul brut"
        )
        bonus_pct = st.slider(
            "Bonus anual mediu (% din salariu)", min_value=0, max_value=100, value=10, key="hc_bonus",
        )

    with hc_c2:
        st.markdown("##### Cost total estimat")
        total_cost_factor = 1 + employer_burden_pct / 100 + bonus_pct / 100
        current_total_cost = current_fte * avg_cost_fte * total_cost_factor
        planned_total_cost = planned_fte * avg_cost_fte * total_cost_factor
        delta_cost = planned_total_cost - current_total_cost

        hc_m1, hc_m2 = st.columns(2)
        hc_m1.metric("Cost personal curent", fmt_fin(current_total_cost))
        hc_m2.metric("Cost personal planificat", fmt_fin(planned_total_cost),
                     delta=fmt_fin(delta_cost), delta_color="inverse")

        ebitda_impact = -delta_cost
        hc_m3, hc_m4 = st.columns(2)
        hc_m3.metric("Impact EBITDA", fmt_fin(ebitda_impact),
                     delta_color="normal" if ebitda_impact >= 0 else "inverse")
        hc_m4.metric(
            "EBITDA ajustat",
            fmt_fin(current_ebitda + ebitda_impact),
            delta=f"{((current_ebitda + ebitda_impact - current_ebitda) / abs(current_ebitda) * 100) if current_ebitda != 0 else 0:+.1f}%",
        )

        st.divider()
        st.markdown("##### Distribuție cost lunar")
        monthly_cost = planned_total_cost / 12
        months_q = ["Ian", "Feb", "Mar", "Apr", "Mai", "Iun",
                    "Iul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig_hc = go.Figure(go.Bar(
            x=months_q, y=[monthly_cost] * 12,
            marker_color=C_NAVY_MID,
            text=[fmt_fin(monthly_cost, unit="M", decimals=1)] * 12,
            textposition="outside",
        ))
        apply_chart_layout(fig_hc, "Cost lunar personal planificat", height=250)
        fig_hc.update_layout(yaxis_title="Cost (RON)")
        st.plotly_chart(fig_hc, use_container_width=True)

    st.divider()
    section_header("Defalcare costuri pe categorie")
    breakdown = {
        "Salarii brute": current_fte * avg_cost_fte,
        "Contribuții angajator": current_fte * avg_cost_fte * (employer_burden_pct / 100),
        "Bonusuri": current_fte * avg_cost_fte * (bonus_pct / 100),
    }
    bd_df = pd.DataFrame([
        {"Categorie": k, "Valoare anuală": fmt_fin(v), "% din total": fmt_pct(v / sum(breakdown.values()) * 100)}
        for k, v in breakdown.items()
    ])
    st.dataframe(bd_df, use_container_width=True, hide_index=True)
