"""
Workflow Aprobare — Gestionarea ciclului de viata al scenariilor FPA.

Flux standard FPA:
  Draft → Trimis spre aprobare → In verificare → Aprobat
                               └──────────────► Respins → Draft
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
import pandas as pd

from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.cache import (
    get_scenarios_with_status, get_dim_scenarios,
    get_published_scenarios, get_fact_only, get_fact_for_scenario,
    get_fact_multi, get_scenarios_including_drafts,
)
from streamlit_app.components.filters import render_active_run_banner
from streamlit_app.utils.theme import apply_theme, page_header, section_header
from streamlit_app.utils.workflow_helpers import (
    get_cached_scenario_status,
    invalidate_status_cache,
    perform_transition,
    status_badge_html,
    scenario_type_badge_html,
    WORKFLOW_COLORS,
    WORKFLOW_ICONS,
    EDITABLE_STATUSES,
)
from database.workflow import (
    get_scenario_history,
    get_allowed_transitions,
    STATUS_LABELS_RO,
    log_status_change,
)
from database.forecast_runs import (
    get_pending_approval_runs,
    promote_to_finance_fact,
    get_run_by_id,
    mark_published,
    RUN_STATUS_SUCCESS,
    RUN_STATUS_PUBLISHED,
)
from ml.policy_configs import POLICY_CONFIGS

try:
    st.set_page_config(page_title="Workflow Aprobare — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()


_ACTION_CONFIG = {
    "Submitted": ("Trimite spre aprobare", "Submitted", "→",  False, "primary"),
    "In Review": ("Preia spre verificare", "In Review", "◑",  False, "secondary"),
    "Approved":  ("Aprobă",               "Approved",  "●",  False, "primary"),
    "Rejected":  ("Respinge",              "Rejected",  "✕",  True,  "secondary"),
    "Draft":     ("Redeschide ca Draft",   "Draft",     "○",  False, "secondary"),
}


def _do_transition(scenario_code: str, target: str, comment: str | None = None, changed_by: str | None = None) -> None:
    ok, msg = perform_transition(scenario_code, target, comment, changed_by or None)
    if ok:
        st.success(msg)
        get_scenarios_with_status.clear()
    else:
        st.error(msg)


def _render_workflow_actions(scenario_code: str, current_status: str) -> None:
    """Renders the action buttons for a scenario based on its current status."""
    allowed = get_allowed_transitions(current_status)
    if not allowed:
        st.markdown(
            '<div style="color:var(--fp-text-muted);font-size:0.8rem;font-style:italic">'
            'Nicio tranziție disponibilă din această stare.</div>',
            unsafe_allow_html=True,
        )
        return

    transition_comment = st.text_area(
        "Comentariu tranziție (opțional)",
        placeholder="Motivare, observații sau context pentru această decizie...",
        height=72,
        key=f"trans_comment_{scenario_code}",
        label_visibility="visible",
    )

    btn_cols = st.columns(len(allowed))
    for col, target in zip(btn_cols, sorted(allowed)):
        cfg = _ACTION_CONFIG.get(target)
        if not cfg:
            continue
        label, _, icon, needs_comment, btn_type = cfg
        with col:
            btn_label = f"{icon} {label}"
            clicked = st.button(
                btn_label,
                key=f"wf_btn_{scenario_code}_{target}",
                type=btn_type,
                use_container_width=True,
            )
            if clicked:
                _do_transition(
                    scenario_code, target,
                    comment=transition_comment.strip() or None,
                    changed_by=None,
                )
                st.rerun()


def _render_scenario_history(scenario_code: str) -> None:
    """Renders the workflow history timeline for a scenario."""
    history_df = get_scenario_history(scenario_code)
    if history_df.empty:
        st.markdown(
            '<div style="color:var(--fp-text-muted);font-size:0.8rem;font-style:italic;padding:8px 0">'
            'Nu există istoric de workflow pentru acest scenariu. '
            'Statusul inițial este Draft.</div>',
            unsafe_allow_html=True,
        )
        return

    for _, row in history_df.sort_values("changed_at", ascending=False).iterrows():
        old_s = str(row.get("old_status") or "Draft")
        new_s = str(row.get("new_status") or "Draft")
        ts    = row.get("changed_at")
        cmt   = row.get("comment") or ""
        ts_str = str(ts)[:16] if ts else "—"

        old_badge = status_badge_html(old_s)
        new_badge = status_badge_html(new_s)
        comment_html = (
            f'<div style="color:var(--fp-text-muted);font-size:0.75rem;margin-top:3px;font-style:italic">{cmt}</div>'
        ) if cmt else ""

        st.markdown(
            f'<div style="border-left:2px solid var(--fp-border);padding:6px 0 6px 12px;margin:4px 0">'
            f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">'
            f'{old_badge}'
            f'<span style="color:var(--fp-text-muted);font-size:0.9rem">→</span>'
            f'{new_badge}'
            f'<span style="color:var(--fp-text-muted);font-size:0.72rem;margin-left:auto">{ts_str}</span>'
            f'</div>{comment_html}</div>',
            unsafe_allow_html=True,
        )


def _get_pending_run_for_scenario(scenario_code: str) -> int | None:
    """Returnează run_id-ul pendinte pentru scenariu, sau None dacă nu există."""
    try:
        pending = get_pending_approval_runs()
        if pending.empty:
            return None
        match = pending[pending["scenario_code"] == scenario_code]
        return int(match.iloc[0]["forecast_run_id"]) if not match.empty else None
    except Exception:
        return None


def _render_scenario_workflow_card(scenario_code: str) -> None:
    """Full workflow card for a single scenario."""
    status = get_cached_scenario_status(scenario_code)
    colors = WORKFLOW_COLORS.get(status, WORKFLOW_COLORS["Draft"])

    stype = "RF" if scenario_code.upper().startswith("RF") else \
            "BDG" if scenario_code.upper().startswith("BDG") else \
            "ACT" if scenario_code.upper().startswith("ACT") else "OTHER"

    st.markdown(
        f'<div style="background:{colors["bg"]};border:1px solid {colors["border"]};'
        f'border-radius:10px;padding:14px 18px;margin-bottom:12px">'
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">'
        f'{scenario_type_badge_html(stype)}'
        f'<span style="color:var(--fp-text-primary);font-size:1rem;font-weight:700">{scenario_code}</span>'
        f'</div>'
        f'<div style="margin-bottom:4px">{status_badge_html(status, large=True)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="color:var(--fp-text-secondary);font-size:0.75rem;font-weight:600;'
        'text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px">'
        'Acțiuni disponibile</div>',
        unsafe_allow_html=True,
    )
    _render_workflow_actions(scenario_code, status)

    _pending_run_id = _get_pending_run_for_scenario(scenario_code)
    if _pending_run_id:
        st.info(
            f"Există o **prognoză ML pendinte** (Rulare #{_pending_run_id}) pentru {scenario_code}. "
            "Aprobă & publică din secțiunea **Prognoze Draft** de mai jos — "
            "statusul scenariului va fi setat automat la Approved.",
            icon="ℹ️",
        )

    with st.expander(f"Istoric workflow — {scenario_code}", expanded=False):
        _render_scenario_history(scenario_code)


def _render_all_scenarios_table() -> None:
    """Renders the overview table of all scenarios with their current status."""
    df = get_scenarios_with_status()

    if df.empty:
        st.info("Nu există scenarii în baza de date.")
        return

    def _fmt_status(s: str) -> str:
        return f"{WORKFLOW_ICONS.get(s, '')} {STATUS_LABELS_RO.get(s, s)}"

    def _fmt_comment(s) -> str:
        text = str(s) if s and str(s) not in ("nan", "None") else "—"
        return text[:60] + ("…" if len(text) > 60 else "")

    status_col = df["workflow_status"].fillna("Draft").astype(str)
    ts_col     = df["last_transition"].apply(lambda t: str(t)[:16] if pd.notna(t) and t else "—")

    display_df = pd.DataFrame({
        "Scenariu":          df["scenario_code"].astype(str),
        "Tip":               df["scenario_type"].astype(str),
        "Status":            status_col.apply(_fmt_status),
        "Ultima tranziție":  ts_col,
        "Comentariu":        df["last_comment"].apply(_fmt_comment),
    })
    if "submitted_by" in df.columns:
        display_df["Trimis de"] = df["submitted_by"].fillna("—").astype(str).replace("None", "—")
    if "approved_by" in df.columns:
        display_df["Aprobat de"] = df["approved_by"].fillna("—").astype(str).replace("None", "—")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    if "workflow_status" in df.columns:
        counts = df["workflow_status"].value_counts()
        s_cols = st.columns(min(len(counts), 5))
        for col, (raw_status, count) in zip(s_cols, counts.items()):
            colors = WORKFLOW_COLORS.get(raw_status, WORKFLOW_COLORS["Draft"])
            label  = f"{WORKFLOW_ICONS.get(raw_status, '')} {STATUS_LABELS_RO.get(raw_status, raw_status)}"
            with col:
                st.markdown(
                    f'<div style="background:{colors["bg"]};border:1px solid {colors["border"]};'
                    f'border-radius:8px;padding:10px;text-align:center">'
                    f'<div style="color:{colors["text"]};font-size:1.4rem;font-weight:700">{int(count)}</div>'
                    f'<div style="color:{colors["text"]};font-size:0.72rem;margin-top:2px">{label}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )



def _render_forecast_run_card(run_row: pd.Series) -> None:
    """Renders a single ForecastRun card with action buttons."""
    run_id = int(run_row["forecast_run_id"])
    scenario = run_row["scenario_code"]
    version = int(run_row["version"])
    policy_key = run_row["policy_key"] or "—"
    policy_label = POLICY_CONFIGS.get(policy_key, {}).get("label", policy_key)
    sources = run_row.get("source_act_codes") or "—"
    baseline = run_row.get("baseline_rf_code") or "—"
    started_by = run_row.get("started_by") or "—"
    completed = str(run_row.get("completed_at") or "")[:16]

    st.markdown(
        f'<div style="background:var(--fp-bg-card);border:1px solid var(--fp-border);'
        f'border-radius:10px;padding:16px 20px;margin-bottom:16px;'
        f'box-shadow:var(--fp-shadow-card)">'
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap">'
        f'<span style="background:var(--fp-bg-info);color:var(--fp-info-text);'
        f'border-radius:6px;padding:3px 10px;font-size:0.72rem;font-weight:700">'
        f'Rulare #{run_id}</span>'
        f'<span style="color:var(--fp-text-primary);font-size:1rem;font-weight:700">'
        f'{scenario}</span>'
        f'<span style="background:var(--fp-bg-warn);color:var(--fp-warn-text);'
        f'border-radius:6px;padding:2px 8px;font-size:0.68rem;font-weight:600">'
        f'v{version}</span>'
        f'<span style="color:var(--fp-text-muted);font-size:0.72rem;margin-left:auto">'
        f'Finalizat: {completed}</span>'
        f'</div>'
        f'<div style="display:flex;gap:16px;flex-wrap:wrap;font-size:0.78rem;'
        f'color:var(--fp-text-secondary);margin-bottom:12px">'
        f'<span>Direcție: <strong>{policy_label}</strong></span>'
        f'<span>Surse ACT: <strong>{sources}</strong></span>'
        f'<span>Baseline RF: <strong>{baseline}</strong></span>'
        f'<span>Inițiat de: <strong>{started_by}</strong></span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    commentary = st.text_area(
        "Comentariu decizie",
        placeholder="Motivarea aprobării / respingerii (obligatoriu pentru trasabilitate audit)...",
        height=68, key=f"fc_comment_{run_id}",
    )
    reviewer_name = st.text_input(
        "Recenzor", placeholder="ex. Ion Popescu",
        key=f"fc_reviewer_{run_id}",
    )

    btn_cols = st.columns([2, 1, 2])

    with btn_cols[0]:
        approve_publish_clicked = st.button(
            "Aprobă & Publică",
            key=f"approve_publish_run_{run_id}",
            type="primary",
            use_container_width=True,
            help="Aprobă rularea și publică imediat în FinanceFact. Statusul scenariului devine Approved.",
        )
        if approve_publish_clicked:
            if not commentary.strip():
                st.error("Comentariul este obligatoriu pentru aprobare.")
            else:
                try:
                    result = promote_to_finance_fact(run_id)
                    log_status_change(
                        object_type="ForecastRun",
                        object_id=run_id,
                        old_status=RUN_STATUS_SUCCESS,
                        new_status=RUN_STATUS_PUBLISHED,
                        changed_by=reviewer_name.strip() or None,
                        comment=f"Aprobat & publicat. {result['n_rows_promoted']:,} rânduri. {commentary.strip()}",
                    )
                    try:
                        perform_transition(
                            scenario, "Approved",
                            comment=f"Auto-aprobat la publicarea rulării #{run_id}. {commentary.strip()}",
                            changed_by=reviewer_name.strip() or None,
                        )
                    except Exception:
                        pass
                    st.success(
                        f"Publicat: **{result['n_rows_promoted']:,}** rânduri în FinanceFact. "
                        f"Scenariul **{scenario}** este acum Aprobat."
                    )
                    get_scenarios_with_status.clear()
                    get_published_scenarios.clear()
                    get_scenarios_including_drafts.clear()
                    get_fact_only.clear()
                    get_fact_multi.clear()
                    get_fact_for_scenario.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Eroare la aprobare & publicare: {e}")

    with btn_cols[2]:
        reject_clicked = st.button(
            "Respinge rularea",
            key=f"reject_run_{run_id}",
            type="secondary",
            use_container_width=True,
            help="Marchează rularea ca respinsă. Draft-urile rămân în ForecastDraft.",
        )
        if reject_clicked:
            if not commentary.strip():
                st.error("Comentariul este obligatoriu la respingere.")
            else:
                try:
                    log_status_change(
                        object_type="ForecastRun",
                        object_id=run_id,
                        old_status=RUN_STATUS_SUCCESS,
                        new_status="Rejected",
                        changed_by=reviewer_name.strip() or None,
                        comment=commentary.strip(),
                    )
                    st.warning(
                        f"Rularea #{run_id} respinsă. "
                        "Draft-urile rămân disponibile — poți relansa prognoza cu alte setări."
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"Eroare la respingere: {e}")


page_header("Workflow Aprobare")


render_active_run_banner()

try:
    _wf_scen_df = get_dim_scenarios()
    _wf_all_codes = sorted(_wf_scen_df["scenario_code"].dropna().tolist()) if not _wf_scen_df.empty else []
except Exception:
    _wf_all_codes = []

_wf_sel_col, _wf_spacer = st.columns([2, 3])
with _wf_sel_col:
    _wf_selected = st.selectbox(
        "Scenariu",
        options=["— selectează —"] + _wf_all_codes,
        key="wf_scenario_sel",
        label_visibility="collapsed",
    )
    selected_scenario = None if _wf_selected == "— selectează —" else _wf_selected

st.divider()

st.markdown(
    '<div style="background:var(--fp-bg-card);border:1px solid var(--fp-border);border-radius:10px;'
    'padding:14px 20px;margin-bottom:24px;box-shadow:var(--fp-shadow-card)">'
    '<div style="color:var(--fp-text-secondary);font-size:0.72rem;text-transform:uppercase;'
    'letter-spacing:0.06em;margin-bottom:10px">Flux standard FPA</div>'
    '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">'
    '<span style="background:var(--fp-bg-card);color:var(--fp-text-secondary);border:1px solid var(--fp-border-muted);'
    'border-radius:8px;padding:5px 14px;font-size:0.82rem;font-weight:600">○ Draft</span>'
    '<span style="color:var(--fp-border-muted);font-size:1.2rem">→</span>'
    '<span style="background:var(--fp-bg-info);color:var(--fp-info-text);border:1px solid var(--fp-info-border);'
    'border-radius:8px;padding:5px 14px;font-size:0.82rem;font-weight:600">◐ Trimis spre aprobare</span>'
    '<span style="color:var(--fp-border-muted);font-size:1.2rem">→</span>'
    '<span style="background:var(--fp-bg-warn);color:var(--fp-warn-text);border:1px solid var(--fp-warn-border);'
    'border-radius:8px;padding:5px 14px;font-size:0.82rem;font-weight:600">◑ În verificare</span>'
    '<span style="color:var(--fp-border-muted);font-size:1.2rem">→</span>'
    '<span style="background:var(--fp-bg-success);color:var(--fp-pos-text);border:1px solid var(--fp-pos-border);'
    'border-radius:8px;padding:5px 14px;font-size:0.82rem;font-weight:600">● Aprobat</span>'
    '<span style="color:var(--fp-text-muted);font-size:0.85rem;padding:0 6px">|</span>'
    '<span style="background:var(--fp-bg-danger);color:var(--fp-neg-text);border:1px solid var(--fp-neg-border);'
    'border-radius:8px;padding:5px 14px;font-size:0.82rem;font-weight:600">✕ Respins → Draft</span>'
    '</div>'
    '<div style="color:var(--fp-text-muted);font-size:0.72rem;margin-top:10px">'
    'Un scenariu <strong>Aprobat</strong> este blocat permanent — nu mai poate fi modificat. '
    'Scenariile <strong>Draft</strong> și <strong>Respins</strong> permit editarea datelor.'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

_pending_runs = get_pending_approval_runs()

if selected_scenario:
    section_header(f"Workflow — {selected_scenario}")

    _sc_pending = (
        _pending_runs[_pending_runs["scenario_code"] == selected_scenario]
        if not _pending_runs.empty else pd.DataFrame()
    )
    if not _sc_pending.empty:
        st.markdown(
            '<div style="color:var(--fp-text-secondary);font-size:0.8rem;font-weight:600;'
            'text-transform:uppercase;letter-spacing:0.05em;margin-bottom:8px">'
            'Prognoză generată — necesită aprobare</div>',
            unsafe_allow_html=True,
        )
        for _, _run_row in _sc_pending.iterrows():
            _render_forecast_run_card(_run_row)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    _render_scenario_workflow_card(selected_scenario)

else:
    if not _pending_runs.empty:
        section_header("Prognoze Draft în așteptare")
        st.caption("Selectează un scenariu din lista de sus pentru a gestiona workflow-ul. Prognoze pendinte:")
        for _, _run_row in _pending_runs.iterrows():
            _render_forecast_run_card(_run_row)
    else:
        st.info("Selectează un scenariu din lista de mai sus pentru a gestiona workflow-ul acestuia.")

st.markdown("---")

with st.expander("Toate scenariile din sistem", expanded=False):
    _render_all_scenarios_table()


with st.expander("Rulări recent publicate (audit trail)", expanded=False):
    try:
        from database.connection import get_connection as _get_conn
        _pub_conn = _get_conn()
        _pub_df = pd.read_sql(
            """SELECT TOP 10
                   forecast_run_id AS [ID Rulare],
                   scenario_code   AS [Scenariu],
                   version         AS [Versiune],
                   policy_key      AS [Directie],
                   started_by      AS [Initiat de],
                   completed_at    AS [Publicat la]
              FROM dbo.ForecastRun
             WHERE status = 'published'
             ORDER BY completed_at DESC""",
            _pub_conn,
        )
        _pub_conn.close()
        if _pub_df.empty:
            st.info("Nicio rulare publicata inca.")
        else:
            _pub_df["Versiune"] = _pub_df["Versiune"].apply(lambda v: f"v{int(v)}" if pd.notna(v) else "—")
            _pub_df["Publicat la"] = pd.to_datetime(_pub_df["Publicat la"], errors="coerce").dt.strftime("%d.%m.%Y %H:%M")
            st.dataframe(_pub_df, use_container_width=True, hide_index=True)
    except Exception as _e_pub:
        st.caption(f"Nu s-au putut incarca rularile publicate: {_e_pub}")
