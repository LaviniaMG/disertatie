"""
FPA Workflow Helpers
====================
Status checks, color mapping, edit-guards and HTML badges for the
approval workflow (Draft → Submitted → In Review → Approved / Rejected).

Import from here on all pages that need to know whether a scenario is
editable or show its status visually.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
from database.workflow import (
    get_scenario_workflow_status,
    log_scenario_transition,
    get_allowed_transitions,
    STATUS_LABELS_RO,
    VALID_TRANSITIONS,
)

WORKFLOW_COLORS: dict[str, dict[str, str]] = {
    "Draft":     {"bg": "var(--fp-bg-purple)",   "text": "var(--fp-purple-text)",    "border": "var(--fp-purple-border)"},
    "Submitted": {"bg": "var(--fp-bg-info)",     "text": "var(--fp-info-text)",      "border": "var(--fp-info-border)"},
    "In Review": {"bg": "var(--fp-bg-warn)",     "text": "var(--fp-warn-text)",      "border": "var(--fp-warn-border)"},
    "Approved":  {"bg": "var(--fp-bg-success)",  "text": "var(--fp-pos-text)",       "border": "var(--fp-pos-border)"},
    "Rejected":  {"bg": "var(--fp-bg-danger)",   "text": "var(--fp-neg-text)",       "border": "var(--fp-neg-border)"},
    "Published": {"bg": "var(--fp-bg-success)",  "text": "var(--fp-pos-text)",       "border": "var(--fp-pos-border)"},
}

WORKFLOW_ICONS: dict[str, str] = {
    "Draft":     "○",
    "Submitted": "◐",
    "In Review": "◑",
    "Approved":  "●",
    "Rejected":  "✕",
    "Published": "★",
}

WORKFLOW_ORDER = ["Draft", "Submitted", "In Review", "Approved", "Rejected", "Published"]

EDITABLE_STATUSES = {"Draft", "Rejected"}


def get_cached_scenario_status(scenario_code: str) -> str:
    """
    Returns the current workflow status for a scenario.
    Uses session-state cache so we don't hit the DB on every Streamlit rerun.
    Cache is invalidated when a transition is performed via `perform_transition()`.
    """
    cache_key = f"_wf_status_{scenario_code}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = get_scenario_workflow_status(scenario_code)
    return st.session_state[cache_key]


def invalidate_status_cache(scenario_code: str) -> None:
    """Call after a successful workflow transition to force a fresh DB read."""
    cache_key = f"_wf_status_{scenario_code}"
    st.session_state.pop(cache_key, None)


def is_editable(scenario_code: str) -> bool:
    """True if the scenario can be edited (Draft or Rejected)."""
    return get_cached_scenario_status(scenario_code) in EDITABLE_STATUSES


def is_locked(scenario_code: str) -> bool:
    """True if the scenario is locked (Submitted / In Review / Approved)."""
    return not is_editable(scenario_code)


def perform_transition(
    scenario_code: str,
    new_status: str,
    comment: str | None = None,
    changed_by: str | None = None,
) -> tuple[bool, str]:
    """
    Executes a workflow transition and invalidates the session-state cache.
    Returns (success, message).
    """
    ok, msg = log_scenario_transition(scenario_code, new_status, comment, changed_by)
    if ok:
        invalidate_status_cache(scenario_code)
    return ok, msg



def status_badge_html(status: str, large: bool = False) -> str:
    """Returns an HTML <span> badge for the given workflow status (text + color only)."""
    colors = WORKFLOW_COLORS.get(status, WORKFLOW_COLORS["Draft"])
    label  = STATUS_LABELS_RO.get(status, status)
    size   = "0.85rem" if large else "0.72rem"
    pad    = "4px 14px" if large else "2px 10px"
    return (
        f'<span style="background:{colors["bg"]};color:{colors["text"]};'
        f'border:1px solid {colors["border"]};border-radius:12px;'
        f'padding:{pad};font-size:{size};font-weight:600;'
        f'letter-spacing:0.04em;display:inline-block;white-space:nowrap">'
        f'{label}</span>'
    )


_STYPE_COLORS = {
    "RF":              {"bg": "var(--fp-bg-info)",    "text": "var(--fp-info-text)"},
    "BDG":             {"bg": "var(--fp-bg-purple)",  "text": "var(--fp-purple-text)"},
    "ACT":             {"bg": "var(--fp-bg-success)", "text": "var(--fp-pos-text)"},
    "SP":              {"bg": "var(--fp-bg-warn)",    "text": "var(--fp-warn-text)"},
    "STRAT":           {"bg": "var(--fp-bg-neutral)", "text": "var(--fp-text-secondary)"},
    "STRATEGIC_PLAN":  {"bg": "var(--fp-bg-neutral)", "text": "var(--fp-text-secondary)"},
}
_STYPE_LABEL = {
    "STRATEGIC_PLAN": "STRAT",
}


def scenario_type_badge_html(scenario_type: str) -> str:
    """Returns a compact HTML badge for the scenario type (RF / BDG / ACT / STRAT)."""
    st_ = (scenario_type or "").upper().strip()
    c   = _STYPE_COLORS.get(st_, {"bg": "var(--fp-bg-neutral)", "text": "var(--fp-text-secondary)"})
    lbl = _STYPE_LABEL.get(st_, st_[:5] if len(st_) > 5 else st_)
    return (
        f'<span style="background:{c["bg"]};color:{c["text"]};'
        f'border-radius:4px;padding:2px 9px;font-size:0.82rem;'
        f'font-weight:700;letter-spacing:0.04em">{lbl}</span>'
    )


def render_locked_banner(scenario_code: str) -> None:
    """
    Renders a warning banner when a scenario is locked.
    Call this at the top of any edit page to guard against accidental changes.
    """
    status = get_cached_scenario_status(scenario_code)
    if status in EDITABLE_STATUSES:
        return
    colors = WORKFLOW_COLORS.get(status, WORKFLOW_COLORS["Draft"])
    label  = STATUS_LABELS_RO.get(status, status)
    st.markdown(
        f'<div style="background:{colors["bg"]};border:1px solid {colors["border"]};'
        f'border-radius:8px;padding:10px 16px;margin-bottom:12px;'
        f'color:{colors["text"]};font-size:0.85rem">'
        f'<strong>Scenariu blocat — {label}</strong><br>'
        f'Scenariul <code>{scenario_code}</code> este în starea <strong>{label}</strong> '
        f'și nu poate fi modificat. Modificările sunt dezactivate.'
        f'</div>',
        unsafe_allow_html=True,
    )
