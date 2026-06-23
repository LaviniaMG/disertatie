"""
Registru Scenarii — Hub Central de Guvernanță.

Secțiuni:
  1. Rezumat KPI-uri (pills)
  2. Tabel scenarii cu filtre și acțiuni pe rând
  3. Creare scenariu nou (Wizard RF 4 pași | BDG | Realizate read-only)
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import re
import datetime
import streamlit as st
import pandas as pd

from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.cache import (
    get_scenarios_with_status, get_scenarios_full, get_dim_scenarios,
)
from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header,
)
from streamlit_app.utils.workflow_helpers import (
    WORKFLOW_ICONS,
    perform_transition,
    get_cached_scenario_status,
    is_editable,
)
from database.workflow import STATUS_LABELS_RO
from streamlit_app.utils.formatters import MONTH_NAMES_RO

try:
    from database.scenarios import (
        create_scenario as _db_create_scenario,
        delete_scenario as _db_delete_scenario,
    )
    _HAS_SCENARIOS_MODULE = True
except ImportError:
    _db_create_scenario  = None
    _db_delete_scenario  = None
    _HAS_SCENARIOS_MODULE = False

try:
    st.set_page_config(page_title="Registru Scenarii — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()

page_header("Registru Scenarii")



_MONTH_NAMES = {
    1: "Ianuarie", 2: "Februarie", 3: "Martie",    4: "Aprilie",
    5: "Mai",      6: "Iunie",     7: "Iulie",      8: "August",
    9: "Septembrie", 10: "Octombrie", 11: "Noiembrie", 12: "Decembrie",
}

_RF_CODE_RE  = re.compile(r"^RF\d{2}_\d{4}$",          re.IGNORECASE)
_BDG_CODE_RE = re.compile(r"^BDG_\d{4}$",             re.IGNORECASE)
_ACT_CODE_RE = re.compile(r"^ACT_(\d{2}_)?\d{4}$",    re.IGNORECASE)


def _extract_year(code: str) -> str:
    m = re.findall(r"\d{4}", code)
    return m[-1] if m else "—"


def _infer_type(code: str) -> str:
    cu = code.upper()
    if cu.startswith("RF"):    return "RF"
    if cu.startswith("BDG"):   return "BDG"
    if cu.startswith("ACT"):   return "ACT"
    if cu.startswith("STRAT"): return "STRATEGIC_PLAN"
    if cu.startswith("SP"):    return "SP"
    return "ALTUL"


def _clear_caches() -> None:
    get_scenarios_with_status.clear()
    get_scenarios_full.clear()
    get_dim_scenarios.clear()


def _get_codes_by_type(stype: str) -> list[str]:
    df = get_dim_scenarios()
    if df.empty or "scenario_code" not in df.columns:
        return []
    return sorted(
        [c for c in df["scenario_code"].dropna().tolist() if c.upper().startswith(stype.upper())],
        reverse=True,
    )



def _do_create_scenario_db_insert(
    code: str,
    stype: str,
    base_code: str | None,
    actuals_through_period_id: int | None,
    reference_scenario_code: str | None = None,
) -> tuple[bool, str]:
    try:
        from database.connection import get_connection
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM dbo.DimScenario WHERE scenario_code = ?", code.upper().strip())
        if cursor.fetchone():
            conn.close()
            return False, f"Scenariul '{code}' există deja în baza de date."
        cursor.execute(
            """INSERT INTO dbo.DimScenario
               (scenario_code, scenario_type,
                base_scenario_code, reference_scenario_code,
                actuals_through_period_id, created_at)
               VALUES (?, ?, ?, ?, ?, GETDATE())""",
            code.upper().strip(),
            stype.upper(),
            base_code.upper().strip() if base_code else None,
            reference_scenario_code.upper().strip() if reference_scenario_code else None,
            actuals_through_period_id,
        )
        conn.commit()
        conn.close()
        return True, f"Scenariul '{code.upper()}' a fost creat cu succes."
    except Exception as exc:
        return False, f"Eroare la creare: {exc}"


def _create_scenario(
    code: str,
    stype: str,
    base_code: str | None = None,
    actuals_through_period_id: int | None = None,
    reference_scenario_code: str | None = None,
) -> tuple[bool, str]:
    if _HAS_SCENARIOS_MODULE:
        try:
            ok, msg = _db_create_scenario(
                scenario_code=code.upper().strip(),
                scenario_type=stype.upper(),
                base_scenario_code=base_code,
                actuals_through_period_id=actuals_through_period_id,
            )
            return ok, msg
        except TypeError:
            pass
    return _do_create_scenario_db_insert(
        code, stype, base_code, actuals_through_period_id, reference_scenario_code
    )



def _delete_scenario(code: str) -> tuple[bool, str]:
    if _db_delete_scenario is not None:
        return _db_delete_scenario(code)
    return _do_delete_scenario_db(code)


def _delete_from_table_if_exists(cursor, table_name: str, where_clause: str, *params) -> int:
    cursor.execute("SELECT OBJECT_ID(?, 'U')", f"dbo.{table_name}")
    if cursor.fetchone()[0] is None:
        return 0
    cursor.execute(f"DELETE FROM dbo.{table_name} WHERE {where_clause}", *params)
    return int(cursor.rowcount or 0)


def _table_exists(cursor, table_name: str) -> bool:
    cursor.execute("SELECT OBJECT_ID(?, 'U')", f"dbo.{table_name}")
    return cursor.fetchone()[0] is not None


def _do_delete_scenario_db(code: str) -> tuple[bool, str]:
    code = (code or "").upper().strip()
    if not code:
        return False, "Codul scenariului este obligatoriu."
    if code.startswith("ACT"):
        return False, "Scenariile ACT sunt protejate. Importurile reale nu se șterg din registru."
    try:
        from database.connection import get_connection
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT scenario_id FROM dbo.DimScenario WHERE scenario_code = ?", code)
        row = cursor.fetchone()
        if row is None:
            conn.close()
            return False, f"Scenariul '{code}' nu a fost găsit."

        scenario_id  = int(row[0])
        cursor.execute("BEGIN TRANSACTION")
        deleted_total = 0

        deleted_total += _delete_from_table_if_exists(
            cursor, "FinanceFact",
            "scenario_code = ? OR scenario_id = ? OR forecast_run_id IN "
            "(SELECT forecast_run_id FROM dbo.ForecastRun WHERE scenario_code = ?)",
            code, scenario_id, code,
        )
        deleted_total += _delete_from_table_if_exists(cursor, "ForecastAssumption", "scenario_code = ?", code)
        deleted_total += _delete_from_table_if_exists(cursor, "ImportBatch",        "scenario_code = ?", code)

        if _table_exists(cursor, "ForecastDraft"):
            cursor.execute(
                "DELETE fd FROM dbo.ForecastDraft fd "
                "LEFT JOIN dbo.ForecastRun fr ON fr.forecast_run_id = fd.forecast_run_id "
                "WHERE fd.scenario_code = ? OR fr.scenario_code = ?",
                code, code,
            )
            deleted_total += int(cursor.rowcount or 0)

        if _table_exists(cursor, "ForecastExplanation"):
            cursor.execute(
                "DELETE fe FROM dbo.ForecastExplanation fe "
                "LEFT JOIN dbo.ForecastRun fr ON fr.forecast_run_id = fe.forecast_run_id "
                "WHERE fe.scenario_code = ? OR fr.scenario_code = ?",
                code, code,
            )
            deleted_total += int(cursor.rowcount or 0)

        deleted_total += _delete_from_table_if_exists(
            cursor, "WorkflowStatusHistory",
            "object_type = 'Scenario' AND object_id = ?", scenario_id,
        )
        deleted_total += _delete_from_table_if_exists(cursor, "ForecastRun", "scenario_code = ?", code)

        cursor.execute(
            "UPDATE dbo.DimScenario "
            "SET base_scenario_code = CASE WHEN base_scenario_code = ? THEN NULL ELSE base_scenario_code END, "
            "    reference_scenario_code = CASE WHEN reference_scenario_code = ? THEN NULL ELSE reference_scenario_code END "
            "WHERE base_scenario_code = ? OR reference_scenario_code = ?",
            code, code, code, code,
        )
        detached_refs = int(cursor.rowcount or 0)

        cursor.execute("DELETE FROM dbo.DimScenario WHERE scenario_id = ?", scenario_id)
        if cursor.rowcount == 0:
            cursor.execute("ROLLBACK TRANSACTION")
            conn.close()
            return False, f"Scenariul '{code}' nu a putut fi șters."

        cursor.execute("COMMIT TRANSACTION")
        conn.close()
        return (
            True,
            f"Scenariul '{code}' a fost șters cu succes. "
            f"Înregistrări dependente șterse: {deleted_total}. "
            f"Referințe decuplate: {detached_refs}.",
        )
    except Exception as exc:
        try: cursor.execute("ROLLBACK TRANSACTION")
        except Exception: pass
        try: conn.close()
        except Exception: pass
        return False, f"Eroare la ștergere scenariu: {exc}"


_all_df = get_scenarios_full()
_dim_df = get_dim_scenarios()



if not _all_df.empty:
    _total        = len(_all_df)
    _draft_cnt    = int((_all_df.get("workflow_status", pd.Series(dtype=str)) == "Draft").sum())          if "workflow_status" in _all_df.columns else 0
    _pending_cnt  = int(_all_df["workflow_status"].isin(["Submitted", "In Review"]).sum())                if "workflow_status" in _all_df.columns else 0
    _approved_cnt = int((_all_df.get("workflow_status", pd.Series(dtype=str)) == "Approved").sum())       if "workflow_status" in _all_df.columns else 0
    _type_cnt     = int(_all_df["scenario_type"].nunique())                                               if "scenario_type"    in _all_df.columns else 0

    _pill_cols = st.columns(5)
    for _pcol, (_lbl, _val) in zip(_pill_cols, [
        ("Scenarii totale",  str(_total)),
        ("Draft",   str(_draft_cnt)),
        ("Spre aprobare",    str(_pending_cnt)),
        ("Aprobate",         str(_approved_cnt)),
        ("Tipuri distincte", str(_type_cnt)),
    ]):
        _pcol.metric(_lbl, _val)
else:
    st.info("Nu există date despre scenarii.")



section_header("Toate scenariile")

_flt1, _flt2 = st.columns([1.5, 2])
with _flt1:
    type_filter = st.selectbox(
        "Tip scenariu",
        ["Toate", "RF", "BDG", "ACT", "SP", "STRATEGIC_PLAN"],
        key="reg_type_filter",
        format_func=lambda t: "Toate" if t == "Toate" else ("STRAT" if t == "STRATEGIC_PLAN" else t),
    )
with _flt2:
    status_filter_raw = st.selectbox(
        "Status workflow",
        ["Toate"] + list(STATUS_LABELS_RO.keys()),
        key="reg_status_filter",
        format_func=lambda s: "Toate" if s == "Toate" else STATUS_LABELS_RO.get(s, s),
    )

if not _all_df.empty:
    _disp = _all_df.copy()

    if type_filter != "Toate":
        _type_mask = (
            _disp["scenario_type"].str.upper().str.strip() == type_filter.upper()
            if "scenario_type" in _disp.columns
            else _disp["scenario_code"].str.upper().str.startswith(type_filter)
        )
        _disp = _disp[_type_mask]

    if status_filter_raw != "Toate" and "workflow_status" in _disp.columns:
        _disp = _disp[_disp["workflow_status"] == status_filter_raw]

    def _clean_ref(col: pd.Series) -> pd.Series:
        return col.fillna("—").astype(str).replace({"nan": "—", "None": "—", "": "—"})

    _cs = set(_disp.columns)
    _codes  = _disp["scenario_code"].astype(str)
    _status = (_disp["workflow_status"].fillna("Draft").astype(str) if "workflow_status" in _cs
               else pd.Series(["Draft"] * len(_disp), index=_disp.index))
    _stype  = (_disp["scenario_type"].fillna("").astype(str) if "scenario_type" in _cs
               else pd.Series([""] * len(_disp), index=_disp.index))
    _stype  = _stype.where(_stype != "", _codes.apply(_infer_type))

    display_df = pd.DataFrame({
        "Tip":               _stype,
        "Cod scenariu":      _codes,
        "An":                _codes.apply(_extract_year),
        "Status":            _status.apply(lambda s: f"{WORKFLOW_ICONS.get(s, '')} {STATUS_LABELS_RO.get(s, s)}"),
        "Scenariu de baza":  _clean_ref(_disp["base_scenario_code"])      if "base_scenario_code"      in _cs else "—",
        "Referinta":         _clean_ref(_disp["reference_scenario_code"]) if "reference_scenario_code" in _cs else "—",
        "Realizate pana in": (
            _disp["actuals_through_period_id"].apply(
                lambda x: MONTH_NAMES_RO.get(int(x), f"P{x}") if pd.notna(x) else "—"
            ) if "actuals_through_period_id" in _cs else "—"
        ),
        "Creat la":          (
            _disp["created_at"].apply(lambda x: str(x)[:10] if pd.notna(x) else "—")
            if "created_at" in _cs else "—"
        ),
        "Ultima tranzitie":  (
            _disp["last_transition"].apply(lambda x: str(x)[:16] if pd.notna(x) else "—")
            if "last_transition" in _cs else "—"
        ),
    })

    if display_df.empty:
        st.info("Niciun scenariu nu corespunde filtrelor selectate.")
    else:
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            height=min(400, 80 + 35 * len(display_df)),
            column_config={
                "Tip":               st.column_config.TextColumn("Tip",               width="small"),
                "An":                st.column_config.TextColumn("An",                width="small"),
                "Scenariu de baza":  st.column_config.TextColumn("Scenariu de bază",  width="medium"),
                "Referinta":         st.column_config.TextColumn("Referință",         width="medium"),
                "Realizate pana in": st.column_config.TextColumn("Realizate până în", width="small"),
                "Creat la":          st.column_config.TextColumn("Creat la",          width="small"),
                "Ultima tranzitie":  st.column_config.TextColumn("Ultima tranziție",  width="medium"),
            },
        )

    if not display_df.empty:
        _ra_c1, _ra_c2 = st.columns([3, 1])
        with _ra_c1:
            _sel_action_code = st.selectbox(
                "Scenariu pentru acțiune",
                display_df["Cod scenariu"].tolist(),
                key="reg_action_code",
            )
        with _ra_c2:
            st.caption("​")
            if st.button("Șterge scenariul", key="reg_delete_start", use_container_width=True):
                st.session_state["reg_delete_candidate"] = _sel_action_code
                st.session_state.pop("reg_delete_confirmed", None)

        _delete_candidate = st.session_state.get("reg_delete_candidate")
        if _delete_candidate:
            _is_act = str(_delete_candidate).upper().startswith("ACT")
            with st.container(border=True):
                if _is_act:
                    st.error(
                        f"Scenariul **{_delete_candidate}** este de tip ACT și nu poate fi șters manual. "
                        "Scenariile de realizate sunt protejate.",
                    )
                    if st.button("Închide", key="reg_delete_close"):
                        st.session_state.pop("reg_delete_candidate", None)
                        st.rerun()
                else:
                    st.warning(
                        f"Ești sigur că vrei să ștergi scenariul **{_delete_candidate}**? "
                        "Se vor elimina: datele de prognoză, ciornele, ipotezele și istoricul de workflow. "
                        "**Această acțiune este ireversibilă.**",
                    )
                    _dc1, _dc2 = st.columns(2)
                    with _dc1:
                        if st.button(
                            "Da, șterge definitiv",
                            key="reg_delete_yes",
                            type="primary",
                            use_container_width=True,
                        ):
                            with st.spinner(f"Se șterge scenariul {_delete_candidate}..."):
                                _ok_del, _msg_del = _delete_scenario(_delete_candidate)
                            if _ok_del:
                                st.success(_msg_del)
                                _clear_caches()
                                st.session_state.pop("reg_delete_candidate", None)
                                st.rerun()
                            else:
                                st.error(_msg_del)
                    with _dc2:
                        if st.button("Nu, anulează", key="reg_delete_no", use_container_width=True):
                            st.session_state.pop("reg_delete_candidate", None)
                            st.rerun()
else:
    st.info("Nu există scenarii în baza de date sau conexiunea a eșuat.")



section_header("Creare scenariu nou")

_tab_rf, _tab_bdg, _tab_act = st.tabs([
    "Prognoză Continuă (RF)",
    "Buget (BDG)",
    "Realizate (ACT)",
])


with _tab_rf:

    for _sk, _sv in [
        ("rf_wizard_step",   1),
        ("rf_wiz_name",      ""),
        ("rf_wiz_year",      datetime.date.today().year),
        ("rf_wiz_month",     datetime.date.today().month),
        ("rf_wiz_act_month", 3),
        ("rf_wiz_act_year",  datetime.date.today().year),
        ("rf_wiz_ref",       None),
    ]:
        if _sk not in st.session_state:
            st.session_state[_sk] = _sv

    _current_step = st.session_state["rf_wizard_step"]
    _STEP_LABELS  = ["Identitate", "Blocare Realizate", "Referință", "Confirmare"]
    _STEP_N       = len(_STEP_LABELS)

    _progress_pct = (_current_step - 1) / (_STEP_N - 1) if _STEP_N > 1 else 1.0
    st.progress(_progress_pct)
    _step_parts = [
        f"✓ {lbl}" if i + 1 < _current_step
        else f"**{lbl}**" if i + 1 == _current_step
        else lbl
        for i, lbl in enumerate(_STEP_LABELS)
    ]
    st.caption(f"Pasul {_current_step} din {_STEP_N} — " + " › ".join(_step_parts))

    if _current_step == 1:
        st.markdown("**Pasul 1 — Identitate scenariu**")
        st.caption(
            "Codul scenariului trebuie să respecte formatul **RF\\<LL\\>\\_\\<AAAA\\>** "
            "— ex: RF09\\_2025 · RF12\\_2026. "
            "Formatul este obligatoriu deoarece luna și anul sunt deduse automat din cod în calcule."
        )
        _wiz_year = st.number_input(
            "An fiscal", min_value=2020, max_value=2035,
            value=st.session_state["rf_wiz_year"], key="rf_step1_year",
        )
        _wiz_month = st.selectbox(
            "Luna prognozei",
            options=list(_MONTH_NAMES.keys()),
            format_func=lambda m: f"{m:02d} — {_MONTH_NAMES[m]}",
            index=st.session_state["rf_wiz_month"] - 1,
            key="rf_step1_month",
        )
        _suggested_code = f"RF{_wiz_month:02d}_{_wiz_year}"
        _wiz_name = st.text_input(
            "Cod scenariu",
            value=st.session_state["rf_wiz_name"] or _suggested_code,
            placeholder=_suggested_code,
            key="rf_step1_name",
            help="Format obligatoriu: RF<LL>_<AAAA>  ex: RF09_2025",
        )
        _wiz_clean  = (_wiz_name or "").strip().upper()
        _code_valid = bool(_RF_CODE_RE.match(_wiz_clean))

        if _wiz_clean and not _code_valid:
            st.error(
                "Format invalid. Cod acceptat: **RF\\<LL\\>\\_\\<AAAA\\>**  "
                "ex: RF09\\_2025, RF12\\_2026",
            )
        elif _wiz_clean and _code_valid:
            st.success(f"Cod valid: **{_wiz_clean}**")

        if st.button(
            "Pasul următor →", key="rf_next_1", type="primary",
            disabled=not _code_valid,
        ):
            st.session_state["rf_wiz_name"]      = _wiz_clean
            st.session_state["rf_wiz_year"]       = int(_wiz_year)
            st.session_state["rf_wiz_month"]      = int(_wiz_month)
            st.session_state["rf_wizard_step"]    = 2
            st.rerun()

    elif _current_step == 2:
        st.markdown("**Pasul 2 — Blocare Realizate**")
        st.caption(
            "Defineste până la ce perioadă datele provin din Realizate (ACT). "
            "Perioadele ulterioare vor folosi valorile prognozei."
        )
        _a2c1, _a2c2 = st.columns(2)
        with _a2c1:
            _act_month = st.selectbox(
                "Realizate până în — lună",
                options=list(_MONTH_NAMES.keys()),
                format_func=lambda m: f"{m:02d} — {_MONTH_NAMES[m]}",
                index=st.session_state["rf_wiz_act_month"] - 1,
                key="rf_step2_act_month",
            )
        with _a2c2:
            _act_year = st.number_input(
                "Realizate până în — an",
                min_value=2020, max_value=2035,
                value=st.session_state["rf_wiz_act_year"],
                key="rf_step2_act_year",
            )
        st.success(
            f"Realizate blocate până în: **{_MONTH_NAMES[_act_month]} {_act_year}** "
            f"— perioadele 1–{_act_month} din {_act_year} vor fi citite din ACT."
        )
        _b2a, _b2b = st.columns(2)
        with _b2a:
            if st.button("← Înapoi", key="rf_back_2"):
                st.session_state["rf_wizard_step"] = 1
                st.rerun()
        with _b2b:
            if st.button("Pasul următor →", key="rf_next_2", type="primary"):
                st.session_state["rf_wiz_act_month"] = int(_act_month)
                st.session_state["rf_wiz_act_year"]  = int(_act_year)
                st.session_state["rf_wizard_step"]   = 3
                st.rerun()

    elif _current_step == 3:
        st.markdown("**Pasul 3 — Scenariu de referință**")
        st.caption(
            "Scenariul față de care se calculează abaterile în rapoarte și Dashboard. "
            "De obicei: Bugetul anului sau RF-ul anterior. Opțional."
        )
        _ref_opts = ["(Niciunul)"] + (
            sorted(_dim_df["scenario_code"].dropna().tolist(), reverse=True)
            if not _dim_df.empty and "scenario_code" in _dim_df.columns else []
        )
        _prev_ref = st.session_state.get("rf_wiz_ref")
        _ref_default = _ref_opts.index(_prev_ref) if _prev_ref in _ref_opts else 0
        _ref_sel = st.selectbox(
            "Scenariu de referință implicit",
            _ref_opts,
            index=_ref_default,
            key="rf_step3_ref",
        )
        if _ref_sel and _ref_sel != "(Niciunul)":
            st.info(f"Abaterile vor fi calculate față de: **{_ref_sel}**")
        _b3a, _b3b = st.columns(2)
        with _b3a:
            if st.button("← Înapoi", key="rf_back_3"):
                st.session_state["rf_wizard_step"] = 2
                st.rerun()
        with _b3b:
            if st.button("Pasul următor →", key="rf_next_3", type="primary"):
                st.session_state["rf_wiz_ref"]     = None if _ref_sel == "(Niciunul)" else _ref_sel
                st.session_state["rf_wizard_step"] = 4
                st.rerun()

    elif _current_step == 4:
        st.markdown("**Pasul 4 — Confirmare și creare**")
        _wz = {
            "code":  st.session_state.get("rf_wiz_name", ""),
            "year":  st.session_state.get("rf_wiz_year",  datetime.date.today().year),
            "month": st.session_state.get("rf_wiz_month", 1),
            "am":    st.session_state.get("rf_wiz_act_month", 3),
            "ay":    st.session_state.get("rf_wiz_act_year",  datetime.date.today().year),
            "ref":   st.session_state.get("rf_wiz_ref"),
        }
        with st.container(border=True):
            st.caption("Sumar creare scenariu RF")
            st.dataframe(
                pd.DataFrame([
                    ("Cod scenariu",       _wz["code"] or "—"),
                    ("An fiscal",          str(_wz["year"])),
                    ("Luna prognozei",     f'{_wz["month"]:02d} — {_MONTH_NAMES.get(_wz["month"], "")}'),
                    ("Realizate pana in",  f'{_MONTH_NAMES.get(_wz["am"], "?")} {_wz["ay"]}'),
                    ("Referinta",          _wz["ref"] or "—"),
                ], columns=["Camp", "Valoare"]),
                use_container_width=True,
                hide_index=True,
            )
        if not _wz["code"]:
            st.error("Codul scenariului lipseste. Reveniti la Pasul 1.")

        _b4a, _b4b, _b4c = st.columns([1, 1, 2])
        with _b4a:
            if st.button("← Inapoi", key="rf_back_4"):
                st.session_state["rf_wizard_step"] = 3
                st.rerun()
        with _b4b:
            if st.button("Reseteaza", key="rf_reset_4"):
                for _rk in ["rf_wizard_step", "rf_wiz_name", "rf_wiz_year",
                            "rf_wiz_month", "rf_wiz_act_month", "rf_wiz_act_year", "rf_wiz_ref"]:
                    st.session_state.pop(_rk, None)
                st.rerun()
        with _b4c:
            if st.button(
                "Creeaza scenariul RF",
                key="rf_create_btn",
                type="primary",
                disabled=not _wz["code"],
                use_container_width=True,
            ):
                with st.spinner(f"Se creeaza scenariul {_wz['code']}..."):
                    _ok_r, _msg_r = _create_scenario(
                        code=_wz["code"],
                        stype="RF",
                        actuals_through_period_id=_wz["am"],
                        reference_scenario_code=_wz["ref"],
                    )
                if _ok_r:
                    _clear_caches()
                    for _rk in ["rf_wizard_step", "rf_wiz_name", "rf_wiz_year",
                                "rf_wiz_month", "rf_wiz_act_month", "rf_wiz_act_year", "rf_wiz_ref",
                                "rf_step1_year", "rf_step1_month", "rf_step1_name",
                                "rf_step2_act_month", "rf_step2_act_year", "rf_step3_ref"]:
                        st.session_state.pop(_rk, None)
                    st.toast(f"✅ {_msg_r}", icon="🎉")
                    st.rerun()
                else:
                    st.error(_msg_r)


with _tab_bdg:
    st.markdown("**Creare scenariu Buget (BDG)**")
    st.caption(
        "Codul trebuie să respecte formatul **BDG\\_\\<AAAA\\>** — ex: BDG\\_2026. "
        "Formatul este obligatoriu pentru deducerea automată a anului fiscal."
    )
    with st.form("bdg_create_form", clear_on_submit=False):
        _bdg_year = st.number_input(
            "An fiscal buget",
            min_value=2020, max_value=2035,
            value=datetime.date.today().year + 1,
            key="bdg_form_year",
        )
        _bdg_suggested = f"BDG_{_bdg_year}"
        _bdg_code = st.text_input(
            "Cod scenariu BDG",
            value=_bdg_suggested,
            placeholder=_bdg_suggested,
            help="Format obligatoriu: BDG_<AAAA>  ex: BDG_2026",
        )
        _bdg_ref_opts = ["(Niciun scenariu)"] + (
            sorted(_dim_df["scenario_code"].dropna().tolist(), reverse=True)
            if not _dim_df.empty and "scenario_code" in _dim_df.columns else []
        )
        _bdg_ref = st.selectbox(
            "Scenariu de referință (comparare)",
            _bdg_ref_opts,
            key="bdg_form_ref",
        )
        _bdg_submitted = st.form_submit_button("Creeaza scenariul BDG", type="primary")

    if _bdg_submitted:
        _bdg_clean = (_bdg_code or "").strip().upper()
        if not _bdg_clean:
            st.error("Codul scenariului este obligatoriu.")
        elif not _BDG_CODE_RE.match(_bdg_clean):
            st.error(
                "Format invalid. Cod acceptat: **BDG\\_\\<AAAA\\>**  ex: BDG\\_2026",
            )
        else:
            _bdg_ref_val = None if _bdg_ref == "(Niciun scenariu)" else _bdg_ref
            with st.spinner(f"Se creeaza scenariul {_bdg_clean}..."):
                _ok_b, _msg_b = _create_scenario(
                    code=_bdg_clean,
                    stype="BDG",
                    actuals_through_period_id=None,
                    reference_scenario_code=_bdg_ref_val,
                )
            if _ok_b:
                st.success(_msg_b)
                _clear_caches()
            else:
                st.error(_msg_b)


with _tab_act:
    st.markdown("**Înregistrare scenariu Realizate (ACT)**")
    st.caption(
        "Scenariile ACT reprezintă date reale importate la închiderea anuală. "
        "Formatul codului: **ACT\\_\\<AAAA\\>** — ex: ACT\\_2025. "
        "Odată create, scenariile ACT **nu pot fi șterse** din registru."
    )

    with st.form("act_create_form", clear_on_submit=False):
        _act_year = st.number_input(
            "An fiscal",
            min_value=2020, max_value=2035,
            value=datetime.date.today().year,
            key="act_form_year",
        )
        _act_suggested = f"ACT_{int(_act_year)}"
        _act_code_input = st.text_input(
            "Cod scenariu ACT",
            value=_act_suggested,
            placeholder=_act_suggested,
            help="Format obligatoriu: ACT_<AAAA>  ex: ACT_2025",
            key="act_form_code",
        )
        _act_ref_opts = ["(Niciunul)"] + (
            sorted(_dim_df["scenario_code"].dropna().tolist(), reverse=True)
            if not _dim_df.empty and "scenario_code" in _dim_df.columns else []
        )
        _act_ref = st.selectbox(
            "Scenariu de referință (opțional)",
            _act_ref_opts,
            key="act_form_ref",
            help="Scenariul față de care se calculează abaterile (ex: bugetul anului)",
        )
        _act_submitted = st.form_submit_button("Înregistrează scenariul ACT", type="primary")

    if _act_submitted:
        _act_clean = (_act_code_input or "").strip().upper()
        if not _act_clean:
            st.error("Codul scenariului este obligatoriu.")
        elif not re.match(r"^ACT_\d{4}$", _act_clean, re.IGNORECASE):
            st.error("Format invalid. Cod acceptat: **ACT\\_\\<AAAA\\>** — ex: ACT\\_2025")
        else:
            _act_ref_val = None if _act_ref == "(Niciunul)" else _act_ref
            with st.spinner(f"Se înregistrează scenariul {_act_clean}..."):
                _ok_act, _msg_act = _create_scenario(
                    code=_act_clean,
                    stype="ACT",
                    actuals_through_period_id=None,
                    reference_scenario_code=_act_ref_val,
                )
            if _ok_act:
                st.success(_msg_act)
                _clear_caches()
                st.balloons()
            else:
                st.error(_msg_act)

