"""Configurare — Gestionare dimensiuni, date financiare și ierarhii."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
import pandas as pd
from io import StringIO, BytesIO

from streamlit_app.utils.state import init_session_state
from streamlit_app.utils.cache import (
    get_dim_entities, get_dim_accounts, get_dim_departments,
    get_dim_coverages, get_dim_scenarios, get_dim_periods,
    get_import_batches, get_dim_hierarchy,
)
from streamlit_app.utils.theme import (
    apply_theme, page_header, section_header,
    fmt_fin, C_POS, C_NEG, C_NEUTRAL,
)
from database.connection import get_connection

try:
    st.set_page_config(page_title="Configurare — FinPlan", layout="wide")
except Exception:
    pass
init_session_state()
apply_theme()

page_header("Configurare sistem")

TABS = [
    "Entitate", "Centru de cost", "Coverage",
    "Conturi", "Perioade", "Ierarhii", "Import Date",
]
tab_entity, tab_dept, tab_cov, tab_acc, tab_per, tab_hier, tab_import = st.tabs(TABS)



def _db_insert(table: str, row: dict) -> bool:
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cols = ", ".join(row.keys())
        placeholders = ", ".join(["?"] * len(row))
        cursor.execute(
            f"INSERT INTO dbo.{table} ({cols}) VALUES ({placeholders})",
            list(row.values()),
        )
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Eroare BD: {e}")
        return False


def _db_delete(table: str, pk_col: str, pk_val) -> bool:
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(f"DELETE FROM dbo.{table} WHERE {pk_col} = ?", pk_val)
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Eroare ștergere BD: {e}")
        return False


def _render_dim_tab(
    tab,
    dim_name: str,
    df: pd.DataFrame,
    table_name: str,
    pk_col: str,
    display_cols: list,
    required_cols: list,
    labels: dict = None,
):
    """Randare tab dimensiune cu upload, tabel, adăugare și ștergere."""
    labels = labels or {}

    with tab:
        section_header(dim_name)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total înregistrări", len(df))
        if "is_active" in df.columns:
            c2.metric("Active",   int(df["is_active"].sum()))
            c3.metric("Inactive", int((~df["is_active"].astype(bool)).sum()))

        st.divider()

        left, right = st.columns([1, 2])

        with left:
            with st.expander("Încarcă fișier (CSV / Excel)", expanded=False):
                uploaded = st.file_uploader(
                    "Fișier", type=["csv", "xlsx"],
                    key=f"upload_{dim_name}",
                    label_visibility="collapsed",
                )
                if uploaded:
                    try:
                        if uploaded.name.endswith(".csv"):
                            df_up = pd.read_csv(StringIO(uploaded.read().decode("utf-8")))
                        else:
                            df_up = pd.read_excel(uploaded)

                        missing = [c for c in required_cols if c not in df_up.columns]
                        if missing:
                            st.error(f"Coloane lipsă în fișier: {missing}")
                        else:
                            name_col = required_cols[0]
                            if not df.empty and name_col in df.columns and name_col in df_up.columns:
                                existing_vals = set(df[name_col].dropna().astype(str).tolist())
                                dup_mask = df_up[name_col].astype(str).isin(existing_vals)
                                dup_count = int(dup_mask.sum())
                                if dup_count > 0:
                                    dup_names = df_up.loc[dup_mask, name_col].head(5).tolist()
                                    st.warning(
                                        f"{dup_count} înregistrări există deja și vor fi sărite: "
                                        f"{', '.join(str(n) for n in dup_names)}"
                                        + (" și altele..." if dup_count > 5 else "")
                                    )
                                    df_up = df_up[~dup_mask].reset_index(drop=True)

                            if df_up.empty:
                                st.info("Toate rândurile din fișier există deja. Nimic de importat.")
                            else:
                                st.success(f"{len(df_up)} rânduri noi detectate")
                                st.dataframe(df_up[required_cols].head(10), use_container_width=True)

                                if st.button(
                                    f"Importă {len(df_up)} rânduri",
                                    key=f"import_btn_{dim_name}",
                                    type="primary",
                                ):
                                    errors = 0
                                    for _, row in df_up.iterrows():
                                        ok = _db_insert(
                                            table_name,
                                            {c: row[c] for c in required_cols if pd.notna(row.get(c))},
                                        )
                                        if not ok:
                                            errors += 1
                                    if errors == 0:
                                        st.success("Import finalizat!")
                                        st.cache_data.clear()
                                        st.rerun()
                                    else:
                                        st.warning(f"{errors} erori la import.")
                    except Exception as e:
                        st.error(f"Eroare citire fișier: {e}")

                template_df = pd.DataFrame({c: [] for c in required_cols})
                st.download_button(
                    "Șablon CSV",
                    template_df.to_csv(index=False).encode("utf-8"),
                    f"sablon_{table_name.lower()}.csv",
                    "text/csv",
                    use_container_width=True,
                    key=f"tpl_{dim_name}",
                )

            st.divider()

            st.markdown("#### Adaugă înregistrare")
            _ver_key = f"form_ver_{dim_name}"
            if _ver_key not in st.session_state:
                st.session_state[_ver_key] = 0
            _ver = st.session_state[_ver_key]

            new_vals = {}
            for col in required_cols:
                label = labels.get(col, col.replace("_", " ").title())
                new_vals[col] = st.text_input(
                    label,
                    key=f"new_{dim_name}_{col}_v{_ver}",
                    placeholder=f"Introdu {label.lower()}...",
                )

            if st.button("Adaugă", key=f"add_{dim_name}", type="primary", use_container_width=True):
                if all(str(v).strip() for v in new_vals.values()):
                    if _db_insert(table_name, new_vals):
                        st.success("Înregistrare adăugată!")
                        st.session_state[_ver_key] += 1
                        st.cache_data.clear()
                        st.rerun()
                else:
                    st.warning("Completează toate câmpurile obligatorii.")

        with right:
            st.markdown(f"#### Date curente — {dim_name} ({len(df)} rânduri)")

            search = st.text_input("Caută...", key=f"search_{dim_name}", placeholder="Cod, nume...")
            show_df = df[[c for c in display_cols if c in df.columns]].copy()
            if search:
                mask = show_df.apply(
                    lambda col: col.astype(str).str.contains(search, case=False, na=False)
                ).any(axis=1)
                show_df = show_df[mask]

            st.dataframe(show_df, use_container_width=True, height=380)

            col_exp, col_del = st.columns(2)
            with col_exp:
                st.download_button(
                    "Export CSV",
                    df.to_csv(index=False).encode("utf-8"),
                    f"{table_name.lower()}.csv",
                    "text/csv",
                    use_container_width=True,
                    key=f"exp_{dim_name}",
                )
            with col_del:
                if not df.empty and pk_col in df.columns:
                    del_pk = st.selectbox(
                        "ID de șters",
                        df[pk_col].astype(str).tolist(),
                        key=f"del_sel_{dim_name}",
                        label_visibility="collapsed",
                    )
                    if st.button("Șterge", key=f"del_{dim_name}", type="secondary", use_container_width=True):
                        if _db_delete(table_name, pk_col, del_pk):
                            st.success(f"ID {del_pk} șters.")
                            st.cache_data.clear()
                            st.rerun()



with tab_entity:
    _ent_df = get_dim_entities()
    section_header("Entitate")

    _ec1, = st.columns(1)[:1]
    _ec1.metric("Total entități", len(_ent_df))


    st.divider()
    _eleft, _eright = st.columns([1, 2])

    with _eleft:
        with st.expander("Încarcă fișier (CSV / Excel)", expanded=False):
            _eup = st.file_uploader("Fișier", type=["csv", "xlsx"],
                                     key="upload_Entitate", label_visibility="collapsed")
            if _eup:
                try:
                    _eup_df = pd.read_csv(StringIO(_eup.read().decode("utf-8"))) \
                              if _eup.name.endswith(".csv") else pd.read_excel(_eup)
                    _req = ["entity_name"]
                    _missing = [c for c in ["entity_name"] if c not in _eup_df.columns]
                    if _missing:
                        st.error(f"Coloane lipsă: {_missing}")
                    else:
                        _existing_names = set(_ent_df["entity_name"].dropna().astype(str).tolist())
                        _dup_mask = _eup_df["entity_name"].astype(str).isin(_existing_names)
                        if _dup_mask.sum() > 0:
                            st.warning(f"{int(_dup_mask.sum())} entități există deja și vor fi sărite.")
                            _eup_df = _eup_df[~_dup_mask].reset_index(drop=True)
                        if _eup_df.empty:
                            st.info("Toate rândurile există deja.")
                        else:
                            st.success(f"{len(_eup_df)} rânduri noi")
                            st.dataframe(_eup_df[["entity_name"]].head(10))
                            if st.button(f"Importă {len(_eup_df)} rânduri", key="import_btn_Entitate", type="primary"):
                                _errs = 0
                                for _, _er in _eup_df.iterrows():
                                    _ins = {"entity_name": _er["entity_name"]}
                                    if not _db_insert("DimEntity", _ins):
                                        _errs += 1
                                if _errs == 0:
                                    st.success("Import finalizat!")
                                    st.cache_data.clear()
                                    st.rerun()
                except Exception as _eex:
                    st.error(f"Eroare: {_eex}")

            _etpl_cols = ["entity_name"]
            st.download_button("Șablon CSV",
                               pd.DataFrame({c: [] for c in _etpl_cols}).to_csv(index=False).encode("utf-8"),
                               "sablon_dimEntity.csv", "text/csv",
                               use_container_width=True, key="tpl_Entitate")

        st.divider()
        st.markdown("#### Adaugă entitate")
        _ever_key = "form_ver_Entitate"
        if _ever_key not in st.session_state:
            st.session_state[_ever_key] = 0
        _ever = st.session_state[_ever_key]

        _new_ename = st.text_input("Nume entitate", key=f"new_Entitate_entity_name_v{_ever}",
                                    placeholder="Introdu numele entității...")

        if st.button("Adaugă", key="add_Entitate", type="primary", use_container_width=True):
            if _new_ename.strip():
                _ins_row = {"entity_name": _new_ename.strip()}
                if _db_insert("DimEntity", _ins_row):
                    st.success(f"Entitate **{_new_ename.strip()}** adăugată!")
                    st.session_state[_ever_key] += 1
                    st.cache_data.clear()
                    st.rerun()
            else:
                st.warning("Completează numele entității.")

    with _eright:
        _edisp_cols = ["entity_id", "entity_name"]
        _esearch = st.text_input("Caută...", key="search_Entitate", placeholder="Cod, nume...")
        _eshow = _ent_df[[c for c in _edisp_cols if c in _ent_df.columns]].copy()
        if _esearch:
            _emask = _eshow.apply(lambda col: col.astype(str).str.contains(_esearch, case=False, na=False)).any(axis=1)
            _eshow = _eshow[_emask]

        st.dataframe(_eshow, use_container_width=True, height=380, hide_index=True)

        _eexp_c, _edel_c = st.columns(2)
        with _eexp_c:
            st.download_button("Export CSV", _ent_df.to_csv(index=False).encode("utf-8"),
                               "DimEntity.csv", "text/csv",
                               use_container_width=True, key="exp_Entitate")
        with _edel_c:
            if not _ent_df.empty and "entity_id" in _ent_df.columns:
                _edel_pk = st.selectbox("ID de șters", _ent_df["entity_id"].astype(str).tolist(),
                                         key="del_sel_Entitate", label_visibility="collapsed")
                if st.button("Șterge", key="del_Entitate", type="secondary", use_container_width=True):
                    if _db_delete("DimEntity", "entity_id", _edel_pk):
                        st.success(f"ID {_edel_pk} șters.")
                        st.cache_data.clear()
                        st.rerun()

_render_dim_tab(
    tab_dept, "Centru de cost", get_dim_departments(),
    table_name="DimDepartment", pk_col="department_id",
    display_cols=["department_id", "department_name"],
    required_cols=["department_name"],
    labels={"department_name": "Nume centru de cost"},
)

_render_dim_tab(
    tab_cov, "Coverage", get_dim_coverages(),
    table_name="DimCoverage", pk_col="coverage_id",
    display_cols=["coverage_id", "coverage_name"],
    required_cols=["coverage_name"],
    labels={"coverage_name": "Denumire coverage"},
)

with tab_acc:
    acc_df = get_dim_accounts()
    section_header("Conturi")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total conturi", len(acc_df))
    if not acc_df.empty and "statement_type" in acc_df.columns:
        for i, stype in enumerate(acc_df["statement_type"].dropna().unique()[:3]):
            [c2, c3, c4][i].metric(stype, int((acc_df["statement_type"] == stype).sum()))

    st.divider()
    left_acc, right_acc = st.columns([1, 2])

    with left_acc:
        with st.expander("Încarcă fișier conturi", expanded=False):
            up_acc = st.file_uploader(
                "Fișier conturi", type=["csv", "xlsx"],
                key="upload_acc", label_visibility="collapsed",
            )
            if up_acc:
                try:
                    if up_acc.name.endswith(".csv"):
                        df_acc_up = pd.read_csv(StringIO(up_acc.read().decode("utf-8")))
                    else:
                        df_acc_up = pd.read_excel(up_acc)
                    req = ["account_code", "account_name", "statement_type"]
                    missing = [c for c in req if c not in df_acc_up.columns]
                    if missing:
                        st.error(f"Coloane lipsă: {missing}")
                    else:
                        if not acc_df.empty and "account_code" in acc_df.columns:
                            existing_codes = set(acc_df["account_code"].dropna().astype(str).tolist())
                            dup_mask = df_acc_up["account_code"].astype(str).isin(existing_codes)
                            dup_count = int(dup_mask.sum())
                            if dup_count > 0:
                                st.warning(
                                    f"{dup_count} coduri de cont există deja și vor fi sărite: "
                                    + ", ".join(df_acc_up.loc[dup_mask, "account_code"].head(5).astype(str).tolist())
                                )
                                df_acc_up = df_acc_up[~dup_mask].reset_index(drop=True)

                        if df_acc_up.empty:
                            st.info("Toate conturile din fișier există deja.")
                        else:
                            st.success(f"{len(df_acc_up)} conturi noi detectate")
                            st.dataframe(df_acc_up[req].head(10), use_container_width=True)
                            if st.button("Importă conturi", type="primary"):
                                errs = 0
                                for _, row in df_acc_up.iterrows():
                                    if not _db_insert("DimAccount", {
                                        "account_code":   str(row["account_code"]),
                                        "account_name":   str(row["account_name"]),
                                        "statement_type": str(row["statement_type"]),
                                    }):
                                        errs += 1
                                if errs == 0:
                                    st.success("Import finalizat!")
                                    st.cache_data.clear()
                                    st.rerun()
                                else:
                                    st.warning(f"{errs} erori.")
                except Exception as e:
                    st.error(f"Eroare: {e}")

            tpl = pd.DataFrame({"account_code": [], "account_name": [], "statement_type": []})
            st.download_button(
                "Șablon CSV",
                tpl.to_csv(index=False).encode("utf-8"),
                "sablon_account.csv", "text/csv",
                use_container_width=True,
            )

        st.divider()
        st.markdown("#### Adaugă cont")

        _acc_ver_key = "form_ver_acc"
        if _acc_ver_key not in st.session_state:
            st.session_state[_acc_ver_key] = 0
        _acc_ver = st.session_state[_acc_ver_key]

        new_code = st.text_input("Cod cont",  key=f"new_acc_code_v{_acc_ver}", placeholder="ex: 6010")
        new_name = st.text_input("Nume cont", key=f"new_acc_name_v{_acc_ver}", placeholder="ex: Cheltuieli salariale")
        new_type = st.selectbox("Tip situație financiară", ["PL", "BS", "CF"], key="new_acc_type")
        if st.button("Adaugă cont", type="primary", use_container_width=True):
            if new_code.strip() and new_name.strip():
                if _db_insert("DimAccount", {
                    "account_code":   new_code.strip(),
                    "account_name":   new_name.strip(),
                    "statement_type": new_type,
                }):
                    st.success("Cont adăugat!")
                    st.session_state[_acc_ver_key] += 1
                    st.cache_data.clear()
                    st.rerun()
            else:
                st.warning("Completează codul și numele contului.")

    with right_acc:
        st.markdown(f"#### Conturi ({len(acc_df)} total)")
        filter_cols = st.columns(2)
        with filter_cols[0]:
            filter_type = st.multiselect(
                "Tip situație",
                options=acc_df["statement_type"].dropna().unique().tolist() if not acc_df.empty else [],
                key="acc_filter_type",
            )
        with filter_cols[1]:
            search_acc = st.text_input("Caută cont...", key="search_acc", placeholder="Cod sau nume...")

        show_acc = acc_df.copy()
        if filter_type:
            show_acc = show_acc[show_acc["statement_type"].isin(filter_type)]
        if search_acc:
            mask = show_acc.apply(
                lambda col: col.astype(str).str.contains(search_acc, case=False, na=False)
            ).any(axis=1)
            show_acc = show_acc[mask]

        st.dataframe(
            show_acc[["account_id", "account_code", "account_name", "statement_type"]],
            use_container_width=True, height=380,
        )
        st.download_button(
            "Export CSV", acc_df.to_csv(index=False).encode("utf-8"),
            "dim_account.csv", "text/csv", key="exp_acc",
        )


with tab_per:
    periods_df = get_dim_periods()
    section_header("Perioade")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total perioade", len(periods_df))
    if not periods_df.empty:
        if "is_month" in periods_df.columns:
            c2.metric("Luni", int(periods_df["is_month"].fillna(0).astype(int).sum()))
        if "quarter_number" in periods_df.columns:
            c3.metric("Trimestre distincte", periods_df["quarter_number"].dropna().nunique())

    st.divider()

    if not periods_df.empty:
        search_p = st.text_input("Caută perioadă...", key="search_per")
        show_per = periods_df.copy()
        if search_p:
            mask = show_per.apply(
                lambda col: col.astype(str).str.contains(search_p, case=False, na=False)
            ).any(axis=1)
            show_per = show_per[mask]

        display_cols_p = [
            "period_id", "period_name", "period_code",
            "month_number", "quarter_number", "quarter_name",
            "is_month", "is_opening_balance", "is_year_end_adjustment", "sort_order",
        ]
        st.dataframe(
            show_per[[c for c in display_cols_p if c in show_per.columns]],
            use_container_width=True, height=450,
        )
        st.download_button(
            "Export CSV", periods_df.to_csv(index=False).encode("utf-8"),
            "dim_period.csv", "text/csv",
        )
    else:
        st.info("Nu există perioade configurate.")


with tab_hier:
    section_header("Întreținere ierarhii")
    st.caption(
        "Ierarhiile definesc structura de agregare pentru rapoarte — de exemplu, "
        "cum se grupează conturile în categorii principale sau cum se organizează "
        "entitățile pe țări/regiuni."
    )

    _DIM_TYPE_OPTIONS = {
        "Conturi (account)":        "account",
        "Entități (entity)":        "entity",
        "Centre de cost (department)": "department",
    }
    _hier_dim_sel = st.selectbox(
        "Dimensiune ierarhie",
        options=list(_DIM_TYPE_OPTIONS.keys()),
        key="hier_dim_sel",
    )
    _hier_dim_type = _DIM_TYPE_OPTIONS[_hier_dim_sel]

    try:
        _hier_df_raw = get_dim_hierarchy(_hier_dim_type)
    except Exception as _e_hier:
        _hier_df_raw = pd.DataFrame()
        st.warning(f"Nu s-a putut încărca ierarhia: {_e_hier}")

    st.divider()
    left_hier, right_hier = st.columns([1, 2])

    with left_hier:
        st.markdown("#### Adaugă legătură ierarhică")
        _hier_ver_key = f"form_ver_hier_{_hier_dim_type}"
        if _hier_ver_key not in st.session_state:
            st.session_state[_hier_ver_key] = 0
        _hier_ver = st.session_state[_hier_ver_key]

        _new_parent = st.text_input(
            "Nod părinte", key=f"hier_parent_v{_hier_ver}",
            placeholder="ex: Venituri Operaționale",
        )
        _new_child = st.text_input(
            "Nod copil", key=f"hier_child_v{_hier_ver}",
            placeholder="ex: Venituri Dobânzi",
        )
        _new_level = st.number_input(
            "Nivel (opțional)", min_value=1, max_value=10, value=1,
            key=f"hier_level_v{_hier_ver}",
        )

        if st.button("Adaugă legătură", type="primary", use_container_width=True, key="hier_add_btn"):
            if _new_parent.strip() and _new_child.strip():
                _ok_hier = _db_insert("DimHierarchy", {
                    "dimension_type": _hier_dim_type,
                    "parent_node":    _new_parent.strip(),
                    "child_node":     _new_child.strip(),
                    "level_number":   int(_new_level),
                })
                if _ok_hier:
                    st.success(f"Legătură adăugată: **{_new_parent.strip()}** → **{_new_child.strip()}**")
                    st.session_state[_hier_ver_key] += 1
                    st.cache_data.clear()
                    st.rerun()
            else:
                st.warning("Completează atât nodul părinte cât și nodul copil.")

        st.divider()
        st.markdown("#### Ștergere legătură")
        if not _hier_df_raw.empty:
            _pk_hier_col = next(
                (c for c in ["hierarchy_id", "id"] if c in _hier_df_raw.columns), None
            )
            if _pk_hier_col:
                _del_hier_id = st.selectbox(
                    "ID de șters",
                    _hier_df_raw[_pk_hier_col].astype(str).tolist(),
                    key="hier_del_sel",
                    label_visibility="visible",
                )
                if st.button("Șterge legătură", type="secondary", use_container_width=True, key="hier_del_btn"):
                    if _db_delete("DimHierarchy", _pk_hier_col, _del_hier_id):
                        st.success(f"Legătura ID {_del_hier_id} a fost ștearsă.")
                        st.cache_data.clear()
                        st.rerun()
            else:
                st.caption("Tabelul ierarhie nu are o coloană ID identificabilă.")

        st.divider()
        with st.expander("Încarcă ierarhie din fișier (CSV)", expanded=False):
            _hier_upload = st.file_uploader(
                "Fișier ierarhie", type=["csv", "xlsx"],
                key=f"upload_hier_{_hier_dim_type}",
                label_visibility="collapsed",
            )
            if _hier_upload:
                try:
                    if _hier_upload.name.endswith(".csv"):
                        _df_hier_up = pd.read_csv(StringIO(_hier_upload.read().decode("utf-8")))
                    else:
                        _df_hier_up = pd.read_excel(_hier_upload)

                    _req_hier = ["parent_node", "child_node"]
                    _miss_hier = [c for c in _req_hier if c not in _df_hier_up.columns]
                    if _miss_hier:
                        st.error(f"Coloane lipsă: {_miss_hier}")
                    else:
                        if not _hier_df_raw.empty and "parent_node" in _hier_df_raw.columns and "child_node" in _hier_df_raw.columns:
                            _existing_pairs = set(
                                zip(
                                    _hier_df_raw["parent_node"].astype(str),
                                    _hier_df_raw["child_node"].astype(str),
                                )
                            )
                            _dup_mask = _df_hier_up.apply(
                                lambda r: (str(r["parent_node"]), str(r["child_node"])) in _existing_pairs,
                                axis=1,
                            )
                            if _dup_mask.sum() > 0:
                                st.warning(f"{int(_dup_mask.sum())} perechi existente vor fi sărite.")
                                _df_hier_up = _df_hier_up[~_dup_mask].reset_index(drop=True)

                        if _df_hier_up.empty:
                            st.info("Toate legăturile există deja.")
                        else:
                            st.success(f"{len(_df_hier_up)} legături noi")
                            st.dataframe(_df_hier_up[_req_hier].head(10), use_container_width=True)
                            if st.button("Importă ierarhie", type="primary", key="hier_import_btn"):
                                _errs_h = 0
                                for _, _hr in _df_hier_up.iterrows():
                                    _row_h = {
                                        "dimension_type": _hier_dim_type,
                                        "parent_node":    str(_hr["parent_node"]),
                                        "child_node":     str(_hr["child_node"]),
                                    }
                                    if "level_number" in _df_hier_up.columns and pd.notna(_hr.get("level_number")):
                                        _row_h["level_number"] = int(_hr["level_number"])
                                    if not _db_insert("DimHierarchy", _row_h):
                                        _errs_h += 1
                                if _errs_h == 0:
                                    st.success("Import ierarhie finalizat!")
                                    st.cache_data.clear()
                                    st.rerun()
                                else:
                                    st.warning(f"{_errs_h} erori la import.")
                except Exception as _e_h_up:
                    st.error(f"Eroare citire fișier ierarhie: {_e_h_up}")

            _hier_tpl = pd.DataFrame({"parent_node": [], "child_node": [], "level_number": []})
            st.download_button(
                "Șablon CSV ierarhie",
                _hier_tpl.to_csv(index=False).encode("utf-8"),
                f"sablon_ierarhie_{_hier_dim_type}.csv", "text/csv",
                use_container_width=True,
                key=f"tpl_hier_{_hier_dim_type}",
            )

    with right_hier:
        st.markdown(f"#### Ierarhie curentă — {_hier_dim_sel} ({len(_hier_df_raw)} legături)")
        if not _hier_df_raw.empty:
            _search_hier = st.text_input(
                "Caută nod...", key="search_hier",
                placeholder="Nume nod părinte sau copil...",
            )
            _show_hier = _hier_df_raw.copy()
            if _search_hier:
                _hier_mask = _show_hier.apply(
                    lambda col: col.astype(str).str.contains(_search_hier, case=False, na=False)
                ).any(axis=1)
                _show_hier = _show_hier[_hier_mask]

            _hier_display_cols = [
                c for c in ["hierarchy_id", "dimension_type", "parent_node", "child_node", "level_number"]
                if c in _show_hier.columns
            ]
            st.dataframe(
                _show_hier[_hier_display_cols] if _hier_display_cols else _show_hier,
                use_container_width=True,
                height=440,
            )
            st.download_button(
                "Export CSV ierarhie",
                _hier_df_raw.to_csv(index=False).encode("utf-8"),
                f"ierarhie_{_hier_dim_type}.csv", "text/csv",
                key=f"exp_hier_{_hier_dim_type}",
            )
        else:
            st.info(
                f"Nu există relații ierarhice definite pentru **{_hier_dim_sel}**. "
                f"Adaugă prima legătură din panoul din stânga.",
            )


with tab_import:
    section_header("Import Date Financiare")
    st.caption("Importă date din Excel/CSV direct în FinanceFact. Fișierul trebuie să conțină coloanele corecte.")

    if st.session_state.get("_import_success_msg"):
        st.success(st.session_state["_import_success_msg"], icon="✅")
        del st.session_state["_import_success_msg"]

    batches_df = get_import_batches()

    with st.expander(
        f"Istoric importuri ({len(batches_df)} batch-uri)",
        expanded=not batches_df.empty,
    ):
        if not batches_df.empty:
            show_cols = [
                "import_batch_id", "batch_name", "file_name",
                "scenario_code", "fiscal_year", "status", "row_count", "uploaded_at",
            ]
            st.dataframe(
                batches_df[[c for c in show_cols if c in batches_df.columns]],
                use_container_width=True, height=250,
            )
        else:
            st.info("Nu există importuri anterioare.")

    st.divider()

    col_form, col_info = st.columns([1, 1])

    with col_form:
        st.markdown("#### Fișier nou")
        _upload_key = f"fin_upload_{st.session_state.get('_fin_upload_counter', 0)}"
        fin_file = st.file_uploader(
            "Fișier FinanceFact (Excel sau CSV)",
            type=["xlsx", "csv"],
            key=_upload_key,
        )

        scenarios_df = get_dim_scenarios()
        sc_options = scenarios_df["scenario_code"].tolist() if not scenarios_df.empty else []
        fin_scenario   = st.selectbox("Scenariu destinație", sc_options, key="fin_scenario_sel")
        fin_year       = st.number_input("An fiscal", value=2025, min_value=2000, max_value=2100, key="fin_year")
        fin_batch_name = st.text_input(
            "Nume lot (opțional)", key="fin_batch_name",
            placeholder="ex: Import actuale Ian 2025",
        )

        if fin_file:
            try:
                if fin_file.name.endswith(".csv"):
                    _df_prev = pd.read_csv(fin_file)
                    fin_file.seek(0)
                else:
                    _df_prev = pd.read_excel(fin_file)
                    fin_file.seek(0)

                required_fin_prev = [
                    "entity_id", "coverage_id", "department_id", "account_id",
                    "period_id", "category_id",
                    "mtd_lcl_amount", "mtd_ccy_amount", "mtd_rpt_amount",
                    "ytd_lcl_amount", "ytd_ccy_amount", "ytd_rpt_amount",
                ]
                _missing_prev = [c for c in required_fin_prev if c not in _df_prev.columns]

                with st.expander("Validare fișier — detalii", expanded=True):
                    if _missing_prev:
                        st.error(f"Coloane lipsă: {_missing_prev}. Import blocat.")
                    else:
                        st.success(f"Coloane obligatorii: toate prezente ({len(required_fin_prev)}/12)")

                        _n_rows    = len(_df_prev)
                        _periods   = sorted(_df_prev["period_id"].dropna().unique().tolist())
                        _bad_per   = [p for p in _periods if not (1 <= int(p) <= 12)]
                        _null_keys = {c: int(_df_prev[c].isna().sum())
                                      for c in ["entity_id","account_id","period_id","mtd_rpt_amount"]
                                      if _df_prev[c].isna().sum() > 0}

                        _c1, _c2, _c3 = st.columns(3)
                        _c1.metric("Rânduri total", f"{_n_rows:,}")
                        _c2.metric("Perioade găsite", f"P{_periods[0]}–P{_periods[-1]}" if _periods else "—")
                        _c3.metric("Entități unice", f"{_df_prev['entity_id'].nunique():,}")

                        _ent_df    = get_dim_entities()
                        _valid_ent = set(_ent_df["entity_id"].tolist()) if not _ent_df.empty else set()
                        _unk_ent   = set(_df_prev["entity_id"].dropna().astype(int)) - _valid_ent
                        if _unk_ent:
                            st.warning(f"entity_id necunoscuti ({len(_unk_ent)}): {sorted(list(_unk_ent))[:10]}")
                        else:
                            st.success(f"entity_id: toate valide vs DimEntity ({_df_prev['entity_id'].nunique():,} unice)")

                        _acc_df    = get_dim_accounts()
                        _valid_acc = set(_acc_df["account_id"].tolist()) if not _acc_df.empty else set()
                        _unk_acc   = set(_df_prev["account_id"].dropna().astype(int)) - _valid_acc
                        if _unk_acc:
                            st.warning(f"account_id necunoscuti ({len(_unk_acc)}): {sorted(list(_unk_acc))[:10]}")
                        else:
                            st.success(f"account_id: toate valide vs DimAccount ({_df_prev['account_id'].nunique():,} unice)")

                        if _bad_per:
                            st.error(f"period_id în afara rangului 1-12: {_bad_per}")
                        else:
                            st.success(f"period_id: toate în rangul 1-12 — perioade găsite: {_periods}")

                        if _null_keys:
                            st.warning(f"Valori null în coloane cheie: {_null_keys}")
                        else:
                            st.success("Valori null: nicio coloană cheie nu are nulluri")

                        _key_dup = ["entity_id","coverage_id","department_id","account_id","period_id"]
                        _key_dup_present = [c for c in _key_dup if c in _df_prev.columns]
                        if _key_dup_present:
                            _n_dup = _df_prev.duplicated(subset=_key_dup_present).sum()
                            if _n_dup > 0:
                                st.warning(f"Rânduri duplicate (aceeași cheie dimensională): {_n_dup:,} — vor fi inserate de 2x!")
                            else:
                                st.success("Duplicate: nicio cheie dimensională duplicată")

                        if "fiscal_year" in _df_prev.columns:
                            _fy_dist = _df_prev["fiscal_year"].value_counts().sort_index().to_dict()
                            _fy_list_prev = sorted(_df_prev["fiscal_year"].dropna().unique().astype(int).tolist())
                            st.info(f"Distribuție fiscal_year din fișier: {_fy_dist}")
                        else:
                            _fy_list_prev = [int(fin_year)]
                            st.info(f"fiscal_year nu e în fișier — se va folosi valoarea din UI: {fin_year}")

                        try:
                            _chk_conn = get_connection()
                            _chk_cur  = _chk_conn.cursor()
                            _fy_ph    = ",".join(["?"] * len(_fy_list_prev))
                            _chk_cur.execute(
                                f"SELECT COUNT(*) FROM dbo.FinanceFact "
                                f"WHERE scenario_code = ? AND fiscal_year IN ({_fy_ph})",
                                fin_scenario, *_fy_list_prev,
                            )
                            _existing_rows = int(_chk_cur.fetchone()[0])
                            _chk_conn.close()
                            if _existing_rows > 0:
                                st.warning(
                                    f"Exista deja **{_existing_rows:,} randuri** in FinanceFact "
                                    f"pentru **{fin_scenario}** / {_fy_list_prev}. "
                                    "Vor fi sterse automat inainte de import."
                                )
                            else:
                                st.success(f"FinanceFact: nu exista date anterioare pentru {fin_scenario} / {_fy_list_prev}")
                        except Exception:
                            pass

            except Exception as _prev_err:
                st.warning(f"Preview validare indisponibil: {_prev_err}")

        if fin_file and st.button("Importă date financiare", type="primary", use_container_width=True):
            from datetime import datetime as _dt
            _bname_input = fin_batch_name.strip() or fin_file.name
            _existing_batches = (
                set(batches_df["batch_name"].dropna().astype(str).tolist())
                if not batches_df.empty and "batch_name" in batches_df.columns
                else set()
            )
            if _bname_input in _existing_batches:
                if fin_delete_before:
                    _bname_check = f"{_bname_input} [{_dt.now().strftime('%d.%m %H:%M')}]"
                else:
                    st.error(
                        f"Exista deja un import cu numele **\"{_bname_input}\"**. "
                        "Schimba campul 'Nume lot' sau activeaza optiunea de stergere pentru re-import."
                    )
                    st.stop()
            else:
                _bname_check = _bname_input

            try:
                if fin_file.name.endswith(".csv"):
                    df_fin = pd.read_csv(StringIO(fin_file.read().decode("utf-8")))
                else:
                    df_fin = pd.read_excel(fin_file)

                required_fin = [
                    "entity_id", "coverage_id", "department_id", "account_id", "period_id",
                    "category_id", "mtd_lcl_amount", "mtd_ccy_amount", "mtd_rpt_amount",
                    "ytd_lcl_amount", "ytd_ccy_amount", "ytd_rpt_amount",
                ]
                missing_fin = [c for c in required_fin if c not in df_fin.columns]
                if missing_fin:
                    st.error(f"Coloane lipsă în fișier: {missing_fin}")
                else:
                    with st.spinner(f"Se importă {len(df_fin)} rânduri..."):
                        conn = get_connection()
                        cursor = conn.cursor()

                        batch_name = _bname_check
                        cursor.execute(
                            """INSERT INTO dbo.ImportBatch
                               (batch_name, file_name, scenario_code, fiscal_year, status, row_count)
                               VALUES (?, ?, ?, ?, 'Loading', ?)""",
                            batch_name, fin_file.name, fin_scenario, int(fin_year), len(df_fin),
                        )
                        conn.commit()
                        cursor.execute("SELECT MAX(import_batch_id) FROM dbo.ImportBatch")
                        batch_id = cursor.fetchone()[0]

                        cursor.execute(
                            "SELECT scenario_id FROM dbo.DimScenario WHERE scenario_code = ?",
                            fin_scenario,
                        )
                        row_sc = cursor.fetchone()
                        scenario_id = row_sc[0] if row_sc else None

                        if "fiscal_year" in df_fin.columns:
                            _fy_to_del = sorted(df_fin["fiscal_year"].dropna().unique().astype(int).tolist())
                        else:
                            _fy_to_del = [int(fin_year)]
                        _del_ph = ",".join(["?"] * len(_fy_to_del))
                        cursor.execute(
                            f"DELETE FROM dbo.FinanceFact "
                            f"WHERE scenario_code = ? AND fiscal_year IN ({_del_ph})",
                            fin_scenario, *_fy_to_del,
                        )
                        deleted_rows = cursor.rowcount
                        conn.commit()

                        inserted = 0
                        errors   = 0
                        for _, row in df_fin.iterrows():
                            try:
                                row_fiscal_year = (
                                    int(row["fiscal_year"])
                                    if "fiscal_year" in row and pd.notna(row["fiscal_year"])
                                    else int(fin_year)
                                )
                                cursor.execute(
                                    """INSERT INTO dbo.FinanceFact
                                       (entity_id, coverage_id, department_id, account_id, period_id,
                                        scenario_id, scenario_code, category_id, fiscal_year,
                                        mtd_lcl_amount, mtd_ccy_amount, mtd_rpt_amount,
                                        ytd_lcl_amount, ytd_ccy_amount, ytd_rpt_amount,
                                        import_batch_id, data_type)
                                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                    int(row["entity_id"]), int(row["coverage_id"]),
                                    int(row["department_id"]), int(row["account_id"]),
                                    int(row["period_id"]), scenario_id, fin_scenario,
                                    int(row["category_id"]), row_fiscal_year,
                                    float(row["mtd_lcl_amount"]), float(row["mtd_ccy_amount"]),
                                    float(row["mtd_rpt_amount"]), float(row["ytd_lcl_amount"]),
                                    float(row["ytd_ccy_amount"]), float(row["ytd_rpt_amount"]),
                                    batch_id, str(row.get("data_type", "IMPORTED")),
                                )
                                inserted += 1
                            except Exception:
                                errors += 1

                        status_final = "Loaded" if errors == 0 else "Partial"
                        cursor.execute(
                            "UPDATE dbo.ImportBatch SET status = ?, row_count = ? WHERE import_batch_id = ?",
                            status_final, inserted, batch_id,
                        )
                        conn.commit()
                        conn.close()

                    if errors == 0:
                        _del_msg = f" · {deleted_rows:,} randuri sterse inainte" if deleted_rows > 0 else ""
                        st.session_state["_import_success_msg"] = (
                            f"Import finalizat cu succes!  "
                            f"{inserted:,} randuri inserate{_del_msg}  "
                            f"· Scenariu: {fin_scenario}  · Lot ID: {batch_id}"
                        )
                        st.session_state["_fin_upload_counter"] = (
                            st.session_state.get("_fin_upload_counter", 0) + 1
                        )
                        st.session_state.pop("fin_batch_name", None)
                    else:
                        st.warning(f"Import partial: {inserted:,} randuri ok, {errors} erori.")
                    st.cache_data.clear()
                    st.rerun()

            except Exception as e:
                st.error(f"Eroare la import: {e}")
                st.exception(e)

    with col_info:
        st.markdown("#### Format fișier așteptat")
        st.markdown("""
Fișierul trebuie să conțină **cel puțin** coloanele:

| Coloană | Tip | Obligatoriu |
|---------|-----|-------------|
| `entity_id` | int | Da |
| `coverage_id` | int | Da |
| `department_id` | int | Da |
| `account_id` | int | Da |
| `period_id` | int | Da |
| `category_id` | int | Da |
| `mtd_lcl_amount` | decimal | Da |
| `mtd_ccy_amount` | decimal | Da |
| `mtd_rpt_amount` | decimal | Da |
| `ytd_lcl_amount` | decimal | Da |
| `ytd_ccy_amount` | decimal | Da |
| `ytd_rpt_amount` | decimal | Da |
| `fiscal_year` | int | opțional* |
| `data_type` | text | opțional |

**Notă:** `scenario_code` se preia din selecția de mai sus. `fiscal_year` se folosește din fișier dacă există coloana; altfel din selecția UI.
        """)

        template_cols = [
            "entity_id", "coverage_id", "department_id", "account_id", "period_id",
            "category_id", "mtd_lcl_amount", "mtd_ccy_amount", "mtd_rpt_amount",
            "ytd_lcl_amount", "ytd_ccy_amount", "ytd_rpt_amount", "data_type",
        ]
        tpl_df = pd.DataFrame({c: [] for c in template_cols})
        buf = BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            tpl_df.to_excel(writer, index=False, sheet_name="FinanceFact")
        st.download_button(
            "Descarcă șablon Excel",
            buf.getvalue(),
            "sablon_financefact.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
