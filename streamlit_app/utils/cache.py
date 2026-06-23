"""Cached data loaders for Streamlit."""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from database.load_data import (
    load_dim_entities, load_dim_accounts, load_dim_departments,
    load_dim_coverages, load_dim_scenarios, load_published_scenarios,
    load_scenarios_including_drafts,
    load_dim_hierarchy, load_dim_periods,
    load_all_fiscal_years, load_dim_products, load_dim_segments,
    load_fiscal_years_for_scenario,
    load_fact_by_scenario_code, load_fact_multi_scenario,
    load_fact_or_draft_multi,
    load_actuals_for_ml, load_active_forecast_runs,
    load_business_warnings, load_import_batches,
    load_calculation_rules,
    load_ff_adj_summary,
)
from database.load_assumptions import load_assumptions_by_scenario
from database.workflow import get_all_scenarios_with_status
from database.scenarios import get_all_scenarios_full


@st.cache_data(ttl=3600, show_spinner=False, persist="disk")
def get_dim_entities() -> pd.DataFrame:
    return load_dim_entities()


@st.cache_data(ttl=3600, show_spinner=False, persist="disk")
def get_dim_accounts() -> pd.DataFrame:
    return load_dim_accounts()


@st.cache_data(ttl=3600, show_spinner=False, persist="disk")
def get_dim_departments() -> pd.DataFrame:
    return load_dim_departments()


@st.cache_data(ttl=3600, show_spinner=False, persist="disk")
def get_dim_coverages() -> pd.DataFrame:
    return load_dim_coverages()


@st.cache_data(ttl=3600, show_spinner=False, persist="disk")
def get_dim_products() -> pd.DataFrame:
    return load_dim_products()


@st.cache_data(ttl=3600, show_spinner=False, persist="disk")
def get_dim_segments() -> pd.DataFrame:
    return load_dim_segments()


@st.cache_data(ttl=60, show_spinner=False)
def get_fiscal_years_for_scenario(scenario_code: str) -> list[int]:
    return load_fiscal_years_for_scenario(scenario_code)


@st.cache_data(ttl=3600, show_spinner=False, persist="disk")
def get_dim_scenarios() -> pd.DataFrame:
    return load_dim_scenarios()


@st.cache_data(ttl=300, show_spinner=False)
def get_published_scenarios() -> pd.DataFrame:
    """Returnează doar scenariile cu date în FinanceFact (publicate/actuale).
    Folosit în paginile de analiză și raportare — nu expune scenariile draft."""
    return load_published_scenarios()


@st.cache_data(ttl=60, show_spinner=False)
def get_scenarios_including_drafts() -> pd.DataFrame:
    """Ca get_published_scenarios, dar include și scenariile cu date în ForecastDraft
    (run cu status='success', în așteptarea aprobării de publish).
    Coloana `is_draft_only` (0/1) permite afișarea vizuală diferențiată.
    Folosit în modul 'Previzualizare draft' din paginile de analiză."""
    return load_scenarios_including_drafts()


@st.cache_data(ttl=3600, show_spinner=False, persist="disk")
def get_dim_hierarchy(dimension_name: str | None = None) -> pd.DataFrame:
    """Return raw DimHierarchy rows for the given dimension.

    The table uses an ID-based schema: node_id, parent_id, node_name, level_number, is_leaf.
    - For hierarchies WITHOUT duplicate node names (account, department, coverage):
      pass through normalize_hierarchy_df() before calling name-based tree functions.
    - For hierarchies WITH duplicate names (entity — same 'Conventional Banking' under
      every country): use build_ancestor_map_from_raw / build_hierarchy_options_from_raw
      which operate directly on this raw format.
    """
    return load_dim_hierarchy(dimension_name)


@st.cache_data(ttl=600, show_spinner=False)
def get_dim_periods() -> pd.DataFrame:
    return load_dim_periods()


@st.cache_data(ttl=60, show_spinner=False)
def get_all_fiscal_years() -> list[int]:
    """Toți anii fiscali distincți din FinanceFact."""
    return load_all_fiscal_years()


@st.cache_data(ttl=300, show_spinner=False)
def get_fact_for_scenario(scenario_code: str) -> pd.DataFrame:
    return load_fact_by_scenario_code(scenario_code)


@st.cache_data(ttl=1800, show_spinner=False, persist="disk")
def get_fact_multi(scenario_codes: tuple[str, ...]) -> pd.DataFrame:
    """Load FinanceFact overlaid with any pending MANUAL_ADJ draft adjustments.
    Folosit în paginile de editare (Ajustari, Ipoteze AI) unde overlay-ul draft e dorit."""
    return load_fact_or_draft_multi(list(scenario_codes))


@st.cache_data(ttl=300, show_spinner=False)
def get_fact_only(scenario_codes: tuple[str, ...]) -> pd.DataFrame:
    """Load FinanceFact pur — fără overlay draft, fără fallback la ForecastDraft.
    Folosit în paginile de analiză și raportare (Dashboard, Abateri, CFO, Scenarii).
    TTL 5 min, fără persist disc, pentru a reflecta imediat ajustările aprobate."""
    return load_fact_multi_scenario(list(scenario_codes))


@st.cache_data(ttl=300, show_spinner=False, persist="disk")
def get_actuals() -> pd.DataFrame:
    return load_actuals_for_ml()


@st.cache_data(ttl=1800, show_spinner=False, persist="disk")
def get_actuals_monthly_summary() -> pd.DataFrame:
    """Agregat lunar al datelor ACT: SUM(mtd_rpt_amount) grupat pe
    fiscal_year, period_id, statement_type.
    Mult mai usor decat toate randurile ACT (zeci vs milioane) —
    folosit in Model Training pentru calculul semnalelor de business."""
    df = load_actuals_for_ml()
    if df.empty:
        return df
    group_cols = [c for c in ["fiscal_year", "period_id", "statement_type"] if c in df.columns]
    if not group_cols:
        return df
    return (
        df.groupby(group_cols, as_index=False)["mtd_rpt_amount"]
        .sum()
        .sort_values(group_cols)
        .reset_index(drop=True)
    )


@st.cache_data(ttl=600, show_spinner=False, persist="disk")
def get_forecast_runs() -> pd.DataFrame:
    return load_active_forecast_runs()


@st.cache_data(ttl=30, show_spinner=False)
def get_business_warnings(scenario_code: str) -> pd.DataFrame:
    return load_business_warnings(scenario_code)


@st.cache_data(ttl=600, show_spinner=False, persist="disk")
def get_assumptions(scenario_code: str) -> pd.DataFrame:
    return load_assumptions_by_scenario(scenario_code)


@st.cache_data(ttl=120, show_spinner=False)
def get_import_batches() -> pd.DataFrame:
    return load_import_batches()


@st.cache_data(ttl=60, show_spinner=False)
def get_ff_adj_summary(scenario_code: str) -> dict:
    """Direct DB aggregate for approved adjustments (assumption_id IS NOT NULL).
    Short TTL so it reflects newly-approved adjustments quickly.
    Returns: {ytd_total, last_period_id, mtd_last, n_accounts, n_entities}
    """
    return load_ff_adj_summary(scenario_code)




@st.cache_data(ttl=600, show_spinner=False)
def get_calculation_rules() -> pd.DataFrame:
    return load_calculation_rules()


@st.cache_data(ttl=15, show_spinner=False)
def get_scenarios_with_status() -> pd.DataFrame:
    """All scenarios with their current workflow status from WorkflowStatusHistory."""
    return get_all_scenarios_with_status()


@st.cache_data(ttl=30, show_spinner=False)
def get_scenarios_full() -> pd.DataFrame:
    """All scenarios with enterprise metadata and latest workflow status."""
    return get_all_scenarios_full()


def build_dim_lookup(df: pd.DataFrame, id_col: str, name_col: str) -> dict:
    """Returns {id: name} dict from a dimension dataframe."""
    if df.empty or id_col not in df.columns or name_col not in df.columns:
        return {}
    return dict(zip(df[id_col], df[name_col]))


def build_select_options(df: pd.DataFrame, id_col: str, name_col: str, add_all: bool = True) -> list[tuple]:
    """Returns [(label, id), ...] for selectbox use. Optionally prepends 'Toate'."""
    if df.empty:
        return [("Toate", None)] if add_all else []
    options = list(zip(df[name_col].fillna("?"), df[id_col]))
    if add_all:
        options = [("Toate", None)] + options
    return options
