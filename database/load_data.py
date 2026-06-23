import pandas as pd
from database.connection import get_connection, db_connection

_FF_HAS_ASSUMPTION_ID: bool | None = None


def _check_ff_has_assumption_id() -> bool:
    """Returns True if FinanceFact.assumption_id column exists (migration 005)."""
    global _FF_HAS_ASSUMPTION_ID
    if _FF_HAS_ASSUMPTION_ID is None:
        try:
            with db_connection() as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT 1 FROM sys.columns "
                    "WHERE object_id = OBJECT_ID('dbo.FinanceFact') AND name = 'assumption_id'"
                )
                _FF_HAS_ASSUMPTION_ID = bool(cur.fetchone())
        except Exception:
            _FF_HAS_ASSUMPTION_ID = False
    return _FF_HAS_ASSUMPTION_ID



def load_dim_entities() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql("SELECT * FROM dbo.DimEntity", conn)


def load_dim_accounts() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql("SELECT * FROM dbo.DimAccount", conn)


def load_dim_departments() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql("SELECT * FROM dbo.DimDepartment", conn)


def load_dim_coverages() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql("SELECT * FROM dbo.DimCoverage", conn)


def load_dim_products() -> pd.DataFrame:
    try:
        with db_connection() as conn:
            return pd.read_sql("SELECT * FROM dbo.DimProduct", conn)
    except Exception:
        return pd.DataFrame()


def load_dim_segments() -> pd.DataFrame:
    try:
        with db_connection() as conn:
            return pd.read_sql("SELECT * FROM dbo.DimSegment", conn)
    except Exception:
        return pd.DataFrame()


def load_fiscal_years_for_scenario(scenario_code: str) -> list[int]:
    """Toți anii fiscali din FinanceFact pentru un scenariu specific."""
    try:
        with db_connection() as conn:
            df = pd.read_sql(
                """SELECT DISTINCT fiscal_year FROM dbo.FinanceFact
                   WHERE scenario_code = ? AND fiscal_year IS NOT NULL
                   ORDER BY fiscal_year""",
                conn,
                params=[scenario_code],
            )
        if not df.empty and "fiscal_year" in df.columns:
            return sorted(df["fiscal_year"].dropna().astype(int).tolist())
    except Exception:
        pass
    return load_all_fiscal_years()


def load_dim_scenarios() -> pd.DataFrame:
    """
    Loads DimScenario with the 10 enterprise columns present in the DB.
    Columns used: scenario_id, scenario_code, scenario_type, is_official,
    base_scenario_code, reference_scenario_code, actuals_through_period_id,
    frozen_flag, created_by, created_at.
    NOTE: is_active and fiscal_year are NOT in DimScenario — not selected.
    """
    with db_connection() as conn:
        return pd.read_sql(
            """
            SELECT
                scenario_id,
                scenario_code,
                COALESCE(scenario_type, '')          AS scenario_type,
                COALESCE(is_official, 0)             AS is_official,
                base_scenario_code,
                reference_scenario_code,
                actuals_through_period_id,
                COALESCE(frozen_flag, 0)             AS frozen_flag,
                created_by,
                created_at
            FROM dbo.DimScenario
            """,
            conn,
        )


def load_published_scenarios() -> pd.DataFrame:
    """
    Returns only scenarios that have at least one row in FinanceFact.
    Use this in analysis / reporting pages so unpublished (draft-only)
    scenarios are never offered as options.
    """
    with db_connection() as conn:
        return pd.read_sql(
            """
            SELECT DISTINCT
                ds.scenario_id,
                ds.scenario_code,
                COALESCE(ds.scenario_type, '')          AS scenario_type,
                COALESCE(ds.is_official, 0)             AS is_official,
                ds.base_scenario_code,
                ds.reference_scenario_code,
                ds.actuals_through_period_id,
                COALESCE(ds.frozen_flag, 0)             AS frozen_flag,
                ds.created_by,
                ds.created_at
            FROM dbo.DimScenario ds
            WHERE EXISTS (
                SELECT 1 FROM dbo.FinanceFact ff
                WHERE ff.scenario_code = ds.scenario_code
            )
            """,
            conn,
        )


def load_scenarios_including_drafts() -> pd.DataFrame:
    """
    Like load_published_scenarios, but also includes scenarios that have rows in
    ForecastDraft from a 'success' run (i.e. awaiting publish approval).

    Extra column `is_draft_only` (0/1) lets callers label draft scenarios.
    Used in analysis pages when the analyst wants to preview before publishing.
    """
    with db_connection() as conn:
        return pd.read_sql(
            """
            SELECT DISTINCT
                ds.scenario_id,
                ds.scenario_code,
                COALESCE(ds.scenario_type, '')          AS scenario_type,
                COALESCE(ds.is_official, 0)             AS is_official,
                ds.base_scenario_code,
                ds.reference_scenario_code,
                ds.actuals_through_period_id,
                COALESCE(ds.frozen_flag, 0)             AS frozen_flag,
                ds.created_by,
                ds.created_at,
                CASE
                    WHEN EXISTS (
                        SELECT 1 FROM dbo.FinanceFact ff
                        WHERE ff.scenario_code = ds.scenario_code
                    ) THEN 0
                    ELSE 1
                END AS is_draft_only
            FROM dbo.DimScenario ds
            WHERE
                -- Scenarii publicate (au date in FinanceFact)
                EXISTS (
                    SELECT 1 FROM dbo.FinanceFact ff
                    WHERE ff.scenario_code = ds.scenario_code
                )
                OR
                -- Scenarii in draft (ForecastDraft dintr-un run cu status=success)
                EXISTS (
                    SELECT 1
                    FROM dbo.ForecastDraft fd
                    INNER JOIN dbo.ForecastRun fr
                        ON fd.forecast_run_id = fr.forecast_run_id
                    WHERE fd.scenario_code = ds.scenario_code
                      AND fr.status = 'success'
                )
            """,
            conn,
        )


def load_dim_hierarchy(dimension_name: str | None = None) -> pd.DataFrame:
    with db_connection() as conn:
        if dimension_name:
            return pd.read_sql(
                """
                SELECT *
                FROM dbo.DimHierarchy
                WHERE LOWER(dimension_name) = LOWER(?)
                """,
                conn,
                params=[dimension_name],
            )
        return pd.read_sql("SELECT * FROM dbo.DimHierarchy", conn)


def load_all_fiscal_years() -> list[int]:
    """Toți anii fiscali distincți din FinanceFact — pentru dropdown an fiscal."""
    try:
        with db_connection() as conn:
            df = pd.read_sql(
                "SELECT DISTINCT fiscal_year FROM dbo.FinanceFact WHERE fiscal_year IS NOT NULL ORDER BY fiscal_year",
                conn,
            )
        if df.empty or "fiscal_year" not in df.columns:
            return [2024, 2025, 2026, 2027]
        return sorted(df["fiscal_year"].dropna().astype(int).tolist())
    except Exception:
        return [2024, 2025, 2026, 2027]


def load_dim_periods() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql("SELECT * FROM dbo.DimPeriod ORDER BY sort_order", conn)


def load_dim_currencies() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql("SELECT * FROM dbo.DimCurrency WHERE is_active = 1", conn)


def load_fx_rates(fiscal_year: int = None) -> pd.DataFrame:
    with db_connection() as conn:
        if fiscal_year:
            return pd.read_sql(
                "SELECT * FROM dbo.FXRates WHERE fiscal_year = ?",
                conn,
                params=[fiscal_year],
            )
        return pd.read_sql("SELECT * FROM dbo.FXRates", conn)


def load_fx_rate_coverage(fiscal_year: int) -> dict:
    """Return coverage stats for FXRates in the given fiscal year.

    Returns:
        {
            "n_periods":  int,   # distinct period_ids with at least one rate
            "currencies": list,  # distinct from_currency values present
        }
    """
    with db_connection() as conn:
        df = pd.read_sql(
            "SELECT DISTINCT period_id, from_currency FROM dbo.FXRates WHERE fiscal_year = ?",
            conn,
            params=[fiscal_year],
        )
    if df.empty:
        return {"n_periods": 0, "currencies": []}
    return {
        "n_periods":  int(df["period_id"].nunique()),
        "currencies": sorted(df["from_currency"].dropna().unique().tolist()),
    }


def load_calculation_rules() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql(
            "SELECT * FROM dbo.CalculationRule WHERE is_active = 1 ORDER BY execution_order",
            conn,
        )



_FACT_SELECT = """
    SELECT
        ff.FinanceFact_id,
        ff.entity_id,
        ff.coverage_id,
        ff.department_id,
        ff.segment_id,
        ff.product_id,
        ff.account_id,
        ff.period_id,
        ff.fiscal_year,
        ff.scenario_id,
        ff.scenario_code,
        ff.category_id,
        ff.mtd_lcl_amount,
        ff.mtd_ccy_amount,
        ff.mtd_rpt_amount,
        ff.ytd_lcl_amount,
        ff.ytd_ccy_amount,
        ff.ytd_rpt_amount,
        ff.forecast_run_id,
        ff.import_batch_id,
        ff.created_at,
        ff.updated_at,
        da.statement_type,
        da.account_code,
        da.account_name
    FROM dbo.FinanceFact ff
    INNER JOIN dbo.DimAccount da ON ff.account_id = da.account_id
"""

_FACT_SELECT_ASSUMPTION_ID = ",\n        ff.assumption_id"

_FACT_KEY_COLS = [
    "scenario_code", "entity_id", "coverage_id", "department_id",
    "segment_id", "product_id", "account_id", "fiscal_year", "period_id",
]


def _build_fact_select() -> str:
    """Return _FACT_SELECT, appending assumption_id when migration 005 is present."""
    if _check_ff_has_assumption_id():
        return _FACT_SELECT.replace(
            "\n    FROM dbo.FinanceFact ff",
            _FACT_SELECT_ASSUMPTION_ID + "\n    FROM dbo.FinanceFact ff",
        )
    return _FACT_SELECT


def _dedup_fact_df(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate dimensional keys from FinanceFact result.

    When both a base row (assumption_id IS NULL) and an adjusted row
    (assumption_id IS NOT NULL) exist for the same key, keep only the
    adjusted row to avoid double-counting.
    """
    if df.empty or "assumption_id" not in df.columns:
        return df
    if not df["assumption_id"].notna().any():
        return df

    key_cols = [c for c in _FACT_KEY_COLS if c in df.columns]
    if not key_cols:
        return df

    df = (
        df.sort_values("assumption_id", na_position="first")
        .drop_duplicates(subset=key_cols, keep="last")
        .reset_index(drop=True)
    )
    return df


def load_fact_by_scenario_prefix(prefix: str) -> pd.DataFrame:
    query = _build_fact_select() + " WHERE ff.scenario_code LIKE ?"
    with db_connection() as conn:
        df = pd.read_sql(query, conn, params=[prefix + "%"])
    return _dedup_fact_df(df)


def load_fact_by_scenario_code(scenario_code: str) -> pd.DataFrame:
    query = _build_fact_select() + " WHERE ff.scenario_code = ?"
    with db_connection() as conn:
        df = pd.read_sql(query, conn, params=[scenario_code])
    if df.empty:
        df = load_draft_by_scenario_code(scenario_code)
    return _dedup_fact_df(df)


def load_fact_multi_scenario(scenario_codes: list[str]) -> pd.DataFrame:
    if not scenario_codes:
        return pd.DataFrame()
    placeholders = ",".join(["?"] * len(scenario_codes))
    query = _build_fact_select() + f" WHERE ff.scenario_code IN ({placeholders})"
    with db_connection() as conn:
        df = pd.read_sql(query, conn, params=scenario_codes)
    return _dedup_fact_df(df)


def _scenario_has_fact_data(scenario_code: str) -> bool:
    with db_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM dbo.FinanceFact WHERE scenario_code = ?",
            scenario_code,
        )
        return cur.fetchone()[0] > 0


_DRAFT_SELECT = """
    SELECT
        fd.draft_id          AS FinanceFact_id,
        fd.entity_id,
        fd.coverage_id,
        fd.department_id,
        fd.segment_id,
        NULL                 AS product_id,
        fd.account_id,
        fd.period_id,
        fd.fiscal_year,
        NULL                 AS scenario_id,
        fd.scenario_code,
        NULL                 AS category_id,
        fd.mtd_lcl_amount,
        fd.mtd_ccy_amount,
        fd.mtd_rpt_amount,
        fd.ytd_lcl_amount,
        fd.ytd_ccy_amount,
        fd.ytd_rpt_amount,
        fd.forecast_run_id,
        NULL                 AS import_batch_id,
        fd.created_at,
        fd.created_at        AS updated_at,
        da.statement_type,
        da.account_code,
        da.account_name
    FROM dbo.ForecastDraft fd
    INNER JOIN dbo.DimAccount da ON fd.account_id = da.account_id
"""


def load_draft_by_scenario_code(scenario_code: str) -> pd.DataFrame:
    query = _DRAFT_SELECT + " WHERE fd.scenario_code = ?"
    with db_connection() as conn:
        return pd.read_sql(query, conn, params=[scenario_code])


def load_draft_multi_scenario(scenario_codes: list[str]) -> pd.DataFrame:
    if not scenario_codes:
        return pd.DataFrame()
    placeholders = ",".join(["?"] * len(scenario_codes))
    query = _DRAFT_SELECT + f" WHERE fd.scenario_code IN ({placeholders})"
    with db_connection() as conn:
        return pd.read_sql(query, conn, params=scenario_codes)


def load_pending_adj_draft_multi(scenario_codes: list[str]) -> pd.DataFrame:
    """Load ForecastDraft rows that belong to a pending MANUAL_ADJ run.

    These rows are pending manual adjustments awaiting workflow approval.
    They are overlaid on top of FinanceFact in load_fact_or_draft_multi.
    """
    if not scenario_codes:
        return pd.DataFrame()
    placeholders = ",".join(["?"] * len(scenario_codes))
    query = (
        _DRAFT_SELECT
        + f"""
        INNER JOIN dbo.ForecastRun fr ON fd.forecast_run_id = fr.forecast_run_id
        WHERE fd.scenario_code IN ({placeholders})
          AND fr.write_mode = 'MANUAL_ADJ'
          AND fr.status     = 'pending'
        """
    )
    try:
        with db_connection() as conn:
            return pd.read_sql(query, conn, params=scenario_codes)
    except Exception:
        return pd.DataFrame()


def load_fact_or_draft_multi(scenario_codes: list[str]) -> pd.DataFrame:
    """Load FinanceFact overlaid with pending MANUAL_ADJ adjustments.

    Priority order (highest to lowest):
      1. Pending MANUAL_ADJ ForecastDraft rows  — in-progress adjustments
      2. FinanceFact rows not overridden by (1) — published / actuals
      3. Any ForecastDraft row (fallback)        — for codes with NO FinanceFact rows at all

    Key columns used for the overlay match:
      scenario_code, entity_id, coverage_id, department_id,
      segment_id, account_id, fiscal_year, period_id
    """
    if not scenario_codes:
        return pd.DataFrame()

    fact_df = load_fact_multi_scenario(scenario_codes)

    adj_df = load_pending_adj_draft_multi(scenario_codes)

    _KEY_COLS = [
        "scenario_code", "entity_id", "coverage_id", "department_id",
        "segment_id", "account_id", "fiscal_year", "period_id",
    ]

    if not adj_df.empty:
        adj_df["_data_source"] = "adj_draft"
        if not fact_df.empty:
            adj_available = [c for c in _KEY_COLS if c in adj_df.columns and c in fact_df.columns]
            if adj_available:
                adj_keys = set(map(tuple, adj_df[adj_available].fillna(-1).values.tolist()))
                mask_override = fact_df[adj_available].fillna(-1).apply(tuple, axis=1).isin(adj_keys)
                fact_df = fact_df[~mask_override].copy()
            fact_df["_data_source"] = "published"
            combined = pd.concat([fact_df, adj_df], ignore_index=True, sort=False)
        else:
            combined = adj_df.copy()
    else:
        if fact_df.empty:
            combined = pd.DataFrame()
        else:
            fact_df["_data_source"] = "published"
            combined = fact_df.copy()

    codes_with_data = set(combined["scenario_code"].unique()) if not combined.empty else set()
    missing_codes = [c for c in scenario_codes if c not in codes_with_data]
    if missing_codes:
        fallback_df = load_draft_multi_scenario(missing_codes)
        if not fallback_df.empty:
            fallback_df["_data_source"] = "draft"
            parts = [p for p in [combined, fallback_df] if not p.empty]
            combined = pd.concat(parts, ignore_index=True, sort=False) if parts else combined

    return combined


def load_actuals_for_ml() -> pd.DataFrame:
    return load_fact_by_scenario_prefix("ACT")


def load_finance_fact() -> pd.DataFrame:
    with db_connection() as conn:
        df = pd.read_sql(_build_fact_select(), conn)
    return _dedup_fact_df(df)



def load_operational_baseline(
    target_scenario: str,
    prev_rf_scenario: str,
    actuals_prefix: str = "ACT",
) -> pd.DataFrame:
    """
    Returns combined dataframe for the operational model:
      - Actuals for all closed periods (source = actuals)
      - Previous RF (prev_rf_scenario) for open/future periods
      - Actuals override prev RF for any period where both exist

    Also attaches prev_rf_amount column so feature engineering can use it.
    """
    actuals_df = load_fact_by_scenario_prefix(actuals_prefix)
    prev_rf_df = load_fact_by_scenario_code(prev_rf_scenario)

    if actuals_df.empty and prev_rf_df.empty:
        return pd.DataFrame()

    key_cols = ["entity_id", "coverage_id", "department_id", "segment_id", "account_id",
                "fiscal_year", "period_id"]

    if not prev_rf_df.empty:
        prev_rf_df = prev_rf_df.copy()
        prev_rf_df["prev_rf_mtd_rpt"] = prev_rf_df["mtd_rpt_amount"]
        prev_rf_df["prev_rf_ytd_rpt"] = prev_rf_df["ytd_rpt_amount"]
        prev_rf_df["data_source"] = "PREV_RF"

    if not actuals_df.empty:
        actuals_df = actuals_df.copy()
        actuals_df["prev_rf_mtd_rpt"] = None
        actuals_df["prev_rf_ytd_rpt"] = None
        actuals_df["data_source"] = "ACTUAL"

    if actuals_df.empty:
        combined = prev_rf_df.copy()
    elif prev_rf_df.empty:
        combined = actuals_df.copy()
    else:
        actual_keys = set(
            map(tuple, actuals_df[key_cols].values.tolist())
        )
        rf_only = prev_rf_df[
            ~prev_rf_df[key_cols].apply(tuple, axis=1).isin(actual_keys)
        ].copy()

        merged_actuals = actuals_df.merge(
            prev_rf_df[key_cols + ["prev_rf_mtd_rpt", "prev_rf_ytd_rpt"]],
            on=key_cols,
            how="left",
            suffixes=("", "_from_rf"),
        )
        if "prev_rf_mtd_rpt_from_rf" in merged_actuals.columns:
            merged_actuals["prev_rf_mtd_rpt"] = merged_actuals["prev_rf_mtd_rpt_from_rf"]
            merged_actuals["prev_rf_ytd_rpt"] = merged_actuals["prev_rf_ytd_rpt_from_rf"]
            merged_actuals.drop(
                columns=["prev_rf_mtd_rpt_from_rf", "prev_rf_ytd_rpt_from_rf"], inplace=True
            )

        combined = pd.concat([merged_actuals, rf_only], ignore_index=True)

    combined = combined.sort_values(key_cols + ["fiscal_year"]).reset_index(drop=True)
    return combined



def load_for_breakback(
    scenario_code: str,
    entity_id: int | None,
    department_id: int | None,
    coverage_id: int | None,
    account_id: int | None,
    fiscal_year: int | None,
    period_id: int | None,
    actuals_scenario_prefix: str = "ACT",
) -> dict:
    """
    Loads forecast values + actuals YTD for computing breakback weights.
    Returns:
      - forecast_df: forecast rows matching the filter (any level)
      - actuals_df: actuals for the same filter (for YTD weight computation)
    """
    shared_conds = []
    shared_params = []
    if fiscal_year:
        shared_conds.append("ff.fiscal_year = ?")
        shared_params.append(fiscal_year)
    if period_id:
        shared_conds.append("ff.period_id = ?")
        shared_params.append(period_id)
    for col, val in [
        ("entity_id", entity_id),
        ("department_id", department_id),
        ("coverage_id", coverage_id),
        ("account_id", account_id),
    ]:
        if val is not None:
            shared_conds.append(f"ff.{col} = ?")
            shared_params.append(val)

    forecast_conds = ["ff.scenario_code = ?"] + shared_conds
    forecast_params = [scenario_code] + shared_params

    actuals_conds = ["ff.scenario_code LIKE ?"] + shared_conds
    actuals_params = [actuals_scenario_prefix + "%"] + shared_params

    where_forecast = " AND ".join(forecast_conds)
    where_actuals = " AND ".join(actuals_conds)

    _fsel = _build_fact_select()
    with db_connection() as conn:
        forecast_df = pd.read_sql(
            _fsel + f" WHERE {where_forecast}", conn, params=forecast_params
        )
        actuals_df = pd.read_sql(
            _fsel + f" WHERE {where_actuals}", conn, params=actuals_params
        )

    return {"forecast": _dedup_fact_df(forecast_df), "actuals": _dedup_fact_df(actuals_df)}



def load_active_forecast_runs() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql(
            """
            SELECT fr.*, ds.scenario_type
            FROM dbo.ForecastRun fr
            LEFT JOIN dbo.DimScenario ds ON fr.scenario_code = ds.scenario_code
            ORDER BY fr.created_at DESC
            """,
            conn,
        )


def load_business_warnings(scenario_code: str) -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql(
            """
            SELECT fe.*, da.account_name, de.entity_name
            FROM dbo.ForecastExplanation fe
            LEFT JOIN dbo.DimAccount da ON fe.account_id = da.account_id
            LEFT JOIN dbo.DimEntity de ON fe.entity_id = de.entity_id
            WHERE fe.scenario_code = ?
              AND fe.confidence_level IN ('Low', 'Medium')
            ORDER BY fe.fiscal_year, fe.period_id
            """,
            conn,
            params=[scenario_code],
        )


def load_import_batches() -> pd.DataFrame:
    with db_connection() as conn:
        return pd.read_sql(
            "SELECT * FROM dbo.ImportBatch ORDER BY uploaded_at DESC",
            conn,
        )


def load_ff_adj_summary(scenario_code: str) -> dict:
    """Aggregate FinanceFact rows where assumption_id IS NOT NULL — queried directly
    from the DB, bypassing any pandas deduplication.

    Returns:
        ytd_total     – SUM(mtd_rpt_amount) for all periods with IS NOT NULL
        last_period_id– MAX(period_id) among adjusted rows (or None)
        mtd_last      – SUM(mtd_rpt_amount) for that last period only
        n_accounts    – COUNT(DISTINCT account_id)
        n_entities    – COUNT(DISTINCT entity_id)
    """
    _empty = {
        "ytd_total": 0.0,
        "last_period_id": None,
        "mtd_last": 0.0,
        "n_accounts": 0,
        "n_entities": 0,
    }
    if not _check_ff_has_assumption_id():
        return _empty
    try:
        with db_connection() as conn:
            df = pd.read_sql(
                """SELECT
                       COALESCE(SUM(mtd_rpt_amount), 0) AS ytd_total,
                       MAX(period_id)                   AS last_period_id,
                       COUNT(DISTINCT account_id)       AS n_accounts,
                       COUNT(DISTINCT entity_id)        AS n_entities
                   FROM dbo.FinanceFact
                   WHERE scenario_code = ? AND assumption_id IS NOT NULL""",
                conn,
                params=[scenario_code],
            )
        if df.empty:
            return _empty
        row = df.iloc[0]
        last_pid = int(row["last_period_id"]) if pd.notna(row.get("last_period_id")) else None

        mtd_last = 0.0
        if last_pid is not None:
            with db_connection() as conn2:
                df2 = pd.read_sql(
                    """SELECT COALESCE(SUM(mtd_rpt_amount), 0) AS mtd_last
                       FROM dbo.FinanceFact
                       WHERE scenario_code = ? AND assumption_id IS NOT NULL
                         AND period_id = ?""",
                    conn2,
                    params=[scenario_code, last_pid],
                )
            if not df2.empty:
                mtd_last = float(df2.iloc[0]["mtd_last"])

        return {
            "ytd_total": float(row["ytd_total"]),
            "last_period_id": last_pid,
            "mtd_last": mtd_last,
            "n_accounts": int(row["n_accounts"]),
            "n_entities": int(row["n_entities"]),
        }
    except Exception:
        return _empty
