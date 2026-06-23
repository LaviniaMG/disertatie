import re
import pandas as pd
import numpy as np
from database.connection import get_connection



def _get_open_forecast_months(
    cursor,
    scenario_code: str,
    fiscal_year: int,
    requested_months: list[int],
) -> list[int]:
    """
    Filters requested_months to exclude periods that are already closed actuals.

    Priority:
      1. DimScenario.actuals_through_period_id (explicit DB value, most authoritative)
      2. Parse RF##_YYYY pattern from scenario code (fallback when DB column is NULL)
      3. BDG / SP / ACT / unknown → no cutoff (all months open)

    Cutoff logic (once actuals_through is known):
      fiscal_year < RF year   → [] (all months are historical actuals)
      fiscal_year == RF year  → keep only months > actuals_through
      fiscal_year > RF year   → all months open (future years)
    """
    if not requested_months:
        return []

    import re as _re

    cursor.execute(
        "SELECT actuals_through_period_id FROM dbo.DimScenario WHERE scenario_code = ?",
        scenario_code,
    )
    row = cursor.fetchone()

    actuals_through: int | None = None
    base_year:       int | None = None

    if row and row[0] is not None:
        _val = int(row[0])
        if _val > 0:
            actuals_through = _val
            _yr_m = _re.search(r'\b(20\d{2})\b', scenario_code)
            if _yr_m:
                base_year = int(_yr_m.group(1))

    if actuals_through is None:
        _rf_m = _re.match(r'RF(\d{2})_(\d{4})$', scenario_code.upper().strip())
        if _rf_m:
            actuals_through = int(_rf_m.group(1)) - 1
            base_year       = int(_rf_m.group(2))

    if actuals_through is None or base_year is None:
        return requested_months

    if fiscal_year < base_year:
        return []
    elif fiscal_year == base_year:
        return [m for m in requested_months if m > actuals_through]
    else:
        return requested_months


ALLOWED_ASSUMPTION_TYPES = {
    "growth_pct",
    "inflation_pct",
    "fixed_value",
    "delta_value",
    "fx_adjustment_pct",
    "fx_rate",
    "headcount_growth_pct",
    "ytd_target",
    "yoy_pct",
}

ALLOWED_INPUT_SOURCES = {"MANUAL", "AI", "SUGGESTED"}



def compute_monthly_from_ytd_target(
    ytd_target: float,
    actuals_ytd: float,
    open_rf_months: list[int],
    seasonal_weights: dict | None = None,
) -> dict[int, float]:
    """
    Year 1 logic: user gives YTD target for the full year.
    Remaining = YTD target - actuals already posted.
    Spread remaining evenly (or seasonally) over open RF months.
    Returns {period_id: monthly_amount}.
    """
    remaining = ytd_target - actuals_ytd
    if not open_rf_months:
        return {}

    if seasonal_weights:
        relevant_weights = {m: seasonal_weights.get(m, 1.0) for m in open_rf_months}
        total_w = sum(relevant_weights.values())
        if total_w == 0:
            total_w = len(open_rf_months)
        return {m: remaining * (relevant_weights[m] / total_w) for m in open_rf_months}
    else:
        monthly = remaining / len(open_rf_months)
        return {m: monthly for m in open_rf_months}


def compute_monthly_from_yoy(
    year1_ytd: float,
    yoy_pct: float,
    seasonal_weights: dict | None = None,
) -> dict[int, float]:
    """
    Year 2+ logic: user gives YOY%.
    annual_target = year1_ytd * (1 + yoy_pct)
    Spread annual_target across 12 months (flat or seasonal).
    Returns {period_id: monthly_amount}.
    """
    annual_target = year1_ytd * (1 + yoy_pct)
    if seasonal_weights:
        total_w = sum(seasonal_weights.values())
        if total_w == 0:
            total_w = 12
        return {m: annual_target * (seasonal_weights.get(m, 1.0 / 12) / total_w) for m in range(1, 13)}
    else:
        return {m: annual_target / 12 for m in range(1, 13)}


def expand_year_level_assumption(
    assumption: dict,
    actuals_df: pd.DataFrame | None = None,
    seasonal_weights: dict | None = None,
) -> list[dict]:
    """
    Converts a ytd_target or yoy_pct assumption into per-month delta_value assumptions.

    assumption dict keys:
      scenario_code, assumption_type, assumption_value,
      fiscal_year, entity_id, department_id, coverage_id, account_id,
      input_source, assumption_text, priority_order
    """
    atype = assumption.get("assumption_type")
    fiscal_year = assumption.get("fiscal_year")
    value = float(assumption.get("assumption_value", 0))

    if atype == "ytd_target":
        actuals_ytd = 0.0
        if actuals_df is not None and not actuals_df.empty:
            actuals_ytd = float(actuals_df["ytd_rpt_amount"].fillna(0).sum())

        scenario_code = assumption.get("scenario_code", "")
        from ml.predict import parse_scenario_code
        try:
            info = parse_scenario_code(scenario_code)
            if info["scenario_type"] == "RF":
                start_month = info["start_month"]
            else:
                start_month = 1
        except Exception:
            start_month = 1

        open_months = list(range(start_month, 13))
        monthly_map = compute_monthly_from_ytd_target(
            ytd_target=value,
            actuals_ytd=actuals_ytd,
            open_rf_months=open_months,
            seasonal_weights=seasonal_weights,
        )

    elif atype == "yoy_pct":
        year1_ytd = 0.0
        if actuals_df is not None and not actuals_df.empty:
            year1_ytd = float(actuals_df["ytd_rpt_amount"].fillna(0).sum())
        monthly_map = compute_monthly_from_yoy(
            year1_ytd=year1_ytd,
            yoy_pct=value,
            seasonal_weights=seasonal_weights,
        )
    else:
        return [assumption]

    expanded = []
    base = {k: v for k, v in assumption.items() if k not in ("assumption_type", "assumption_value")}
    for period_id, monthly_val in monthly_map.items():
        row = base.copy()
        row["assumption_type"] = "delta_value"
        row["assumption_value"] = monthly_val
        row["period_from"] = period_id
        row["period_to"] = period_id
        expanded.append(row)

    return expanded



def validate_assumptions_dataframe(assumptions_df: pd.DataFrame):
    required_columns = ["scenario_code", "assumption_type", "assumption_value", "input_source"]
    missing = [c for c in required_columns if c not in assumptions_df.columns]
    if missing:
        raise ValueError(f"assumptions_df is missing required columns: {missing}")

    invalid_types = set(assumptions_df["assumption_type"].dropna().unique()) - ALLOWED_ASSUMPTION_TYPES
    if invalid_types:
        raise ValueError(f"Invalid assumption_type values: {sorted(invalid_types)}")

    invalid_sources = {str(x).upper() for x in assumptions_df["input_source"].dropna().unique()} - ALLOWED_INPUT_SOURCES
    if invalid_sources:
        raise ValueError(f"Invalid input_source values: {sorted(invalid_sources)}")


def normalize_assumptions_dataframe(assumptions_df: pd.DataFrame) -> pd.DataFrame:
    df = assumptions_df.copy()
    optional_defaults = {
        "entity_id": None,
        "coverage_id": None,
        "department_id": None,
        "segment_id": None,
        "product_id": None,
        "account_id": None,
        "fiscal_year": None,
        "period_from": None,
        "period_to": None,
        "assumption_text": None,
        "priority_order": 1,
        "is_active": 1,
        "status": "draft",
    }
    for col, default_value in optional_defaults.items():
        if col not in df.columns:
            df[col] = default_value

    df["scenario_code"] = df["scenario_code"].astype(str).str.upper().str.strip()
    df["assumption_type"] = df["assumption_type"].astype(str).str.strip()
    df["input_source"] = df["input_source"].astype(str).str.upper().str.strip()

    _MAX_VAL = 9_999_999_999_999_999_999_999.999999
    df["assumption_value"] = (
        pd.to_numeric(df["assumption_value"], errors="coerce")
        .fillna(0.0)
        .replace([float("inf"), float("-inf")], 0.0)
        .clip(-_MAX_VAL, _MAX_VAL)
        .round(6)
    )
    return df



def save_assumptions_to_db(assumptions_df: pd.DataFrame) -> list[int]:
    if assumptions_df.empty:
        raise ValueError("assumptions_df is empty.")

    df = normalize_assumptions_dataframe(assumptions_df)
    validate_assumptions_dataframe(df)

    insert_sql_with_status = """
        INSERT INTO dbo.ForecastAssumption (
            scenario_code, entity_id, coverage_id, department_id, segment_id, product_id, account_id,
            fiscal_year, period_from, period_to,
            assumption_type, assumption_value, input_source,
            assumption_text, priority_order, is_active, status, created_at
        )
        OUTPUT INSERTED.assumption_id
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, GETDATE())
    """
    insert_sql_no_status = """
        INSERT INTO dbo.ForecastAssumption (
            scenario_code, entity_id, coverage_id, department_id, segment_id, product_id, account_id,
            fiscal_year, period_from, period_to,
            assumption_type, assumption_value, input_source,
            assumption_text, priority_order, is_active, created_at
        )
        OUTPUT INSERTED.assumption_id
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, GETDATE())
    """

    conn = get_connection()
    try:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT 1 FROM sys.columns"
            " WHERE object_id = OBJECT_ID('dbo.ForecastAssumption') AND name = 'status'"
        )
        _has_status_col: bool = bool(cursor.fetchall())

        insert_sql = insert_sql_with_status if _has_status_col else insert_sql_no_status

        inserted_ids = []
        for _, row in df.iterrows():
            _base_params = (
                row["scenario_code"],
                int(row["entity_id"]) if pd.notna(row["entity_id"]) else None,
                int(row["coverage_id"]) if pd.notna(row["coverage_id"]) else None,
                int(row["department_id"]) if pd.notna(row["department_id"]) else None,
                int(row["segment_id"]) if pd.notna(row["segment_id"]) else None,
                int(row["product_id"]) if pd.notna(row.get("product_id")) else None,
                int(row["account_id"]) if pd.notna(row["account_id"]) else None,
                int(row["fiscal_year"]) if pd.notna(row["fiscal_year"]) else None,
                int(row["period_from"]) if pd.notna(row["period_from"]) else None,
                int(row["period_to"]) if pd.notna(row["period_to"]) else None,
                row["assumption_type"],
                float(row["assumption_value"]),
                row["input_source"],
                row["assumption_text"] if pd.notna(row["assumption_text"]) else None,
                int(row["priority_order"]) if pd.notna(row["priority_order"]) else 1,
                int(row["is_active"]) if pd.notna(row["is_active"]) else 1,
            )
            if _has_status_col:
                _params = _base_params + (str(row["status"]) if pd.notna(row.get("status")) else "draft",)
            else:
                _params = _base_params
            cursor.execute(insert_sql, *_params)
            out_row = cursor.fetchone()
            if out_row is not None and out_row[0] is not None:
                inserted_ids.append(int(out_row[0]))
        conn.commit()
        return inserted_ids
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def find_batch_siblings(assumption_id: int) -> list[int]:
    """Returns IDs of all assumptions saved in the same batch as assumption_id.
    Siblings share scenario_code + assumption_text (the text is identical for
    all rows created by a single multi-year save: ytd_target + yoy_pct rows).
    Used to promote all fiscal years together when the user clicks Aprobă once."""
    assumption = _load_assumption_by_id(assumption_id)
    if not assumption or not (assumption.get("assumption_text") or "").strip():
        return [assumption_id]
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT assumption_id FROM dbo.ForecastAssumption
               WHERE scenario_code    = ?
                 AND assumption_text  = ?
                 AND is_active        = 1
               ORDER BY fiscal_year ASC, assumption_id ASC""",
            assumption["scenario_code"],
            assumption["assumption_text"],
        )
        siblings = [int(r[0]) for r in cursor.fetchall()]
        return siblings if siblings else [assumption_id]
    except Exception:
        return [assumption_id]
    finally:
        conn.close()


def deactivate_assumption(assumption_id: int) -> None:
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE dbo.ForecastAssumption SET is_active = 0 WHERE assumption_id = ?",
            assumption_id,
        )
        conn.commit()
    finally:
        conn.close()


def update_assumption_status(assumption_id: int, status: str) -> None:
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE dbo.ForecastAssumption SET status = ? WHERE assumption_id = ?",
            status, assumption_id,
        )
        conn.commit()
    finally:
        conn.close()



def _load_assumption_by_id(assumption_id: int) -> dict | None:
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT assumption_id, scenario_code, entity_id, coverage_id,
                      department_id, segment_id, product_id, account_id, fiscal_year,
                      period_from, period_to, assumption_type, assumption_value,
                      input_source, assumption_text
               FROM dbo.ForecastAssumption WHERE assumption_id = ?""",
            int(assumption_id),
        )
        row = cursor.fetchone()
        if not row:
            return None
        cols = [d[0] for d in cursor.description]
        return dict(zip(cols, row))
    finally:
        conn.close()


def _compute_seasonal_weights_from_act(
    cursor, entity_id, coverage_id, department_id, account_id,
    forecast_months: list[int],
    account_ids:     list[int] | None = None,
    entity_ids:      list[int] | None = None,
    coverage_ids:    list[int] | None = None,
    department_ids:  list[int] | None = None,
    product_id:      int | None       = None,
    product_ids:     list[int] | None = None,
) -> dict[int, float]:
    """Query ACT data from FinanceFact to build seasonal weights for breakback.

    *_ids list params override the scalar *_id when a hierarchy node covers multiple items.
    """
    n = len(forecast_months)
    if n == 0:
        return {}
    equal = {m: 1.0 / n for m in forecast_months}

    dim_clauses = ["scenario_code LIKE 'ACT%'"]
    params = []
    if entity_ids is not None:
        ph = ",".join(["?"] * len(entity_ids))
        dim_clauses.append(f"entity_id IN ({ph})")
        params.extend([int(v) for v in entity_ids])
    elif entity_id is not None:
        dim_clauses.append("entity_id = ?")
        params.append(int(entity_id))
    if coverage_ids is not None:
        ph = ",".join(["?"] * len(coverage_ids))
        dim_clauses.append(f"coverage_id IN ({ph})")
        params.extend([int(v) for v in coverage_ids])
    elif coverage_id is not None:
        dim_clauses.append("coverage_id = ?")
        params.append(int(coverage_id))
    if department_ids is not None:
        ph = ",".join(["?"] * len(department_ids))
        dim_clauses.append(f"department_id IN ({ph})")
        params.extend([int(v) for v in department_ids])
    elif department_id is not None:
        dim_clauses.append("department_id = ?")
        params.append(int(department_id))
    if product_ids is not None:
        ph = ",".join(["?"] * len(product_ids))
        dim_clauses.append(f"product_id IN ({ph})")
        params.extend([int(v) for v in product_ids])
    elif product_id is not None:
        dim_clauses.append("product_id = ?")
        params.append(int(product_id))
    if account_ids is not None:
        ph = ",".join(["?"] * len(account_ids))
        dim_clauses.append(f"account_id IN ({ph})")
        params.extend([int(a) for a in account_ids])
    elif account_id is not None:
        dim_clauses.append("account_id = ?")
        params.append(int(account_id))

    where = " AND ".join(dim_clauses)
    sql = f"""
        SELECT TOP 1 fiscal_year
        FROM dbo.FinanceFact
        WHERE {where}
        GROUP BY fiscal_year
        HAVING COUNT(DISTINCT period_id) >= 6
        ORDER BY fiscal_year DESC
    """
    cursor.execute(sql, *params)
    fy_row = cursor.fetchone()
    if not fy_row:
        return equal

    best_fy = fy_row[0]
    sql2 = f"""
        SELECT period_id, SUM(ABS(mtd_rpt_amount)) AS abs_mtd
        FROM dbo.FinanceFact
        WHERE {where} AND fiscal_year = ?
        GROUP BY period_id
    """
    cursor.execute(sql2, *params, int(best_fy))
    rows = cursor.fetchall()
    if not rows:
        return equal

    monthly_abs = {int(r[0]): float(r[1] or 0) for r in rows}
    relevant = {m: monthly_abs.get(m, 0.0) for m in forecast_months}
    total = sum(relevant.values())
    if total == 0:
        return equal
    return {m: relevant[m] / total for m in forecast_months}



def _get_or_create_adj_run(conn, scenario_code: str) -> dict:
    """
    Returns the active MANUAL_ADJ ForecastRun for this scenario as
    {"run_id": int, "version": int}.

    A single 'pending' MANUAL_ADJ run is reused so that successive
    adjustments accumulate in the same draft batch.  A new run is created
    only when none exists.
    """
    scenario_code = scenario_code.upper().strip()
    cursor = conn.cursor()
    cursor.execute(
        """SELECT TOP 1 forecast_run_id, version
             FROM dbo.ForecastRun
            WHERE write_mode    = 'MANUAL_ADJ'
              AND status        = 'pending'
              AND scenario_code = ?
            ORDER BY created_at DESC""",
        scenario_code,
    )
    row = cursor.fetchone()
    if row:
        return {"run_id": int(row[0]), "version": int(row[1])}

    cursor.execute(
        "SELECT ISNULL(MAX(version), 0) + 1 FROM dbo.ForecastRun WHERE scenario_code = ?",
        scenario_code,
    )
    version = int(cursor.fetchone()[0] or 1)

    cursor.execute(
        """INSERT INTO dbo.ForecastRun (
               scenario_code, model_name, amount_basis, mode,
               years_ahead_for_rf, budget_months, created_at,
               version, policy_key, policy_config_json,
               source_act_codes, baseline_rf_code, write_mode,
               status, current_step, progress_pct, started_by
           )
           OUTPUT INSERTED.forecast_run_id
           VALUES (?, 'MANUAL_ADJ', 'rpt', 'standard',
                     0, NULL, GETDATE(),
                     ?, 'MANUAL_ADJ', NULL,
                     NULL, NULL, 'MANUAL_ADJ',
                     'pending', 'queued', 0, 'system')""",
        scenario_code, version,
    )
    out_row = cursor.fetchone()
    if out_row is None or out_row[0] is None:
        raise RuntimeError(
            "INSERT dbo.ForecastRun (MANUAL_ADJ) nu a returnat un ID. "
            "Verifica coloana forecast_run_id IDENTITY."
        )
    run_id = int(out_row[0])
    return {"run_id": run_id, "version": version}


def _infer_scenario_type(scenario_code: str) -> str:
    code = (scenario_code or "").upper().strip()
    if code.startswith("ACT"):  return "ACT"
    if code.startswith("RF"):   return "RF"
    if code.startswith("BDG"):  return "BDG"
    if code.startswith("SP") or code.startswith("STRAT"): return "SP"
    return "OTHER"


def _resolve_node_ids_subtree(normalized_hdf, dim_df, node_name, id_col, name_col):
    """Id-urile din SUBARBORELE complet al unui nod = frunze + noduri-părinte care
    au ȘI date proprii (ex. 40140 „Investment Securities", 40150 „Interbank" sub
    Interest Income). Consistent cu build_hierarchy_options din UI. `resolve_to_leaf_ids`
    ar lua DOAR frunzele → o ajustare pe „Total Operating Income" ar rata ~33B (cele
    2 conturi duale). Fallback la frunze dacă build eșuează."""
    from database.hierarchy import build_hierarchy_options, resolve_to_leaf_ids
    try:
        _opts = build_hierarchy_options(normalized_hdf, dim_df, id_col, name_col, add_all=False)
        _m = next((o for o in _opts if str(o.get("node_name")) == str(node_name)), None)
        if _m and _m.get("ids"):
            return [int(x) for x in _m["ids"]]
    except Exception:
        pass
    return resolve_to_leaf_ids(normalized_hdf, dim_df, node_name, id_col, name_col) or None


def _expand_node_account_id(account_id, resolved_account_ids):
    """Dacă `account_id` e un NOD (rollup cu subarbore, ex. 50100 „Personnel Costs —
    Total" care n-are date proprii) și nu avem deja o listă din HIERNODE, întoarce
    lista subarborelui. Altfel scope-ul ar fi un singur cont GOL → 0 rânduri aplicate.
    Pentru frunze reale (subarbore = 1 id) lasă neschimbat."""
    if account_id is None or resolved_account_ids:
        return resolved_account_ids
    try:
        from database.load_data import load_dim_accounts, load_dim_hierarchy
        from database.hierarchy import normalize_hierarchy_df
        _adf = load_dim_accounts()
        _r = _adf[_adf["account_id"] == int(account_id)]
        if not _r.empty:
            _sub = _resolve_node_ids_subtree(
                normalize_hierarchy_df(load_dim_hierarchy("account")), _adf,
                str(_r.iloc[0]["account_name"]), "account_id", "account_name")
            if _sub and len(_sub) > 1:
                return _sub
    except Exception:
        pass
    return resolved_account_ids


def apply_assumption_to_draft(assumption_id: int) -> dict:
    """
    Materialise an assumption's deltas into ForecastDraft (MANUAL_ADJ sandbox).

    Flow:
      1. Load assumption + resolve any HIERNODE tags in assumption_text.
      2. Compute monthly_deltas using the identical logic used by
         promote_assumption_to_finance_fact (so Draft ↔ FinanceFact stay
         numerically consistent).
      3. Get-or-create a pending MANUAL_ADJ ForecastRun for the scenario.
      4. Query FinanceFact leaf rows for the full scope (all 12 months).
      5. DELETE existing draft rows from this run that cover the same scope.
      6. INSERT new rows: base FinanceFact values + monthly delta per period.
      7. Recompute ytd_* as running cumulative sums per leaf series.

    Returns {"run_id": int, "n_rows_written": int, "assumption_id": int}.
    """
    assumption = _load_assumption_by_id(assumption_id)
    if not assumption:
        raise ValueError(f"Assumption {assumption_id} not found.")

    scenario_code = assumption["scenario_code"]
    fiscal_year   = assumption["fiscal_year"]
    entity_id     = assumption["entity_id"]
    coverage_id   = assumption["coverage_id"]
    department_id = assumption["department_id"]
    segment_id    = assumption["segment_id"]
    product_id    = assumption.get("product_id")
    account_id    = assumption["account_id"]
    atype         = assumption["assumption_type"]
    avalue        = float(assumption["assumption_value"] or 0)
    period_from   = assumption["period_from"]
    period_to     = assumption["period_to"]
    assumption_text = assumption.get("assumption_text") or ""

    if fiscal_year is None:
        raise ValueError(f"Assumption {assumption_id} has no fiscal_year.")

    _hnode_acc  = re.search(r'\[HIERNODE_ACCT:([^\]]+)\]', assumption_text)
    _hnode_dept = re.search(r'\[HIERNODE_DEPT:([^\]]+)\]', assumption_text)
    _hnode_ent  = re.search(r'\[HIERNODE_ENT:([^\]]+)\]',  assumption_text)
    _hnode_cov  = re.search(r'\[HIERNODE_COV:([^\]]+)\]',  assumption_text)

    resolved_account_ids: list[int] | None = None
    resolved_dept_ids:    list[int] | None = None
    resolved_entity_ids:  list[int] | None = None
    resolved_cov_ids:     list[int] | None = None

    if _hnode_acc or _hnode_dept or _hnode_ent or _hnode_cov:
        from database.hierarchy import (
            resolve_to_leaf_ids, normalize_hierarchy_df,
            build_hierarchy_options_from_raw,
        )
        from database.load_data import (
            load_dim_accounts, load_dim_departments,
            load_dim_entities, load_dim_coverages, load_dim_hierarchy,
        )

    if _hnode_acc and account_id is None:
        _hdf = normalize_hierarchy_df(load_dim_hierarchy("account"))
        _ddf = load_dim_accounts()
        resolved_account_ids = _resolve_node_ids_subtree(
            _hdf, _ddf, _hnode_acc.group(1), "account_id", "account_name"
        )

    if _hnode_dept and department_id is None:
        _hdf = normalize_hierarchy_df(load_dim_hierarchy("department"))
        _ddf = load_dim_departments()
        resolved_dept_ids = _resolve_node_ids_subtree(
            _hdf, _ddf, _hnode_dept.group(1), "department_id", "department_name"
        )

    if _hnode_ent and entity_id is None:
        _raw_hdf   = load_dim_hierarchy("entity")
        _ddf       = load_dim_entities()
        _node_name = _hnode_ent.group(1)
        _ent_opts  = build_hierarchy_options_from_raw(
            _raw_hdf, _ddf, "entity_id", "entity_name", group_level=4, add_all=False
        )
        _ent_match = next((o for o in _ent_opts if o.get("node_name") == _node_name), None)
        if _ent_match and _ent_match.get("ids"):
            resolved_entity_ids = _ent_match["ids"]
        else:
            resolved_entity_ids = resolve_to_leaf_ids(
                normalize_hierarchy_df(_raw_hdf), _ddf,
                _node_name, "entity_id", "entity_name"
            ) or None

    if _hnode_cov and coverage_id is None:
        _hdf = normalize_hierarchy_df(load_dim_hierarchy("coverage"))
        _ddf = load_dim_coverages()
        resolved_cov_ids = _resolve_node_ids_subtree(
            _hdf, _ddf, _hnode_cov.group(1), "coverage_id", "coverage_name"
        )

    resolved_account_ids = _expand_node_account_id(account_id, resolved_account_ids)

    if period_from and period_to:
        forecast_months = list(range(int(period_from), int(period_to) + 1))
    else:
        forecast_months = list(range(1, 13))

    def _build_dim_where(prefix: str = ""):
        """Returns (clauses_list, params_list) for the assumption scope."""
        clauses: list[str] = [
            f"{prefix}scenario_code = ?",
            f"{prefix}fiscal_year = ?",
        ]
        params: list = [scenario_code, int(fiscal_year)]

        def _add(col, single_val, multi_vals):
            if multi_vals is not None:
                ph = ",".join(["?"] * len(multi_vals))
                clauses.append(f"{prefix}{col} IN ({ph})")
                params.extend([int(v) for v in multi_vals])
            elif single_val is not None:
                clauses.append(f"{prefix}{col} = ?")
                params.append(int(single_val))

        _add("entity_id",     entity_id,     resolved_entity_ids)
        _add("coverage_id",   coverage_id,   resolved_cov_ids)
        _add("department_id", department_id, resolved_dept_ids)
        _add("account_id",    account_id,    resolved_account_ids)
        if segment_id is not None:
            clauses.append(f"{prefix}segment_id = ?")
            params.append(int(segment_id))
        if product_id is not None:
            clauses.append(f"{prefix}product_id = ?")
            params.append(int(product_id))
        return clauses, params

    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT 1 FROM sys.columns"
            " WHERE object_id = OBJECT_ID('dbo.ForecastDraft') AND name = 'assumption_id'"
        )
        _draft_has_assumption_col: bool = bool(cursor.fetchall())

        forecast_months = _get_open_forecast_months(
            cursor, scenario_code, int(fiscal_year), forecast_months
        )
        if not forecast_months:
            conn.commit()
            return {
                "run_id":        None,
                "n_rows_written": 0,
                "assumption_id": assumption_id,
                "reason": (
                    f"Toate lunile selectate din FY{fiscal_year} sunt perioade de realizări "
                    f"(actuale, închise) pentru scenariul {scenario_code}. "
                    f"Ajustările nu se aplică pe luni istorice."
                ),
            }

        ff_clauses, ff_params = _build_dim_where(prefix="")
        where_ff = " AND ".join(ff_clauses)

        _bs_account_ids = (
            resolved_account_ids if resolved_account_ids
            else ([account_id] if account_id is not None else None)
        )
        _is_bs = False
        if _bs_account_ids:
            _ph_bs = ",".join(["?"] * len(_bs_account_ids))
            cursor.execute(
                f"SELECT DISTINCT statement_type FROM dbo.DimAccount"
                f" WHERE account_id IN ({_ph_bs})",
                *[int(x) for x in _bs_account_ids],
            )
            _is_bs = {r[0] for r in cursor.fetchall()} == {"BS"}

        _eff_account_id  = account_id
        _eff_account_ids = resolved_account_ids

        if atype == "ytd_target":
            _n_open = len(forecast_months)
            _target_monthly = avalue if _is_bs else (avalue / _n_open if _n_open > 0 else 0.0)
            monthly_deltas = {}
            for m in forecast_months:
                cursor.execute(
                    f"SELECT ISNULL(SUM(mtd_rpt_amount), 0) FROM dbo.FinanceFact"
                    f" WHERE {where_ff} AND period_id = ?",
                    *ff_params, m,
                )
                _ff_m = float(cursor.fetchone()[0])
                monthly_deltas[m] = _target_monthly - _ff_m

        elif atype == "delta_value":
            if _is_bs:
                monthly_deltas = {m: avalue for m in forecast_months}
            else:
                act_weights = _compute_seasonal_weights_from_act(
                    cursor, entity_id, coverage_id, department_id,
                    _eff_account_id, forecast_months, _eff_account_ids,
                    entity_ids=resolved_entity_ids,
                    coverage_ids=resolved_cov_ids,
                    department_ids=resolved_dept_ids,
                    product_id=product_id,
                )
                monthly_deltas = {m: avalue * act_weights.get(m, 0.0) for m in forecast_months}

        elif atype in ("growth_pct", "inflation_pct", "fx_adjustment_pct", "headcount_growth_pct"):
            monthly_deltas = {}
            for m in forecast_months:
                cursor.execute(
                    f"SELECT ISNULL(SUM(mtd_rpt_amount), 0) FROM dbo.FinanceFact"
                    f" WHERE {where_ff} AND period_id = ?",
                    *ff_params, m,
                )
                monthly_deltas[m] = float(cursor.fetchone()[0]) * avalue

        elif atype == "fixed_value":
            monthly_deltas = {}
            for m in forecast_months:
                cursor.execute(
                    f"SELECT ISNULL(SUM(mtd_rpt_amount), 0) FROM dbo.FinanceFact"
                    f" WHERE {where_ff} AND period_id = ?",
                    *ff_params, m,
                )
                current_mtd = float(cursor.fetchone()[0])
                monthly_deltas[m] = avalue - current_mtd

        elif atype == "yoy_pct":

            _target_monthly_yoy: float | None = None

            if assumption_text.strip():
                cursor.execute(
                    """SELECT TOP 1 fa.assumption_value, fa.period_from, fa.period_to,
                                    fa.fiscal_year
                       FROM dbo.ForecastAssumption fa
                       WHERE fa.scenario_code   = ?
                         AND fa.assumption_text = ?
                         AND fa.assumption_type = 'ytd_target'
                         AND fa.is_active       = 1
                       ORDER BY fa.fiscal_year ASC, fa.assumption_id ASC""",
                    scenario_code, assumption_text,
                )
                _y1_row = cursor.fetchone()
                if _y1_row:
                    _y1_value    = float(_y1_row[0])
                    _y1_pfrom    = int(_y1_row[1]) if _y1_row[1] else 1
                    _y1_pto      = int(_y1_row[2]) if _y1_row[2] else 12
                    _y1_n_open   = max(_y1_pto - _y1_pfrom + 1, 1)
                    _y1_fy       = int(_y1_row[3])
                    _year_offset = max(int(fiscal_year) - _y1_fy, 1)
                    _y1_monthly  = _y1_value if _is_bs else _y1_value / _y1_n_open
                    _target_monthly_yoy = _y1_monthly * ((1.0 + avalue) ** _year_offset)

            if _target_monthly_yoy is None:
                _prior_fy = int(fiscal_year) - 1
                _prior_params = list(ff_params)
                _prior_params[1] = _prior_fy
                cursor.execute(
                    f"SELECT ISNULL(SUM(mtd_rpt_amount), 0) FROM dbo.FinanceFact"
                    f" WHERE {where_ff}",
                    *_prior_params,
                )
                _prior_annual = float(cursor.fetchone()[0])
                if _prior_annual == 0.0:
                    cursor.execute(
                        "SELECT TOP 1 fiscal_year FROM dbo.FinanceFact"
                        " WHERE scenario_code LIKE 'ACT%' AND fiscal_year <= ?"
                        " GROUP BY fiscal_year"
                        " HAVING COUNT(DISTINCT period_id) >= 6"
                        " ORDER BY fiscal_year DESC",
                        _prior_fy,
                    )
                    _act_fy_r = cursor.fetchone()
                    if _act_fy_r:
                        _act_fy = int(_act_fy_r[0])
                        _dim_params_only = list(ff_params[2:])
                        _act_dim_clauses = [c for c in ff_clauses[2:]]
                        _act_where_str = " AND ".join(
                            ["scenario_code LIKE 'ACT%'", "fiscal_year = ?"] + _act_dim_clauses
                        )
                        cursor.execute(
                            f"SELECT ISNULL(SUM(mtd_rpt_amount), 0) FROM dbo.FinanceFact"
                            f" WHERE {_act_where_str}",
                            _act_fy, *_dim_params_only,
                        )
                        _prior_annual = float(cursor.fetchone()[0])
                _target_monthly_yoy = _prior_annual * (1.0 + avalue) / 12.0

            monthly_deltas = {}
            for m in forecast_months:
                cursor.execute(
                    f"SELECT ISNULL(SUM(mtd_rpt_amount), 0) FROM dbo.FinanceFact"
                    f" WHERE {where_ff} AND period_id = ?",
                    *ff_params, m,
                )
                _ff_m = float(cursor.fetchone()[0])
                monthly_deltas[m] = _target_monthly_yoy - _ff_m

        else:
            raise ValueError(f"Unsupported assumption_type for draft: {atype}")

        run_info   = _get_or_create_adj_run(conn, scenario_code)
        run_id     = run_info["run_id"]
        version    = run_info["version"]
        scen_type  = _infer_scenario_type(scenario_code)

        fd_clauses, fd_params = _build_dim_where(prefix="fd.")
        fd_clauses = [
            "fd.forecast_run_id = ?",
            "fd.scenario_code = ?",
            "fd.fiscal_year = ?",
        ] + fd_clauses[2:]
        fd_params = [run_id, scenario_code, int(fiscal_year)] + fd_params[2:]
        del_where = " AND ".join(fd_clauses)

        if _draft_has_assumption_col:
            _check_where  = "fd.forecast_run_id = ? AND fd.assumption_id = ?"
            _check_params = [run_id, int(assumption_id)]
        else:
            _check_where  = del_where
            _check_params = fd_params

        cursor.execute(
            f"SELECT COUNT(*) FROM dbo.ForecastDraft fd WHERE {_check_where}",
            *_check_params,
        )
        _draft_has_rows = int(cursor.fetchone()[0]) > 0
        _used_act_fallback = False

        if _draft_has_rows and atype == "ytd_target":
            cursor.execute(
                f"SELECT ISNULL(SUM(fd.mtd_rpt_amount), 0)"
                f" FROM dbo.ForecastDraft fd WHERE {_check_where}",
                *_check_params,
            )
            _draft_ytd      = float(cursor.fetchone()[0])
            _new_remaining  = avalue - _draft_ytd
            _n_fc           = len(forecast_months)
            _per_month      = (_new_remaining / _n_fc) if _n_fc > 0 else 0.0
            monthly_deltas  = {m: _per_month for m in forecast_months}

        if _draft_has_rows:
            draft_base_sql = f"""
                SELECT fd.entity_id, fd.coverage_id, fd.department_id, fd.segment_id,
                       fd.product_id, fd.account_id, fd.fiscal_year, fd.period_id,
                       ISNULL(fd.mtd_lcl_amount, 0) AS mtd_lcl,
                       ISNULL(fd.mtd_ccy_amount, 0) AS mtd_ccy,
                       ISNULL(fd.mtd_rpt_amount, 0) AS mtd_rpt,
                       da.statement_type
                FROM dbo.ForecastDraft fd
                INNER JOIN dbo.DimAccount da ON fd.account_id = da.account_id
                WHERE {_check_where}
                ORDER BY fd.entity_id, fd.coverage_id, fd.department_id,
                         fd.segment_id, fd.product_id, fd.account_id, fd.period_id
            """
            cursor.execute(draft_base_sql, *_check_params)
            leaf_rows = cursor.fetchall()
            if not leaf_rows:
                _draft_has_rows = False

        if not _draft_has_rows:
            _leaf_select = """
                SELECT ff.entity_id, ff.coverage_id, ff.department_id, ff.segment_id,
                       ff.product_id, ff.account_id, ff.fiscal_year, ff.period_id,
                       ISNULL(ff.mtd_lcl_amount, 0) AS mtd_lcl,
                       ISNULL(ff.mtd_ccy_amount, 0) AS mtd_ccy,
                       ISNULL(ff.mtd_rpt_amount, 0) AS mtd_rpt,
                       da.statement_type
                FROM dbo.FinanceFact ff
                INNER JOIN dbo.DimAccount da ON ff.account_id = da.account_id
            """
            _ff_pfx_clauses, _ff_pfx_params = _build_dim_where(prefix="ff.")
            _where_ff_pfx = " AND ".join(_ff_pfx_clauses)
            leaf_sql = _leaf_select + f"WHERE {_where_ff_pfx} ORDER BY ff.entity_id, ff.coverage_id, ff.department_id, ff.segment_id, ff.product_id, ff.account_id, ff.period_id"
            cursor.execute(leaf_sql, *_ff_pfx_params)
            leaf_rows = cursor.fetchall()

            if not leaf_rows and product_id is not None:
                _ff_clauses_no_prod = [
                    c for c in ff_clauses
                    if not c.startswith("product_id")
                ]
                _ff_params_no_prod = list(ff_params)
                if product_id is not None and int(product_id) in _ff_params_no_prod:
                    _ff_params_no_prod.remove(int(product_id))
                _where_no_prod = " AND ".join(_ff_clauses_no_prod)
                cursor.execute(
                    _leaf_select + f"WHERE {_where_no_prod} ORDER BY ff.entity_id, ff.coverage_id, ff.department_id, ff.segment_id, ff.product_id, ff.account_id, ff.period_id",
                    *_ff_params_no_prod,
                )
                _rows_no_prod = cursor.fetchall()
                if _rows_no_prod:
                    leaf_rows = [
                        (r[0], r[1], r[2], r[3], product_id,
                         r[5], r[6], r[7], r[8], r[9], r[10], r[11])
                        for r in _rows_no_prod
                    ]

            if not leaf_rows and scen_type != "ACT":
                _act_extra: list[str] = []
                _act_params: list = []
                def _add_act(col, single_val, multi_vals):
                    if multi_vals is not None:
                        ph = ",".join(["?"] * len(multi_vals))
                        _act_extra.append(f"ff.{col} IN ({ph})")
                        _act_params.extend([int(v) for v in multi_vals])
                    elif single_val is not None:
                        _act_extra.append(f"ff.{col} = ?")
                        _act_params.append(int(single_val))
                _add_act("entity_id",     entity_id,     resolved_entity_ids)
                _add_act("coverage_id",   coverage_id,   resolved_cov_ids)
                _add_act("department_id", department_id, resolved_dept_ids)
                _add_act("account_id",    account_id,    resolved_account_ids)
                if segment_id is not None:
                    _act_extra.append("ff.segment_id = ?")
                    _act_params.append(int(segment_id))

                _act_dim_where = (" AND " + " AND ".join(_act_extra)) if _act_extra else ""

                cursor.execute(
                    f"""SELECT TOP 1 fiscal_year FROM dbo.FinanceFact ff
                        WHERE ff.scenario_code LIKE 'ACT%'{_act_dim_where}
                        GROUP BY fiscal_year
                        HAVING COUNT(DISTINCT ff.period_id) >= 6
                        ORDER BY fiscal_year DESC""",
                    *_act_params,
                )
                _act_fy_row = cursor.fetchone()
                if _act_fy_row:
                    _act_fy = int(_act_fy_row[0])
                    cursor.execute(
                        f"""SELECT ff.entity_id, ff.coverage_id, ff.department_id, ff.segment_id,
                                   ff.product_id, ff.account_id, ? AS fiscal_year, ff.period_id,
                                   0 AS mtd_lcl, 0 AS mtd_ccy, 0 AS mtd_rpt,
                                   da.statement_type
                            FROM dbo.FinanceFact ff
                            INNER JOIN dbo.DimAccount da ON ff.account_id = da.account_id
                            WHERE ff.scenario_code LIKE 'ACT%' AND ff.fiscal_year = ?{_act_dim_where}
                            ORDER BY ff.entity_id, ff.coverage_id, ff.department_id,
                                     ff.segment_id, ff.product_id, ff.account_id, ff.period_id""",
                        int(fiscal_year), _act_fy, *_act_params,
                    )
                    leaf_rows = cursor.fetchall()
                    if leaf_rows and product_id is not None:
                        leaf_rows = [
                            (r[0], r[1], r[2], r[3], product_id,
                             r[5], r[6], r[7], r[8], r[9], r[10], r[11])
                            for r in leaf_rows
                        ]
                    _used_act_fallback = bool(leaf_rows)

        if not leaf_rows:
            _can_synth = (
                entity_id   is not None and resolved_entity_ids   is None
                and coverage_id  is not None and resolved_cov_ids      is None
                and department_id is not None and resolved_dept_ids    is None
                and account_id   is not None and resolved_account_ids  is None
            )
            if _can_synth:
                cursor.execute(
                    "SELECT statement_type FROM dbo.DimAccount WHERE account_id = ?",
                    int(account_id),
                )
                _stmt_row = cursor.fetchone()
                if _stmt_row:
                    _synth_stmt = str(_stmt_row[0])
                    leaf_rows = [
                        (
                            entity_id, coverage_id, department_id,
                            segment_id, product_id, account_id,
                            int(fiscal_year), m,
                            0.0, 0.0, 0.0,
                            _synth_stmt,
                        )
                        for m in forecast_months
                    ]

            if not leaf_rows:
                conn.commit()
                _missing = []
                if entity_id is None and resolved_entity_ids is None:     _missing.append("Entitate")
                if coverage_id is None and resolved_cov_ids is None:      _missing.append("Acoperire")
                if department_id is None and resolved_dept_ids is None:   _missing.append("Centru de cost")
                if account_id is None and resolved_account_ids is None:   _missing.append("Linie bugetară")
                _no_data_reason = (
                    f"Intersecția selectată nu are date în {scenario_code} (FY{fiscal_year}). "
                    + (
                        f"Pentru a crea o ajustare pe o intersecție nouă (fără date existente), "
                        f"selectează valori EXACTE pentru: {', '.join(_missing)} "
                        f"(înlocuiește „Toate” cu o valoare specifică)."
                        if _missing else
                        "Verifică dacă această combinație de dimensiuni există în buget."
                    )
                )
                return {
                    "run_id": run_id,
                    "n_rows_written": 0,
                    "assumption_id": assumption_id,
                    "reason": _no_data_reason,
                }

        if forecast_months and not _used_act_fallback:
            _fm_set = set(forecast_months)
            leaf_rows = [r for r in leaf_rows if int(r[7]) in _fm_set]
        elif forecast_months and _used_act_fallback:
            _fm_set = set(forecast_months)
            leaf_rows = [r for r in leaf_rows if int(r[7]) in _fm_set]
        if not leaf_rows:
            conn.commit()
            return {"run_id": run_id, "n_rows_written": 0, "assumption_id": assumption_id}

        if _draft_has_assumption_col:
            cursor.execute(
                "DELETE fd FROM dbo.ForecastDraft fd"
                " WHERE fd.forecast_run_id = ? AND fd.assumption_id = ?",
                run_id, int(assumption_id),
            )
            cursor.execute(
                f"DELETE fd FROM dbo.ForecastDraft fd"
                f" WHERE {del_where} AND fd.assumption_id IS NULL",
                *fd_params,
            )
        else:
            cursor.execute(
                f"DELETE fd FROM dbo.ForecastDraft fd WHERE {del_where}",
                *fd_params,
            )

        if _draft_has_assumption_col:
            insert_sql = """
                INSERT INTO dbo.ForecastDraft (
                    forecast_run_id, scenario_code, scenario_type, version,
                    entity_id, coverage_id, department_id, segment_id, product_id, account_id,
                    fiscal_year, period_id, statement_type,
                    mtd_lcl_amount, mtd_ccy_amount, mtd_rpt_amount,
                    ytd_lcl_amount, ytd_ccy_amount, ytd_rpt_amount,
                    assumption_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        else:
            insert_sql = """
                INSERT INTO dbo.ForecastDraft (
                    forecast_run_id, scenario_code, scenario_type, version,
                    entity_id, coverage_id, department_id, segment_id, product_id, account_id,
                    fiscal_year, period_id, statement_type,
                    mtd_lcl_amount, mtd_ccy_amount, mtd_rpt_amount,
                    ytd_lcl_amount, ytd_ccy_amount, ytd_rpt_amount
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """

        def _opt_int(v):
            return None if v is None else int(v)

        from collections import defaultdict
        _period_abs_total: dict[int, float] = defaultdict(float)
        _period_n_rows:    dict[int, int]   = defaultdict(int)
        for r in leaf_rows:
            _pid_key = int(r[7])
            _period_abs_total[_pid_key] += abs(float(r[10]))
            _period_n_rows[_pid_key]    += 1

        payload = []
        for r in leaf_rows:
            (r_eid, r_cid, r_did, r_sid, r_product_id,
             r_aid, r_fy, r_pid,
             r_mtd_lcl, r_mtd_ccy, r_mtd_rpt,
             r_stmt) = r
            _p          = int(r_pid)
            total_delta = monthly_deltas.get(_p, 0.0)

            if abs(total_delta) < 0.001:
                leaf_delta = 0.0
            elif _period_abs_total[_p] > 0:
                leaf_delta = total_delta * abs(float(r_mtd_rpt)) / _period_abs_total[_p]
            else:
                n = _period_n_rows[_p]
                leaf_delta = total_delta / n if n > 0 else 0.0

            _row = (
                run_id, scenario_code, scen_type, version,
                _opt_int(r_eid), _opt_int(r_cid), _opt_int(r_did), _opt_int(r_sid),
                _opt_int(r_product_id),
                int(r_aid), int(r_fy), int(r_pid), str(r_stmt or "PL"),
                float(r_mtd_lcl) + leaf_delta,
                float(r_mtd_ccy) + leaf_delta,
                float(r_mtd_rpt) + leaf_delta,
                0.0, 0.0, 0.0,
            )
            if _draft_has_assumption_col:
                _row = _row + (int(assumption_id),)
            payload.append(_row)

        cursor.fast_executemany = True
        cursor.executemany(insert_sql, payload)

        cursor.execute(
            """
            UPDATE fd
            SET fd.ytd_rpt_amount = sub.ytd_rpt,
                fd.ytd_lcl_amount = sub.ytd_lcl,
                fd.ytd_ccy_amount = sub.ytd_ccy
            FROM dbo.ForecastDraft fd
            INNER JOIN (
                SELECT draft_id,
                       SUM(ISNULL(mtd_rpt_amount, 0)) OVER (
                           PARTITION BY forecast_run_id, scenario_code, fiscal_year,
                                        entity_id, coverage_id, department_id,
                                        segment_id, product_id, account_id
                           ORDER BY period_id
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS ytd_rpt,
                       SUM(ISNULL(mtd_lcl_amount, 0)) OVER (
                           PARTITION BY forecast_run_id, scenario_code, fiscal_year,
                                        entity_id, coverage_id, department_id,
                                        segment_id, product_id, account_id
                           ORDER BY period_id
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS ytd_lcl,
                       SUM(ISNULL(mtd_ccy_amount, 0)) OVER (
                           PARTITION BY forecast_run_id, scenario_code, fiscal_year,
                                        entity_id, coverage_id, department_id,
                                        segment_id, product_id, account_id
                           ORDER BY period_id
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS ytd_ccy
                FROM dbo.ForecastDraft
                WHERE forecast_run_id = ? AND scenario_code = ? AND fiscal_year = ?
            ) sub ON fd.draft_id = sub.draft_id
            """,
            run_id, scenario_code, int(fiscal_year),
        )

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return {
        "run_id":        run_id,
        "n_rows_written": len(payload),
        "assumption_id": assumption_id,
    }


def promote_assumption_to_finance_fact(assumption_id: int) -> dict:
    """
    Apply an approved assumption's breakback deltas to FinanceFact.

    For ytd_target: computes delta = new_ytd - current_ytd, distributes seasonally.
    For delta_value/growth_pct/etc: applies per-month delta directly.

    Updates existing FinanceFact rows in a transaction:
      1. Compute monthly deltas (breakback with ACT seasonal weights)
      2. UPDATE mtd amounts += delta for each forecast month
      3. Recompute ytd amounts cumulatively
      4. Mark assumption status = 'applied'

    Returns dict with n_rows_updated.
    """
    assumption = _load_assumption_by_id(assumption_id)
    if not assumption:
        raise ValueError(f"Assumption {assumption_id} not found.")

    scenario_code = assumption["scenario_code"]
    fiscal_year = assumption["fiscal_year"]
    entity_id = assumption["entity_id"]
    coverage_id = assumption["coverage_id"]
    department_id = assumption["department_id"]
    segment_id = assumption["segment_id"]
    product_id = assumption.get("product_id")
    account_id = assumption["account_id"]
    atype = assumption["assumption_type"]
    avalue = float(assumption["assumption_value"] or 0)
    period_from = assumption["period_from"]
    period_to = assumption["period_to"]
    assumption_text = assumption.get("assumption_text") or ""

    if fiscal_year is None:
        raise ValueError(f"Assumption {assumption_id} has no fiscal_year.")

    _hnode_acc  = re.search(r'\[HIERNODE_ACCT:([^\]]+)\]', assumption_text)
    _hnode_dept = re.search(r'\[HIERNODE_DEPT:([^\]]+)\]', assumption_text)
    _hnode_ent  = re.search(r'\[HIERNODE_ENT:([^\]]+)\]',  assumption_text)
    _hnode_cov  = re.search(r'\[HIERNODE_COV:([^\]]+)\]',  assumption_text)

    resolved_account_ids: list[int] | None = None
    resolved_dept_ids:    list[int] | None = None
    resolved_entity_ids:  list[int] | None = None
    resolved_cov_ids:     list[int] | None = None

    if _hnode_acc or _hnode_dept or _hnode_ent or _hnode_cov:
        from database.hierarchy import (
            resolve_to_leaf_ids, normalize_hierarchy_df,
            build_hierarchy_options_from_raw,
        )
        from database.load_data import (
            load_dim_accounts, load_dim_departments,
            load_dim_entities, load_dim_coverages, load_dim_hierarchy,
        )

    if _hnode_acc and account_id is None:
        _hdf = normalize_hierarchy_df(load_dim_hierarchy("account"))
        _ddf = load_dim_accounts()
        resolved_account_ids = _resolve_node_ids_subtree(
            _hdf, _ddf, _hnode_acc.group(1), "account_id", "account_name"
        )

    if _hnode_dept and department_id is None:
        _hdf = normalize_hierarchy_df(load_dim_hierarchy("department"))
        _ddf = load_dim_departments()
        resolved_dept_ids = _resolve_node_ids_subtree(
            _hdf, _ddf, _hnode_dept.group(1), "department_id", "department_name"
        )

    if _hnode_ent and entity_id is None:
        _raw_hdf   = load_dim_hierarchy("entity")
        _ddf       = load_dim_entities()
        _node_name = _hnode_ent.group(1)
        _ent_opts  = build_hierarchy_options_from_raw(
            _raw_hdf, _ddf, "entity_id", "entity_name", group_level=4, add_all=False
        )
        _ent_match = next((o for o in _ent_opts if o.get("node_name") == _node_name), None)
        if _ent_match and _ent_match.get("ids"):
            resolved_entity_ids = _ent_match["ids"]
        else:
            resolved_entity_ids = resolve_to_leaf_ids(
                normalize_hierarchy_df(_raw_hdf), _ddf,
                _node_name, "entity_id", "entity_name"
            ) or None

    if _hnode_cov and coverage_id is None:
        _hdf = normalize_hierarchy_df(load_dim_hierarchy("coverage"))
        _ddf = load_dim_coverages()
        resolved_cov_ids = _resolve_node_ids_subtree(
            _hdf, _ddf, _hnode_cov.group(1), "coverage_id", "coverage_name"
        )

    _unresolved = []
    if _hnode_acc  and account_id    is None and not resolved_account_ids:
        _unresolved.append(f"cont '{_hnode_acc.group(1)}'")
    if _hnode_dept and department_id is None and not resolved_dept_ids:
        _unresolved.append(f"centru de cost '{_hnode_dept.group(1)}'")
    if _hnode_ent  and entity_id     is None and not resolved_entity_ids:
        _unresolved.append(f"entitate '{_hnode_ent.group(1)}'")
    if _hnode_cov  and coverage_id   is None and not resolved_cov_ids:
        _unresolved.append(f"acoperire '{_hnode_cov.group(1)}'")
    if _unresolved:
        raise ValueError(
            "Promovare anulată — scope-ul " + ", ".join(_unresolved) +
            " nu s-a putut rezolva (nod redenumit sau șters de la crearea ajustării). "
            "NU aplic pe toate conturile (ar corupe scenariul). "
            "Recreează ajustarea cu nodurile curente din ierarhie."
        )

    resolved_account_ids = _expand_node_account_id(account_id, resolved_account_ids)

    if period_from and period_to:
        forecast_months = list(range(int(period_from), int(period_to) + 1))
    else:
        forecast_months = list(range(1, 13))

    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT 1 FROM sys.columns"
            " WHERE object_id = OBJECT_ID('dbo.ForecastDraft') AND name = 'assumption_id'"
        )
        _promo_has_assumption_col: bool = bool(cursor.fetchall())

        cursor.execute(
            "SELECT name FROM sys.columns"
            " WHERE object_id = OBJECT_ID('dbo.FinanceFact')"
            "   AND name IN ('assumption_id', 'updated_at')"
        )
        _ff_extra_cols = {r[0] for r in cursor.fetchall()}
        _ff_has_assumption_id = "assumption_id" in _ff_extra_cols
        _ff_has_updated_at    = "updated_at"    in _ff_extra_cols

        forecast_months = _get_open_forecast_months(
            cursor, scenario_code, int(fiscal_year), forecast_months
        )
        _actuals_period_cutoff: int | None = None
        if forecast_months:
            _actuals_period_cutoff = min(forecast_months) - 1
        else:
            conn.commit()
            return {
                "assumption_id":  assumption_id,
                "scenario_code":  scenario_code,
                "n_rows_updated": 0,
                "reason": (
                    f"Toate lunile din FY{fiscal_year} sunt perioade de realizări "
                    f"(actuale, închise) pentru {scenario_code}. Nu s-a scris nimic în FinanceFact."
                ),
            }

        dim_clauses = ["scenario_code = ?", "fiscal_year = ?"]
        dim_params: list = [scenario_code, int(fiscal_year)]

        def _add_dim(col: str, single_val, multi_vals):
            """Append equality or IN clause for a dimension."""
            if multi_vals is not None:
                ph = ",".join(["?"] * len(multi_vals))
                dim_clauses.append(f"{col} IN ({ph})")
                dim_params.extend([int(v) for v in multi_vals])
            elif single_val is not None:
                dim_clauses.append(f"{col} = ?")
                dim_params.append(int(single_val))

        _add_dim("entity_id",     entity_id,     resolved_entity_ids)
        _add_dim("coverage_id",   coverage_id,   resolved_cov_ids)
        _add_dim("department_id", department_id, resolved_dept_ids)
        _add_dim("account_id",    account_id,    resolved_account_ids)

        if segment_id is not None:
            dim_clauses.append("segment_id = ?")
            dim_params.append(int(segment_id))
        if product_id is not None:
            dim_clauses.append("product_id = ?")
            dim_params.append(int(product_id))

        where_base = " AND ".join(dim_clauses)

        cursor.execute(
            """SELECT TOP 1 forecast_run_id FROM dbo.ForecastRun
               WHERE write_mode    = 'MANUAL_ADJ'
                 AND status        IN ('pending', 'published')
                 AND scenario_code = ?
               ORDER BY
                 CASE status WHEN 'pending' THEN 0 ELSE 1 END,
                 created_at DESC""",
            scenario_code,
        )
        _promo_run_row = cursor.fetchone()
        if not _promo_run_row:
            raise ValueError(
                f"Nu există un ForecastRun MANUAL_ADJ (pending/published) pentru "
                f"scenariul {scenario_code}. Apasă 'Re-aplică în Draft' întâi."
            )
        _promo_run_id = int(_promo_run_row[0])

        if _promo_has_assumption_col:
            _fd_where  = "fd.forecast_run_id = ? AND fd.assumption_id = ?"
            _fd_params: list = [_promo_run_id, int(assumption_id)]
        else:
            _fd_clauses: list[str] = [
                "fd.forecast_run_id = ?",
                "fd.scenario_code   = ?",
                "fd.fiscal_year     = ?",
            ]
            _fd_params = [_promo_run_id, scenario_code, int(fiscal_year)]

            def _add_fd_dim(col: str, single_val, multi_vals):
                if multi_vals is not None:
                    ph = ",".join(["?"] * len(multi_vals))
                    _fd_clauses.append(f"fd.{col} IN ({ph})")
                    _fd_params.extend([int(v) for v in multi_vals])
                elif single_val is not None:
                    _fd_clauses.append(f"fd.{col} = ?")
                    _fd_params.append(int(single_val))

            _add_fd_dim("entity_id",     entity_id,     resolved_entity_ids)
            _add_fd_dim("coverage_id",   coverage_id,   resolved_cov_ids)
            _add_fd_dim("department_id", department_id, resolved_dept_ids)
            _add_fd_dim("account_id",    account_id,    resolved_account_ids)
            if segment_id is not None:
                _fd_clauses.append("fd.segment_id = ?")
                _fd_params.append(int(segment_id))
            if product_id is not None:
                _fd_clauses.append("fd.product_id = ?")
                _fd_params.append(int(product_id))
            if period_from and period_to:
                _fd_clauses.append("fd.period_id BETWEEN ? AND ?")
                _fd_params.extend([int(period_from), int(period_to)])

            _fd_where = " AND ".join(_fd_clauses)

        if _actuals_period_cutoff is not None and _actuals_period_cutoff > 0:
            _fd_where  = f"({_fd_where}) AND fd.period_id > ?"
            _fd_params = list(_fd_params) + [_actuals_period_cutoff]

        _upd_set = (
            "ff.mtd_rpt_amount = fd.mtd_rpt_amount,\n"
            "                    ff.mtd_lcl_amount = fd.mtd_lcl_amount,\n"
            "                    ff.mtd_ccy_amount = fd.mtd_ccy_amount"
        )
        _upd_extra_params: list = []
        if _ff_has_assumption_id:
            _upd_set += ",\n                    ff.assumption_id = ?"
            _upd_extra_params.append(int(assumption_id))
        if _ff_has_updated_at:
            _upd_set += ",\n                    ff.updated_at = GETDATE()"

        cursor.execute(
            f"""UPDATE ff
                SET {_upd_set}
                FROM dbo.FinanceFact ff
                INNER JOIN dbo.ForecastDraft fd
                    ON  ff.scenario_code            = fd.scenario_code
                    AND ff.fiscal_year              = fd.fiscal_year
                    AND ff.period_id                = fd.period_id
                    AND ISNULL(ff.entity_id,-1)     = ISNULL(fd.entity_id,-1)
                    AND ISNULL(ff.coverage_id,-1)   = ISNULL(fd.coverage_id,-1)
                    AND ISNULL(ff.department_id,-1) = ISNULL(fd.department_id,-1)
                    AND ISNULL(ff.segment_id,-1)    = ISNULL(fd.segment_id,-1)
                    AND ISNULL(ff.product_id,-1)    = ISNULL(fd.product_id,-1)
                    AND ff.account_id               = fd.account_id
                WHERE {_fd_where}""",
            *_upd_extra_params, *_fd_params,
        )
        n_updated = cursor.rowcount

        cursor.execute(
            "SELECT scenario_id FROM dbo.DimScenario WHERE scenario_code = ?",
            scenario_code,
        )
        _sc_row2 = cursor.fetchone()
        _promo_scenario_id = int(_sc_row2[0]) if _sc_row2 else None

        _ins_cols = (
            "entity_id, coverage_id, department_id, segment_id, product_id,\n"
            "                    account_id, period_id, fiscal_year,\n"
            "                    scenario_code, scenario_id, category_id,\n"
            "                    forecast_run_id,\n"
            "                    mtd_lcl_amount, mtd_ccy_amount, mtd_rpt_amount,\n"
            "                    ytd_lcl_amount, ytd_ccy_amount, ytd_rpt_amount"
        )
        _ins_select = (
            "fd.entity_id, fd.coverage_id, fd.department_id,\n"
            "                       fd.segment_id, fd.product_id,\n"
            "                       fd.account_id, fd.period_id, fd.fiscal_year,\n"
            "                       fd.scenario_code, ?, 1,\n"
            "                       fd.forecast_run_id,\n"
            "                       fd.mtd_lcl_amount, fd.mtd_ccy_amount, fd.mtd_rpt_amount,\n"
            "                       fd.ytd_lcl_amount, fd.ytd_ccy_amount, fd.ytd_rpt_amount"
        )
        _ins_extra_params: list = [_promo_scenario_id]
        if _ff_has_assumption_id:
            _ins_cols   += ", assumption_id"
            _ins_select += ", ?"
            _ins_extra_params.append(int(assumption_id))
        if _ff_has_updated_at:
            _ins_cols   += ", updated_at"
            _ins_select += ", GETDATE()"
        _ins_cols   += ", created_at"
        _ins_select += ", GETDATE()"

        cursor.execute(
            f"""INSERT INTO dbo.FinanceFact ({_ins_cols})
                SELECT {_ins_select}
                FROM dbo.ForecastDraft fd
                WHERE {_fd_where}
                  AND NOT EXISTS (
                      SELECT 1 FROM dbo.FinanceFact ff2
                      WHERE ff2.scenario_code            = fd.scenario_code
                        AND ff2.fiscal_year              = fd.fiscal_year
                        AND ff2.period_id                = fd.period_id
                        AND ISNULL(ff2.entity_id,-1)     = ISNULL(fd.entity_id,-1)
                        AND ISNULL(ff2.coverage_id,-1)   = ISNULL(fd.coverage_id,-1)
                        AND ISNULL(ff2.department_id,-1) = ISNULL(fd.department_id,-1)
                        AND ISNULL(ff2.segment_id,-1)    = ISNULL(fd.segment_id,-1)
                        AND ISNULL(ff2.product_id,-1)    = ISNULL(fd.product_id,-1)
                        AND ff2.account_id               = fd.account_id
                  )""",
            *_ins_extra_params, *_fd_params,
        )
        n_updated += cursor.rowcount

        cursor.execute(
            f"DELETE fd FROM dbo.ForecastDraft fd WHERE {_fd_where}",
            *_fd_params,
        )

        for period_id in range(1, 13):
            sql_ytd = f"""
                UPDATE ff
                SET ff.ytd_rpt_amount = sub.running_ytd,
                    ff.ytd_lcl_amount = sub.running_ytd_lcl,
                    ff.ytd_ccy_amount = sub.running_ytd_ccy
                FROM dbo.FinanceFact ff
                INNER JOIN (
                    SELECT entity_id, coverage_id, department_id, segment_id, product_id,
                           account_id,
                           SUM(ISNULL(mtd_rpt_amount, 0)) AS running_ytd,
                           SUM(ISNULL(mtd_lcl_amount, 0)) AS running_ytd_lcl,
                           SUM(ISNULL(mtd_ccy_amount, 0)) AS running_ytd_ccy
                    FROM dbo.FinanceFact
                    WHERE scenario_code = ? AND fiscal_year = ? AND period_id <= ?
                    GROUP BY entity_id, coverage_id, department_id, segment_id, product_id,
                             account_id
                ) sub
                ON ff.entity_id = sub.entity_id
                   AND ISNULL(ff.coverage_id, -1) = ISNULL(sub.coverage_id, -1)
                   AND ISNULL(ff.department_id, -1) = ISNULL(sub.department_id, -1)
                   AND ISNULL(ff.segment_id, -1) = ISNULL(sub.segment_id, -1)
                   AND ISNULL(ff.product_id, -1) = ISNULL(sub.product_id, -1)
                   AND ff.account_id = sub.account_id
                WHERE ff.scenario_code = ? AND ff.fiscal_year = ? AND ff.period_id = ?
            """
            cursor.execute(
                sql_ytd,
                scenario_code, int(fiscal_year), period_id,
                scenario_code, int(fiscal_year), period_id,
            )

        try:
            cursor.execute(
                "UPDATE dbo.ForecastAssumption SET status = 'applied' WHERE assumption_id = ?",
                int(assumption_id),
            )
        except Exception:
            pass

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return {
        "assumption_id": assumption_id,
        "scenario_code": scenario_code,
        "n_rows_updated": n_updated,
    }
