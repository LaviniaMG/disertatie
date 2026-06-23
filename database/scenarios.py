"""Scenario CRUD and metadata helpers for DimScenario (enterprise columns)."""
import pandas as pd
from database.connection import get_connection



def _row_to_dict(cursor, row) -> dict:
    """Convert a pyodbc Row to a plain dict using cursor.description."""
    columns = [col[0] for col in cursor.description]
    return dict(zip(columns, row))



def parse_scenario_year(scenario_code: str) -> int | None:
    """Derive the year from scenario_code naming convention (e.g. RF09_2025 -> 2025)."""
    import re
    m = re.search(r'(\d{4})$', scenario_code.upper().strip())
    return int(m.group(1)) if m else None


def parse_scenario_month(scenario_code: str) -> int | None:
    """Derive the month from RF scenario_code (e.g. RF09_2025 -> 9). None for BDG/ACT."""
    import re
    code = scenario_code.upper().strip()
    for pat in [r'^RF(\d{1,2})_\d{4}$', r'^RF_(\d{1,2})_\d{4}$']:
        m = re.match(pat, code)
        if m:
            mo = int(m.group(1))
            return mo if 1 <= mo <= 12 else None
    return None



def get_scenario_metadata(scenario_code: str) -> dict | None:
    """
    Returns full row from DimScenario as dict, including enterprise columns.
    Returns None if not found or on error.
    Gracefully handles pre-migration state (enterprise columns may not exist yet).
    """
    try:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT
                    scenario_id,
                    scenario_code,
                    COALESCE(scenario_type, '')              AS scenario_type,
                    COALESCE(is_active, 0)                   AS is_active,
                    COALESCE(is_official, 0)                 AS is_official,
                    base_scenario_code,
                    reference_scenario_code,
                    actuals_through_period_id,
                    COALESCE(frozen_flag, 0)                 AS frozen_flag,
                    created_by,
                    created_at
                FROM dbo.DimScenario
                WHERE scenario_code = ?
                """,
                scenario_code.upper().strip(),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return _row_to_dict(cursor, row)
        finally:
            conn.close()
    except Exception:
        try:
            conn = get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT * FROM dbo.DimScenario WHERE scenario_code = ?",
                    scenario_code.upper().strip(),
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                result = _row_to_dict(cursor, row)
                for col, default in [
                    ("is_official", 0), ("base_scenario_code", None),
                    ("reference_scenario_code", None), ("actuals_through_period_id", None),
                    ("frozen_flag", 0), ("created_by", None), ("created_at", None),
                ]:
                    result.setdefault(col, default)
                return result
            finally:
                conn.close()
        except Exception:
            return None


def get_all_scenarios_full() -> pd.DataFrame:
    """
    Returns DimScenario joined with latest workflow status from WorkflowStatusHistory.
    Columns: scenario_id, scenario_code, scenario_type,
             is_official, base_scenario_code, reference_scenario_code,
             actuals_through_period_id, frozen_flag, created_by, created_at,
             workflow_status (default 'Draft'), last_transition, last_comment.
    Handles gracefully if enterprise columns don't exist yet.
    """
    try:
        conn = get_connection()
        try:
            df = pd.read_sql(
                """
                SELECT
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
                    COALESCE(latest_wh.current_status, 'Draft') AS workflow_status,
                    latest_wh.changed_at                         AS last_transition,
                    latest_wh.last_comment
                FROM dbo.DimScenario ds
                LEFT JOIN (
                    SELECT
                        wh.object_id,
                        wh.new_status  AS current_status,
                        wh.changed_at,
                        wh.comment     AS last_comment
                    FROM dbo.WorkflowStatusHistory wh
                    INNER JOIN (
                        SELECT object_id, MAX(changed_at) AS max_ts
                        FROM dbo.WorkflowStatusHistory
                        WHERE object_type = 'Scenario'
                        GROUP BY object_id
                    ) t ON wh.object_id = t.object_id AND wh.changed_at = t.max_ts
                    WHERE wh.object_type = 'Scenario'
                ) latest_wh ON ds.scenario_id = latest_wh.object_id
                ORDER BY ds.scenario_code DESC
                """,
                conn,
            )
            return df
        finally:
            conn.close()
    except Exception:
        try:
            conn = get_connection()
            try:
                df = pd.read_sql(
                    """
                    SELECT
                        ds.scenario_id,
                        ds.scenario_code,
                        COALESCE(ds.scenario_type, '') AS scenario_type,
                        COALESCE(latest_wh.current_status, 'Draft') AS workflow_status,
                        latest_wh.changed_at                         AS last_transition,
                        latest_wh.last_comment
                    FROM dbo.DimScenario ds
                    LEFT JOIN (
                        SELECT
                            wh.object_id,
                            wh.new_status  AS current_status,
                            wh.changed_at,
                            wh.comment     AS last_comment
                        FROM dbo.WorkflowStatusHistory wh
                        INNER JOIN (
                            SELECT object_id, MAX(changed_at) AS max_ts
                            FROM dbo.WorkflowStatusHistory
                            WHERE object_type = 'Scenario'
                            GROUP BY object_id
                        ) t ON wh.object_id = t.object_id AND wh.changed_at = t.max_ts
                        WHERE wh.object_type = 'Scenario'
                    ) latest_wh ON ds.scenario_id = latest_wh.object_id
                    ORDER BY ds.scenario_code DESC
                    """,
                    conn,
                )
                for col, default in [
                    ("is_official", 0), ("base_scenario_code", None),
                    ("reference_scenario_code", None), ("actuals_through_period_id", None),
                    ("frozen_flag", 0), ("created_by", None), ("created_at", None),
                ]:
                    if col not in df.columns:
                        df[col] = default
                return df
            finally:
                conn.close()
        except Exception:
            return pd.DataFrame()


def create_scenario(
    scenario_code: str,
    scenario_type: str,
    is_official: bool = False,
    base_scenario_code: str | None = None,
    reference_scenario_code: str | None = None,
    actuals_through_period_id: int | None = None,
    created_by: str | None = None,
) -> tuple[bool, str]:
    """
    Insert a new scenario into DimScenario.
    scenario_year and scenario_month are NOT stored — derive from scenario_code.
    Returns (success, message).
    """
    code = scenario_code.upper().strip()
    stype = scenario_type.upper().strip()
    try:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT 1 FROM dbo.DimScenario WHERE scenario_code = ?",
                code,
            )
            if cursor.fetchone():
                return False, f"Scenariul '{code}' există deja în baza de date."

            cursor.execute(
                """
                INSERT INTO dbo.DimScenario (
                    scenario_code, scenario_type,
                    is_official,
                    base_scenario_code, reference_scenario_code,
                    actuals_through_period_id,
                    frozen_flag,
                    created_by,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, GETDATE())
                """,
                code,
                stype,
                1 if is_official else 0,
                base_scenario_code,
                reference_scenario_code,
                actuals_through_period_id,
                created_by,
            )
            conn.commit()
            return True, f"Scenariul '{code}' a fost creat cu succes."
        finally:
            conn.close()
    except Exception as exc:
        return False, f"Eroare la creare scenariu: {exc}"


def update_scenario_metadata(
    scenario_code: str,
    **kwargs,
) -> tuple[bool, str]:
    """
    UPDATE DimScenario for the given scenario_code with any subset of:
      is_official, base_scenario_code, reference_scenario_code,
      actuals_through_period_id, frozen_flag, created_by.
    Returns (success, message).
    """
    allowed_cols = {
        "is_official", "base_scenario_code", "reference_scenario_code",
        "actuals_through_period_id", "frozen_flag", "created_by",
    }
    updates = {k: v for k, v in kwargs.items() if k in allowed_cols}
    if not updates:
        return False, "Nicio coloană validă furnizată pentru actualizare."

    code = scenario_code.upper().strip()
    set_clause = ", ".join(f"{col} = ?" for col in updates)
    values = list(updates.values())
    values.append(code)

    try:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                f"UPDATE dbo.DimScenario SET {set_clause} WHERE scenario_code = ?",
                *values,
            )
            if cursor.rowcount == 0:
                return False, f"Scenariul '{code}' nu a fost găsit."
            conn.commit()
            return True, f"Scenariul '{code}' a fost actualizat."
        finally:
            conn.close()
    except Exception as exc:
        return False, f"Eroare la actualizare scenariu: {exc}"


def _delete_from_table_if_exists(cursor, table_name: str, where_clause: str, *params) -> int:
    """Delete rows from a table only when that table exists."""
    cursor.execute("SELECT OBJECT_ID(?, 'U')", f"dbo.{table_name}")
    if cursor.fetchone()[0] is None:
        return 0

    cursor.execute(f"DELETE FROM dbo.{table_name} WHERE {where_clause}", *params)
    return int(cursor.rowcount or 0)


def _table_exists(cursor, table_name: str) -> bool:
    cursor.execute("SELECT OBJECT_ID(?, 'U')", f"dbo.{table_name}")
    return cursor.fetchone()[0] is not None


def delete_scenario(scenario_code: str, *, allow_actuals: bool = False) -> tuple[bool, str]:
    """
    Deletes a scenario and related forecast artifacts.
    ACT scenarios are protected by default because they are imported source data.
    """
    code = scenario_code.upper().strip()
    if not code:
        return False, "Codul scenariului este obligatoriu."
    if code.startswith("ACT") and not allow_actuals:
        return False, "Scenariile ACT sunt protejate. Importurile reale nu se șterg din registru."

    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT scenario_id FROM dbo.DimScenario WHERE scenario_code = ?",
            code,
        )
        row = cursor.fetchone()
        if row is None:
            return False, f"Scenariul '{code}' nu a fost găsit."

        scenario_id = int(row[0])

        deleted_counts = {
            "FinanceFact": _delete_from_table_if_exists(
                cursor,
                "FinanceFact",
                """
                scenario_code = ?
                OR scenario_id = ?
                OR forecast_run_id IN (
                    SELECT forecast_run_id FROM dbo.ForecastRun WHERE scenario_code = ?
                )
                """,
                code,
                scenario_id,
                code,
            ),
            "ForecastAssumption": _delete_from_table_if_exists(cursor, "ForecastAssumption", "scenario_code = ?", code),
            "ImportBatch": _delete_from_table_if_exists(cursor, "ImportBatch", "scenario_code = ?", code),
        }

        if _table_exists(cursor, "ForecastDraft"):
            cursor.execute(
                """
                DELETE fd
                  FROM dbo.ForecastDraft fd
             LEFT JOIN dbo.ForecastRun fr ON fr.forecast_run_id = fd.forecast_run_id
                 WHERE fd.scenario_code = ? OR fr.scenario_code = ?
                """,
                code,
                code,
            )
            deleted_counts["ForecastDraft"] = int(cursor.rowcount or 0)

        if _table_exists(cursor, "ForecastExplanation"):
            cursor.execute(
                """
                DELETE fe
                  FROM dbo.ForecastExplanation fe
             LEFT JOIN dbo.ForecastRun fr ON fr.forecast_run_id = fe.forecast_run_id
                 WHERE fe.scenario_code = ? OR fr.scenario_code = ?
                """,
                code,
                code,
            )
            deleted_counts["ForecastExplanation"] = int(cursor.rowcount or 0)

        deleted_counts["WorkflowStatusHistory"] = _delete_from_table_if_exists(
            cursor,
            "WorkflowStatusHistory",
            "object_type = 'Scenario' AND object_id = ?",
            scenario_id,
        )

        deleted_counts["ForecastRun"] = _delete_from_table_if_exists(
            cursor,
            "ForecastRun",
            "scenario_code = ?",
            code,
        )

        cursor.execute(
            """
            UPDATE dbo.DimScenario
               SET base_scenario_code = CASE WHEN base_scenario_code = ? THEN NULL ELSE base_scenario_code END,
                   reference_scenario_code = CASE WHEN reference_scenario_code = ? THEN NULL ELSE reference_scenario_code END
             WHERE base_scenario_code = ? OR reference_scenario_code = ?
            """,
            code, code, code, code,
        )
        detached_refs = int(cursor.rowcount or 0)

        cursor.execute("DELETE FROM dbo.DimScenario WHERE scenario_id = ?", scenario_id)
        if cursor.rowcount == 0:
            conn.rollback()
            return False, f"Scenariul '{code}' nu a putut fi șters."

        conn.commit()

        deleted_total = sum(deleted_counts.values())
        return (
            True,
            f"Scenariul '{code}' a fost șters. Rânduri dependente șterse: {deleted_total}; "
            f"referințe lineage decuplate: {detached_refs}."
        )
    except Exception as exc:
        conn.rollback()
        return False, f"Eroare la ștergere scenariu: {exc}"
    finally:
        conn.close()


def get_scenario_lineage(scenario_code: str, max_depth: int = 10) -> list[str]:
    """
    Returns the ancestor chain by following base_scenario_code links.
    Result is ordered from oldest ancestor to current scenario:
      ['BDG_2026', 'RF03_2026', ..., scenario_code]
    Returns [scenario_code] if no parent chain exists or on error.
    """
    code = scenario_code.upper().strip()
    chain: list[str] = []
    visited: set[str] = set()

    try:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            current = code
            for _ in range(max_depth):
                if current in visited:
                    break
                visited.add(current)
                chain.append(current)

                cursor.execute(
                    "SELECT base_scenario_code FROM dbo.DimScenario WHERE scenario_code = ?",
                    current,
                )
                row = cursor.fetchone()
                if row is None or row[0] is None:
                    break
                current = row[0].upper().strip()
        finally:
            conn.close()

        chain.reverse()
        return chain
    except Exception:
        return [code]


def freeze_scenario(scenario_code: str) -> tuple[bool, str]:
    """
    Set frozen_flag = 1 for a scenario.
    Returns (success, message).
    """
    code = scenario_code.upper().strip()
    try:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE dbo.DimScenario SET frozen_flag = 1 WHERE scenario_code = ?",
                code,
            )
            if cursor.rowcount == 0:
                return False, f"Scenariul '{code}' nu a fost găsit."
            conn.commit()
            return True, f"Scenariul '{code}' a fost înghețat (frozen_flag = 1)."
        finally:
            conn.close()
    except Exception as exc:
        return False, f"Eroare la înghețare scenariu: {exc}"
