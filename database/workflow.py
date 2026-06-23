"""WorkflowStatusHistory — save and load approval workflow transitions."""
import pandas as pd
from database.connection import get_connection

VALID_STATUSES = {"Draft", "Submitted", "In Review", "Approved", "Rejected", "Published"}
VALID_TRANSITIONS = {
    "Draft":     {"Submitted"},
    "Submitted": {"In Review", "Approved", "Rejected"},
    "In Review": {"Approved", "Rejected"},
    "Rejected":  {"Draft"},
    "Approved":  set(),
}

VALID_TRANSITIONS_BY_TYPE = {
    "ForecastRun": {
        "Draft":     {"Submitted"},
        "Submitted": {"In Review", "Approved", "Rejected"},
        "In Review": {"Approved", "Rejected"},
        "Rejected":  {"Draft"},
        "Approved":  {"Published"},
        "Published": set(),
    },
}

STATUS_LABELS_RO = {
    "Draft":     "Draft",
    "Submitted": "Trimis spre aprobare",
    "In Review": "În verificare",
    "Approved":  "Aprobat",
    "Rejected":  "Respins",
    "Published": "Publicat",
}


def log_status_change(
    object_type: str,
    object_id: int,
    old_status: str | None,
    new_status: str,
    comment: str | None = None,
    changed_by: str | None = None,
) -> int:
    """
    Inserts a row into WorkflowStatusHistory.
    Returns the new workflow_history_id.
    Tries to include changed_by; falls back silently if the column doesn't exist.
    """
    conn = get_connection()
    cursor = conn.cursor()
    try:
        try:
            cursor.execute(
                """INSERT INTO dbo.WorkflowStatusHistory
                   (object_type, object_id, old_status, new_status, comment, changed_by)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                object_type, int(object_id), old_status, new_status, comment, changed_by or None,
            )
        except Exception:
            cursor.execute(
                """INSERT INTO dbo.WorkflowStatusHistory
                   (object_type, object_id, old_status, new_status, comment)
                   VALUES (?, ?, ?, ?, ?)""",
                object_type, int(object_id), old_status, new_status, comment,
            )
        conn.commit()
        cursor.execute("SELECT SCOPE_IDENTITY()")
        wh_id = cursor.fetchone()[0]
        return wh_id
    finally:
        conn.close()


def get_current_status(object_type: str, object_id: int) -> str | None:
    """Returns the latest status for a given object, or None if no history."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT TOP 1 new_status
               FROM dbo.WorkflowStatusHistory
               WHERE object_type = ? AND object_id = ?
               ORDER BY changed_at DESC""",
            object_type,
            int(object_id),
        )
        row = cursor.fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def get_workflow_history(object_type: str, object_id: int) -> pd.DataFrame:
    """Returns the full status history for an object."""
    conn = get_connection()
    try:
        return pd.read_sql(
            """SELECT workflow_history_id, object_type, object_id,
                      old_status, new_status, changed_at, comment
               FROM dbo.WorkflowStatusHistory
               WHERE object_type = ? AND object_id = ?
               ORDER BY changed_at ASC""",
            conn,
            params=[object_type, int(object_id)],
        )
    finally:
        conn.close()


def get_workflow_history_for_scenario(scenario_code: str) -> pd.DataFrame:
    """Returns all workflow entries linked to assumptions for a given scenario."""
    conn = get_connection()
    try:
        return pd.read_sql(
            """SELECT wh.workflow_history_id, wh.object_type, wh.object_id,
                      wh.old_status, wh.new_status, wh.changed_at, wh.comment,
                      fa.scenario_code, fa.assumption_type, fa.assumption_text
               FROM dbo.WorkflowStatusHistory wh
               LEFT JOIN dbo.ForecastAssumption fa
                   ON wh.object_type = 'ForecastAssumption' AND wh.object_id = fa.assumption_id
               WHERE fa.scenario_code = ?
               ORDER BY wh.changed_at DESC""",
            conn,
            params=[scenario_code.upper().strip()],
        )
    finally:
        conn.close()


def get_pending_approvals() -> pd.DataFrame:
    """Returns all objects currently in Submitted or In Review state."""
    conn = get_connection()
    try:
        return pd.read_sql(
            """SELECT wh.object_type, wh.object_id, wh.new_status AS current_status,
                      wh.changed_at, wh.comment
               FROM dbo.WorkflowStatusHistory wh
               INNER JOIN (
                   SELECT object_type, object_id, MAX(changed_at) AS last_changed
                   FROM dbo.WorkflowStatusHistory
                   GROUP BY object_type, object_id
               ) latest
               ON wh.object_type = latest.object_type
               AND wh.object_id = latest.object_id
               AND wh.changed_at = latest.last_changed
               WHERE wh.new_status IN ('Submitted', 'In Review')
               ORDER BY wh.changed_at DESC""",
            conn,
        )
    finally:
        conn.close()


def _transitions_for_type(object_type: str | None) -> dict:
    """Returns the transition map for an object type, falling back to the default one."""
    if object_type and object_type in VALID_TRANSITIONS_BY_TYPE:
        return VALID_TRANSITIONS_BY_TYPE[object_type]
    return VALID_TRANSITIONS


def can_transition(
    current_status: str | None,
    target_status: str,
    object_type: str | None = None,
) -> bool:
    """Checks if a transition is valid. ForecastRun allows Approved -> Published."""
    if current_status is None:
        current_status = "Draft"
    return target_status in _transitions_for_type(object_type).get(current_status, set())


def get_allowed_transitions(
    current_status: str | None,
    object_type: str | None = None,
) -> list[str]:
    """Returns allowed next statuses from the current one for a given object type."""
    if current_status is None:
        current_status = "Draft"
    return sorted(_transitions_for_type(object_type).get(current_status, set()))



def get_scenario_id(scenario_code: str) -> int | None:
    """Returns scenario_id from DimScenario for a given scenario_code."""
    try:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT scenario_id FROM dbo.DimScenario WHERE scenario_code = ?",
                scenario_code.upper().strip(),
            )
            row = cursor.fetchone()
            return int(row[0]) if row else None
        finally:
            conn.close()
    except Exception:
        return None


def get_scenario_workflow_status(scenario_code: str) -> str:
    """
    Returns the current workflow status for a scenario from WorkflowStatusHistory.
    Falls back to 'Draft' if no history exists.
    """
    try:
        scenario_id = get_scenario_id(scenario_code)
        if scenario_id is None:
            return "Draft"
        status = get_current_status("Scenario", scenario_id)
        return status if status else "Draft"
    except Exception:
        return "Draft"


def log_scenario_transition(
    scenario_code: str,
    new_status: str,
    comment: str | None = None,
    changed_by: str | None = None,
) -> tuple[bool, str]:
    """
    Transitions a scenario to a new workflow status.
    Returns (success: bool, message: str).
    """
    try:
        scenario_id = get_scenario_id(scenario_code)
        if scenario_id is None:
            return False, f"Scenariul '{scenario_code}' nu există în baza de date."

        current_status = get_current_status("Scenario", scenario_id) or "Draft"

        if not can_transition(current_status, new_status):
            allowed = get_allowed_transitions(current_status)
            allowed_ro = [STATUS_LABELS_RO.get(s, s) for s in allowed]
            return False, (
                f"Tranziție invalidă: {STATUS_LABELS_RO.get(current_status, current_status)} "
                f"→ {STATUS_LABELS_RO.get(new_status, new_status)}. "
                f"Permise: {', '.join(allowed_ro) if allowed_ro else 'niciuna'}."
            )

        log_status_change("Scenario", scenario_id, current_status, new_status, comment, changed_by)
        label_old = STATUS_LABELS_RO.get(current_status, current_status)
        label_new = STATUS_LABELS_RO.get(new_status, new_status)
        return True, f"Scenariul '{scenario_code}' a trecut din '{label_old}' în '{label_new}'."
    except Exception as exc:
        return False, f"Eroare la tranziție: {exc}"


def get_scenario_history(scenario_code: str) -> pd.DataFrame:
    """Returns full workflow history for a scenario, newest first."""
    try:
        scenario_id = get_scenario_id(scenario_code)
        if scenario_id is None:
            return pd.DataFrame()
        return get_workflow_history("Scenario", scenario_id)
    except Exception:
        return pd.DataFrame()


def get_all_scenarios_with_status() -> pd.DataFrame:
    """
    Returns all scenarios from DimScenario joined with their latest workflow status
    from WorkflowStatusHistory (defaults to 'Draft' if no history).
    Also returns submitted_by and approved_by when the changed_by column exists.
    """
    conn = get_connection()
    try:
        df = pd.read_sql(
            """
            SELECT
                ds.scenario_id,
                ds.scenario_code,
                ds.scenario_type,
                COALESCE(latest_wh.current_status, 'Draft') AS workflow_status,
                latest_wh.changed_at                         AS last_transition,
                latest_wh.comment                            AS last_comment,
                sub_wh.changed_by                            AS submitted_by,
                app_wh.changed_by                            AS approved_by
            FROM dbo.DimScenario ds
            LEFT JOIN (
                SELECT wh.object_id,
                       wh.new_status AS current_status,
                       wh.changed_at,
                       wh.comment
                FROM dbo.WorkflowStatusHistory wh
                INNER JOIN (
                    SELECT object_id, MAX(changed_at) AS max_ts
                    FROM dbo.WorkflowStatusHistory
                    WHERE object_type = 'Scenario'
                    GROUP BY object_id
                ) t ON wh.object_id = t.object_id AND wh.changed_at = t.max_ts
                WHERE wh.object_type = 'Scenario'
            ) latest_wh ON ds.scenario_id = latest_wh.object_id
            LEFT JOIN (
                SELECT wh2.object_id, wh2.changed_by
                FROM dbo.WorkflowStatusHistory wh2
                INNER JOIN (
                    SELECT object_id, MAX(changed_at) AS max_ts
                    FROM dbo.WorkflowStatusHistory
                    WHERE object_type = 'Scenario' AND new_status = 'Submitted'
                    GROUP BY object_id
                ) ts2 ON wh2.object_id = ts2.object_id AND wh2.changed_at = ts2.max_ts
                WHERE wh2.object_type = 'Scenario' AND wh2.new_status = 'Submitted'
            ) sub_wh ON ds.scenario_id = sub_wh.object_id
            LEFT JOIN (
                SELECT wh3.object_id, wh3.changed_by
                FROM dbo.WorkflowStatusHistory wh3
                INNER JOIN (
                    SELECT object_id, MAX(changed_at) AS max_ts
                    FROM dbo.WorkflowStatusHistory
                    WHERE object_type = 'Scenario' AND new_status = 'Approved'
                    GROUP BY object_id
                ) ts3 ON wh3.object_id = ts3.object_id AND wh3.changed_at = ts3.max_ts
                WHERE wh3.object_type = 'Scenario' AND wh3.new_status = 'Approved'
            ) app_wh ON ds.scenario_id = app_wh.object_id
            ORDER BY ds.scenario_code DESC
            """,
            conn,
        )
        conn.close()
        return df
    except Exception:
        pass
    try:
        df = pd.read_sql(
            """
            SELECT
                ds.scenario_id,
                ds.scenario_code,
                ds.scenario_type,
                COALESCE(latest_wh.current_status, 'Draft') AS workflow_status,
                latest_wh.changed_at                         AS last_transition,
                latest_wh.comment                            AS last_comment
            FROM dbo.DimScenario ds
            LEFT JOIN (
                SELECT wh.object_id,
                       wh.new_status AS current_status,
                       wh.changed_at,
                       wh.comment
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
        conn.close()
        return df
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        return pd.DataFrame()
