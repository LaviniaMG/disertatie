import time
import pyodbc
from contextlib import contextmanager
from config.settings import (
    DB_AUTH_MODE,
    DB_DRIVER,
    DB_NAME,
    DB_PASSWORD,
    DB_SERVER,
    DB_USER,
)


def get_connection():
    conn_parts = [
        f"DRIVER={{{DB_DRIVER}}}",
        f"SERVER={DB_SERVER}",
        f"DATABASE={DB_NAME}",
        "TrustServerCertificate=yes",
    ]

    if DB_AUTH_MODE == "sql":
        if not DB_USER or not DB_PASSWORD:
            raise ValueError(
                "SQL authentication requires DB_USER and DB_PASSWORD to be set."
            )
        conn_parts.extend(
            [
                f"UID={DB_USER}",
                f"PWD={DB_PASSWORD}",
            ]
        )
    else:
        conn_parts.append("Trusted_Connection=yes")

    conn_str = ";".join(conn_parts) + ";"

    last_err: Exception | None = None
    for _attempt in range(3):
        try:
            conn = pyodbc.connect(conn_str, timeout=30)
            return conn
        except pyodbc.OperationalError as exc:
            last_err = exc
            if _attempt < 2:
                time.sleep(2 ** _attempt)
    raise last_err  # type: ignore[misc]


@contextmanager
def db_connection():
    """Context manager that opens a connection and always closes it on exit."""
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()
