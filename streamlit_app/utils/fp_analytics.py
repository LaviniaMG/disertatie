"""
FP&A analytics utilities — shared measure resolution and P&L aggregation.

Used by both Dashboard and Scenario Planning pages to avoid duplicating
the measure-to-account mapping and sign-based fallback logic.

Measure keys (lowercase): "revenue", "costs", "nii", "net"
"""
from __future__ import annotations

import pandas as pd

_M = 1_000_000

MEASURE_KEYWORDS: dict[str, list[str]] = {
    "revenue": [
        "revenue", "total revenue", "income", "total income",
        "venituri", "total venituri", "venituri totale",
        "net revenue", "operating income",
    ],
    "nii": [
        "nii", "net interest income", "net interest",
        "dobanzi nete", "venituri nete din dobanzi", "net interest margin",
    ],
    "costs": [
        "costs", "total costs", "opex", "total opex", "expenses",
        "total expenses", "cheltuieli", "total cheltuieli",
        "operating expenses", "operating costs",
    ],
    "net": [
        "net profit", "profit net", "net income", "net earnings",
        "profit before tax", "profit after tax", "net result",
        "rezultat net",
    ],
}


def get_bs_account_ids(accounts_df: pd.DataFrame) -> set[int]:
    """Return account_ids with statement_type == 'BS' (Balance Sheet).

    Used to compute proxy total assets for ROA and NIM calculations.
    """
    if (
        accounts_df.empty
        or "statement_type" not in accounts_df.columns
        or "account_id" not in accounts_df.columns
    ):
        return set()
    return set(
        accounts_df.loc[accounts_df["statement_type"] == "BS", "account_id"]
        .dropna().astype(int)
    )


def total_assets(df: pd.DataFrame, bs_ids: set[int], amount_col: str = "ytd_rpt_amount") -> float:
    """Total active = SOLDUL conturilor de Activ (partea pozitivă a Bilanțului) la
    ULTIMA perioadă disponibilă.

    Bilanțul e snapshot (sold), NU flux — deci NU se însumează peste cele 12 luni
    (ar da ~12× soldul real). Și se ia DOAR Activul (valorile pozitive; Pasiv/Equity
    sunt negative în convenția datelor), nu suma absolută a întregului bilanț
    (care ar fi ~2× Activul). Vechea implementare (abs-sum pe toate lunile) umfla
    numitorul de ~25× → ROA/NIM artificial de mici (0,12% / 0,28% în loc de ~3% / ~2,7%).
    Returns 0.0 când bs_ids e gol, ca apelantul să poată împărți în siguranță.
    """
    if df.empty or not bs_ids or amount_col not in df.columns:
        return 0.0
    bs = df.loc[df["account_id"].isin(bs_ids)]
    if bs.empty:
        return 0.0
    if "period_id" in bs.columns and bs["period_id"].notna().any():
        bs = bs[bs["period_id"] == bs["period_id"].max()]
    vals = bs[amount_col].fillna(0)
    return float(vals[vals > 0].sum())


def get_pl_account_ids(accounts_df: pd.DataFrame) -> set[int]:
    """Return the set of account_ids with statement_type == 'PL'.

    Used to restrict sign-based fallback calculations to P&L accounts only,
    excluding Balance Sheet accounts (assets, liabilities, equity) which
    would otherwise pollute revenue / cost / net totals.
    Returns an empty set when the column is absent (caller gets unrestricted behaviour).
    """
    if (
        accounts_df.empty
        or "statement_type" not in accounts_df.columns
        or "account_id" not in accounts_df.columns
    ):
        return set()
    return set(
        accounts_df.loc[accounts_df["statement_type"] == "PL", "account_id"]
        .dropna().astype(int)
    )


def build_measure_ids(
    hierarchy_df: pd.DataFrame,
    accounts_df: pd.DataFrame,
) -> dict[str, set]:
    """
    Map measure buckets to sets of account_id via DimHierarchy.

    Strategy:
    - Find rows where parent_node (lowercase) matches a keyword for a measure.
    - The child_node is an account_code; resolve to account_id via accounts_df.
    - Returns empty sets when hierarchy is absent — callers fall back to sign heuristic.
    """
    result: dict[str, set] = {k: set() for k in MEASURE_KEYWORDS}

    if (
        accounts_df.empty
        or "account_code" not in accounts_df.columns
        or "account_id" not in accounts_df.columns
    ):
        return result

    code_to_id: dict[str, int] = dict(zip(
        accounts_df["account_code"].astype(str).str.upper().str.strip(),
        accounts_df["account_id"].astype(int),
    ))

    if (
        hierarchy_df.empty
        or "parent_node" not in hierarchy_df.columns
        or "child_node" not in hierarchy_df.columns
    ):
        return result

    h = hierarchy_df[["parent_node", "child_node"]].copy()
    h["_parent"] = h["parent_node"].fillna("").str.lower().str.strip()
    h["_child"] = h["child_node"].fillna("").str.upper().str.strip()

    for measure, keywords in MEASURE_KEYWORDS.items():
        kw_set = set(keywords)
        matched = h[h["_parent"].isin(kw_set)]
        result[measure] = {
            code_to_id[c]
            for c in matched["_child"]
            if c in code_to_id
        }

    if not result.get("nii"):
        try:
            from database.hierarchy import build_hierarchy_options
            _nii_nodes = {"Interest Income — Total", "Interest Expense — Total",
                          "Interest Income", "Interest Expense"}
            for _o in build_hierarchy_options(hierarchy_df, accounts_df,
                                              "account_id", "account_name", add_all=False):
                if str(_o.get("node_name")) in _nii_nodes and _o.get("ids"):
                    result["nii"].update(int(x) for x in _o["ids"])
        except Exception:
            pass

    return result


def sum_measure(
    df: pd.DataFrame,
    measure: str,
    measure_ids: dict[str, set],
    amount_col: str = "ytd_rpt_amount",
    pl_ids: set[int] | None = None,
) -> float:
    """
    Sum `amount_col` for accounts belonging to `measure`.

    Uses hierarchy-mapped account_ids when available.
    Falls back to sign heuristic when no IDs are mapped:
      revenue / nii → positive accounts
      costs         → negative accounts
      net           → all accounts

    pl_ids: set of account_ids with statement_type == 'PL'.  When provided,
    the sign-based fallback is restricted to P&L accounts, preventing Balance
    Sheet accounts (assets, liabilities) from contaminating P&L totals.
    """
    if df.empty or amount_col not in df.columns:
        return 0.0

    ids = measure_ids.get(measure, set())
    if ids:
        return float(df.loc[df["account_id"].isin(ids), amount_col].fillna(0).sum())

    scope = df if not pl_ids else df[df["account_id"].isin(pl_ids)]
    by_acc = scope.groupby("account_id")[amount_col].sum()
    if measure in ("revenue", "nii"):
        return float(by_acc[by_acc > 0].sum())
    if measure == "costs":
        return float(by_acc[by_acc < 0].sum())
    return float(by_acc.sum())


def pl_kpis(
    df: pd.DataFrame,
    measure_ids: dict[str, set] | None = None,
    accounts_df: pd.DataFrame | None = None,
) -> dict:
    """Compute standard P&L KPIs for a filtered fact DataFrame.

    accounts_df: pass DimAccount so that the sign-based fallback is restricted
    to P&L accounts (statement_type == 'PL'), keeping BS accounts out of totals.

    Uses mtd_rpt_amount intentionally: SUM(MTD over filtered rows) gives the
    correct P&L total (annual when the filter spans the year, partial when it
    spans a subset of months). Summing ytd_rpt_amount across multiple periods
    would triangular-sum cumulative values and inflate totals by ~6.5× for a
    full-year filter.
    """
    if df.empty or "mtd_rpt_amount" not in df.columns:
        return {"revenue": 0.0, "costs": 0.0, "nii": 0.0, "net": 0.0}
    ids     = measure_ids or {}
    pl_ids  = get_pl_account_ids(accounts_df) if accounts_df is not None else None
    rev = sum_measure(df, "revenue", ids, amount_col="mtd_rpt_amount", pl_ids=pl_ids)
    cst = sum_measure(df, "costs",   ids, amount_col="mtd_rpt_amount", pl_ids=pl_ids)
    nii = sum_measure(df, "nii",     ids, amount_col="mtd_rpt_amount", pl_ids=pl_ids)
    net = (sum_measure(df, "net", ids, amount_col="mtd_rpt_amount", pl_ids=pl_ids)
           if ids.get("net") else rev + cst)
    return {"revenue": rev, "costs": cst, "nii": nii, "net": net}


def delta_pct(curr: float, ref: float) -> float | None:
    """Percentage change from ref to curr. Returns None when ref is zero."""
    if ref == 0:
        return None
    return (curr - ref) / abs(ref) * 100
